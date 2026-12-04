//! Model validation rules. They are evaluated continuously while the model is edited
//! (issues are shown on the map; a connection that would introduce a new error is refused)
//! and again before every run (errors block the run).

use crate::library::{self, Cat, Domain};
use crate::model::{InterfaceRef, Project, StudyKind, Value};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, PartialEq)]
pub struct Issue {
    pub error: bool,
    pub comp: Option<u32>,
    pub conn: Option<usize>,
    pub msg: String,
}

impl Issue {
    pub fn text(&self, p: &Project) -> String {
        match self.comp.and_then(|c| p.comp(c)) {
            Some(c) => format!("{}: {}", c.name, self.msg),
            None => self.msg.clone(),
        }
    }
}

/// What an interface contributes to its connection node.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Owner {
    Ground,
    Body,
    /// single FEA node (rotational?)
    Node,
    /// node set: (has displacement, thermal, scalar field, has surface facets)
    Set { mech: bool, thermal: bool, scalar: bool, surface: bool, electro: bool },
    Shaft,
    Vehicle,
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
        "body" | "floor" => Owner::Body,
        "shaft" | "shaft_ground" => Owner::Shaft,
        k if crate::vehicle::is_vehicle(k) => {
            if interface == "chassis" { Owner::Body } else { Owner::Vehicle }
        }
        "beam" | "cable" if interface != "all nodes" => Owner::Node,
        "beam" | "cable" => Owner::Set { mech: true, thermal: false, scalar: false, surface: false, electro: false },
        "plate" => Owner::Set { mech: true, thermal: false, scalar: false, surface: interface == "surface", electro: false },
        "fe_line" => Owner::Set { mech: true, thermal: false, scalar: false, surface: false, electro: false },
        "fe_shell" => Owner::Set { mech: true, thermal: false, scalar: false, surface: true, electro: false },
        "fe_solid" => {
            let scalar = physics.starts_with("Scalar");
            let electro = physics.contains("electro");
            Owner::Set {
                mech: !scalar && physics != "Thermal (multiphysics)",
                thermal: physics == "Thermal (multiphysics)" || physics == "Thermo-elastic (multiphysics)" || (scalar && !electro),
                scalar,
                surface: true,
                electro,
            }
        }
        _ => match pdef.domain {
            Domain::Shaft => Owner::Shaft,
            Domain::Vehicle | Domain::Acoustic | Domain::Electric | Domain::Signal | Domain::Heat | Domain::Gas | Domain::Fluid | Domain::Refrigerant | Domain::Valvetrain => Owner::Vehicle,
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
        if let (Some(&a), Some(&b)) = (idx.get(&(con.a.comp, con.a.interface.clone())), idx.get(&(con.b.comp, con.b.interface.clone()))) {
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
    let others: Vec<&(u32, String)> = n.members[g].iter().filter(|(cid, pn)| !(*cid == c.id && pn == interface)).collect();
    if others.is_empty() {
        return Some(None);
    }
    let mut found: Option<Option<String>> = None;
    for (cid, pn) in others {
        let Some(o) = p.comp(*cid) else { continue };
        let fixed = match owner_of(o, pn) {
            Some(Owner::Ground) => Some(None),
            Some(Owner::Body) if o.kind == "floor" || (o.kind == "body" && flag(o, "fixed")) => Some(Some(o.name.clone())),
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
                pd.owner && pd.domain == Domain::Mech && !matches!(owner_of(c, &pd.name), Some(Owner::Set { mech: false, .. }) | Some(Owner::Set { scalar: true, .. }))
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
        let mech: Vec<_> = library::interfaces_of(c).into_iter().filter(|pd| pd.domain == Domain::Mech && !pd.owner).collect();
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
                        if cc.kind == "floor" || matches!(owner_of(cc, pn), Some(Owner::Ground)) {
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
            if cc.kind == "floor" || matches!(owner_of(cc, pn), Some(Owner::Ground)) {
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

fn num(c: &crate::model::Component, key: &str) -> Option<f64> {
    match c.params.get(key).cloned().or_else(|| library::def(&c.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()))? {
        Value::Num(v) => Some(v),
        Value::Int(i) => Some(i as f64),
        _ => None,
    }
}

fn choice(c: &crate::model::Component, key: &str) -> String {
    match c.params.get(key).cloned().or_else(|| library::def(&c.kind).and_then(|d| d.param(key)).map(|p| p.default.clone())) {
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
    if library::def(&c.kind).and_then(|d| d.param("angvel")).is_some() && q.vec3("angvel").map_or(false, |w| w.iter().any(|x| *x != 0.0)) {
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
fn fe_contact_estimate(c: &crate::model::Component) -> Option<(f64, f64, f64)> {
    let rho = num(c, "rho").or_else(|| num(c, "density"));
    let (Some(e_c), Some(r_s), Some(el), Some(rho)) = (num(c, "contact_young"), num(c, "contact_radius"), num(c, "size"), rho) else { return None };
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
    use crate::fe::geom::{add, cross, dot, scale, sub, unit};
    use crate::fe::Shape;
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

/// Beams with a section direction `ydir`: the section frame is built from `ydir` and the tangent, so it is ill-defined
/// where they are (nearly) parallel and the stiffness is silently wrong (an IGA rod with ydir ∥ tangent at the clamp:
/// 1.66 mm against 1.78 mm of Castigliano). Warns when the angle between them falls below 3° (sin < 0.05) anywhere
/// along the curve, and suggests the axis most perpendicular to the beam.
fn ydir_checks(p: &Project, out: &mut Vec<Issue>) {
    const ELEMENTS: [&str; 6] = ["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam", "Tapered Timoshenko beam (FPM)", "ANCF beam 3243", "ANCF beam 3333"];
    for c in &p.components {
        let tangents = match c.kind.as_str() {
            "beam" => {
                let q = crate::assemble::P { comp: c, project: p, case: 0 };
                let (Ok(a), Ok(b)) = (q.vec3("a"), q.vec3("b")) else { continue };
                vec![crate::fe::geom::unit(crate::fe::geom::sub(b, a))]
            }
            "fe_line" if ELEMENTS.contains(&choice(c, "element").as_str()) => match &c.fe {
                Some(part) => curve_tangents(&part.features),
                None => continue,
            },
            _ => continue,
        };
        let Ok(y) = (crate::assemble::P { comp: c, project: p, case: 0 }).vec3("ydir") else { continue };
        let ny = (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]).sqrt();
        if tangents.is_empty() || !(ny > 0.0) {
            continue;
        }
        // smallest sine of the angle between direction d and the tangents
        let min_sin = |d: [f64; 3]| {
            let nd = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            tangents.iter().map(|t| crate::fe::geom::dot(d, *t).abs() / nd).map(|cs| (1.0 - cs * cs).max(0.0).sqrt()).fold(f64::INFINITY, f64::min)
        };
        let s = min_sin(y);
        if !(s < 0.05) {
            continue;
        }
        let best = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].into_iter().map(|d| (min_sin(d), d)).max_by(|a, b| a.0.total_cmp(&b.0));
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
    def.params.iter().map(|p| (dist(&k, &p.key.to_lowercase()), p.key)).filter(|(d, pk)| *d <= 2 || (k.len() >= 3 && (pk.to_lowercase().contains(&k) || k.contains(&pk.to_lowercase()) && pk.len() >= 3))).min_by_key(|(d, _)| *d).map(|(_, k)| k)
}

/// All issues of the project (fast checks; meshing is not attempted).
pub fn validate(p: &Project) -> Vec<Issue> {
    if crate::subassembly::needs_flatten(p) {
        return crate::subassembly::validate(p);
    }
    let mut out = vec![];
    let err = |out: &mut Vec<Issue>, c: Option<u32>, m: String| out.push(Issue { error: true, comp: c, conn: None, msg: m });
    let warn = |out: &mut Vec<Issue>, c: Option<u32>, m: String| out.push(Issue { error: false, comp: c, conn: None, msg: m });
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
        let pa = p.comp(con.a.comp).and_then(|c| library::interfaces_of(c).into_iter().find(|x| x.name == con.a.interface));
        let pb = p.comp(con.b.comp).and_then(|c| library::interfaces_of(c).into_iter().find(|x| x.name == con.b.interface));
        let end = |r: &InterfaceRef| format!("{}.{}", p.comp(r.comp).map(|c| c.name.as_str()).unwrap_or("?"), r.interface);
        let label = format!("{} — {}", end(&con.a), end(&con.b));
        let issue = |m: String| Issue { error: true, comp: None, conn: Some(i), msg: format!("connection {label}: {m}") };
        match (pa, pb) {
            (Some(a), Some(b)) => {
                let (ka, kb) = (p.comp(con.a.comp).map(|c| c.kind.as_str()).unwrap_or(""), p.comp(con.b.comp).map(|c| c.kind.as_str()).unwrap_or(""));
                if a.domain != b.domain && !crate::thermal_net::heat_fe_pair(ka, &a, kb, &b) {
                    out.push(issue(format!("joins a {} interface to a {} interface: only interfaces of the same domain connect (delete it, and use a bridging component such as shaft_body between a shaft and a 3D body)", a.domain.name(), b.domain.name())));
                }
            }
            _ => out.push(issue("an interface does not exist on its component (the component kind changed or the file was edited): delete this connection".to_string())),
        }
        if con.a.comp == con.b.comp {
            out.push(issue("a component is connected to itself: delete it".into()));
        }
        let key = if con.a < con.b { (con.a.clone(), con.b.clone()) } else { (con.b.clone(), con.a.clone()) };
        if !pairs.insert(key) {
            out.push(Issue { error: false, comp: None, conn: Some(i), msg: format!("connection {label}: duplicate of an earlier connection") });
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
        let mech_conn: Vec<&library::InterfaceDef> = interfaces.iter().filter(|x| !x.owner && x.domain == Domain::Mech).collect();
        // ------------------------------------------------ connections category
        if def.cat == Cat::Connection && mech_conn.len() == 2 {
            let (a, b) = (&mech_conn[0].name, &mech_conn[1].name);
            if !n.connected(c.id, a) && !n.connected(c.id, b) {
                err(&mut out, id, "both sides are unconnected (ground to ground): connect at least one side to a part".into());
            } else if n.connected(c.id, a) && n.connected(c.id, b) && n.same_group(c.id, a, b) {
                err(&mut out, id, "both sides are connected to the same part".into());
            }
            for interface in [a, b] {
                for o in n.owners(p, c.id, interface) {
                    if let Owner::Set { scalar: true, .. } = o {
                        err(&mut out, id, format!("interface '{interface}' is connected to a scalar-field part, which has no displacements"));
                    }
                    if let Owner::Set { mech: false, .. } = o {
                        err(&mut out, id, format!("interface '{interface}' is connected to a thermal-only part"));
                    }
                }
            }
            // a constraint between two immovable parts has no effect: no Chrono link is created and its channels read 0
            if !["tsda", "rsda", "bushing", "hydraulic_actuator"].contains(&def.kind) && !n.same_group(c.id, a, b) {
                if let (Some(x), Some(y)) = (immovable_end(p, &n, c, a), immovable_end(p, &n, c, b)) {
                    let what = match (x, y) {
                        (Some(u), Some(v)) => Some(format!("two fixed parts ('{u}' and '{v}')")),
                        (Some(u), None) | (None, Some(u)) => Some(format!("a fixed part ('{u}') and the ground")),
                        (None, None) => None, // ground to ground: reported above
                    };
                    if let Some(what) = what {
                        warn(&mut out, id, format!("connects {what}. It has no effect and carries no load; remove it, or unfix one of the parts."));
                    }
                }
            }
            let body_only = ["tsda", "rsda", "bushing", "gear_3d", "pulley", "screw", "rack_pinion", "hydraulic_actuator", "rev_sph", "rev_trans", "universal", "point_line", "point_plane", "oldham", "rev_prismatic", "align"];
            if body_only.contains(&def.kind) {
                for interface in [a, b] {
                    if n.owners(p, c.id, interface).iter().any(|o| matches!(o, Owner::Node | Owner::Set { .. })) {
                        warn(&mut out, id, format!("'{interface}' acts on FEA nodes through an automatic rigid connector frame"));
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
                if let (Ok(za), Ok(zb)) = (q.num(ka), q.num(kb))
                    && let Err(e) = crate::mechviz::teeth::pair_radii(1.0, 1.0, za.round() as i64, zb.round() as i64) {
                    err(&mut out, id, e);
                }
            }
        }
        // ------------------------------------------------ boundary conditions
        if def.cat == Cat::Boundary && !mech_conn.is_empty() {
            let interface = &mech_conn[0].name;
            if !n.connected(c.id, interface) {
                err(&mut out, id, "is not connected: boundary conditions act on the object they are wired to".into());
            } else {
                let owners = n.owners(p, c.id, interface);
                let has = |f: &dyn Fn(&Owner) -> bool| owners.iter().any(f);
                if owners.is_empty() {
                    err(&mut out, id, "is connected only to other connectors, not to a part".into());
                }
                match c.kind.as_str() {
                    "pressure" => {
                        if !has(&|o| matches!(o, Owner::Set { surface: true, mech: true, .. })) {
                            err(&mut out, id, "needs a surface: a shell part, the plate surface or a connection area of a solid".into());
                        }
                    }
                    "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc" | "heat_source" => {
                        if !has(&|o| matches!(o, Owner::Set { thermal: true, .. })) {
                            err(&mut out, id, "needs a thermal part (multiphysics thermal / thermo-elastic or scalar heat conduction)".into());
                        }
                        if matches!(c.kind.as_str(), "convection_bc" | "radiation_bc") && has(&|o| matches!(o, Owner::Set { scalar: true, .. })) {
                            err(&mut out, id, "convection and radiation need a multiphysics thermal part (not Tetra 4_P)".into());
                        }
                    }
                    "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region" => {
                        if !has(&|o| matches!(o, Owner::Set { electro: true, .. })) {
                            err(&mut out, id, "needs an electrostatics part (Scalar field: electrostatics)".into());
                        }
                    }
                    "fixed_support" | "force" | "prescribed_motion" => {
                        if has(&|o| matches!(o, Owner::Set { mech: false, .. })) {
                            err(&mut out, id, "is connected to a part without displacements (thermal or scalar field)".into());
                        }
                        if owners.iter().all(|o| *o == Owner::Ground) && !owners.is_empty() {
                            err(&mut out, id, "is connected to ground only".into());
                        } else if c.kind != "force"
                            && let Some(Some(part)) = immovable_end(p, &n, c, interface) {
                            warn(&mut out, id, format!("acts on the fixed part '{part}': it has no effect and carries no load (no constraint is created); remove it, or unfix the part."));
                        }
                        if c.kind == "force" && choice(c, "type") == "Moment" && has(&|o| matches!(o, Owner::Set { .. } | Owner::Node)) {
                            warn(&mut out, id, "moments on FEA nodes act through an automatic rigid connector frame".into());
                        }
                        // a force whose (absolute) application point is left at the world origin while the
                        // body is elsewhere also applies the moment (0 − x_body) × F
                        if c.kind == "force" && choice(c, "type") == "Force" && choice(c, "local") != "true" {
                            let v3 = |cc: &crate::model::Component, k: &str| match cc.params.get(k).cloned().or_else(|| library::def(&cc.kind).and_then(|d| d.param(k)).map(|p| p.default.clone())) {
                                Some(Value::Vec3(v)) => v,
                                _ => [0.0; 3],
                            };
                            let pt = v3(c, "point");
                            let body = n.group_of.get(&(c.id, interface.to_string())).and_then(|g| n.members[*g].iter().filter_map(|(cid, _)| p.comp(*cid)).find(|x| x.kind == "body"));
                            if let Some(bd) = body
                                && pt == [0.0; 3] {
                                    let bp = v3(bd, "pos");
                                    let d = v3(c, "dir");
                                    let cr = [bp[1] * d[2] - bp[2] * d[1], bp[2] * d[0] - bp[0] * d[2], bp[0] * d[1] - bp[1] * d[0]];
                                    let comps = choice(c, "mode").starts_with("Components");
                                    let off = bp.iter().any(|x| x.abs() > 1e-12);
                                    if off && (comps || cr.iter().any(|x| x.abs() > 1e-12)) {
                                        warn(&mut out, id, format!("the application point is the world origin (absolute), away from {}: the force also applies a moment about its center of mass — set the point (e.g. the body position) or Body-fixed vectors", bd.name));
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
            "point_probe" if !n.connected(c.id, "at") => err(&mut out, id, "is not connected: wire its 'at' interface to the body (or FE connection area) whose point it records".into()),
            "relative_probe" if !n.connected(c.id, "A") || !n.connected(c.id, "B") => err(&mut out, id, "both interfaces (A, B) must be wired to the bodies whose relative motion it records".into()),
            "wbm_acoustics" if choice(c, "mode").starts_with("Radiation") => {
                let fe_solid = p.connections.iter().any(|x| {
                    let other = if x.a.comp == c.id && x.a.interface == "body" { Some(x.b.comp) } else if x.b.comp == c.id && x.b.interface == "body" { Some(x.a.comp) } else { None };
                    other.and_then(|o| p.comp(o)).map(|o| o.kind == "fe_solid").unwrap_or(false)
                });
                if !fe_solid && !n.owners(p, c.id, "body").contains(&Owner::Body) {
                    err(&mut out, id, "radiation needs the 'body' interface connected to a rigid body or to a connection area of an FE Solid Part".into());
                }
                if !matches!(p.study.kind, StudyKind::Transient | StudyKind::Frequency) {
                    err(&mut out, id, "radiation needs a transient study (the vibration is Fourier transformed) or a frequency-domain study".into());
                }
            }
            "wbm_acoustics" if choice(c, "mode").contains("file") && choice(c, "file").is_empty() => err(&mut out, id, "choose a WBM model file".into()),
            "vehicle_terrain" | "vehicle_driver" if !n.connected(c.id, "vehicle") => err(&mut out, id, "is not connected to a vehicle".into()),
            k if crate::vehicle::is_vehicle(k) => {
                if k == "vehicle_tracked" && choice(c, "model") == "Marder" {
                    if choice(c, "driveline") != "Simple" {
                        warn(&mut out, id, "the Marder model has only the simple driveline (Chrono leaves its braked differential steering unimplemented): it is used".into());
                    }
                    if choice(c, "engine") == "Shafts" || choice(c, "transmission").contains("shafts") {
                        warn(&mut out, id, "the Marder (about 33 t) hardly moves with the Shafts engine / transmission (the torque converter stalls the engine at about 38 rad/s): use the Simple map engine with the Automatic (simple map) transmission".into());
                    }
                }
                let mates: Vec<String> = n.group_of.get(&(c.id, "systems".to_string())).map(|g| n.members[*g].iter().filter_map(|(cid, _)| p.comp(*cid).map(|x| x.kind.clone())).collect()).unwrap_or_default();
                if !mates.iter().any(|k| k == "vehicle_terrain") {
                    warn(&mut out, id, "no terrain connected: flat rigid ground will be used".into());
                }
                if !mates.iter().any(|k| k == "vehicle_driver") {
                    warn(&mut out, id, "no driver connected: all driver inputs are zero".into());
                }
                if mates.iter().filter(|k| *k == "vehicle_terrain").count() > 1 || mates.iter().filter(|k| *k == "vehicle_driver").count() > 1 {
                    err(&mut out, id, "only one terrain and one driver can be connected".into());
                }
                let cnt = |k: &str| mates.iter().filter(|m| *m == k).count();
                if k == "vehicle_custom" {
                    for (kind, what) in [("veh_chassis", "a Chassis"), ("veh_driveline", "a Driveline"), ("veh_engine", "an Engine"), ("veh_transmission", "a Transmission"), ("veh_tire", "a Tires")] {
                        match cnt(kind) {
                            0 => err(&mut out, id, format!("needs {what} component on its systems interface")),
                            1 => {}
                            _ => err(&mut out, id, format!("has more than one {} component", &what[what.find(' ').map(|i| i + 1).unwrap_or(0)..])),
                        }
                    }
                    if cnt("veh_axle") == 0 {
                        err(&mut out, id, "needs at least one Axle component on its systems interface".into());
                    }
                } else if mates.iter().any(|m| crate::vehicle::is_subsystem(m)) {
                    err(&mut out, id, "subsystem templates can only be wired to an Assembled Wheeled Vehicle".into());
                }
            }
            k if crate::vehicle::is_subsystem(k) && !n.connected(c.id, "vehicle") => err(&mut out, id, "is not connected to an assembled vehicle".into()),
            "vehicle_metrics" if !n.connected(c.id, "vehicle") => err(&mut out, id, "is not connected to a vehicle".into()),
            k if crate::wbm_link::is_acoustic(k) && k != "ac_domain" && !n.connected(c.id, "domain") => err(&mut out, id, "is not wired to an Acoustic Fluid Domain".into()),
            "wbm_acoustics" if choice(c, "mode") == "Acoustic model built on the map" && !n.connected(c.id, "model") => err(&mut out, id, "wire the model interface to an Acoustic Fluid Domain".into()),
            "cfd_rotor" if n.connected(c.id, "acoustic") => {
                let members: Vec<(&crate::model::Component, &str)> = n.group_of.get(&(c.id, "acoustic".to_string())).map(|g| n.members[*g].iter().filter_map(|(cid, pn)| p.comp(*cid).map(|cc| (cc, pn.as_str()))).collect()).unwrap_or_default();
                let doms: Vec<&crate::model::Component> = members.iter().filter(|(cc, pn)| cc.kind == "ac_domain" && *pn == "boundaries").map(|(cc, _)| *cc).collect();
                if doms.is_empty() {
                    err(&mut out, id, "its 'acoustic' interface is wired to something other than the 'boundaries' interface of an Acoustic Fluid Domain".into());
                } else {
                    if doms.iter().any(|d| choice(d, "adim") != "3D") {
                        err(&mut out, id, "radiates in three dimensions: set the dimension of the Acoustic Fluid Domain it is wired to to 3D".into());
                    }
                    if !members.iter().any(|(cc, pn)| cc.kind == "wbm_acoustics" && *pn == "model" && choice(cc, "mode") == "Acoustic model built on the map") {
                        warn(&mut out, id, "no Acoustics (WBM) analysis in the mode 'Acoustic model built on the map' is wired to its acoustic domain: the rotor tones are not solved".into());
                    }
                    if flag(c, "floor") && !members.iter().any(|(cc, _)| cc.kind == "ac_baffle") {
                        warn(&mut out, id, "its floor is part of the direct noise model only: the wave based model has no floor (wire an Acoustic Baffle at the floor height to the domain)".into());
                    }
                }
            }
            _ => {}
        }
        // ------------------------------------------------ physical values
        let pos = |k: &str| num(c, k).map(|v| v > 0.0).unwrap_or(true);
        match c.kind.as_str() {
            "body" => {
                let shape = choice(c, "shape");
                let mm = choice(c, "mass_mode");
                if mm == "From density" && shape != "Point mass" && !pos("density") {
                    err(&mut out, id, "density must be positive".into());
                }
                if (mm != "From density" || shape == "Point mass") && !pos("mass") {
                    err(&mut out, id, "mass must be positive".into());
                }
                if mm == "Given mass, COM and inertia" && shape != "Mesh (OBJ)" {
                    err(&mut out, id, "the center of mass can only be given for a mesh body (shape 'Mesh (OBJ)')".into());
                }
                let bad = match shape.as_str() {
                    "Box" => matches!(c.params.get("size"), Some(Value::Vec3(v)) if v.iter().any(|x| *x <= 0.0)),
                    "Sphere" => !pos("radius"),
                    "Cylinder" => !pos("radius") || !pos("length"),
                    "Ellipsoid" => matches!(c.params.get("semi"), Some(Value::Vec3(v)) if v.iter().any(|x| *x <= 0.0)),
                    "Mesh (OBJ)" | "Convex hull (points file)" => choice(c, "file").is_empty(),
                    _ => false,
                };
                if bad {
                    err(&mut out, id, "geometry dimensions must be positive (or choose a file)".into());
                }
                let file = choice(c, "file");
                if shape == "Mesh (OBJ)" && crate::fe::io::is_cad(&file) && !crate::chrono::cad_available() {
                    err(&mut out, id, "STEP / IGES / BREP import needs OpenCASCADE: install it and rebuild, or export the CAD model to STL / OBJ".into());
                }
                let nc = interfaces.iter().filter(|x| n.connected(c.id, &x.name)).count();
                if nc == 0 && p.study.kind == StudyKind::Static {
                    err(&mut out, id, "is unconstrained: a static analysis needs every body to be supported".into());
                }
                // collision margin: the edges of GJK shapes (hulls, cylinders) are rounded by it
                if flag(c, "collide") {
                    // (smallest half dimension, longest side / widest other side) of the collision shape, when known
                    let size = match shape.as_str() {
                        "Cylinder" => num(c, "radius").zip(num(c, "length")).map(|(r, l)| (r.min(0.5 * l), l / (2.0 * r))),
                        "Convex hull (points file)" if !file.is_empty() => crate::fe::io::read_points(&file).ok().filter(|v| v.len() >= 4).map(|v| {
                            let ext: Vec<f64> = (0..3).map(|k| v.iter().map(|q| q[k]).fold(f64::NEG_INFINITY, f64::max) - v.iter().map(|q| q[k]).fold(f64::INFINITY, f64::min)).collect();
                            let (lo, hi) = (ext.iter().cloned().fold(f64::INFINITY, f64::min), ext.iter().cloned().fold(0.0, f64::max));
                            let mid = ext.iter().sum::<f64>() - lo - hi;
                            (0.5 * lo, hi / mid.max(1e-12))
                        }),
                        _ => None,
                    };
                    if let Some((half, aspect)) = size {
                        let m = p.study.collision_margin;
                        if half > 0.0 && m > 0.05 * half {
                            warn(&mut out, id, format!("the collision margin of the Run Setup ({} m) is larger than 5 % of the smallest half dimension of this {} ({} m): its edges are rounded by the margin, which shrinks the supported footprint and the tipping stability; use a smaller margin, or 0 (automatic: 2 % of the half dimension of each body)", crate::model::fmt_num(m), shape.to_lowercase(), crate::model::fmt_num(half)));
                        }
                        // (slender hulls need no note: Chrono is built with double-precision Bullet, which resolves them)
                        let _ = aspect;
                    }
                }
            }
            "fe_line" | "fe_shell" | "fe_solid" => {
                for k in ["size", "rho"] {
                    if !pos(k) {
                        err(&mut out, id, format!("'{k}' must be positive"));
                    }
                }
                if num(c, "growth").map(|g| g < 1.0).unwrap_or(false) {
                    err(&mut out, id, "growth rate must be ≥ 1".into());
                }
                if let (Some(a), Some(b)) = (num(c, "min_size"), num(c, "size"))
                    && a > b {
                        warn(&mut out, id, "minimum size is larger than the element size".into());
                    }
                if let Some(nu) = num(c, "nu")
                    && !(0.0..0.5).contains(&nu) {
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
                    if c.kind == "fe_line" && ct.starts_with("Surface") && !el.contains("Euler") && !el.contains("ANCF") && !el.contains("Cable") && !el.contains("cable") {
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
                                err(&mut out, id, format!("{ph} needs 'Tetra 4 (corotational)' or 'Hexa 8 (corotational)' elements"));
                            }
                            if !ph.starts_with("Scalar") && info.code == 47 {
                                err(&mut out, id, "Tetra 4_P is a scalar element: choose a scalar-field physics".into());
                            }
                            if (44..=46).contains(&info.code) {
                                warn(&mut out, id, "ANCF hexahedra assume brick-shaped elements: use a box geometry".into());
                            }
                        }
                        if (21..=23).contains(&info.code) {
                            warn(&mut out, id, "ANCF shells assume rectangular elements: best with a single rectangle geometry".into());
                        }
                    }
                }
                match &c.fe {
                    None => err(&mut out, id, "the part has no geometry: open it in the FE part editor and add a shape (a new part starts with a default box)".into()),
                    Some(fe) => {
                        if fe.features.is_empty() {
                            err(&mut out, id, "the part has no geometry: open it in the FE part editor and add a shape (a new part starts with a default box)".into());
                        }
                        for ft in &fe.features {
                            if let crate::fe::Shape::SurfaceMesh { path, .. } = &ft.shape
                                && crate::fe::io::is_cad(path) && !crate::chrono::cad_available() {
                                    err(&mut out, id, "STEP / IGES / BREP import needs OpenCASCADE: install it and rebuild, or export the CAD model to STL / OBJ".into());
                                }
                        }
                        for w in crate::fe::select::check_patch_selectors(fe) {
                            warn(&mut out, id, w);
                        }
                        let mut names = HashSet::new();
                        for a in &fe.areas {
                            if !names.insert(a.name.clone()) || library::def(&c.kind).map(|d| d.interface(&a.name).is_some()).unwrap_or(false) {
                                err(&mut out, id, format!("duplicate connection area name '{}'", a.name));
                            }
                            if a.sel.is_empty() {
                                warn(&mut out, id, format!("connection area '{}' has no selection", a.name));
                            }
                        }
                        if num(c, "n_modes").is_some() && matches!(c.params.get("reduce"), Some(Value::Bool(true))) && fe.areas.is_empty() {
                            err(&mut out, id, "modal reduction needs connection areas (boundary nodes)".into());
                        }
                        // ChModalAssembly works on nodes with 6 velocity coordinates (ChNodeFEAxyzrot): Euler / IGA / Timoshenko beams and Reissner shells
                        let ph = choice(c, "physics");
                        let field_part = ph.starts_with("Scalar") || ph.ends_with("(multiphysics)");
                        if matches!(c.params.get("reduce"), Some(Value::Bool(true))) && !field_part && crate::fe::elem_info(&el).map(|e| !matches!(e.code, 0..=3 | 20)).unwrap_or(false) {
                            err(&mut out, id, format!("modal reduction needs elements with 6-DOF nodes (Euler, IGA or Timoshenko beams, Reissner shell): '{el}' is not supported"));
                        }
                    }
                }
                if !interfaces.iter().any(|x| n.connected(c.id, &x.name)) && p.study.kind == StudyKind::Static {
                    warn(&mut out, id, "part is not connected to anything".into());
                }
            }
            "beam" | "cable" | "plate" => {
                for k in ["E", "rho"] {
                    if !pos(k) {
                        err(&mut out, id, format!("'{k}' must be positive"));
                    }
                }
            }
            "shaft" if !pos("inertia") => err(&mut out, id, "inertia must be positive".into()),
            _ => {}
        }
    }
    // study
    let st = &p.study;
    if st.kind == StudyKind::Transient {
        if st.t_end <= 0.0 {
            err(&mut out, None, "Run Setup: end time must be positive".into());
        }
        if !st.dt.is_finite() || st.dt < crate::model::MIN_TIME_STEP {
            err(&mut out, None, format!("Run Setup: time step must be at least {} s (negative, zero and smaller values are not allowed)", crate::model::fmt_sci(crate::model::MIN_TIME_STEP)));
        }
        if !st.out_dt.is_finite() || st.out_dt < crate::model::MIN_TIME_STEP {
            err(&mut out, None, format!("Run Setup: output interval must be at least {} s", crate::model::fmt_sci(crate::model::MIN_TIME_STEP)));
        } else if st.out_dt < st.dt {
            warn(&mut out, None, "Run Setup: output interval is smaller than the time step".into());
        }
    }
    if st.kind == StudyKind::Modal && st.n_modes == 0 {
        err(&mut out, None, "Run Setup: number of modes must be ≥ 1".into());
    }
    if p.components.is_empty() {
        err(&mut out, None, "the model is empty: add components (drag one from the library; add_component in the assistant) or open an example".into());
    }
    let solver = st.effective_solver();
    if !solver.available() {
        out.push(Issue { error: false, comp: None, conn: None, msg: format!("{} is not compiled into this build (Chrono without that module): ChSolverSparseLU is used instead", solver.name()) });
    }
    if st.multicore == crate::model::MulticoreMode::On {
        if !crate::chrono::multicore_available() {
            out.push(Issue { error: false, comp: None, conn: None, msg: "Chrono::Multicore is not compiled into this build: the standard Chrono system is used".into() });
        } else if let Err(e) = crate::assemble::multicore_compatible(p) {
            err(&mut out, None, format!("Run Setup → Multicore is On, but {e} (set it to Auto or Off)"));
        }
    }
    if st.kind == StudyKind::Transient && st.integrator != crate::model::Integrator::EulerImplicitLinearized
        && let Some(why) = crate::assemble::needs_linearized_euler(p) {
            out.push(Issue { error: false, comp: None, conn: None, msg: format!("{why} need(s) the linearized Euler integrator: it is used instead of {}", st.integrator.name()) });
        }
    // electrostatics parts: every part needs an electrode (the potential is otherwise undetermined), and only the
    // Static and Transient studies solve the field
    for c in p.components.iter().filter(|c| c.kind == "fe_solid" && choice(c, "physics").contains("electro")) {
        let groups: Vec<usize> = library::interfaces_of(c).iter().filter_map(|x| n.group_of.get(&(c.id, x.name.clone())).copied()).collect();
        let has_electrode = p.components.iter().any(|v| v.kind == "voltage_bc" && n.group_of.get(&(v.id, "surface".to_string())).is_some_and(|g| groups.contains(g)));
        if !has_electrode {
            err(&mut out, Some(c.id), "an electrostatics part needs at least one Electrode (Electric Potential) on a connection area: the potential is otherwise undetermined".into());
        }
        if matches!(st.kind, StudyKind::Modal | StudyKind::Frequency) {
            warn(&mut out, Some(c.id), format!("the {} study does not solve the electrostatic field: use a Static or Transient study", st.kind.name()));
        }
    }
    // frequency-domain study: harmonic inputs and what the linearization leaves out
    if st.kind == StudyKind::Frequency {
        let loads = p.components.iter().any(|c| library::HARMONIC_LOADS.iter().any(|(k, _, _)| *k == c.kind));
        let acoustic_model = p.components.iter().any(|c| c.kind == "wbm_acoustics" && !choice(c, "mode").starts_with("Radiation")) || (!p.components.iter().any(|c| !crate::circuit::is_circuit(&c.kind) && !crate::gas::is_gas(&c.kind) && library::interfaces_of(c).iter().any(|x| x.domain == Domain::Mech)) && p.components.iter().any(|c| crate::circuit::is_circuit(&c.kind) || c.kind == "gas_source"));
        if !loads && !acoustic_model {
            out.push(Issue { error: false, comp: None, conn: None, msg: "frequency-domain study without a harmonic load (Force / Moment, Pressure, Torque Source, Applied Torque): the response is zero".into() });
        }
        if st.f_min <= 0.0 || st.f_max < st.f_min {
            err(&mut out, None, "frequency-domain study: the frequency range must satisfy 0 < f_min ≤ f_max".into());
        }
        for c in &p.components {
            let msg = match c.kind.as_str() {
                "prescribed_motion" | "motor_rot" | "motor_lin" | "motor_speed" | "motor_angle" => Some("imposed motions are held at their initial state in the frequency-domain study (they are constraints, not harmonic inputs)"),
                "floor" | "conveyor" | "particle_cloud" | "granular" => Some("contact is not part of the linearized frequency-domain model"),
                "peri_solid" => Some("peridynamic matter is not linearized in the frequency-domain study"),
                k if crate::vehicle::is_vehicle(k) => Some("vehicles (tires, terrain contact, drivers) are not linearized in the frequency-domain study"),
                _ => None,
            };
            if let Some(m) = msg {
                warn(&mut out, Some(c.id), m.into());
            }
        }
    }
    // mesh quality of FE parts (from their latest mesh: preview, FE editor or run)
    for c in p.components.iter().filter(|c| c.kind.starts_with("fe_")) {
        if let Some(part) = &c.fe {
            for w in crate::fe::mesh_warnings(part) {
                // hexahedra that are invalid at a Gauss point (non-positive det J) give a wrong stiffness and mass:
                // an error. A flat corner or a jagged boundary only degrades the accuracy.
                if w.starts_with("invalid hexahedra") {
                    out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("mesh: {w}") });
                } else if w.starts_with("jagged") || w.starts_with("flat hexahedron") {
                    out.push(Issue { error: false, comp: Some(c.id), conn: None, msg: format!("mesh: {w}") });
                }
            }
        }
    }
    for c in &p.components {
        let slip = matches!(c.kind.as_str(), "clutch" | "brake" | "freewheel") || c.kind == "vehicle_json" || (c.kind == "vehicle_wheeled" && choice(c, "brake") == "Shafts");
        if slip && solver.is_direct() && st.kind == StudyKind::Transient {
            warn(&mut out, Some(c.id), "direct solvers treat clutch / brake friction limits as rigid (no slip): choose ChSolverBB, APGD or PSOR in the Run Setup for slipping clutches and brakes (rigid / shaft systems)".into());
        }
        // the clearance contact is a one-sided (unilateral) constraint: a direct solver treats it as an equality,
        // reports contradicting redundant constraints and blows up at the first contact
        if c.kind == "clearance_joint" && solver.is_direct() && st.kind == StudyKind::Transient {
            err(&mut out, Some(c.id), "the clearance joint is a one-sided contact constraint that direct solvers cannot enforce: choose ChSolverBB, APGD or PSOR in the Run Setup".into());
        }
        let rigid_vi = matches!(solver, crate::model::LinearSolver::BarzilaiBorwein | crate::model::LinearSolver::Apgd | crate::model::LinearSolver::Psor);
        // tracked vehicles (kinematic track-shoe joints, no tires), drivers and rigid terrains
        // run with the VI solvers, as in Chrono's btest_VEH_m113Acc (NSC + PSOR)
        let veh_rigid = matches!(c.kind.as_str(), "vehicle_tracked" | "vehicle_driver" | "vehicle_metrics") || (c.kind == "vehicle_terrain" && !choice(c, "type").contains("SCM"));
        let stiff = matches!(c.kind.as_str(), "elastic_gear" | "bushing" | "fe_line" | "fe_shell" | "fe_solid" | "beam" | "cable" | "plate") || (crate::vehicle::is_vehicle(&c.kind) && !veh_rigid);
        if rigid_vi && stiff {
            err(&mut out, Some(c.id), "this component has stiffness matrices (FEA, compliant loads, vehicle tires): ChSolverBB / APGD / PSOR handle rigid systems only — use a direct solver or ChSolverADMM".into());
        }
        if c.kind != "vehicle_wheeled" && slip && solver == crate::model::LinearSolver::Admm && st.kind == StudyKind::Transient {
            warn(&mut out, Some(c.id), "ChSolverADMM does not enforce clutch / brake friction limits (they stay locked); ChSolverBB, APGD or PSOR do, for systems without FEA".into());
        }
        if crate::vehicle::is_vehicle(&c.kind) && c.kind != "vehicle_tracked" && solver == crate::model::LinearSolver::SparseLU {
            err(&mut out, Some(c.id), "Chrono::Vehicle models contain redundant constraints: use the SparseQR solver or an iterative solver (Run Setup)".into());
        }
        // wheeled vehicles with deformable (FEA) tires: the linearized Euler rule drops the centripetal part of the
        // rotation of the tire mesh within a step and dissipates the wheel spin
        if c.kind == "vehicle_wheeled" && st.kind == StudyKind::Transient && matches!(choice(c, "tire").as_str(), "ANCF shell" | "Reissner shell" | "FEA (corotational)") {
            if st.integrator == crate::model::Integrator::EulerImplicitLinearized || crate::assemble::needs_linearized_euler(p).is_some() {
                warn(&mut out, Some(c.id), "deformable (FEA) tires lose their wheel spin with the linearized Euler integrator (HMMWV with ANCF tires: 21.40 → 21.24 rad/s in 5 ms, still falling): use HHT-α (Run Setup), which keeps it for about 35 % more solver time".into());
            }
            if st.dt > 5e-4 + 1e-12 {
                warn(&mut out, Some(c.id), format!("deformable (FEA) tires: use dt ≤ 5e-4 s (the Newton iteration on the rotating tire mesh needs extra factorizations above that): dt is {} s", crate::model::fmt_num(st.dt)));
            }
        }
        // tracked vehicles: the braked differential (lock clutches) and the stiff sprocket-shoe contact set the numerics
        if c.kind == "vehicle_tracked" && st.kind == StudyKind::Transient {
            if solver != crate::model::LinearSolver::BarzilaiBorwein {
                warn(&mut out, Some(c.id), "tracked vehicles: use the Barzilai-Borwein solver (Run Setup). A direct solver treats the lock clutches of the braked differential as rigid, so the vehicle cannot steer (SparseLU drifts straight ahead with saturated steering)".into());
            }
            if st.contact_method == crate::model::ContactMethod::Smc && st.dt > 5e-4 + 1e-12 {
                warn(&mut out, Some(c.id), format!("tracked vehicle with SMC contact needs dt ≤ 5e-4 s (the stiff sprocket–shoe contact is unstable with the linearized Euler rule above that; Chrono's demo_VEH_M113 uses 5e-4): dt is {} s", crate::model::fmt_num(st.dt)));
            }
        }
        // a connector between a part at rest and one that starts moving is stretched (or jumps) in the first steps
        let interfaces = library::interfaces_of(c);
        if ["A", "B"].iter().all(|pn| interfaces.iter().any(|d| d.name == *pn && !d.owner && d.domain == Domain::Mech)) {
            let speed_at = |interface: &str| -> Option<f64> {
                let g = n.group_of.get(&(c.id, interface.to_string()))?;
                let mut s: Option<f64> = None;
                for (cid, pn) in &n.members[*g] {
                    let Some(o) = p.comp(*cid) else { continue };
                    if o.kind != "floor" && matches!(owner_of(o, pn), Some(Owner::Body) | Some(Owner::Node) | Some(Owner::Set { .. })) {
                        s = Some(s.unwrap_or(0.0).max(initial_speed(p, o)?));
                    }
                }
                s
            };
            if let (Some(a), Some(b)) = (speed_at("A"), speed_at("B"))
                && ((a == 0.0 && b > 0.1) || (b == 0.0 && a > 0.1)) {
                warn(&mut out, Some(c.id), format!("connects a part at rest to one that starts at {:.1} m/s: give both the same initial velocity (vel / init_speed), otherwise the connection is stretched or jumps in the first steps", a.max(b)));
            }
        }
    }
    // rolling / spinning friction coefficients of contact materials are lengths ≥ 0
    for c in &p.components {
        for key in ["rolling_friction", "spinning_friction", "contact_rolling_friction", "contact_spinning_friction"] {
            if num(c, key).is_some_and(|v| v < 0.0) {
                err(&mut out, Some(c.id), format!("{} must be ≥ 0 (a length in m; 0 switches it off)", key.replace('_', " ")));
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
        if st.stiff_contact && matches!(solver, crate::model::LinearSolver::BarzilaiBorwein | crate::model::LinearSolver::Apgd | crate::model::LinearSolver::Psor) {
            warn(&mut out, None, "Run Setup: stiff (implicit) contact needs a direct solver: ChSolverBB / APGD / PSOR ignore the contact Jacobians (stiffness blocks), so the setting has no effect".into());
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
        let linearized = st.integrator == crate::model::Integrator::EulerImplicitLinearized || crate::assemble::needs_linearized_euler(p).is_some();
        if st.kind == StudyKind::Transient && !st.stiff_contact && st.dt > 0.0 && linearized {
            for c in p.components.iter().filter(|c| matches!(c.kind.as_str(), "fe_solid" | "fe_shell" | "fe_line") && choice(c, "contact") != "None") {
                let Some((k, m, limit)) = fe_contact_estimate(c) else { continue };
                let h = st.dt;
                let zeta = smc_damping_ratio(num(c, "contact_restitution").unwrap_or(0.2));
                let damp = (2.0 * (5.0f64 / 6.0).sqrt() * zeta * (k * m).sqrt()).min(m / (4.0 * h));
                let lhs = h * h * k + 2.0 * h * damp;
                let rhs = limit * limit * m;
                if lhs > rhs {
                    // largest step with h²·k + 2·h·c ≤ L²·m (c at its undamped-limit value): positive root
                    let h_ok = (-damp + (damp * damp + k * rhs).sqrt()) / k;
                    warn(&mut out, Some(c.id), format!(
                        "SMC contact of this FE part is not resolved by the time step: h²·k + 2·h·c = {lhs:.2e} kg exceeds the explicit stability limit {} ≈ {rhs:.2e} kg (step h = {} s, contact stiffness k ≈ {k:.2e} N/m, contact damping c ≈ {damp:.2e} N·s/m, node mass m ≈ {m:.2e} kg): the contact force is explicit and creates energy above it. Use a smaller step (dt ≲ {} s), a softer contact Young's modulus, a heavier mesh (larger elements or density), or stiff contact with a direct solver (Run Setup)",
                        if limit == 2.0 { "4·m" } else { "m" },
                        crate::model::fmt_num(h),
                        crate::model::fmt_num(h_ok)
                    ));
                }
            }
        }
        // Newton integrators (Euler implicit, HHT-α, Newmark) with the contact force evaluated at every Newton iterate but
        // without the contact Jacobian (stiff contact off): the iteration on the contact force is a fixed-point
        // iteration x ← x_pred + β·h²·(1 + α)·M⁻¹·F(x), which converges only when (1 + α)·β·h²·k/m < 1 (k: tangent
        // stiffness of the contact, m: mass it acts on). Euler implicit: β = 1, α = 0 → h²·k/m < 1 (ω·h < 1); HHT-α
        // with the α = −0.2 of the Run Setup, β = (1 − α)²/4 = 0.36 → h²·k/m < 1/(0.8·0.36) ≈ 3.5; Newmark with the
        // Chrono defaults (γ = 0.6, β = 0.3) → h²·k/m < 1/0.3 ≈ 3.3. Contact damping adds to the iteration factor and
        // is not included. With stiff contact the Jacobian makes the Newton iteration converge at any step.
        let newton_limit = match st.integrator {
            _ if linearized => None,
            crate::model::Integrator::EulerImplicit => Some(1.0),
            crate::model::Integrator::Hht => Some(1.0 / (0.8 * 0.36)),
            crate::model::Integrator::Newmark => Some(1.0 / 0.3),
            crate::model::Integrator::EulerImplicitLinearized => None,
        };
        if let (Some(limit), true, true) = (newton_limit, st.kind == StudyKind::Transient && !st.stiff_contact, st.dt > 0.0) {
            let h2 = st.dt * st.dt;
            let g = (st.gravity[0].powi(2) + st.gravity[1].powi(2) + st.gravity[2].powi(2)).sqrt();
            // (part, stiffness [N/m], mass [kg]) of every contacting FE part and rigid body
            let mut items: Vec<(&crate::model::Component, f64, f64, &str)> = vec![];
            for c in p.components.iter().filter(|c| matches!(c.kind.as_str(), "fe_solid" | "fe_shell" | "fe_line") && choice(c, "contact") != "None") {
                if let Some((k, m, _)) = fe_contact_estimate(c) {
                    items.push((c, k, m, "contact mass of a surface element"));
                }
            }
            // rigid bodies: Hertz tangent stiffness 2·E_eff·√(R·δ) at the penetration δ that carries the weight m·g
            // ((4/3)·E_eff·√R·δ^1.5 = m·g; a faster impact penetrates deeper, so this is a lower bound), against a partner
            // of the same material (the floor's if there is one) and of infinite mass; R is the sphere radius, else the
            // 0.1 m of flat contact faces as for FE parts. ν = 0.3 (Chrono's default).
            let floor_e = p.components.iter().filter(|c| c.kind == "floor").filter_map(|c| num(c, "young")).fold(None, |a: Option<f64>, e| Some(a.map_or(e, |x| x.max(e))));
            for c in p.components.iter().filter(|c| c.kind == "body" && flag(c, "collide") && !flag(c, "fixed")) {
                let Some(e_b) = num(c, "young").filter(|e| *e > 0.0) else { continue };
                let q = crate::assemble::P { comp: c, project: p, case: 0 };
                let vol = match choice(c, "shape").as_str() {
                    "Box" => q.vec3("size").ok().map(|v| v[0] * v[1] * v[2]),
                    "Sphere" => num(c, "radius").map(|r| 4.0 / 3.0 * std::f64::consts::PI * r.powi(3)),
                    "Cylinder" => num(c, "radius").zip(num(c, "length")).map(|(r, l)| std::f64::consts::PI * r * r * l),
                    "Ellipsoid" => q.vec3("semi").ok().map(|v| 4.0 / 3.0 * std::f64::consts::PI * v[0] * v[1] * v[2]),
                    _ => None,
                };
                let m = if choice(c, "mass_mode") == "From density" { num(c, "density").zip(vol).map(|(d, v)| d * v) } else { num(c, "mass") };
                let Some(m) = m.filter(|m| *m > 0.0) else { continue };
                if g <= 0.0 {
                    continue; // no weight, no penetration scale to estimate the stiffness at
                }
                let r = if choice(c, "shape") == "Sphere" { num(c, "radius").unwrap_or(0.1) } else { 0.1 };
                let e_p = floor_e.unwrap_or(e_b);
                let e_eff = 1.0 / ((1.0 - 0.09) * (1.0 / e_b + 1.0 / e_p));
                let delta = (3.0 * m * g / (4.0 * e_eff * r.sqrt())).powf(2.0 / 3.0);
                items.push((c, 2.0 * e_eff * (r * delta).sqrt(), m, "body mass"));
            }
            for (c, k, m, what) in items {
                let ratio = h2 * k / m;
                if ratio > limit {
                    warn(&mut out, Some(c.id), format!(
                        "SMC contact without contact Jacobian under {}: the Newton iteration on the contact force converges only while h²·k/m < {limit:.1}, here h²·k/m ≈ {ratio:.1} (step h = {} s, contact stiffness k ≈ {k:.2e} N/m, {what} m ≈ {m:.2e} kg), so the iterations stall or diverge. Switch on stiff contact in the Run Setup (the contact Jacobian makes the Newton iteration converge at any step; direct solver), or use the linearized Euler integrator, or a step below h_max = {} s",
                        st.integrator.name(),
                        crate::model::fmt_num(st.dt),
                        crate::model::fmt_num((limit * m / k).sqrt())
                    ));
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
    if st.kind == StudyKind::Transient && st.dt > 0.0 && matches!(st.integrator, crate::model::Integrator::Hht | crate::model::Integrator::Newmark) && crate::assemble::needs_linearized_euler(p).is_none() {
        for c in p.components.iter().filter(|c| c.kind == "fe_solid") {
            let ph = choice(c, "physics");
            if !(ph == "Thermal (multiphysics)" || ph == "Thermo-elastic (multiphysics)" || ph.starts_with("Scalar field: heat")) {
                continue;
            }
            let (Some(rho), Some(cp), Some(k), Some(size)) = (num(c, "rho"), num(c, "cp"), num(c, "k"), num(c, "size")) else { continue };
            // the smallest elements (graded meshes) have the shortest time constant
            let h = num(c, "min_size").filter(|m| *m > 0.0).map_or(size, |m| m.min(size));
            if !(rho > 0.0 && cp > 0.0 && k > 0.0 && h > 0.0) {
                continue;
            }
            let tau = rho * cp * h * h / k;
            if st.dt > 10.0 * tau {
                warn(&mut out, Some(c.id), format!(
                    "{} is not L-stable for the temperature field of this thermal FE part: the step {} s is {:.0}× its smallest thermal time constant ρ·c_p·h²/k ≈ {} s (h = {} m), so the fastest temperature modes are not damped but ring with amplification factors near −1 (oscillating temperatures, overshoot at sharp heating). Choose Euler implicit (Newton) in the Run Setup (L-stable), or a step ≲ {} s (10 time constants)",
                    st.integrator.name(),
                    crate::model::fmt_num(st.dt),
                    st.dt / tau,
                    crate::model::fmt_num(tau),
                    crate::model::fmt_num(h),
                    crate::model::fmt_num(10.0 * tau)
                ));
            }
        }
    }
    crate::circuit::link::validate(p, &mut out);
    crate::thermal_net::validate(p, &mut out);
    crate::control::validate(p, &mut out);
    crate::gas::link::validate(p, &mut out);
    crate::gas::nozzle::validate(p, &mut out);
    crate::cfd::link::validate(p, &mut out);
    housing_checks(p, &mut out);
    ydir_checks(p, &mut out);
    // ChMatterPeriLinearElastic does not use its critical stretch (its bond-breaking is marked "not ready to use" in
    // Chrono): the bonds of that material never break whatever 'max_stretch' says
    for c in p.components.iter().filter(|c| c.kind == "peri_solid" && choice(c, "material").starts_with("Linear elastic state-based")) {
        if num(c, "max_stretch").is_some_and(|v| v > 0.0) {
            warn(&mut out, Some(c.id), "the linear elastic state-based material (ChMatterPeriLinearElastic) ignores the critical bond stretch: its bonds never break, so there is no cracking or fragmentation. Use the bond-based material (ChMatterPeriBB or the implicit one) or the breakable springs for fracture, or set the critical stretch to 0".into());
        }
    }
    crate::refrig::validate(p, &mut out);
    crate::valvetrain::validate(p, &mut out);
    crate::chem::check(p, &mut out);
    for r in p.referenced_params() {
        if !p.cases.params.iter().any(|x| x.name == r) {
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
    if p.study.kind == StudyKind::Static {
        for (id, m) in static_free_parts(p, &n) {
            warn(&mut out, Some(id), m);
        }
    }
    out
}

/// Checks a connection before it is made: returns the reason it is refused, if the new
/// connection would introduce an error.
pub fn check_connection(p: &Project, a: &InterfaceRef, b: &InterfaceRef) -> Result<(), String> {
    if a.comp == b.comp {
        return Err("a component cannot be connected to itself".into());
    }
    let pa = p.comp(a.comp).and_then(|c| library::interfaces_of(c).into_iter().find(|x| x.name == a.interface));
    let pb = p.comp(b.comp).and_then(|c| library::interfaces_of(c).into_iter().find(|x| x.name == b.interface));
    let (Some(pa), Some(pb)) = (pa, pb) else { return Err("unknown interface".into()) };
    let (ka, kb) = (p.comp(a.comp).map(|c| c.kind.as_str()).unwrap_or(""), p.comp(b.comp).map(|c| c.kind.as_str()).unwrap_or(""));
    if pa.domain != pb.domain && !crate::thermal_net::heat_fe_pair(ka, &pa, kb, &pb) {
        if pa.domain == Domain::Heat || pb.domain == Domain::Heat {
            return Err("a heat interface connects to other heat interfaces or to a painted surface (connection area) of an FE Solid Part".into());
        }
        return Err(format!("cannot connect a {} interface to a {} interface", pa.domain.name(), pb.domain.name()));
    }
    if pa.owner && pb.owner {
        let (oa, ob) = (owner_of(p.comp(a.comp).unwrap(), &a.interface), owner_of(p.comp(b.comp).unwrap(), &b.interface));
        let scal = |o: Option<Owner>| matches!(o, Some(Owner::Set { scalar: true, .. }) | Some(Owner::Set { mech: false, .. }));
        if scal(oa) || scal(ob) {
            return Err("thermal-only and scalar-field parts cannot be welded to other parts".into());
        }
    }
    let before: HashSet<String> = validate(p).into_iter().filter(|i| i.error).map(|i| i.text(p)).collect();
    let mut q = p.clone();
    q.connect((a.comp, &a.interface), (b.comp, &b.interface));
    let new: Vec<String> = validate(&q)
        .into_iter()
        .filter(|i| i.error && i.conn.is_none() && (i.comp == Some(a.comp) || i.comp == Some(b.comp)))
        .map(|i| i.text(&q))
        .filter(|t| !before.contains(t))
        .collect();
    match new.first() {
        Some(m) => Err(m.clone()),
        None => Ok(()),
    }
}

/// Valid interface pairs for a connection between components `a` and `b` (optionally with a fixed
/// interface on either side), best first: unconnected interfaces before used ones, a connector wired to
/// an owner before two owners, then library order.
pub fn interface_pairs(p: &Project, a: u32, pa: Option<&str>, b: u32, pb: Option<&str>) -> Vec<(String, String)> {
    scored_pairs(p, a, pa, b, pb).into_iter().map(|(_, x, y)| (x, y)).collect()
}

/// (score class, interface of a, interface of b), best first.
fn scored_pairs(p: &Project, a: u32, pa: Option<&str>, b: u32, pb: Option<&str>) -> Vec<(i32, String, String)> {
    if a == b {
        return vec![];
    }
    let used = |c: u32, interface: &str| p.connections.iter().any(|x| (x.a.comp == c && x.a.interface == interface) || (x.b.comp == c && x.b.interface == interface));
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
            let (ra, rb) = (InterfaceRef { comp: a, interface: x.name.clone() }, InterfaceRef { comp: b, interface: y.name.clone() });
            if p.connections.iter().any(|c| (c.a == ra && c.b == rb) || (c.a == rb && c.b == ra)) || check_connection(p, &ra, &rb).is_err() {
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

/// Housing (stator) interfaces of shaft drives: the body that takes the reaction torque. Wired to a fixed body or the
/// ground it is accepted silently (it states that the reaction goes to ground); wired to an FE part it is an error.
fn housing_checks(p: &Project, out: &mut Vec<Issue>) {
    for x in &p.connections {
        for (me, other) in [(&x.a, &x.b), (&x.b, &x.a)] {
            if me.interface != "housing" {
                continue;
            }
            let Some(c) = p.comp(me.comp) else { continue };
            if !crate::library::interfaces_of(c).iter().any(|pt| pt.name == "housing" && pt.domain == crate::library::Domain::Mech) {
                continue;
            }
            let Some(o) = p.comp(other.comp) else { continue };
            // wiring the housing to the ground or a fixed body is the explicit way to state that the reaction acts on the
            // ground (no warning; an open housing interface is the one that may hint at a forgotten wire)
            if o.kind.starts_with("fe_") || matches!(o.kind.as_str(), "beam" | "cable" | "plate") {
                out.push(Issue { error: true, comp: Some(c.id), conn: None, msg: format!("the housing interface must be wired to a rigid body, not to the FE part {}", o.name) });
            }
        }
    }
}
