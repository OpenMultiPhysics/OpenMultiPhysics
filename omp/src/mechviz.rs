//! Visualization data of the mechanical system on the model map (Mechanics view): the layout of
//! every mechanical component (glyph kind, ports, the recorded channels that drive it) and
//! connection, with the power flow along the connections and the energy balance derived from the
//! channels of a run.
//!
//! Power is routed through the network by energy conservation: every component has a power it
//! absorbs from its neighbors (inertias J·ω·α, springs −F·v̇, dampers and clutches their
//! dissipation, sources minus the power they deliver); the rest is attributed to the rigid bodies
//! (whose mass is not tracked) and the flows along the connections follow from Kirchhoff's law
//! over a spanning tree of the connection graph.

use crate::library::{self, Cat, Domain};
use crate::model::Project;
use crate::run::CaseResult;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

fn fin(x: f64) -> f32 {
    if x.is_finite() { x as f32 } else { 0.0 }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MechViz {
    pub layout: MechLayout,
    /// per frame: kinetic energy of the bodies, of the shafts, gravitational potential energy,
    /// elastic energy of the springs, work done by the sources (cumulative), energy dissipated
    /// by dampers and clutches (cumulative), contact count
    pub energy: Vec<[f32; 7]>,
    /// per frame and component: power absorbed from the network [W] (negative: delivers)
    pub power: Vec<Vec<f32>>,
    /// per frame and link: power flowing from end a to end b [W]
    pub flow: Vec<Vec<f32>>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MechLayout {
    pub comps: Vec<MechGeo>,
    pub links: Vec<MechLink>,
    pub lo: [f32; 2],
    pub hi: [f32; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MechGeo {
    pub name: String,
    pub kind: String,
    /// glyph class: shaft, ground, body, spring, rspring, gear, clutch, source, load, joint, other
    pub role: String,
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub pins: Vec<MechPin>,
    /// recorded channels of the component: (name, index into the case's channels)
    pub ch: Vec<(String, usize)>,
    /// numeric attributes that matter for the glyph (stiffness k, damping c, inertia j, ratio)
    pub par: Vec<(String, f64)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MechPin {
    pub name: String,
    pub pos: [f32; 2],
    pub dir: [f32; 2],
    /// 1D shaft port (otherwise 3D frame)
    pub shaft: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MechLink {
    pub a: (usize, usize),
    pub b: (usize, usize),
    pub pts: Vec<[f32; 2]>,
    pub shaft: bool,
}

fn role_of(kind: &str) -> &'static str {
    match kind {
        "shaft" => "shaft",
        "shaft_ground" | "ground" | "floor" | "fixed_support" => "ground",
        "body" | "beam" | "cable" | "plate" | "fe_line" | "fe_shell" | "fe_solid" | "conveyor" => "body",
        "tsda" | "bushing" | "distance" => "spring",
        "rsda" | "torsion_spring" => "rspring",
        "gear" | "gearbox" | "planetary" | "gear_3d" | "pulley" | "screw" | "rack_pinion" | "elastic_gear" => "gear",
        "clutch" | "brake" | "freewheel" | "torque_converter" => "clutch",
        "motor_speed" | "motor_angle" | "torque_source" | "applied_torque" | "engine" | "motor_rot" | "motor_lin" | "motor_driveline" | "motor_driveline_lin" | "lin_actuator" | "hydraulic_actuator" | "prescribed_motion" => "source",
        "force" | "pressure" => "load",
        _ => "other",
    }
}

use crate::circuit::viz::route;

/// Whether the component is part of the mechanical schematic.
fn is_mech(c: &crate::model::Component) -> bool {
    if super::circuit::is_circuit(&c.kind) || c.kind.starts_with("gas_") || c.kind.starts_with("th_") || c.kind.starts_with("chem_") {
        return false;
    }
    match library::def(&c.kind) {
        Some(d) => d.cat != Cat::Electric && d.ports.iter().any(|p| matches!(p.domain, Domain::Mech | Domain::Shaft)),
        None => false,
    }
}

/// Builds the visualization of the mechanical system from a finished case (transient: every frame;
/// static: initial and equilibrium; modal / frequency: the base state); `energy` is `Sim::energy()` at
/// every frame. None for models without mechanical components.
pub fn build(project: &Project, res: &CaseResult, energy: &[[f64; 4]]) -> Option<MechViz> {
    if res.time.is_empty() {
        return None;
    }
    let mut layout = MechLayout::default();
    let mut index: HashMap<u32, usize> = HashMap::new();
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    let mut port_geo: HashMap<(u32, String), (usize, usize, [f32; 2], [f32; 2])> = HashMap::new();
    for c in project.components.iter().filter(|c| is_mech(c)) {
        let ci = layout.comps.len();
        let size = library::map_size(c);
        let mut pins = vec![];
        for (pd, pos, dir) in library::port_points(c) {
            if !matches!(pd.domain, Domain::Mech | Domain::Shaft) {
                continue;
            }
            port_geo.insert((c.id, pd.name.clone()), (ci, pins.len(), pos, dir));
            pins.push(MechPin { name: pd.name.clone(), pos, dir, shaft: pd.domain == Domain::Shaft });
        }
        if pins.is_empty() {
            continue;
        }
        lo[0] = lo[0].min(c.pos[0] - 0.5 * size[0]);
        lo[1] = lo[1].min(c.pos[1] - 0.5 * size[1]);
        hi[0] = hi[0].max(c.pos[0] + 0.5 * size[0]);
        hi[1] = hi[1].max(c.pos[1] + 0.5 * size[1]);
        let ch: Vec<(String, usize)> = res.channels.iter().enumerate().filter(|(_, m)| m.comp == c.name).map(|(i, m)| (m.name.clone(), i)).collect();
        let p = crate::assemble::P { comp: c, project, case: res.case };
        let mut par = vec![];
        for k in ["k", "c", "inertia", "ratio", "tmax"] {
            if let Ok(v) = p.num(k)
                && library::def(&c.kind).is_some_and(|d| d.param(k).is_some()) {
                    par.push((k.to_string(), v));
                }
        }
        index.insert(c.id, ci);
        layout.comps.push(MechGeo { name: c.name.clone(), kind: c.kind.clone(), role: role_of(&c.kind).into(), pos: c.pos, size, pins, ch, par });
    }
    if layout.comps.is_empty() {
        return None;
    }
    for con in &project.connections {
        let ka = (con.a.comp, con.a.port.clone());
        let kb = (con.b.comp, con.b.port.clone());
        let (Some(&(ca, ia, pa, da)), Some(&(cb, ib, pb, db))) = (port_geo.get(&ka), port_geo.get(&kb)) else { continue };
        let pts = if con.pts.is_empty() {
            route(pa, da, pb, db)
        } else {
            let mut v = vec![pa];
            v.extend(con.pts.iter().copied());
            v.push(pb);
            v
        };
        for q in &pts {
            lo[0] = lo[0].min(q[0]);
            lo[1] = lo[1].min(q[1]);
            hi[0] = hi[0].max(q[0]);
            hi[1] = hi[1].max(q[1]);
        }
        let shaft = layout.comps[ca].pins[ia].shaft && layout.comps[cb].pins[ib].shaft;
        layout.links.push(MechLink { a: (ca, ia), b: (cb, ib), pts, shaft });
    }
    layout.lo = [lo[0] - 30.0, lo[1] - 30.0];
    layout.hi = [hi[0] + 30.0, hi[1] + 30.0];

    // spanning forest of the connection graph (roots: grounds)
    let nc = layout.comps.len();
    let mut adj: Vec<Vec<(usize, usize, bool)>> = vec![vec![]; nc];
    let mut uf: Vec<usize> = (0..nc).collect();
    fn find(u: &mut [usize], i: usize) -> usize {
        let mut r = i;
        while u[r] != r {
            r = u[r];
        }
        r
    }
    for (k, l) in layout.links.iter().enumerate() {
        let (a, b) = (l.a.0, l.b.0);
        if a == b {
            continue;
        }
        let (ra, rb) = (find(&mut uf, a), find(&mut uf, b));
        if ra != rb {
            uf[ra] = rb;
            adj[a].push((b, k, true));
            adj[b].push((a, k, false));
        }
    }
    let mut roots: Vec<usize> = (0..nc).filter(|c| layout.comps[*c].role == "ground").collect();
    roots.extend(0..nc);
    let mut seen = vec![false; nc];
    let mut order = vec![];
    let mut parent: Vec<Option<(usize, usize, bool)>> = vec![None; nc];
    for r in roots {
        if seen[r] {
            continue;
        }
        seen[r] = true;
        let mut stack = vec![r];
        while let Some(u) = stack.pop() {
            order.push(u);
            for &(v, k, fwd) in &adj[u] {
                if !seen[v] {
                    seen[v] = true;
                    parent[v] = Some((u, k, fwd));
                    stack.push(v);
                }
            }
        }
    }

    let nt = res.time.len();
    let ch = |c: &MechGeo, name: &str| c.ch.iter().find(|x| x.0 == name).map(|x| x.1);
    let val = |ci: Option<usize>, k: usize| ci.and_then(|i| res.data.get(i)).and_then(|d| d.get(k)).copied().unwrap_or(0.0);
    let par = |c: &MechGeo, n: &str| c.par.iter().find(|x| x.0 == n).map(|x| x.1).unwrap_or(0.0);
    let bodies: Vec<usize> = (0..nc).filter(|c| layout.comps[*c].role == "body").collect();
    let grounds: Vec<usize> = (0..nc).filter(|c| layout.comps[*c].role == "ground").collect();
    let sinks: Vec<usize> = if bodies.is_empty() { grounds } else { bodies };

    let mut viz = MechViz { layout: layout.clone(), ..Default::default() };
    let (mut w_in, mut e_diss) = (0.0f64, 0.0f64);
    for k in 0..nt {
        let dt = if k == 0 { 0.0 } else { res.time[k] - res.time[k - 1] };
        let mut p_abs = vec![0.0f64; nc];
        let (mut e_el, mut p_src, mut p_dis) = (0.0f64, 0.0f64, 0.0f64);
        for (i, c) in layout.comps.iter().enumerate() {
            match c.role.as_str() {
                "shaft" => {
                    p_abs[i] = par(c, "inertia") * val(ch(c, "speed"), k) * val(ch(c, "acceleration"), k);
                }
                "spring" => {
                    let (f, v, d) = (val(ch(c, "force"), k), val(ch(c, "length rate"), k), val(ch(c, "deflection"), k));
                    p_abs[i] = -f * v;
                    e_el += 0.5 * par(c, "k") * d * d;
                    p_dis += par(c, "c") * v * v;
                }
                "rspring" => {
                    if c.kind == "torsion_spring" {
                        p_abs[i] = -val(ch(c, "torque"), k) * val(ch(c, "twist rate"), k);
                        e_el += val(ch(c, "elastic energy"), k);
                        p_dis += par(c, "c") * val(ch(c, "twist rate"), k).powi(2);
                    } else {
                        let (t, w, a) = (val(ch(c, "torque"), k), val(ch(c, "angular rate"), k), val(ch(c, "angle"), k));
                        p_abs[i] = -t * w;
                        e_el += 0.5 * par(c, "k") * a * a;
                        p_dis += par(c, "c") * w * w;
                    }
                }
                "clutch" => {
                    let d = val(ch(c, "dissipated power"), k);
                    p_abs[i] = d;
                    p_dis += d;
                }
                "source" => {
                    // channels report the power delivered into the system
                    let p = ch(c, "power").map(|x| val(Some(x), k)).unwrap_or_else(|| match c.kind.as_str() {
                        "applied_torque" => 0.0,
                        _ => 0.0,
                    });
                    p_abs[i] = -p;
                    p_src += p;
                }
                _ => {}
            }
        }
        // the remainder (rigid body energies, which are not tracked per body) goes to the bodies
        let known: f64 = p_abs.iter().sum();
        if !sinks.is_empty() {
            let share = -known / sinks.len() as f64;
            for s in &sinks {
                p_abs[*s] += share;
            }
        }
        // power through the connections: subtree sums of the injected power (−absorbed)
        let mut sub: Vec<f64> = p_abs.iter().map(|x| -x).collect();
        let mut flow = vec![0.0f64; layout.links.len()];
        for &u in order.iter().rev() {
            if let Some((p, l, fwd)) = parent[u] {
                let s = sub[u];
                flow[l] = if fwd { -s } else { s };
                sub[p] += s;
            }
        }
        w_in += p_src * dt;
        e_diss += p_dis * dt;
        let e = energy.get(k).copied().unwrap_or([0.0; 4]);
        viz.energy.push([fin(e[0]), fin(e[1]), fin(e[2]), fin(e_el), fin(w_in), fin(e_diss), fin(e[3])]);
        viz.power.push(p_abs.iter().map(|x| fin(*x)).collect());
        viz.flow.push(flow.iter().map(|x| fin(*x)).collect());
    }
    Some(viz)
}
