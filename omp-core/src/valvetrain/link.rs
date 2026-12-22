//! Valvetrains of a model: built from the `vt_*` components and their wiring, stepped with the Chrono system (the
//! camshafts read the angle, speed and acceleration of the shaft they are wired to at the start of each study step and
//! load it with the cam torque of the step), coupled to the valves of the engine cylinders of the gas network through
//! the lift of the poppet valves, with result channels, metrics and curves.

use super::cam::{Family, Follower, Lobe, Profile};
use super::defs::{GENERATED, VtPushrodParams, VtSpringParams, is_vt};
use super::engine::{Act, BINS, CamRt, Ch, Hla, Hyd, Law, Link, Node, Runtime, Shaft, Src, ValveRt};
use super::viz::{CamViz, Face, N_BASE, Part, PartKind, Viz, placement_quat};
use crate::assemble::{Ctx, P, Probe};
use crate::chrono::Sim;
use crate::issue::Issue;
use crate::model::{Component, FnSpec, Project, StudyKind};
use crate::run::{Curve, CurveDomain};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

/// How a camshaft (or the crankshaft of an actuator) is turned.
struct Drive {
    /// component name owning this drive
    comp: String,
    /// cam revolutions per revolution of the wired shaft
    ratio: f64,
    /// angle offset [rad]
    angle0: f64,
    /// Chrono shaft that sets the angle (None: speed function)
    sid: Option<i32>,
    /// index into `VtRt::couples` of the torque item that loads the shaft
    couple: Option<usize>,
    /// speed function [rpm] of a drive without a shaft
    rpm: Option<FnSpec>,
    /// angle of a drive without a shaft [rad]
    angle: f64,
}

/// A valve whose lift drives the flow area of an engine cylinder valve, and whose valve head
/// receives the cylinder-to-port gas pressure load `(p_cyl − p_port) · A_head` from the gas network.
struct GasLift {
    valve: usize,
    slot: usize,
    cyl_vol: usize,
    port: Option<crate::gas::net::NodeRef>,
}

/// Valvetrains of a model (all `vt_*` components together form one dynamic model).
pub struct VtRt {
    pub rt: Runtime,
    drives: Vec<Drive>,
    /// (Chrono shaft, torque item): the camshaft torque acts on the shaft, its reaction on the ground
    couples: Vec<(i32, i32)>,
    buf: Arc<Mutex<Vec<f64>>>,
    gas: Vec<GasLift>,
    /// valve component → valve index
    valve_of: HashMap<u32, usize>,
    /// per cam: component name, plot the profile curves, allowable Hertz stress [Pa], minimum radius of curvature
    cam_info: Vec<CamInfo>,
    /// per spring: (component, link)
    springs: Vec<(String, usize)>,
    /// largest force of every pushrod link relative to its buckling load: (component, link)
    rods: Vec<(String, usize)>,
    saved_rpm: HashMap<String, FnSpec>,
    /// result channel (index into `Runtime::out`) of every value the 3D drawing reads each frame, valve after valve
    /// (usize::MAX: no such channel, the value is 0); see `viz_values`
    viz_slots: Vec<usize>,
}

struct CamInfo {
    plot: bool,
    hertz_limit: f64,
}

/// Wiring of the valvetrain interfaces: peers of every (component, interface).
struct Wires {
    peers: HashMap<(u32, String), Vec<(u32, String)>>,
}

impl Wires {
    fn of(project: &Project) -> Wires {
        let mut peers: HashMap<(u32, String), Vec<(u32, String)>> = HashMap::new();
        for c in &project.connections {
            peers.entry((c.a.comp, c.a.interface.clone())).or_default().push((c.b.comp, c.b.interface.clone()));
            peers.entry((c.b.comp, c.b.interface.clone())).or_default().push((c.a.comp, c.a.interface.clone()));
        }
        Wires { peers }
    }

    fn all(&self, id: u32, interface: &str) -> &[(u32, String)] {
        self.peers.get(&(id, interface.to_string())).map(|v| v.as_slice()).unwrap_or(&[])
    }
}

/// Follows the chain from the interface `interface` of the valve back to its cam: (cam component, elements from the cam
/// to the valve).
fn trace(project: &Project, w: &Wires, valve: u32, interface: &str) -> Result<(u32, Vec<u32>), (u32, String)> {
    let mut cur = (valve, interface.to_string());
    let mut rev: Vec<u32> = vec![];
    for _ in 0..24 {
        let ps = w.all(cur.0, &cur.1);
        let Some(first) = ps.first() else {
            return Err((
                cur.0,
                format!(
                    "'{}' is not wired: connect it to the 'out' interface of the part before it, or to the 'follower' of a cam",
                    cur.1
                ),
            ));
        };
        if ps.len() > 1 {
            return Err((
                cur.0,
                format!(
                    "'{}' is wired more than once: a chain does not branch backwards (the cam may feed several parts, but a part is driven from one side)",
                    cur.1
                ),
            ));
        }
        let Some(pc) = project.comp(first.0) else { return Err((cur.0, "broken valvetrain connection".into())) };
        match (pc.kind.as_str(), first.1.as_str()) {
            ("vt_cam", "follower") => {
                rev.reverse();
                return Ok((pc.id, rev));
            }
            ("vt_tappet" | "vt_pushrod" | "vt_rocker" | "vt_hydraulic" | "vt_desmo", "out") => {
                rev.push(pc.id);
                cur = (pc.id, "in".to_string());
            }
            (k, i) => {
                return Err((
                    cur.0,
                    format!(
                        "'{}' is wired to the '{i}' interface of {} ({k}): wire it to the 'out' of the part before it or the 'follower' of a cam",
                        cur.1, pc.name
                    ),
                ));
            }
        }
    }
    Err((valve, "the chain loops or is too long".into()))
}

fn series(a: f64, b: f64) -> f64 {
    1.0 / (1.0 / a + 1.0 / b)
}

fn kg(p: &P, key: &str) -> Result<f64, String> {
    Ok(p.num(key)? * 1e-3)
}

fn mm(p: &P, key: &str) -> Result<f64, String> {
    Ok(p.num(key)? * 1e-3)
}

fn mm2(p: &P, key: &str) -> Result<f64, String> {
    Ok(p.num(key)? * 1e-6)
}

fn bar(p: &P, key: &str) -> Result<f64, String> {
    Ok(p.num(key)? * 1e5)
}

/// Stiffness [N/m] of an attribute given in N/mm.
fn npm(p: &P, key: &str) -> Result<f64, String> {
    Ok(p.num(key)? * 1e3)
}

fn positive(p: &P, key: &str) -> Result<f64, String> {
    let v = p.num(key)?;
    if !(v > 0.0) {
        return Err(format!("{}: '{key}' must be positive", p.comp.name));
    }
    Ok(v)
}

fn mk_link(comp: &str, a: Src, b: usize, sigma: f64, k: f64, c: f64) -> Link {
    Link {
        comp: comp.to_string(),
        a,
        b,
        sigma,
        k,
        c,
        gap: 0.0,
        bilateral: false,
        preload: 0.0,
        law: Law::Linear,
        bind: None,
        hla: None,
        watch: None,
        k_rod: 0.0,
        f_buckle: 0.0,
        delta: 0.0,
        force: 0.0,
        v_in: 0.0,
        f_step: 0.0,
        f_peak: 0.0,
    }
}

fn hla_of(p: &P) -> Result<Option<Hla>, String> {
    if !p.boolean("hla") {
        return Ok(None);
    }
    Ok(Some(Hla {
        lam: 0.0,
        lam_max: positive(p, "hla_travel")? * 1e-3,
        leak: p.num("hla_leak")?.max(0.0) * 1e-3 / 1000.0,
        fill_tau: positive(p, "hla_tau")?,
        fill_v: positive(p, "hla_fill_v")? * 1e-3,
    }))
}

fn follower_of(p: &P) -> Result<Follower, String> {
    let face = p.choice("face");
    Ok(if face.starts_with("Roller") {
        Follower::Roller { r: positive(p, "r_roller")? * 1e-3 }
    } else if face.starts_with("Crowned") {
        Follower::Mushroom { r_crown: positive(p, "r_crown")? * 1e-3, r_face: positive(p, "r_face")? * 1e-3 }
    } else {
        Follower::Flat { r_face: positive(p, "r_face")? * 1e-3 }
    })
}

/// Points of a table attribute.
fn table_pts(f: &FnSpec) -> Vec<[f64; 2]> {
    match f {
        FnSpec::Table { pts } | FnSpec::File { pts, .. } => pts.clone(),
        other => (0..=24).map(|i| [i as f64 * 0.5, other.eval(i as f64 * 0.5)]).collect(),
    }
}

/// Pending contributions of the passive parts (pushrods, hydraulic links) between two lumped parts.
#[derive(Default)]
struct Pend {
    /// sum of the compliances of the pushrods [m/N]
    compliance: f64,
    mass: f64,
    k_rod: f64,
    f_buckle: f64,
    rods: Vec<u32>,
    hyd: Option<u32>,
}

#[derive(Clone, Copy)]
struct NodeInfo {
    node: usize,
    /// link into the node (None: a hydraulic link)
    link: Option<usize>,
    /// link from the cam, when the node is the first of a chain
    cam_link: Option<usize>,
    r_in: f64,
    r_out: f64,
    gap: f64,
    k_arm: f64,
}

struct B<'a> {
    project: &'a Project,
    case: usize,
    wires: Wires,
    rt: Runtime,
    drives: Vec<Drive>,
    couples: Vec<(i32, i32)>,
    cam_of: HashMap<u32, usize>,
    cam_info: Vec<CamInfo>,
    node_of: HashMap<u32, NodeInfo>,
    hyd_of: HashMap<u32, usize>,
    rod_link: HashMap<u32, usize>,
    spring_of: HashMap<u32, usize>,
    act_of: HashMap<u32, usize>,
    valve_of: HashMap<u32, usize>,
    log: Vec<String>,
    gs: Option<i32>,
    springs: Vec<(String, usize)>,
}

fn ctx_err(name: &str) -> impl Fn(String) -> String + '_ {
    move |e| if e.starts_with(name) { e } else { format!("{name}: {e}") }
}

impl<'a> B<'a> {
    fn p(&self, c: &'a Component) -> P<'a> {
        P { comp: c, project: self.project, case: self.case }
    }

    fn comp(&self, id: u32) -> Result<&'a Component, String> {
        self.project.comp(id).ok_or_else(|| "broken valvetrain connection".to_string())
    }

    /// A drive for the component `c` (speed function or Chrono shaft wired to `interface`); returns the engine shaft index.
    fn drive(
        &mut self,
        cx: &mut Ctx,
        shaft_interfaces: &HashMap<(u32, String), i32>,
        c: &'a Component,
        interface: &str,
        couple: bool,
    ) -> Result<usize, String> {
        let p = self.p(c);
        let e = ctx_err(&c.name);
        let from_shaft = p.choice("speed_drive").starts_with("Shaft");
        let ratio = if c.kind == "vt_cam" && from_shaft { p.num("ratio").map_err(&e)? } else { 1.0 };
        if !(ratio > 0.0) {
            return Err(e("the ratio of cam to shaft revolutions must be positive".into()));
        }
        let angle0 = p.num("angle0").unwrap_or(0.0).to_radians();
        let mut d = Drive { comp: c.name.clone(), ratio, angle0, sid: None, couple: None, rpm: None, angle: angle0 };
        if from_shaft {
            let sid = match shaft_interfaces.get(&(c.id, interface.to_string())) {
                Some(&s) if Some(s) != self.gs => s,
                _ => {
                    return Err(e(format!(
                        "wire a shaft with an inertia (power train) to the '{interface}' interface, or choose the speed function"
                    )));
                }
            };
            d.sid = Some(sid);
            if couple {
                let k = match self.couples.iter().position(|(s, _)| *s == sid) {
                    Some(k) => k,
                    None => {
                        let g = cx.ground_shaft()?;
                        let item = cx.sim.shaft_couple_add(12, sid, g, -1, &[], -1, -1)?;
                        self.couples.push((sid, item));
                        self.couples.len() - 1
                    }
                };
                d.couple = Some(k);
            }
        } else {
            d.rpm = Some(p.func("rpm"));
        }
        self.rt.shafts.push(Shaft { th0: 0.0, w0: 0.0, a0: 0.0, t_int: 0.0, chrono: d.sid.map(|s| (s, None)) });
        self.drives.push(d);
        Ok(self.rt.shafts.len() - 1)
    }

    /// The runtime cam of the component `id` (built at the first use).
    fn cam(&mut self, cx: &mut Ctx, shaft_interfaces: &HashMap<(u32, String), i32>, id: u32) -> Result<usize, String> {
        if let Some(&i) = self.cam_of.get(&id) {
            return Ok(i);
        }
        let c = self.comp(id)?;
        let p = self.p(c);
        let e = ctx_err(&c.name);
        let profile = cam_profile(&p).map_err(&e)?;
        // geometry of the contact with the first follower
        let fol = match self.wires.all(id, "follower").first().and_then(|(fid, _)| self.project.comp(*fid)) {
            Some(fc) if crate::library::def(&fc.kind).is_some_and(|d| d.param("face").is_some()) => {
                follower_of(&self.p(fc)).map_err(&e)?
            }
            _ => Follower::Flat { r_face: 0.016 },
        };
        let base_r = positive(&p, "base_r").map_err(&e)? * 1e-3;
        let geom = profile.geometry(base_r, &fol);
        if geom.undercut {
            self.log.push(format!("{}: warning: the profile is undercut for its follower (smallest radius of curvature {:.2} mm at {:.0}°): the follower cannot follow the profile, increase the base circle or the nose radius, or reduce the lift or the roller radius", c.name, geom.min_rho * 1e3, geom.phi_min_rho.to_degrees()));
        }
        let shaft = self.drive(cx, shaft_interfaces, c, "shaft", true)?;
        let ci = self.rt.cams.len();
        self.rt.cams.push(CamRt {
            comp: c.name.clone(),
            profile,
            geom: Some(geom),
            shaft,
            width: positive(&p, "width").map_err(&e)? * 1e-3,
            e_star: positive(&p, "e_star").map_err(&e)? * 1e9,
            links: vec![],
            phi: 0.0,
            w: 0.0,
            h: 0.0,
            hv: 0.0,
            ha: 0.0,
            q: 0.0,
            q_step: 0.0,
            q_peak: 0.0,
            q_sum: 0.0,
            hertz_step: 0.0,
            hertz_peak: 0.0,
            t_total: 0.0,
        });
        self.cam_info
            .push(CamInfo { plot: p.boolean("show_profile"), hertz_limit: p.num("hertz_limit").map_err(&e)? * 1e6 });
        self.cam_of.insert(id, ci);
        Ok(ci)
    }

    fn add_link(&mut self, l: Link) -> usize {
        let a = l.a;
        self.rt.links.push(l);
        let i = self.rt.links.len() - 1;
        if let Src::Cam(ci) = a {
            self.rt.cams[ci].links.push(i);
        }
        i
    }

    fn hydraulic(&mut self, c: &'a Component, a: Src, b: usize, cam: usize) -> Result<usize, String> {
        let p = self.p(c);
        let closed = p.choice("mode").starts_with("Closed");
        let h = Hyd {
            comp: c.name.clone(),
            a,
            b,
            a_in: mm2(&p, "a_in")?,
            a_out: mm2(&p, "a_out")?,
            v0: positive(&p, "v0")? * 1e-6,
            bulk: positive(&p, "bulk")? * 1e9,
            rho: positive(&p, "rho")?,
            cd: positive(&p, "cd")?,
            a_spill: mm2(&p, "a_spill")?,
            a_chk: mm2(&p, "a_chk")?,
            p_gal: bar(&p, "p_gal")?.max(0.0),
            p_min: bar(&p, "p_min")?.max(0.0),
            sol: if closed { None } else { Some((p.num("sol_on")?, p.num("sol_off")?)) },
            cam: Some(cam),
            snub_lift: mm(&p, "snub_lift")?,
            snub_frac: p.num("snub_frac")?.clamp(0.0, 1.0),
            a_snub: mm2(&p, "a_snub")?,
            ya0: 0.0,
            xb0: 0.0,
            p: 0.0,
            spill_open: 0.0,
            f_out: 0.0,
            f_step: 0.0,
        };
        if !(h.a_in > 0.0 && h.a_out > 0.0) {
            return Err(format!("{}: the piston areas must be positive", c.name));
        }
        self.rt.hyds.push(h);
        let i = self.rt.hyds.len() - 1;
        self.hyd_of.insert(c.id, i);
        Ok(i)
    }

    /// Springs of the valve `vi` (component `vid`): links from the ground onto the valve node.
    fn add_springs(&mut self, vid: u32, vi: usize) -> Result<(), String> {
        let vn = self.rt.valves[vi].node;
        for (sid, iface) in self.wires.all(vid, "spring").to_vec() {
            let c = self.comp(sid)?;
            if c.kind != "vt_spring" || iface != "valve" {
                return Err(format!(
                    "{}: the 'spring' interface is wired to {} ({}): wire it to the 'valve' interface of a Valve Spring",
                    self.comp(vid)?.name,
                    c.name,
                    c.kind
                ));
            }
            let p = self.p(c);
            let e = ctx_err(&c.name);
            let sp = VtSpringParams::try_read(&p).map_err(&e)?;
            let ty = sp.spring_type.as_str();
            let damping = sp.damping.max(0.0);
            let mut l = mk_link(&c.name, Src::Ground, vn, -1.0, 0.0, damping);
            l.bilateral = true;
            if ty.starts_with("Linear") || ty.starts_with("Coil") {
                l.k = sp.rate * 1e3;
                l.preload = sp.preload;
                if ty.starts_with("Coil spring with") {
                    l.bind = Some((sp.bind_at * 1e-3, sp.bind_rate * 1e3));
                }
            } else if ty.starts_with("Force") {
                let mut pts: Vec<[f64; 2]> = table_pts(&sp.table).iter().map(|q| [q[0] * 1e-3, q[1]]).collect();
                pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
                if pts.len() < 2 {
                    return Err(e("the force table needs at least two points".into()));
                }
                l.law = Law::Table(pts);
            } else {
                let area = sp.area * 1e-6;
                if !(sp.v0 > 0.0) {
                    return Err(e("'v0' must be positive".into()));
                }
                if !(sp.gamma > 0.0) {
                    return Err(e("'gamma' must be positive".into()));
                }
                let v0 = sp.v0 * 1e-6;
                l.law = Law::Pneumatic { area, p0: sp.p0 * 1e5, v0, gamma: sp.gamma, p_atm: 101_325.0 };
            }
            self.rt.nodes[vn].m += (sp.mass * 1e-3).max(0.0) / 3.0;
            let li = self.add_link(l);
            self.rt.valves[vi].spring_links.push(li);
            let eq = self.rt.links[li].clone();
            self.rt.valves[vi].spring_eq.push(eq);
            self.spring_of.insert(sid, li);
            self.springs.push((c.name.clone(), li));
        }
        Ok(())
    }

    /// The opening chain from the cam to the valve.
    fn opening(
        &mut self,
        cx: &mut Ctx,
        shaft_interfaces: &HashMap<(u32, String), i32>,
        vid: u32,
        vi: usize,
    ) -> Result<(), String> {
        let vc = self.comp(vid)?;
        let vp = self.p(vc);
        let ve = ctx_err(&vc.name);
        let vn = self.rt.valves[vi].node;
        let (cam_id, elems) = trace(self.project, &self.wires, vid, "in").map_err(|(id, m)| {
            format!("{}: {m}", self.project.comp(id).map(|c| c.name.as_str()).unwrap_or("valvetrain"))
        })?;
        let ci = self.cam(cx, shaft_interfaces, cam_id)?;
        let mut src = Src::Cam(ci);
        let mut r_src = 1.0;
        let mut pend = Pend::default();
        let mut chain: Vec<(usize, f64, f64)> = vec![];
        let mut kin: Vec<(f64, f64)> = vec![];
        let mut first_link: Option<usize> = None;
        let mut arm_k = f64::INFINITY;
        for eid in &elems {
            let c = self.comp(*eid)?;
            let p = self.p(c);
            let e = ctx_err(&c.name);
            match c.kind.as_str() {
                "vt_pushrod" => {
                    let pr = VtPushrodParams::try_read(&p).map_err(&e)?;
                    let (len, d, wall) = (pr.length * 1e-3, pr.diameter * 1e-3, pr.wall * 1e-3);
                    if !(pr.e_mod > 0.0) {
                        return Err(e("'e_mod' must be positive".into()));
                    }
                    let e_mod = pr.e_mod * 1e9;
                    if !(len > 0.0 && d > 0.0) || wall < 0.0 || (wall > 0.0 && 2.0 * wall >= d) {
                        return Err(e(
                            "the rod needs a positive length and diameter and a wall thinner than the radius".into(),
                        ));
                    }
                    let di = if wall > 0.0 { d - 2.0 * wall } else { 0.0 };
                    let area = 0.25 * PI * (d * d - di * di);
                    let inertia = PI / 64.0 * (d.powi(4) - di.powi(4));
                    let k = e_mod * area / len;
                    let kl = pr.k_end.max(0.1) * len;
                    let f_buckle = PI * PI * e_mod * inertia / (kl * kl);
                    pend.compliance += 1.0 / k;
                    pend.k_rod = if pend.k_rod > 0.0 { series(pend.k_rod, k) } else { k };
                    pend.f_buckle = if pend.f_buckle > 0.0 { pend.f_buckle.min(f_buckle) } else { f_buckle };
                    // half of the mass moves with each end of the rod
                    let m_rod = pr.mass * 1e-3;
                    if let Src::Node(n) = src {
                        let r = self.rt.nodes[n].r_out;
                        self.rt.nodes[n].m += 0.5 * m_rod * r * r;
                        pend.mass += 0.5 * m_rod;
                    } else {
                        pend.mass += m_rod;
                    }
                    pend.rods.push(*eid);
                }
                "vt_hydraulic" => {
                    if pend.hyd.is_some() {
                        return Err(e(
                            "two hydraulic links follow each other: put a lumped part (tappet or rocker) between them"
                                .into(),
                        ));
                    }
                    pend.hyd = Some(*eid);
                    pend.mass += kg(&p, "m_piston").map_err(&e)?;
                }
                "vt_tappet" | "vt_rocker" => {
                    if let Some(info) = self.node_of.get(eid).copied() {
                        chain.push((info.node, info.r_in, info.gap));
                        kin.push((info.r_in, info.gap));
                        if chain.len() == 1 {
                            first_link = info.cam_link;
                        }
                        src = Src::Node(info.node);
                        r_src = info.r_out;
                        arm_k = info.k_arm;
                        pend = Pend::default();
                        continue;
                    }
                    let rocker = c.kind == "vt_rocker";
                    let (mass, r_out, k_arm) = if rocker {
                        let (li, lo) = (positive(&p, "l_in").map_err(&e)?, positive(&p, "l_out").map_err(&e)?);
                        (
                            positive(&p, "inertia").map_err(&e)? / (li * li) + kg(&p, "mass_in").map_err(&e)?,
                            lo / li,
                            npm(&p, "k_arm").map_err(&e)?,
                        )
                    } else {
                        (positive(&p, "mass").map_err(&e)? * 1e-3, 1.0, f64::INFINITY)
                    };
                    let m_tot = mass + pend.mass;
                    let node = self.rt.nodes.len();
                    self.rt.nodes.push(Node {
                        comp: c.name.clone(),
                        m: m_tot,
                        x: 0.0,
                        v: 0.0,
                        acc: 0.0,
                        r_out,
                        hold: p.num("return_force").map_err(&e)?.max(0.0),
                        dir: 1.0,
                        f: 0.0,
                    });
                    let lash = mm(&p, "lash").map_err(&e)?;
                    let (link, gap, r_eff) = if let Some(hid) = pend.hyd {
                        let hc = self.comp(hid)?;
                        let hi = self.hydraulic(hc, src, node, ci)?;
                        let ratio = self.rt.hyds[hi].a_in / self.rt.hyds[hi].a_out;
                        (None, 0.0, r_src * ratio)
                    } else {
                        let k_in = npm(&p, "k_in").map_err(&e)?;
                        let mut k = if pend.compliance > 0.0 { 1.0 / (1.0 / k_in + pend.compliance) } else { k_in };
                        k = series(k, arm_k);
                        let zeta = p.num("zeta").map_err(&e)?.max(0.0);
                        let mut l = mk_link(&c.name, src, node, 1.0, k, 2.0 * zeta * (k * m_tot).sqrt());
                        l.gap = lash;
                        l.hla = hla_of(&p).map_err(&e)?;
                        l.k_rod = pend.k_rod;
                        l.f_buckle = pend.f_buckle;
                        l.watch = Some(vn);
                        let li = self.add_link(l);
                        for r in &pend.rods {
                            self.rod_link.insert(*r, li);
                        }
                        (Some(li), lash, r_src)
                    };
                    let cam_link = if chain.is_empty() { link } else { None };
                    if chain.is_empty() {
                        first_link = link;
                    }
                    chain.push((node, r_eff, gap));
                    kin.push((r_eff, gap));
                    self.node_of.insert(*eid, NodeInfo { node, link, cam_link, r_in: r_eff, r_out, gap, k_arm });
                    src = Src::Node(node);
                    r_src = r_out;
                    arm_k = k_arm;
                    pend = Pend::default();
                }
                other => {
                    return Err(e(format!(
                        "a {other} cannot be part of the opening chain of a valve (the closing arm of a desmodromic valve is wired to the 'close' interface)"
                    )));
                }
            }
        }
        // the link into the valve
        let tip_lash = mm(&vp, "tip_lash").map_err(&ve)?;
        let m_v = self.rt.nodes[vn].m + pend.mass;
        self.rt.nodes[vn].m = m_v;
        if let Some(hid) = pend.hyd {
            let hc = self.comp(hid)?;
            let hi = self.hydraulic(hc, src, vn, ci)?;
            let ratio = self.rt.hyds[hi].a_in / self.rt.hyds[hi].a_out;
            self.rt.valves[vi].hyds.push(hi);
            kin.push((r_src * ratio, 0.0));
        } else {
            let k_tip = npm(&vp, "k_tip").map_err(&ve)?;
            let mut k = if pend.compliance > 0.0 { 1.0 / (1.0 / k_tip + pend.compliance) } else { k_tip };
            k = series(k, arm_k);
            let zeta = vp.num("zeta").map_err(&ve)?.max(0.0);
            let mut l = mk_link(&format!("{} tip", vc.name), src, vn, 1.0, k, 2.0 * zeta * (k * m_v).sqrt());
            l.gap = tip_lash;
            l.k_rod = pend.k_rod;
            l.f_buckle = pend.f_buckle;
            l.watch = Some(vn);
            let li = self.add_link(l);
            for r in &pend.rods {
                self.rod_link.insert(*r, li);
            }
            if chain.is_empty() {
                first_link = Some(li);
            }
            self.rt.valves[vi].tip_links.push(li);
            kin.push((r_src, tip_lash));
        }
        let v = &mut self.rt.valves[vi];
        v.chain = chain;
        v.kin = kin;
        v.cam = Some(ci);
        v.cam_link = first_link;
        Ok(())
    }

    /// The closing chain of a desmodromic valve.
    fn closing(
        &mut self,
        cx: &mut Ctx,
        shaft_interfaces: &HashMap<(u32, String), i32>,
        vid: u32,
        vi: usize,
    ) -> Result<(), String> {
        let vc = self.comp(vid)?;
        let vp = self.p(vc);
        let ve = ctx_err(&vc.name);
        let vn = self.rt.valves[vi].node;
        let (cam_id, arms) = trace(self.project, &self.wires, vid, "close").map_err(|(id, m)| {
            format!("{}: {m}", self.project.comp(id).map(|c| c.name.as_str()).unwrap_or("valvetrain"))
        })?;
        if arms.is_empty() {
            return Err(ve("the closing cam must act on the valve through a Desmodromic Closing Arm".into()));
        }
        let ci = self.cam(cx, shaft_interfaces, cam_id)?;
        let mut src = Src::Cam(ci);
        let mut r_src = 1.0;
        let mut arm_k = f64::INFINITY;
        let mut clearance = 0.0;
        let mut chain: Vec<(usize, f64, f64)> = vec![];
        for aid in &arms {
            let c = self.comp(*aid)?;
            if c.kind != "vt_desmo" {
                return Err(format!("{}: only Desmodromic Closing Arms can be part of the closing chain", c.name));
            }
            let p = self.p(c);
            let e = ctx_err(&c.name);
            let (li, lo) = (positive(&p, "l_in").map_err(&e)?, positive(&p, "l_out").map_err(&e)?);
            let mass = positive(&p, "inertia").map_err(&e)? / (li * li) + kg(&p, "mass_in").map_err(&e)?;
            let r_out = lo / li;
            let node = self.rt.nodes.len();
            self.rt.nodes.push(Node {
                comp: c.name.clone(),
                m: mass,
                x: 0.0,
                v: 0.0,
                acc: 0.0,
                r_out,
                hold: p.num("return_force").map_err(&e)?.max(0.0),
                dir: -1.0,
                f: 0.0,
            });
            let k = series(npm(&p, "k_in").map_err(&e)?, arm_k);
            let zeta = p.num("zeta").map_err(&e)?.max(0.0);
            let mut l = mk_link(&c.name, src, node, -1.0, k, 2.0 * zeta * (k * mass).sqrt());
            l.watch = Some(vn);
            let lk = self.add_link(l);
            chain.push((node, r_src, 0.0));
            self.node_of.insert(
                *aid,
                NodeInfo {
                    node,
                    link: Some(lk),
                    cam_link: None,
                    r_in: r_src,
                    r_out,
                    gap: 0.0,
                    k_arm: npm(&p, "k_arm").map_err(&e)?,
                },
            );
            src = Src::Node(node);
            r_src = r_out;
            arm_k = npm(&p, "k_arm").map_err(&e)?;
            clearance = mm(&p, "clearance").map_err(&e)?;
        }
        let k_tip = npm(&vp, "k_tip").map_err(&ve)?;
        let k = series(k_tip, arm_k);
        let zeta = vp.num("zeta").map_err(&ve)?.max(0.0);
        let m_v = self.rt.nodes[vn].m;
        let mut l = mk_link(&format!("{} collar", vc.name), src, vn, -1.0, k, 2.0 * zeta * (k * m_v).sqrt());
        l.gap = clearance;
        l.watch = Some(vn);
        let li = self.add_link(l);
        let v = &mut self.rt.valves[vi];
        v.close_links.push(li);
        v.chain_close = chain;
        Ok(())
    }

    fn actuators(
        &mut self,
        cx: &mut Ctx,
        shaft_interfaces: &HashMap<(u32, String), i32>,
        vid: u32,
        vi: usize,
    ) -> Result<(), String> {
        let vn = self.rt.valves[vi].node;
        for (aid, iface) in self.wires.all(vid, "actuator").to_vec() {
            let c = self.comp(aid)?;
            if c.kind != "vt_actuator" || iface != "valve" {
                return Err(format!(
                    "{}: the 'actuator' interface is wired to {} ({}): wire it to the 'valve' interface of a Camless Valve Actuator",
                    self.comp(vid)?.name,
                    c.name,
                    c.kind
                ));
            }
            let p = self.p(c);
            let e = ctx_err(&c.name);
            let shaft = self.drive(cx, shaft_interfaces, c, "timing", false)?;
            let a = Act {
                comp: c.name.clone(),
                b: vn,
                area: mm2(&p, "area").map_err(&e)?,
                v0: positive(&p, "v0").map_err(&e)? * 1e-6,
                bulk: positive(&p, "bulk").map_err(&e)? * 1e9,
                rho: positive(&p, "rho").map_err(&e)?,
                cd: positive(&p, "cd").map_err(&e)?,
                p_supply: bar(&p, "p_supply").map_err(&e)?,
                p_return: bar(&p, "p_return").map_err(&e)?,
                a_supply: mm2(&p, "a_supply").map_err(&e)?,
                a_drain: mm2(&p, "a_drain").map_err(&e)?,
                tau: positive(&p, "tau").map_err(&e)?,
                shaft,
                period_deg: positive(&p, "period").map_err(&e)?,
                t_on: p.num("t_on").map_err(&e)?,
                t_off: p.num("t_off").map_err(&e)?,
                snub_lift: mm(&p, "snub_lift").map_err(&e)?,
                snub_frac: p.num("snub_frac").map_err(&e)?.clamp(0.0, 1.0),
                p: bar(&p, "p_return").map_err(&e)?,
                u: 0.0,
                cmd: 0.0,
                force: 0.0,
                f_step: 0.0,
            };
            self.rt.acts.push(a);
            let ai = self.rt.acts.len() - 1;
            self.rt.valves[vi].acts.push(ai);
            self.act_of.insert(aid, ai);
            if self.rt.valves[vi].ang.is_none() {
                let per = self.rt.acts[ai].period_deg;
                self.rt.valves[vi].ang = Some((shaft, per.to_radians()));
                self.rt.valves[vi].period_deg = per;
            }
        }
        Ok(())
    }
}

/// Profile of a cam component.
fn cam_profile(p: &P) -> Result<Profile, String> {
    let choice = p.choice("profile");
    match Family::of(&choice) {
        Some(family) => {
            let lobe = Lobe {
                family,
                lift: positive(p, "lift")? * 1e-3,
                nose: p.num("nose")?.to_radians(),
                dur_open: p.num("dur_open")?.to_radians(),
                dur_close: p.num("dur_close")?.to_radians(),
                ramp_h: p.num("ramp_h")? * 1e-3,
                ramp_dur: p.num("ramp_dur")?.to_radians(),
                nose_acc: p.num("nose_k")?,
                n: p.int("lobes")?.max(1) as usize,
            };
            let problems = lobe.problems();
            if !problems.is_empty() {
                return Err(problems.join("; "));
            }
            Ok(Profile::from_lobe(&lobe))
        }
        None => {
            let f = match p.func("table") {
                FnSpec::Table { pts } => FnSpec::Table { pts: pts.iter().map(|q| [q[0], q[1] * 1e-3]).collect() },
                FnSpec::File { path, x_col, y_col, scale, pts } => {
                    FnSpec::File { path, x_col, y_col, scale, pts: pts.iter().map(|q| [q[0], q[1] * 1e-3]).collect() }
                }
                other => FnSpec::Table { pts: (0..360).map(|i| [i as f64, other.eval(i as f64) * 1e-3]).collect() },
            };
            Profile::from_table(&f, p.num("smooth")?.max(0.0))
        }
    }
}

/// Drawing data of the valves of the valvetrain (one `Visual::Valvetrain` per valve, side by side along the camshaft
/// axis) and the result channels each of them reads every frame (the values `VtRt::viz_values` records).
fn build_viz(
    project: &Project,
    case: usize,
    rt: &Runtime,
    cam_of: &HashMap<u32, usize>,
    node_of: &HashMap<u32, NodeInfo>,
    valve_of: &HashMap<u32, usize>,
) -> (Vec<crate::assemble::Visual>, Vec<usize>) {
    let wires = Wires::of(project);
    let chan = |f: &dyn Fn(&Ch) -> bool| rt.chans.iter().position(|c| f(&c.3)).unwrap_or(usize::MAX);
    // attribute given in mm, as metres
    let attr =
        |c: &Component, key: &str, def: f64| P { comp: c, project, case }.num(key).map(|v| v * 1e-3).unwrap_or(def);
    // contact face of a cam on the part after it, when it has one: (face, radius [m])
    let face_of = |first: Option<&u32>| -> (Face, f64) {
        let face = first
            .and_then(|id| project.comp(*id))
            .filter(|e| crate::library::def(&e.kind).is_some_and(|d| d.param("face").is_some()))
            .and_then(|e| follower_of(&P { comp: e, project, case }).ok());
        match face {
            Some(Follower::Roller { r }) => (Face::Roller, r),
            Some(Follower::Flat { r_face } | Follower::Mushroom { r_face, .. }) => (Face::Flat, r_face),
            None => (Face::Flat, 0.016),
        }
    };
    let mut visuals = vec![];
    let mut slots: Vec<usize> = vec![];
    let mut y = 0.0;
    for c in project.components.iter().filter(|c| c.kind == "vt_valve") {
        let Some(&vi) = valve_of.get(&c.id) else { continue };
        let valve = &rt.valves[vi];
        let head_d = attr(c, "diameter", 0.036).max(1e-3);
        // values: cam angle, cam lift, valve lift, then the lifts of the parts
        let mut idx = vec![usize::MAX, usize::MAX, chan(&|k| matches!(k, Ch::ValveLift(i) if *i == vi))];
        let mut cam = None;
        let mut parts: Vec<Part> = vec![];
        // largest value [mm] of each of them, for the bounds of the drawing; a camless valve has no known stroke here: a
        // quarter of the head diameter, the lift at which the curtain area equals the seat area
        let mut stroke = vec![0.0, 0.0, if valve.cam.is_some() { valve.lift_nom * 1e3 } else { 0.25 * head_d * 1e3 }];
        let mut cam_peak = 0.0;
        if let (Some(ci), Ok((cam_id, elems))) = (valve.cam, trace(project, &wires, c.id, "in")) {
            idx[0] = chan(&|k| matches!(k, Ch::CamAngle(i) if *i == ci));
            idx[1] = chan(&|k| matches!(k, Ch::CamLift(i) if *i == ci));
            if let Some(cc) = project.comp(cam_id).filter(|_| cam_of.contains_key(&cam_id)) {
                // contact face: the part after the cam, when it has one
                let (face, face_r) = face_of(elems.first());
                let prof = &rt.cams[ci].profile;
                cam_peak = prof.h.iter().cloned().fold(0.0, f64::max) * 1e3;
                stroke[1] = cam_peak;
                cam = Some(CamViz::from_samples(
                    &cc.name,
                    attr(cc, "base_r", 0.016),
                    attr(cc, "width", 0.012),
                    face,
                    face_r,
                    &prof.h,
                    &prof.v,
                ));
            }
            for eid in &elems {
                let Some(ec) = project.comp(*eid) else { continue };
                let mut part = match ec.kind.as_str() {
                    "vt_tappet" => Part { kind: PartKind::Tappet, lift: None, dims: [0.0; 2] },
                    "vt_rocker" => Part {
                        kind: PartKind::Rocker,
                        lift: None,
                        dims: [attr(ec, "l_in", 0.025), attr(ec, "l_out", 0.038)],
                    },
                    "vt_pushrod" => Part {
                        kind: PartKind::Pushrod,
                        lift: None,
                        dims: [attr(ec, "length", 0.2), attr(ec, "diameter", 0.008)],
                    },
                    "vt_hydraulic" => Part { kind: PartKind::Hydraulic, lift: None, dims: [0.0; 2] },
                    _ => continue,
                };
                // tappets and rockers are lumped parts with a lift of their own; pushrods and hydraulic links follow
                if let Some(ni) = node_of
                    .get(eid)
                    .map(|n| chan(&|k| matches!(k, Ch::NodeLift(j) if *j == n.node)))
                    .filter(|k| *k != usize::MAX)
                {
                    part.lift = Some(idx.len());
                    idx.push(ni);
                    // lift of the part in its own coordinate: the cam lift through the ratios of the chain up to it
                    let r: f64 = node_of
                        .get(eid)
                        .and_then(|n| valve.chain.iter().position(|c| c.0 == n.node))
                        .map_or(1.0, |j| valve.chain[..=j].iter().map(|c| c.1).product());
                    stroke.push(cam_peak * r);
                }
                parts.push(part);
            }
        }
        // closing side of a desmodromic valve: the closing cam (angle, profile) and the closing arms (lifts), drawn
        // opposite the opening rocker; the values follow those of the opening chain
        let mut close_cam = None;
        let mut close_angle = None;
        let mut close_parts: Vec<Part> = vec![];
        if cam.is_some() && !valve.chain_close.is_empty() {
            if let Ok((cc_id, arms)) = trace(project, &wires, c.id, "close") {
                if let (Some(cc), Some(&cci)) = (project.comp(cc_id), cam_of.get(&cc_id)) {
                    let (face, face_r) = face_of(arms.first());
                    let prof = &rt.cams[cci].profile;
                    let close_peak = prof.h.iter().cloned().fold(0.0, f64::max) * 1e3;
                    close_cam = Some(CamViz::from_samples(
                        &cc.name,
                        attr(cc, "base_r", 0.016),
                        attr(cc, "width", 0.012),
                        face,
                        face_r,
                        &prof.h,
                        &prof.v,
                    ));
                    close_angle = Some(idx.len());
                    idx.push(chan(&|k| matches!(k, Ch::CamAngle(i) if *i == cci)));
                    stroke.push(0.0);
                    for aid in &arms {
                        let Some(ec) = project.comp(*aid).filter(|e| e.kind == "vt_desmo") else { continue };
                        let mut part = Part {
                            kind: PartKind::Desmo,
                            lift: None,
                            dims: [attr(ec, "l_in", 0.02), attr(ec, "l_out", 0.02)],
                        };
                        if let Some(ni) = node_of
                            .get(aid)
                            .map(|n| chan(&|k| matches!(k, Ch::NodeLift(j) if *j == n.node)))
                            .filter(|k| *k != usize::MAX)
                        {
                            part.lift = Some(idx.len());
                            idx.push(ni);
                            // the arm follows the closing cam through the ratios of the chain up to it
                            let r: f64 = node_of
                                .get(aid)
                                .and_then(|n| valve.chain_close.iter().position(|c| c.0 == n.node))
                                .map_or(1.0, |j| valve.chain_close[..=j].iter().map(|c| c.1).product());
                            stroke.push(close_peak * r);
                        }
                        close_parts.push(part);
                    }
                }
            }
        }
        let width = cam.as_ref().map_or(0.0, |c| c.width);
        // placement: the given seat position, or (at the origin) the valves side by side along the camshaft axis, clear
        // of the spring coils and of the cam
        let vp = P { comp: c, project, case };
        let pos = vp.vec3("pos").unwrap_or([0.0; 3]);
        let quat = placement_quat(vp.vec3("axis").unwrap_or([0.0, 0.0, 1.0]), vp.num("roll").unwrap_or(0.0));
        let origin = if pos == [0.0; 3] {
            let o = crate::assemble::qrot(quat, [0.0, y, 0.0]);
            y += (2.6 * head_d).max(4.0 * width);
            o
        } else {
            pos
        };
        let viz = Viz {
            slot: slots.len(),
            n_values: idx.len(),
            origin,
            quat,
            head_d,
            springs: valve.spring_links.len().min(3) as u8,
            cam,
            parts,
            close_cam,
            close_angle,
            close_parts,
            lo: [0.0; 3],
            hi: [0.0; 3],
        }
        .finish(&stroke);
        debug_assert!(viz.n_values >= N_BASE);
        slots.extend(idx);
        visuals.push(crate::assemble::Visual::Valvetrain { comp: c.id, name: c.name.clone(), viz: Arc::new(viz) });
    }
    (visuals, slots)
}

/// Builds the valvetrain; None without `vt_*` components.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_interfaces: &HashMap<(u32, String), i32>,
) -> Result<Option<VtRt>, String> {
    if !project.components.iter().any(|c| is_vt(&c.kind)) {
        return Ok(None);
    }
    if project.study.kind != StudyKind::Transient {
        return Err("valvetrains run in the Transient study".into());
    }
    let gs = cx.ground_shaft_id();
    let mut b = B {
        project,
        case,
        wires: Wires::of(project),
        rt: Runtime::new(),
        drives: vec![],
        couples: vec![],
        cam_of: HashMap::new(),
        cam_info: vec![],
        node_of: HashMap::new(),
        hyd_of: HashMap::new(),
        rod_link: HashMap::new(),
        spring_of: HashMap::new(),
        act_of: HashMap::new(),
        valve_of: HashMap::new(),
        log: vec![],
        gs,
        springs: vec![],
    };
    // valves first: the chains act on their nodes
    for c in project.components.iter().filter(|c| c.kind == "vt_valve") {
        let p = b.p(c);
        let e = ctx_err(&c.name);
        let m = positive(&p, "mass").map_err(&e)? * 1e-3;
        let node = b.rt.nodes.len();
        b.rt.nodes.push(Node {
            comp: c.name.clone(),
            m,
            x: 0.0,
            v: 0.0,
            acc: 0.0,
            r_out: 1.0,
            hold: 0.0,
            dir: 1.0,
            f: 0.0,
        });
        let seat = b.rt.links.len();
        b.rt.links.push(mk_link(
            &format!("{} seat", c.name),
            Src::Ground,
            node,
            1.0,
            npm(&p, "k_seat").map_err(&e)?,
            0.0,
        ));
        let mut v = ValveRt::new(&c.name, node, seat);
        let d_head = positive(&p, "diameter").map_err(&e)? * 1e-3;
        v.head_area = 0.25 * PI * d_head * d_head;
        v.gas_pressure_load = p.boolean("gas_pressure_load");
        let gf = p.func("gas_force");
        if gf != (FnSpec::Const { v: 0.0 }) {
            v.gas_force = Some(gf);
        }
        b.valve_of.insert(c.id, b.rt.valves.len());
        b.rt.valves.push(v);
    }
    let valves: Vec<(u32, usize)> =
        project.components.iter().filter(|c| c.kind == "vt_valve").map(|c| (c.id, b.valve_of[&c.id])).collect();
    for (vid, vi) in &valves {
        let vc = b.comp(*vid)?;
        b.add_springs(*vid, *vi)?;
        if !b.wires.all(*vid, "in").is_empty() {
            b.opening(cx, shaft_interfaces, *vid, *vi)?;
        }
        if !b.wires.all(*vid, "close").is_empty() {
            b.closing(cx, shaft_interfaces, *vid, *vi)?;
        }
        b.actuators(cx, shaft_interfaces, *vid, *vi)?;
        let vp = b.p(vc);
        let e = ctx_err(&vc.name);
        // the seat damping from the final mass of the valve (springs and pistons added)
        let seat = b.rt.valves[*vi].seat;
        let m = b.rt.nodes[b.rt.valves[*vi].node].m;
        let zeta = vp.num("seat_zeta").map_err(&e)?.max(0.0);
        let k = b.rt.links[seat].k;
        b.rt.links[seat].c = 2.0 * zeta * (k * m).sqrt();
        // timing reference and nominal lift
        let v = &mut b.rt.valves[*vi];
        if let Some(ci) = v.cam {
            v.ang = Some((b.rt.cams[ci].shaft, 2.0 * PI));
            v.period_deg = 360.0;
            let prof = &b.rt.cams[ci].profile;
            let mut best: f64 = 0.0;
            for i in (0..prof.len()).step_by(8) {
                let mut y = prof.h[i];
                for (r, g) in &v.kin {
                    y = (r * y - g).max(0.0);
                }
                best = best.max(y);
            }
            v.lift_nom = best;
        }
    }
    for (vid, vi) in &valves {
        let vc = b.comp(*vid)?;
        if b.rt.valves[*vi].cam.is_none() && b.rt.valves[*vi].acts.is_empty() {
            return Err(format!(
                "{}: nothing drives the valve: wire the 'in' interface to a chain from a cam or the 'actuator' interface to a camless actuator",
                vc.name
            ));
        }
    }
    let B {
        wires,
        rt,
        drives,
        couples,
        cam_info,
        valve_of,
        springs,
        rod_link,
        node_of,
        hyd_of,
        act_of,
        spring_of,
        cam_of,
        log,
        ..
    } = b;
    let mut rt = rt;
    // result channels
    let mut chans: Vec<(String, String, String, Ch)> = vec![];
    {
        let mut ch = |c: &str, n: &str, u: &str, k: Ch| chans.push((c.to_string(), n.to_string(), u.to_string(), k));
        for c in project.components.iter().filter(|c| is_vt(&c.kind)) {
            let name = c.name.as_str();
            if let Some(&ci) = cam_of.get(&c.id) {
                ch(name, "angle", "deg", Ch::CamAngle(ci));
                ch(name, "speed", "rpm", Ch::CamSpeed(ci));
                ch(name, "lift", "mm", Ch::CamLift(ci));
                ch(name, "lift velocity", "m/s", Ch::CamVel(ci));
                ch(name, "lift acceleration", "m/s²", Ch::CamAcc(ci));
                ch(name, "load torque on the shaft", "N·m", Ch::CamTorque(ci));
                ch(name, "contact force", "N", Ch::CamForce(ci));
                ch(name, "Hertz stress", "MPa", Ch::CamHertz(ci));
            }
            if let Some(info) = node_of.get(&c.id) {
                ch(name, "lift", "mm", Ch::NodeLift(info.node));
                ch(name, "velocity", "m/s", Ch::NodeVel(info.node));
                ch(name, "acceleration", "m/s²", Ch::NodeAcc(info.node));
                if let Some(li) = info.link {
                    ch(name, "contact force", "N", Ch::LinkForce(li));
                    ch(name, "clearance", "mm", Ch::LinkClear(li));
                    if rt.links[li].hla.is_some() {
                        ch(name, "lash adjuster extension", "mm", Ch::LinkLam(li));
                    }
                }
            }
            if let Some(&li) = rod_link.get(&c.id) {
                ch(name, "compression", "mm", Ch::LinkCompr(li));
                ch(name, "load to buckling load", "-", Ch::LinkBuckle(li));
                ch(name, "force", "N", Ch::LinkForce(li));
            }
            if let Some(&hi) = hyd_of.get(&c.id) {
                ch(name, "pressure", "bar", Ch::HydP(hi));
                ch(name, "force on the output piston", "N", Ch::HydForce(hi));
                ch(name, "spill valve open", "-", Ch::HydSpill(hi));
            }
            if let Some(&ai) = act_of.get(&c.id) {
                ch(name, "pressure", "bar", Ch::ActP(ai));
                ch(name, "force", "N", Ch::ActForce(ai));
                ch(name, "command", "-", Ch::ActCmd(ai));
                ch(name, "spool opening", "-", Ch::ActOpen(ai));
            }
            if let Some(&li) = spring_of.get(&c.id) {
                ch(name, "force", "N", Ch::LinkForce(li));
                ch(name, "compression", "mm", Ch::LinkSpringDefl(li));
            }
            if let Some(&vi) = valve_of.get(&c.id) {
                ch(name, "lift", "mm", Ch::ValveLift(vi));
                ch(name, "velocity", "m/s", Ch::ValveVel(vi));
                ch(name, "acceleration", "m/s²", Ch::ValveAcc(vi));
                if rt.valves[vi].cam.is_some() {
                    ch(name, "kinematic lift", "mm", Ch::ValveKin(vi));
                    ch(name, "cam separation (fraction of the step)", "-", Ch::ValveSep(vi));
                }
                ch(name, "seat force", "N", Ch::ValveSeatForce(vi));
                ch(name, "seating velocity", "m/s", Ch::ValveSeatVel(vi));
                ch(name, "bounces", "-", Ch::ValveBounces(vi));
                ch(name, "drive force at the tip", "N", Ch::ValveTip(vi));
                if !rt.valves[vi].close_links.is_empty() {
                    ch(name, "closing force", "N", Ch::ValveClose(vi));
                }
                ch(name, "spring force", "N", Ch::ValveSpring(vi));
                if !wires.all(c.id, "lift").is_empty() {
                    ch(name, "gas pressure load", "N", Ch::ValveGasLoad(vi));
                }
            }
        }
    }
    rt.chans = chans;
    let (viz_visuals, viz_slots) = build_viz(project, case, &rt, &cam_of, &node_of, &valve_of);
    cx.visuals.extend(viz_visuals);
    let mut vt = VtRt {
        rt,
        drives,
        couples,
        buf: Arc::new(Mutex::new(vec![])),
        gas: vec![],
        valve_of,
        cam_info,
        springs,
        rods: rod_link.iter().filter_map(|(id, li)| project.comp(*id).map(|c| (c.name.clone(), *li))).collect(),
        saved_rpm: HashMap::new(),
        viz_slots,
    };
    vt.rt.prepare();
    vt.feed(&mut cx.sim, 1e-3);
    vt.rt.init_state();
    vt.rt.outputs();
    *vt.buf.lock().map_err(|_| "valvetrain: output buffer")? = vt.rt.out.clone();
    for (i, (c, n, u, _)) in vt.rt.chans.iter().enumerate() {
        cx.ch(c, n, u, Probe::Vt(vt.buf.clone(), i));
    }
    for l in log {
        cx.log.push(l);
    }
    for c in project.components.iter().filter(|c| c.kind == "vt_valve") {
        let Some(&vi) = vt.valve_of.get(&c.id) else { continue };
        let v = &vt.rt.valves[vi];
        let name = c.name.as_str();
        let kind = if v.cam.is_some() && !v.close_links.is_empty() {
            "desmodromic"
        } else if !v.hyds.is_empty() {
            "hydraulic lost motion"
        } else if v.cam.is_none() {
            "camless"
        } else {
            "spring-closed"
        };
        let fs = vt
            .rt
            .float_speed(vi)
            .map(|w| format!(", kinematic float speed {:.0} cam rpm", w * 30.0 / PI))
            .unwrap_or_default();
        cx.log.push(format!(
            "valvetrain {name}: {kind} valve, nominal lift {:.2} mm, {} spring(s){fs}; sub-step <= {:.2} us",
            v.lift_nom * 1e3,
            v.spring_links.len(),
            vt.rt.h_max * 1e6
        ));
    }
    Ok(Some(vt))
}

impl VtRt {
    /// Whether `comp` owns an unwired speed-function valvetrain drive.
    pub(crate) fn has_live_rpm(&self, comp: &str) -> bool {
        self.drives.iter().any(|d| d.comp == comp && d.sid.is_none() && d.rpm.is_some())
    }

    /// Real-time manual override (`Some(v)`) or Auto restore (`None`) on a speed-function valvetrain drive [rpm].
    pub fn set_live_rpm(&mut self, comp: &str, val: Option<f64>) {
        for d in self.drives.iter_mut().filter(|d| d.comp == comp && d.sid.is_none() && d.rpm.is_some()) {
            match val {
                Some(v) => {
                    if let Some(orig) = d.rpm.clone() {
                        self.saved_rpm.entry(comp.to_string()).or_insert(orig);
                    }
                    d.rpm = Some(FnSpec::Const { v: v.max(0.0) });
                }
                None => {
                    if let Some(orig) = self.saved_rpm.remove(comp) {
                        d.rpm = Some(orig);
                    }
                }
            }
        }
    }

    /// Values the 3D drawing reads in this frame (`Snapshot::scalars`): for each valve visual, in the order of the
    /// visuals, the cam angle [deg], the cam lift [mm], the valve lift [mm] and the lifts [mm] of its followers, as the
    /// result channels of the same step.
    pub fn viz_values(&self) -> Vec<f64> {
        self.viz_slots.iter().map(|&i| self.rt.out.get(i).copied().unwrap_or(0.0)).collect()
    }

    /// Sets the shaft states of the engine from the Chrono shafts (or the speed functions).
    fn feed(&mut self, sim: &mut Sim, dt: f64) {
        let t = self.rt.t;
        for (i, d) in self.drives.iter().enumerate() {
            let s = &mut self.rt.shafts[i];
            match (d.sid, &d.rpm) {
                (Some(sid), _) => {
                    let a = sim.shaft_get(sid);
                    s.th0 = d.ratio * a[0] + d.angle0;
                    s.w0 = d.ratio * a[1];
                    s.a0 = d.ratio * a[2];
                }
                (None, Some(f)) => {
                    let (w0, w1) = (f.eval(t) * PI / 30.0, f.eval(t + dt) * PI / 30.0);
                    s.th0 = d.angle;
                    s.w0 = w0;
                    s.a0 = (w1 - w0) / dt.max(1e-12);
                }
                (None, None) => {}
            }
        }
    }

    /// Wires the lift of the valves to the cylinder valves of the gas network (`intake_valve` / `exhaust_valve`
    /// interfaces of the cylinders).
    pub(crate) fn link_gas(&mut self, gas: &mut crate::gas::link::GasRt, project: &Project) -> Result<(), String> {
        let w = Wires::of(project);
        for (&vid, &vi) in &self.valve_of {
            for (cid, iface) in w.all(vid, "lift") {
                let Some(cc) = project.comp(*cid) else { continue };
                let which = match (cc.kind.as_str(), iface.as_str()) {
                    ("gas_cylinder", "intake_valve") => 0,
                    ("gas_cylinder", "exhaust_valve") => 1,
                    _ => {
                        return Err(format!(
                            "{}: the 'lift' interface is wired to '{iface}' of {}: wire it to the intake_valve or exhaust_valve interface of an Engine Cylinder",
                            project.comp(vid).map(|c| c.name.as_str()).unwrap_or("valve"),
                            cc.name
                        ));
                    }
                };
                let Some(ci) = gas.net.cyls.iter().position(|c| c.comp == cc.name) else {
                    return Err(format!(
                        "{}: the engine cylinder {} is not part of the gas network",
                        project.comp(vid).map(|c| c.name.as_str()).unwrap_or("valve"),
                        cc.name
                    ));
                };
                let slot = gas.net.lifts.len();
                gas.net.lifts.push(crate::gas::net::LiftTrack {
                    t0: 0.0,
                    dt: 1.0,
                    x: self.rt.valves[vi].track.clone(),
                });
                gas.net.cyls[ci].ext[which] = Some(slot);
                let cyl_vol = gas.net.cyls[ci].vol;
                let port = gas.net.flows.iter().find_map(|f| match f.kind {
                    crate::gas::net::FlowKind::CylValve { cyl, which: w } if cyl == ci && w == which => f.b,
                    _ => None,
                });
                self.gas.push(GasLift { valve: vi, slot, cyl_vol, port });
            }
        }
        self.apply_gas_pressure_loads(Some(gas));
        self.rt.outputs();
        if let Ok(mut b) = self.buf.lock() {
            *b = self.rt.out.clone();
        }
        Ok(())
    }

    /// Updates each coupled poppet valve's gas pressure force from the last gas-network state.
    ///
    /// Governing equation (inward-opening poppet valve, lift `x >= 0` into cylinder):
    /// ```text
    /// A_head       = (π/4) · d_head²                  [m²]
    /// F_gas_close  = (p_cylinder − p_port) · A_head   [N]  (opposes opening)
    /// F_gas_open   = −F_gas_close                     [N]  (added to valve node along +x)
    /// ```
    /// When `valve.gas_pressure_load == false` (explicit off switch), `F_gas_open = 0`.
    fn apply_gas_pressure_loads(&mut self, gas: Option<&crate::gas::link::GasRt>) {
        for v in &mut self.rt.valves {
            v.gas_pressure_force = 0.0;
        }
        let Some(g) = gas else { return };
        for l in &self.gas {
            let v = &mut self.rt.valves[l.valve];
            if !v.gas_pressure_load {
                continue;
            }
            let p_cyl = g.net.vols[l.cyl_vol].p;
            let p_port = match l.port {
                Some(crate::gas::net::NodeRef::Vol(vi)) => g.net.vols[vi].p,
                Some(crate::gas::net::NodeRef::End(pi, e)) => {
                    let pp = &g.net.pipes[pi];
                    pp.prim[if e == 0 { 0 } else { pp.n - 1 }].p
                }
                None => p_cyl,
            };
            let f_close = (p_cyl - p_port) * v.head_area;
            if f_close.is_finite() {
                v.gas_pressure_force -= f_close;
            }
        }
    }

    /// Gathers Chrono shaft kinematics into the valvetrain runtime before an off-thread Wave-A solve.
    pub(crate) fn prepare_wave_a(&mut self, sim: &mut Sim, dt: f64) {
        if !(dt > 0.0) {
            return;
        }
        self.feed(sim, dt);
    }

    /// Advances the valvetrain physics off-thread (without touching Chrono) and hands the updated
    /// valve lift tracks to `gas` when present.
    pub(crate) fn solve_wave_a(
        &mut self,
        dt: f64,
        gas: Option<&mut crate::gas::link::GasRt>,
    ) -> Result<(), String> {
        if !(dt > 0.0) {
            return Ok(());
        }
        let t0 = self.rt.t;
        self.apply_gas_pressure_loads(gas.as_deref());
        self.rt.advance(dt)?;
        for (i, d) in self.drives.iter_mut().enumerate() {
            if d.sid.is_none() {
                let s = &self.rt.shafts[i];
                d.angle = s.th0 + s.w0 * dt + 0.5 * s.a0 * dt * dt;
            }
        }
        if let Ok(mut b) = self.buf.lock() {
            *b = self.rt.out.clone();
        }
        if let Some(g) = gas {
            for l in &self.gas {
                g.net.lifts[l.slot] = crate::gas::net::LiftTrack { t0, dt, x: self.rt.valves[l.valve].track.clone() };
            }
        }
        Ok(())
    }

    /// Scatters camshaft reaction torques onto Chrono shafts after [`Self::solve_wave_a`].
    pub(crate) fn scatter_wave_a(&mut self, sim: &mut Sim, dt: f64) {
        if !(dt > 0.0) {
            return;
        }
        let mut tq = vec![0.0; self.couples.len()];
        for (i, d) in self.drives.iter().enumerate() {
            if let Some(k) = d.couple {
                tq[k] += d.ratio * self.rt.shafts[i].t_int / dt;
            }
        }
        for (k, (_, item)) in self.couples.iter().enumerate() {
            sim.shaft_torque_set(*item, tq[k]);
        }
    }

    /// Advances the valvetrain over a study step with the shaft states of the step start, loads the Chrono shafts with the
    /// camshaft torques and hands the valve lift to the gas network.
    pub(crate) fn step(
        &mut self,
        sim: &mut Sim,
        dt: f64,
        gas: Option<&mut crate::gas::link::GasRt>,
    ) -> Result<(), String> {
        if !(dt > 0.0) {
            return Ok(());
        }
        self.prepare_wave_a(sim, dt);
        self.solve_wave_a(dt, gas)?;
        self.scatter_wave_a(sim, dt);
        Ok(())
    }

    /// Scalar results of the run: (component, name, value, unit).
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        let rt = &self.rt;
        let mut m = |c: &str, n: &str, v: f64, u: &str| out.push((c.to_string(), n.to_string(), v, u.to_string()));
        for cam in rt.cams.iter() {
            let w = if cam.t_total > 0.0 { cam.q_sum / cam.t_total } else { 0.0 };
            m(&cam.comp, "peak torque on the camshaft", cam.q_peak, "N·m");
            m(&cam.comp, "mean load torque on the camshaft", -w, "N·m");
            m(&cam.comp, "peak Hertz stress", cam.hertz_peak * 1e-6, "MPa");
            if let Some(g) = &cam.geom {
                m(&cam.comp, "smallest radius of curvature", g.min_rho * 1e3, "mm");
                if g.max_pressure_deg > 0.0 {
                    m(&cam.comp, "largest pressure angle", g.max_pressure_deg, "deg");
                }
            }
            let st = cam.profile.stats();
            m(&cam.comp, "profile maximum lift", st.h_max * 1e3, "mm");
            m(&cam.comp, "profile peak jerk", st.j_max * 1e3, "mm/rad³");
            m(&cam.comp, "profile maximum acceleration", st.a_max * 1e3, "mm/rad²");
            m(&cam.comp, "profile maximum deceleration", st.a_min * 1e3, "mm/rad²");
        }
        for (vi, v) in rt.valves.iter().enumerate() {
            m(&v.comp, "maximum lift", v.x_max * 1e3, "mm");
            m(&v.comp, "maximum seating velocity", v.seat_v_max, "m/s");
            m(&v.comp, "bounces", v.bounces as f64, "-");
            m(&v.comp, "cam separation events (float)", v.sep_events as f64, "-");
            m(&v.comp, "time off the cam while open", v.sep_time, "s");
            m(&v.comp, "peak valve acceleration", v.a_max, "m/s²");
            m(&v.comp, "peak spring force", v.f_spring_peak, "N");
            m(&v.comp, "kinematic maximum lift", v.lift_nom * 1e3, "mm");
            if let Some(w) = rt.float_speed(vi) {
                m(&v.comp, "kinematic float speed (cam)", w * 30.0 / PI, "rpm");
            }
        }
        for (name, li) in &self.rods {
            let l = &rt.links[*li];
            if l.f_buckle > 0.0 {
                m(name, "peak load to buckling load", l.f_peak / l.f_buckle, "-");
            }
        }
        for (name, li) in &self.springs {
            m(name, "peak force", rt.links[*li].f_peak, "N");
        }
    }

    /// x-y curves: cam profile (lift, velocity, acceleration, jerk over the cam angle), valve lift and forces over the cam angle.
    pub fn curves(&self, out: &mut Vec<Curve>) {
        let rt = &self.rt;
        let mut push = |comp: &str, name: &str, xn: &str, xu: &str, u: &str, x: Vec<f64>, y: Vec<f64>| {
            out.push(Curve {
                comp: comp.to_string(),
                name: name.to_string(),
                x_name: xn.to_string(),
                x_unit: xu.to_string(),
                unit: u.to_string(),
                x,
                y,
                log_x: false,
                log_y: false,
                domain: CurveDomain::Valvetrain,
            })
        };
        for (ci, cam) in rt.cams.iter().enumerate() {
            if !self.cam_info.get(ci).is_some_and(|i| i.plot) {
                continue;
            }
            let pr = &cam.profile;
            let idx: Vec<usize> = (0..pr.len()).step_by((pr.len() / 720).max(1)).collect();
            let x: Vec<f64> = idx.iter().map(|&i| pr.angle(i).to_degrees()).collect();
            push(
                &cam.comp,
                "profile lift",
                "cam angle",
                "deg",
                "mm",
                x.clone(),
                idx.iter().map(|&i| pr.h[i] * 1e3).collect(),
            );
            push(
                &cam.comp,
                "profile velocity dh/dφ",
                "cam angle",
                "deg",
                "mm/rad",
                x.clone(),
                idx.iter().map(|&i| pr.v[i] * 1e3).collect(),
            );
            push(
                &cam.comp,
                "profile acceleration d²h/dφ²",
                "cam angle",
                "deg",
                "mm/rad²",
                x.clone(),
                idx.iter().map(|&i| pr.a[i] * 1e3).collect(),
            );
            push(
                &cam.comp,
                "profile jerk d³h/dφ³",
                "cam angle",
                "deg",
                "mm/rad³",
                x,
                idx.iter().map(|&i| pr.j[i] * 1e3).collect(),
            );
        }
        for v in &rt.valves {
            if v.ang.is_none() {
                continue;
            }
            let x: Vec<f64> = (0..BINS).map(|b| (b as f64 + 0.5) * v.period_deg / BINS as f64).collect();
            push(
                &v.comp,
                "valve lift over the cam angle",
                "cam angle",
                "deg",
                "mm",
                x.clone(),
                v.bin_lift.iter().map(|y| y * 1e3).collect(),
            );
            if v.cam.is_some() {
                push(
                    &v.comp,
                    "kinematic (rigid) lift over the cam angle",
                    "cam angle",
                    "deg",
                    "mm",
                    x.clone(),
                    v.bin_kin.iter().map(|y| y * 1e3).collect(),
                );
                push(
                    &v.comp,
                    "cam contact force over the cam angle",
                    "cam angle",
                    "deg",
                    "N",
                    x.clone(),
                    v.bin_force.clone(),
                );
            }
            push(&v.comp, "spring force over the cam angle", "cam angle", "deg", "N", x, v.bin_spring.clone());
        }
    }

    /// Run log lines.
    pub fn summary(&self) -> String {
        let rt = &self.rt;
        let mut s = String::new();
        for (vi, v) in rt.valves.iter().enumerate() {
            s.push_str(&format!(
                "valvetrain {}: lift max {:.3} mm (kinematic {:.3} mm), seating velocity max {:.3} m/s, {} bounce(s), {} cam separation event(s) ({:.2} ms off the cam while open){}\n",
                v.comp,
                v.x_max * 1e3,
                v.lift_nom * 1e3,
                v.seat_v_max,
                v.bounces,
                v.sep_events,
                v.sep_time * 1e3,
                rt.float_speed(vi).map(|w| format!(", kinematic float speed {:.0} cam rpm", w * 30.0 / PI)).unwrap_or_default()
            ));
        }
        for (ci, cam) in rt.cams.iter().enumerate() {
            let lim = self.cam_info.get(ci).map_or(f64::INFINITY, |i| i.hertz_limit);
            s.push_str(&format!(
                "valvetrain {}: peak cam torque {:.3} N·m, peak Hertz stress {:.0} MPa{}\n",
                cam.comp,
                cam.q_peak,
                cam.hertz_peak * 1e-6,
                if cam.hertz_peak > lim { " (ABOVE the allowable stress)" } else { "" }
            ));
        }
        s.push_str(&format!("valvetrain: {} sub-steps, sub-step {:.2} us", rt.substeps, rt.h_max * 1e6));
        s
    }
}

/// Model checks of the valvetrain components.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    if !p.components.iter().any(|c| is_vt(&c.kind)) {
        return;
    }
    let issue = |out: &mut Vec<Issue>, error: bool, id: Option<u32>, m: String| {
        out.push(Issue { error, comp: id, conn: None, msg: m })
    };
    if p.study.kind != StudyKind::Transient {
        issue(out, true, None, "valvetrains run in the Transient study".into());
    }
    let case = p.cases.cases.iter().position(|c| c.active).unwrap_or(0);
    let w = Wires::of(p);
    let val = |c: &Component, key: &str| -> Option<f64> { P { comp: c, project: p, case }.num(key).ok() };
    let choice = |c: &Component, key: &str| -> String { P { comp: c, project: p, case }.choice(key) };
    for c in p.components.iter().filter(|c| is_vt(&c.kind)) {
        match c.kind.as_str() {
            "vt_valve" => {
                let (has_in, has_close, has_act) = (
                    !w.all(c.id, "in").is_empty(),
                    !w.all(c.id, "close").is_empty(),
                    !w.all(c.id, "actuator").is_empty(),
                );
                if !has_in && !has_act {
                    issue(out, true, Some(c.id), "nothing drives the valve: wire its 'in' interface to a chain from a cam (tappet, pushrod, rocker) or its 'actuator' interface to a camless actuator".into());
                }
                if has_in && let Err((id, m)) = trace(p, &w, c.id, "in") {
                    issue(out, true, Some(id), m);
                }
                if has_close {
                    match trace(p, &w, c.id, "close") {
                        Ok((_, arms)) if arms.is_empty() => issue(
                            out,
                            true,
                            Some(c.id),
                            "the closing cam must act on the valve through a Desmodromic Closing Arm".into(),
                        ),
                        Ok((_, arms)) => {
                            for a in arms {
                                if p.comp(a).is_some_and(|a| a.kind != "vt_desmo") {
                                    issue(
                                        out,
                                        true,
                                        Some(a),
                                        "only Desmodromic Closing Arms can be part of the closing chain".into(),
                                    );
                                }
                            }
                        }
                        Err((id, m)) => issue(out, true, Some(id), m),
                    }
                }
                if w.all(c.id, "spring").is_empty() && !has_close && !has_act {
                    issue(
                        out,
                        false,
                        Some(c.id),
                        "the valve has no spring, closing arm or actuator: nothing closes it".into(),
                    );
                }
                for (id, i) in w.all(c.id, "spring") {
                    if p.comp(*id).is_some_and(|x| x.kind != "vt_spring") || i != "valve" {
                        issue(
                            out,
                            true,
                            Some(c.id),
                            "the 'spring' interface is wired to a part that is not a Valve Spring".into(),
                        );
                    }
                }
                if let Some(v) = val(c, "mass")
                    && !(v > 0.0)
                {
                    issue(out, true, Some(c.id), "the valve mass must be positive".into());
                }
            }
            "vt_cam" => {
                if w.all(c.id, "follower").is_empty() {
                    issue(out, false, Some(c.id), "the cam drives nothing: wire 'follower' to the 'in' interface of a tappet, rocker, pushrod or valve".into());
                }
                if choice(c, "speed_drive").starts_with("Shaft") && w.all(c.id, "shaft").is_empty() {
                    issue(
                        out,
                        true,
                        Some(c.id),
                        "the shaft drive needs a shaft wired to the 'shaft' interface (or choose the speed function)"
                            .into(),
                    );
                }
                let prof = choice(c, "profile");
                if GENERATED.contains(&prof.as_str()) {
                    if let Some(f) = Family::of(&prof) {
                        let g = |k: &str| val(c, k).unwrap_or(0.0);
                        let lobe = Lobe {
                            family: f,
                            lift: g("lift") * 1e-3,
                            nose: g("nose").to_radians(),
                            dur_open: g("dur_open").to_radians(),
                            dur_close: g("dur_close").to_radians(),
                            ramp_h: g("ramp_h") * 1e-3,
                            ramp_dur: g("ramp_dur").to_radians(),
                            nose_acc: g("nose_k"),
                            n: g("lobes").round().max(1.0) as usize,
                        };
                        for m in lobe.problems() {
                            issue(out, true, Some(c.id), m);
                        }
                        if f == Family::Polydyne && !(2.0..=8.0).contains(&g("nose_k")) {
                            issue(out, true, Some(c.id), "the polydyne nose curvature k must be between 2 and 8 (outside this range the flank polynomial is not monotone)".into());
                        }
                    }
                } else if let crate::model::Value::Func(f) =
                    c.params.get("table").cloned().unwrap_or(crate::model::Value::Num(0.0))
                {
                    let n = match &f {
                        FnSpec::Table { pts } | FnSpec::File { pts, .. } => pts.len(),
                        _ => 8,
                    };
                    if n < 4 {
                        issue(
                            out,
                            true,
                            Some(c.id),
                            "the lift table needs at least 4 points over the cam angle 0…360°".into(),
                        );
                    }
                }
                if val(c, "ratio").is_some_and(|r| !(r > 0.0)) {
                    issue(out, true, Some(c.id), "the ratio of cam to shaft revolutions must be positive".into());
                }
            }
            "vt_tappet" | "vt_pushrod" | "vt_rocker" | "vt_desmo" | "vt_hydraulic" => {
                if w.all(c.id, "in").is_empty() {
                    issue(out, true, Some(c.id), "the 'in' interface is not wired: connect it to the 'follower' of a cam or the 'out' of the part before it".into());
                }
                if w.all(c.id, "out").is_empty() {
                    issue(out, true, Some(c.id), "the 'out' interface is not wired: connect it to the 'in' of the next part, or to the 'in' ('close' for a closing arm) of a valve".into());
                }
                if c.kind == "vt_rocker" || c.kind == "vt_desmo" {
                    for k in ["l_in", "l_out", "inertia"] {
                        if val(c, k).is_some_and(|v| !(v > 0.0)) {
                            issue(out, true, Some(c.id), format!("'{k}' must be positive"));
                        }
                    }
                }
                if c.kind == "vt_tappet" && val(c, "mass").is_some_and(|v| !(v > 0.0)) {
                    issue(out, true, Some(c.id), "the mass must be positive".into());
                }
            }
            "vt_spring" => {
                if w.all(c.id, "valve").is_empty() {
                    issue(out, true, Some(c.id), "the spring is not wired to a valve: connect 'valve' to the 'spring' interface of a Poppet Valve".into());
                }
            }
            "vt_actuator" => {
                if w.all(c.id, "valve").is_empty() {
                    issue(out, true, Some(c.id), "the actuator is not wired to a valve: connect 'valve' to the 'actuator' interface of a Poppet Valve".into());
                }
                if choice(c, "speed_drive").starts_with("Shaft") && w.all(c.id, "timing").is_empty() {
                    issue(
                        out,
                        true,
                        Some(c.id),
                        "the shaft timing needs a shaft wired to the 'timing' interface (or choose the speed function)"
                            .into(),
                    );
                }
            }
            _ => {}
        }
    }
}
