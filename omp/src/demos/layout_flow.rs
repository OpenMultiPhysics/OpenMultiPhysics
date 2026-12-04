//! Flow layout of the example maps: components of the same physics sit in the same lane
//! (controllers on top, then electrical, refrigerant, gas, CFD, shaft, 3D mechanics, acoustics and
//! heat at the bottom), the energy / signal flow reads from left to right, grounds and
//! boundary conditions sit next to what they act on, boxes are sized by role and by the number
//! of lines they carry, and lines that would cross a third box get bend points.
//!
//! The geometry functions mirror the model map of the app (`app/canvas.rs`: facing sides and
//! the even spread of several lines over one side), so the quality measures used here are those
//! of what the user sees.

use crate::library::{self, Domain};
use crate::model::{Component, Project};
use std::collections::{BTreeMap, HashMap, HashSet};

// ---------------------------------------------------------------------------------------------
// geometry (mirror of the canvas)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct Rc {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

impl Rc {
    fn l(&self) -> f32 {
        self.cx - self.w / 2.0
    }
    fn r(&self) -> f32 {
        self.cx + self.w / 2.0
    }
    fn t(&self) -> f32 {
        self.cy - self.h / 2.0
    }
    fn b(&self) -> f32 {
        self.cy + self.h / 2.0
    }
    pub fn overlaps_with(&self, o: &Rc, m: f32) -> bool {
        self.overlaps(o, m)
    }
    fn overlaps(&self, o: &Rc, m: f32) -> bool {
        self.l() < o.r() + m && o.l() < self.r() + m && self.t() < o.b() + m && o.t() < self.b() + m
    }
}

pub const BOX: [f32; 2] = library::MAP_BOX;

pub fn rect_of(c: &Component) -> Rc {
    let [w, h] = c.size.unwrap_or(BOX);
    Rc { cx: c.pos[0], cy: c.pos[1], w, h }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Sd {
    L,
    R,
    T,
    B,
}

/// Side of `a` that faces box `b` (as the canvas chooses it).
fn facing(a: &Rc, b: &Rc) -> Sd {
    let (dx, dy) = (b.cx - a.cx, b.cy - a.cy);
    if dx.abs() / (a.w + b.w).max(1e-6) >= dy.abs() / (a.h + b.h).max(1e-6) {
        if dx >= 0.0 { Sd::R } else { Sd::L }
    } else if dy >= 0.0 {
        Sd::B
    } else {
        Sd::T
    }
}

fn side_pt(r: &Rc, s: Sd, o: f32) -> [f32; 2] {
    match s {
        Sd::L => [r.l(), r.t() + o * r.h],
        Sd::R => [r.r(), r.t() + o * r.h],
        Sd::T => [r.l() + o * r.w, r.t()],
        Sd::B => [r.l() + o * r.w, r.b()],
    }
}

/// Line polylines of all connections (canvas coordinates), with the box sides they use:
/// `(path, side_a, side_b)`.
pub fn conn_paths(p: &Project) -> Vec<Option<(Vec<[f32; 2]>, Sd, Sd)>> {
    let rects: HashMap<u32, Rc> = p.components.iter().map(|c| (c.id, rect_of(c))).collect();
    let n = p.connections.len();
    let mut ends: Vec<Option<[[f32; 2]; 2]>> = vec![None; n];
    let mut sides: Vec<Option<(Sd, Sd)>> = vec![None; n];
    let mut groups: BTreeMap<(u32, u8), Vec<(usize, usize, f32)>> = BTreeMap::new();
    let sidx = |s: Sd| match s {
        Sd::L => 0u8,
        Sd::R => 1,
        Sd::T => 2,
        Sd::B => 3,
    };
    for (i, c) in p.connections.iter().enumerate() {
        let (Some(ra), Some(rb)) = (rects.get(&c.a.comp), rects.get(&c.b.comp)) else { continue };
        let pt_rect = |q: &[f32; 2]| Rc { cx: q[0], cy: q[1], w: 0.0, h: 0.0 };
        let ta = c.pts.first().map(pt_rect).unwrap_or(*rb);
        let tb = c.pts.last().map(pt_rect).unwrap_or(*ra);
        let sa = facing(ra, &ta);
        let sb = facing(rb, &tb);
        sides[i] = Some((sa, sb));
        let key = |s: Sd, o: &Rc| if matches!(s, Sd::L | Sd::R) { o.cy } else { o.cx };
        groups.entry((c.a.comp, sidx(sa))).or_default().push((i, 0, key(sa, &ta)));
        groups.entry((c.b.comp, sidx(sb))).or_default().push((i, 1, key(sb, &tb)));
        ends[i] = Some([[ra.cx, ra.cy], [rb.cx, rb.cy]]);
    }
    for ((comp, _), mut v) in groups {
        v.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        let m = v.len();
        let r = rects[&comp];
        for (k, (i, end, _)) in v.into_iter().enumerate() {
            let Some((sa, sb)) = sides[i] else { continue };
            let s = if end == 0 { sa } else { sb };
            let pt = side_pt(&r, s, (k as f32 + 1.0) / (m as f32 + 1.0));
            if let Some(e) = ends[i].as_mut() {
                e[end] = pt;
            }
        }
    }
    (0..n)
        .map(|i| {
            let e = ends[i]?;
            let (sa, sb) = sides[i]?;
            let mut v = vec![e[0]];
            v.extend(p.connections[i].pts.iter().copied());
            v.push(e[1]);
            Some((v, sa, sb))
        })
        .collect()
}

/// Whether the segment `a`-`b` runs through the box `r` (shrunk by `m`).
fn seg_hits(a: [f32; 2], b: [f32; 2], r: &Rc, m: f32) -> bool {
    let (l, rr, t, bt) = (r.l() + m, r.r() - m, r.t() + m, r.b() - m);
    if l >= rr || t >= bt {
        return false;
    }
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for (pp, qq) in [(-dx, a[0] - l), (dx, rr - a[0]), (-dy, a[1] - t), (dy, bt - a[1])] {
        if pp == 0.0 {
            if qq < 0.0 {
                return false;
            }
        } else {
            let tt = qq / pp;
            if pp < 0.0 {
                if tt > t1 {
                    return false;
                }
                t0 = t0.max(tt);
            } else {
                if tt < t0 {
                    return false;
                }
                t1 = t1.min(tt);
            }
        }
    }
    t0 < t1 - 1e-6 && (t1 - t0) * (dx * dx + dy * dy).sqrt() > 2.0
}

fn seg_cross(p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], p4: [f32; 2]) -> bool {
    let ccw = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0]);
    let (d1, d2, d3, d4) = (ccw(p3, p4, p1), ccw(p3, p4, p2), ccw(p1, p2, p3), ccw(p1, p2, p4));
    let e = 1e-3;
    ((d1 > e && d2 < -e) || (d1 < -e && d2 > e)) && ((d3 > e && d4 < -e) || (d3 < -e && d4 > e))
}

fn path_len(v: &[[f32; 2]]) -> f32 {
    v.windows(2).map(|w| ((w[0][0] - w[1][0]).powi(2) + (w[0][1] - w[1][1]).powi(2)).sqrt()).sum()
}

/// Width of a component's name label under its box.
pub fn name_w(name: &str) -> f32 {
    6.3 * name.chars().count() as f32 + 4.0
}

fn name_rect(c: &Component) -> Rc {
    let r = rect_of(c);
    Rc { cx: r.cx, cy: r.b() + 11.0, w: name_w(&c.name), h: 16.0 }
}

/// Layout quality measures: (box overlaps, name-label collisions, lines through boxes, line crossings, total length).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Quality {
    pub overlap: usize,
    pub label: usize,
    pub line_box: usize,
    pub line_line: usize,
    pub length: f32,
}

impl Quality {
    pub fn cost(&self) -> f32 {
        100.0 * self.overlap as f32 + 10.0 * (self.label + self.line_box) as f32 + 3.0 * self.line_line as f32 + 0.004 * self.length
    }
}

pub fn quality(p: &Project) -> Quality {
    let mut q = Quality::default();
    let rects: Vec<Rc> = p.components.iter().map(rect_of).collect();
    let labels: Vec<Rc> = p.components.iter().map(name_rect).collect();
    for i in 0..rects.len() {
        for j in i + 1..rects.len() {
            if rects[i].overlaps(&rects[j], 0.0) {
                q.overlap += 1;
            }
            if labels[i].overlaps(&labels[j], 0.0) {
                q.label += 1;
            }
        }
        for j in 0..rects.len() {
            if i != j && labels[i].overlaps(&rects[j], 0.0) {
                q.label += 1;
            }
        }
    }
    let paths = conn_paths(p);
    let ids: Vec<u32> = p.components.iter().map(|c| c.id).collect();
    for (k, pa) in paths.iter().enumerate() {
        let Some((v, ..)) = pa else { continue };
        q.length += path_len(v);
        let c = &p.connections[k];
        for (j, id) in ids.iter().enumerate() {
            if *id == c.a.comp || *id == c.b.comp {
                continue;
            }
            if v.windows(2).any(|w| seg_hits(w[0], w[1], &rects[j], 1.0) || seg_hits(w[0], w[1], &labels[j], 0.0)) {
                q.line_box += 1;
            }
        }
        for pb in paths.iter().skip(k + 1).flatten() {
            for s in v.windows(2) {
                for t in pb.0.windows(2) {
                    if seg_cross(s[0], s[1], t[0], t[1]) {
                        q.line_line += 1;
                    }
                }
            }
        }
    }
    q
}

// ---------------------------------------------------------------------------------------------
// bend points for lines that would run through a box
// ---------------------------------------------------------------------------------------------

/// Adds bend points to connections whose line runs through a box that is not one of its ends.
pub fn route(p: &mut Project) {
    let ids: Vec<u32> = p.components.iter().map(|c| c.id).collect();
    for _round in 0..2 {
        let mut changed = false;
        for k in 0..p.connections.len() {
            let paths = conn_paths(p);
            let Some((v, ..)) = &paths[k] else { continue };
            let rects: Vec<Rc> = p.components.iter().map(rect_of).collect();
            let labels: Vec<Rc> = p.components.iter().map(name_rect).collect();
            let (ca, cb) = (p.connections[k].a.comp, p.connections[k].b.comp);
            let blockers: Vec<usize> = (0..ids.len()).filter(|j| ids[*j] != ca && ids[*j] != cb && v.windows(2).any(|w| seg_hits(w[0], w[1], &rects[*j], 1.0) || seg_hits(w[0], w[1], &labels[*j], 0.0))).collect();
            if blockers.is_empty() {
                continue;
            }
            let (ia, ib) = (ids.iter().position(|x| *x == ca).unwrap(), ids.iter().position(|x| *x == cb).unwrap());
            let (a, b) = (rects[ia], rects[ib]);
            // candidate bend point lists
            let mut cands: Vec<Vec<[f32; 2]>> = vec![];
            let m = 20.0;
            for j in &blockers {
                let r = &rects[*j];
                let (l, rr, t, bt) = (r.l() - m, r.r() + m, r.t() - m, r.b() + m + 16.0);
                for c in [[l, t], [rr, t], [l, bt], [rr, bt]] {
                    cands.push(vec![c]);
                }
                cands.push(vec![[l, t], [rr, t]]);
                cands.push(vec![[rr, t], [l, t]]);
                cands.push(vec![[l, bt], [rr, bt]]);
                cands.push(vec![[rr, bt], [l, bt]]);
                cands.push(vec![[l, t], [l, bt]]);
                cands.push(vec![[l, bt], [l, t]]);
                cands.push(vec![[rr, t], [rr, bt]]);
                cands.push(vec![[rr, bt], [rr, t]]);
            }
            // channels: vertical and horizontal lines beside any box
            let mut xs: Vec<f32> = rects.iter().flat_map(|r| [r.l() - m, r.r() + m]).collect();
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            xs.dedup_by(|a, b| (*a - *b).abs() < 6.0);
            let mut ys: Vec<f32> = rects.iter().flat_map(|r| [r.t() - m, r.b() + m + 16.0]).collect();
            ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ys.dedup_by(|a, b| (*a - *b).abs() < 6.0);
            let (mx, my) = ((a.cx + b.cx) / 2.0, (a.cy + b.cy) / 2.0);
            let near = |v: &Vec<f32>, c: f32| {
                let mut w = v.clone();
                w.sort_by(|p, q| (p - c).abs().partial_cmp(&(q - c).abs()).unwrap());
                w.truncate(14);
                w
            };
            for x in near(&xs, mx) {
                cands.push(vec![[x, a.cy], [x, b.cy]]);
            }
            for y in near(&ys, my) {
                cands.push(vec![[a.cx, y], [b.cx, y]]);
            }
            let others: Vec<Vec<[f32; 2]>> = paths.iter().enumerate().filter(|(i, _)| *i != k).filter_map(|(_, x)| x.as_ref().map(|y| y.0.clone())).collect();
            let old = p.connections[k].pts.clone();
            let eval = |p: &mut Project, pts: Vec<[f32; 2]>| -> Option<f32> {
                p.connections[k].pts = pts.clone();
                let pa = conn_paths(p);
                let (v, ..) = pa[k].as_ref()?;
                let hits = (0..ids.len()).filter(|j| ids[*j] != ca && ids[*j] != cb && v.windows(2).any(|w| seg_hits(w[0], w[1], &rects[*j], 1.0) || seg_hits(w[0], w[1], &labels[*j], 0.0))).count();
                let mut cross = 0;
                for o in &others {
                    for s in v.windows(2) {
                        for t in o.windows(2) {
                            if seg_cross(s[0], s[1], t[0], t[1]) {
                                cross += 1;
                            }
                        }
                    }
                }
                // a line must not double back through its own boxes either
                let own = [ia, ib].iter().map(|i| v[1..v.len() - 1].windows(1).filter(|w| rects[*i].overlaps(&Rc { cx: w[0][0], cy: w[0][1], w: 0.0, h: 0.0 }, -1.0)).count()).sum::<usize>();
                Some(path_len(v) + 1000.0 * (hits + own) as f32 + 25.0 * cross as f32 + 12.0 * pts.len() as f32)
            };
            let mut best: (f32, Vec<[f32; 2]>) = (eval(p, old.clone()).unwrap_or(f32::INFINITY), old.clone());
            for c in cands {
                if let Some(s) = eval(p, c.clone())
                    && s < best.0 - 1e-3
                {
                    best = (s, c);
                }
            }
            if best.1 != old {
                changed = true;
            }
            p.connections[k].pts = best.1;
        }
        if !changed {
            break;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// component roles and sizes
// ---------------------------------------------------------------------------------------------

/// Lanes, top to bottom.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Lane {
    Ctrl,
    Electric,
    Refrig,
    Gas,
    Cfd,
    Shaft,
    Mech,
    Acoustic,
    Heat,
}

fn lane_of(c: &Component) -> Lane {
    let k = c.kind.as_str();
    let interfaces = library::interfaces_of(c);
    if interfaces.iter().all(|x| x.domain == Domain::Signal) || crate::control::is_control(k) || k == "gas_ecu" {
        return Lane::Ctrl;
    }
    if k.starts_with("el_") {
        return Lane::Electric;
    }
    if k.starts_with("th_") {
        return Lane::Heat;
    }
    if k.starts_with("gas_") {
        return Lane::Gas;
    }
    if k.starts_with("ref_") {
        return Lane::Refrig;
    }
    if k.starts_with("cfd_") {
        return Lane::Cfd;
    }
    if k.starts_with("ac_") || k.starts_with("wbm_") {
        return Lane::Acoustic;
    }
    let d = interfaces.iter().find(|x| x.owner).or(interfaces.first()).map(|x| x.domain).unwrap_or(Domain::Mech);
    match d {
        Domain::Mech | Domain::Vehicle => Lane::Mech,
        Domain::Shaft => Lane::Shaft,
        Domain::Acoustic => Lane::Acoustic,
        Domain::Electric => Lane::Electric,
        Domain::Signal => Lane::Ctrl,
        Domain::Heat => Lane::Heat,
        Domain::Gas => Lane::Gas,
        Domain::Fluid => Lane::Cfd,
        Domain::Refrigerant => Lane::Refrig,
        Domain::Valvetrain => Lane::Mech,
    }
}

fn is_ground(k: &str) -> bool {
    matches!(k, "ground" | "el_ground" | "shaft_ground")
}

/// Boundary conditions, loads, supports and probes: they sit beside what they act on.
fn is_satellite_kind(k: &str) -> bool {
    matches!(
        k,
        "fixed_support" | "force" | "applied_torque" | "torque_source" | "pressure" | "temperature_bc" | "heat_flux_bc" | "convection_bc" | "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region" | "th_temperature" | "th_heat_source" | "point_probe" | "energy_probe" | "beam_stress" | "el_voltmeter" | "el_ammeter" | "el_zprobe" | "gas_mic" | "ac_mic" | "cfd_probe" | "ac_plane_wave" | "ac_source" | "gas_source" | "gas_setup" | "vehicle_driver" | "vehicle_terrain" | "vehicle_metrics" | "motor_speed" | "motor_angle" | "prescribed_motion" | "gas_fuel_injector" | "gas_spark_plug"
    )
}

/// Role-based size of a component box (before the line-count growth).
pub fn role_size(c: &Component) -> [f32; 2] {
    let k = c.kind.as_str();
    let s: [f32; 2] = match k {
        "ground" | "el_ground" | "shaft_ground" | "el_voltmeter" | "el_ammeter" | "el_zprobe" | "energy_probe" | "point_probe" | "beam_stress" | "gas_mic" | "ac_mic" | "cfd_probe" | "fixed_support" | "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region" | "temperature_bc" | "heat_flux_bc" | "convection_bc" | "pressure" | "gas_setup" | "vehicle_metrics" => [60.0, 48.0],
        "vehicle_wheeled" | "vehicle_tracked" | "vehicle_json" | "vehicle_custom" | "veh_chassis" => [144.0, 100.0],
        "fe_line" | "fe_shell" | "fe_solid" | "peri_solid" | "granular" | "particle_cloud" => [112.0, 72.0],
        "cfd_domain" | "wbm_acoustics" | "ac_domain" => [140.0, 96.0],
        "cfd_rotor" | "cfd_body" => [92.0, 68.0],
        "gas_cylinder" => [104.0, 80.0],
        "el_foc" | "el_dc_ctrl" | "el_afe_ctrl" | "el_dab_ctrl" | "el_vhz" | "el_thermostat" | "ctl_pid" | "gas_ecu" => [104.0, 64.0],
        "el_inverter3" | "el_hbridge" | "el_pmsm" | "el_induction" | "el_dc_motor" | "el_battery" | "ref_compressor" | "ref_condenser" | "ref_evaporator" | "gas_combustor" | "gas_compressor" | "gas_turbine" | "engine" | "gearbox" | "planetary" | "clutch" | "hydraulic_actuator" | "chem_reactor" | "chem_flame" | "veh_engine" | "veh_driveline" | "veh_transmission" => [96.0, 72.0],
        _ => BOX,
    };
    s
}

// ---------------------------------------------------------------------------------------------
// the flow layout
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ik {
    Core,
    Ctrl,
    Sat,
    Dummy,
}

#[derive(Clone, Debug)]
struct It {
    comp: Option<usize>,
    kind: Ik,
    w: f32,
    h: f32,
    lane: f32,
    rank: i32,
    host: Option<usize>,
    above: bool,
    y: f32,
    auth: [f32; 2],
}

const COL_GAP: f32 = 96.0;
const ROW_GAP: f32 = 54.0;

/// Weighted isotonic regression (pool adjacent violators): minimizes Σ w (z - d)² with z non-decreasing.
fn pava(d: &[f32], w: &[f32]) -> Vec<f32> {
    let mut blocks: Vec<(f32, f32, usize)> = vec![]; // (mean, weight, count)
    for i in 0..d.len() {
        blocks.push((d[i], w[i], 1));
        while blocks.len() > 1 && blocks[blocks.len() - 2].0 > blocks[blocks.len() - 1].0 {
            let b = blocks.pop().unwrap();
            let a = blocks.pop().unwrap();
            let ww = a.1 + b.1;
            blocks.push(((a.0 * a.1 + b.0 * b.1) / ww, ww, a.2 + b.2));
        }
    }
    let mut out = vec![];
    for b in blocks {
        out.extend(std::iter::repeat_n(b.0, b.2));
    }
    out
}

/// Places a column of items (in order) as close as possible to their desired `y` with the given separations.
fn place_col(d: &[f32], w: &[f32], sep: &[f32]) -> Vec<f32> {
    let mut off = vec![0.0f32; d.len()];
    for i in 1..d.len() {
        off[i] = off[i - 1] + sep[i - 1];
    }
    let t: Vec<f32> = d.iter().zip(&off).map(|(a, o)| a - o).collect();
    pava(&t, w).iter().zip(&off).map(|(z, o)| z + o).collect()
}

pub struct Flow {
    pub pos: Vec<[f32; 2]>,
    pub pts: Vec<Vec<[f32; 2]>>,
}

/// Lays the model out; `sizes[i]` is the box size of component `i`. Returns centers and bend points.
pub fn flow(p: &Project, sizes: &[[f32; 2]]) -> Flow {
    let n = p.components.len();
    let idx: HashMap<u32, usize> = p.components.iter().enumerate().map(|(i, c)| (c.id, i)).collect();
    let mut nbr: Vec<Vec<usize>> = vec![vec![]; n];
    for c in &p.connections {
        if let (Some(a), Some(b)) = (idx.get(&c.a.comp), idx.get(&c.b.comp))
            && a != b
        {
            if !nbr[*a].contains(b) {
                nbr[*a].push(*b);
            }
            if !nbr[*b].contains(a) {
                nbr[*b].push(*a);
            }
        }
    }
    let lane: Vec<Lane> = p.components.iter().map(lane_of).collect();
    // roles
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Role {
        Core,
        Ctrl,
        Sat,
        GroundHub,
    }
    let mut role = vec![Role::Core; n];
    for i in 0..n {
        let k = p.components[i].kind.as_str();
        role[i] = if is_ground(k) && nbr[i].len() >= 2 {
            Role::GroundHub
        } else if is_ground(k) || (is_satellite_kind(k) && nbr[i].len() <= 2) {
            Role::Sat
        } else if lane[i] == Lane::Ctrl && !nbr[i].is_empty() {
            Role::Ctrl
        } else {
            Role::Core
        };
    }
    // a ground that touches a satellite (a motor's stator interface) sits with that satellite
    for i in 0..n {
        if role[i] == Role::GroundHub && nbr[i].iter().any(|j| role[*j] == Role::Sat && !is_ground(&p.components[*j].kind)) {
            role[i] = Role::Sat;
        }
    }
    // a satellite or controller whose neighbours are all non-core needs a host: promote to core
    for _ in 0..3 {
        for i in 0..n {
            if matches!(role[i], Role::Sat | Role::Ctrl) && !nbr[i].iter().any(|j| role[*j] == Role::Core) {
                let k = p.components[i].kind.as_str();
                if !is_ground(k) && !nbr[i].is_empty() && nbr[i].iter().all(|j| matches!(role[*j], Role::Sat | Role::Ctrl | Role::GroundHub)) {
                    role[i] = Role::Core;
                }
            }
        }
    }
    // core components (connected components of the core graph)
    let mut comp_of: Vec<Option<usize>> = vec![None; n];
    let mut blocks: Vec<Vec<usize>> = vec![];
    for s in 0..n {
        if role[s] != Role::Core || comp_of[s].is_some() {
            continue;
        }
        let b = blocks.len();
        let mut st = vec![s];
        comp_of[s] = Some(b);
        let mut v = vec![];
        while let Some(u) = st.pop() {
            v.push(u);
            for w in &nbr[u] {
                if role[*w] == Role::Core && comp_of[*w].is_none() {
                    comp_of[*w] = Some(b);
                    st.push(*w);
                }
            }
        }
        v.sort();
        blocks.push(v);
    }
    // host block of the others: the block of most of their core neighbours
    let mut block_of: Vec<Option<usize>> = comp_of.clone();
    for i in 0..n {
        if role[i] == Role::Core {
            continue;
        }
        let mut cnt: BTreeMap<usize, usize> = BTreeMap::new();
        for j in &nbr[i] {
            if let Some(b) = comp_of[*j] {
                *cnt.entry(b).or_default() += 1;
            }
        }
        block_of[i] = cnt.iter().max_by_key(|(b, c)| (**c, std::cmp::Reverse(**b))).map(|(b, _)| *b);
    }
    // satellites that touch only other satellites follow them
    for _ in 0..3 {
        for i in 0..n {
            if block_of[i].is_none() && role[i] != Role::Core {
                block_of[i] = nbr[i].iter().find_map(|j| if role[*j] == Role::Sat { block_of[*j] } else { None });
            }
        }
    }
    let mut pos = vec![[0.0f32; 2]; n];
    let mut block_boxes: Vec<(usize, [f32; 4], Vec<(usize, [f32; 2])>, Vec<(usize, Vec<[f32; 2]>)>)> = vec![];
    for (bi, core) in blocks.iter().enumerate() {
        let members: Vec<usize> = (0..n).filter(|i| block_of[*i] == Some(bi)).collect();
        let (placed, bends) = layout_block(p, sizes, &nbr, &lane, &members, core, &role.iter().map(|r| *r as u8).collect::<Vec<_>>());
        let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (i, q) in &placed {
            x0 = x0.min(q[0] - sizes[*i][0] / 2.0);
            x1 = x1.max(q[0] + sizes[*i][0] / 2.0);
            y0 = y0.min(q[1] - sizes[*i][1] / 2.0);
            y1 = y1.max(q[1] + sizes[*i][1] / 2.0 + 20.0);
        }
        block_boxes.push((bi, [x0, y0, x1, y1], placed, bends));
    }
    // shelf-pack the blocks: biggest first, rows as wide as the biggest block (at least 900)
    let mut pts: Vec<Vec<[f32; 2]>> = vec![vec![]; p.connections.len()];
    let mut done: HashSet<usize> = HashSet::new();
    let mut order: Vec<usize> = (0..block_boxes.len()).collect();
    order.sort_by_key(|k| std::cmp::Reverse(block_boxes[*k].2.len()));
    let max_w = block_boxes.iter().map(|b| b.1[2] - b.1[0]).fold(900.0f32, f32::max);
    let (mut x_cur, mut y_cur, mut row_h) = (0.0f32, 0.0f32, 0.0f32);
    for k in order {
        let (_, bb, placed, bends) = &block_boxes[k];
        let (w, h) = (bb[2] - bb[0], bb[3] - bb[1]);
        if x_cur > 0.0 && x_cur + w > max_w {
            y_cur += row_h + 40.0;
            x_cur = 0.0;
            row_h = 0.0;
        }
        for (i, q) in placed {
            pos[*i] = [q[0] - bb[0] + x_cur, q[1] - bb[1] + y_cur];
            done.insert(*i);
        }
        for (ci, v) in bends {
            pts[*ci] = v.iter().map(|q| [q[0] - bb[0] + x_cur, q[1] - bb[1] + y_cur]).collect();
        }
        x_cur += w + 50.0;
        row_h = row_h.max(h);
    }
    let y_cursor = y_cur + row_h + 40.0;
    // loose components (no host): one row at the bottom
    let mut x_cursor = 0.0f32;
    let loose: Vec<usize> = (0..n).filter(|i| !done.contains(i)).collect();
    for i in loose {
        // the slot is as wide as the box or its name, whichever is wider: the box sits in the middle of it
        let slot = sizes[i][0].max(name_w(&p.components[i].name));
        pos[i] = [x_cursor + slot / 2.0, y_cursor + sizes[i][1] / 2.0];
        x_cursor += slot + 30.0;
    }
    Flow { pos, pts }
}

fn layout_block(p: &Project, sizes: &[[f32; 2]], nbr: &[Vec<usize>], lane: &[Lane], members: &[usize], core: &[usize], role_u8: &[u8]) -> (Vec<(usize, [f32; 2])>, Vec<(usize, Vec<[f32; 2]>)>) {
    // roles as numbers: Core=0, Ctrl=1, Sat=2, GroundHub=3
    let role = |i: usize| role_u8[i];
    let in_core: HashSet<usize> = core.iter().copied().collect();
    // BFS ranks from the leftmost author position
    let auth = |i: usize| p.components[i].pos;
    let start = *core.iter().min_by(|a, b| (auth(**a)[0], auth(**a)[1], **a).partial_cmp(&(auth(**b)[0], auth(**b)[1], **b)).unwrap()).unwrap();
    let mut rank: HashMap<usize, i32> = HashMap::new();
    rank.insert(start, 0);
    let mut q = std::collections::VecDeque::from([start]);
    while let Some(u) = q.pop_front() {
        let mut ns: Vec<usize> = nbr[u].iter().copied().filter(|j| in_core.contains(j) && !rank.contains_key(j)).collect();
        ns.sort_by(|a, b| auth(*a)[1].partial_cmp(&auth(*b)[1]).unwrap());
        for j in ns {
            rank.insert(j, rank[&u] + 1);
            q.push_back(j);
        }
    }
    // controllers: mean rank of their core neighbours; satellites: the rank of their host
    let mut host: HashMap<usize, usize> = HashMap::new();
    let mut follows: HashMap<usize, usize> = HashMap::new();
    let mut sats: Vec<usize> = members.iter().copied().filter(|i| role(*i) == 2).collect();
    sats.sort_by_key(|i| {
        let k = p.components[*i].kind.as_str();
        (is_ground(k), matches!(k, "fixed_support" | "vehicle_terrain"), *i)
    });
    for &i in members {
        if role(i) == 1 {
            let hs: Vec<usize> = nbr[i].iter().copied().filter(|j| in_core.contains(j)).collect();
            if hs.is_empty() {
                continue;
            }
            let m = hs.iter().map(|j| rank[j] as f32).sum::<f32>() / hs.len() as f32;
            rank.insert(i, m.round() as i32);
            host.insert(i, hs[0]);
        }
    }
    for _pass in 0..3 {
        for &i in &sats {
            if host.contains_key(&i) {
                continue;
            }
            let hs: Vec<usize> = nbr[i].iter().copied().filter(|j| in_core.contains(j)).collect();
            if !hs.is_empty() {
                // host: neighbour with the most connections (ties: first)
                let h = *hs.iter().max_by_key(|j| (nbr[**j].len(), std::cmp::Reverse(**j))).unwrap();
                host.insert(i, h);
            } else if let Some(j) = nbr[i].iter().copied().find(|j| role(*j) == 2 && host.contains_key(j)) {
                host.insert(i, host[&j]);
                follows.insert(i, j);
            }
        }
    }
    // slots around the host: supports and grounds below or to the left, loads, sources and probes above
    // or to the right; the left and right sides only where no line of the host arrives from there
    let mut above: HashMap<usize, bool> = HashMap::new();
    let mut side: HashMap<usize, i32> = HashMap::new(); // -1 left, +1 right
    let mut taken: BTreeMap<(usize, u8), bool> = BTreeMap::new();
    for &i in &sats {
        let Some(&h) = host.get(&i) else { continue };
        let k = p.components[i].kind.as_str();
        if let Some(j) = follows.get(&i) {
            if let Some(d) = side.get(j).copied() {
                side.insert(i, d);
                rank.insert(i, rank[j] + d);
            } else {
                above.insert(i, above[j]);
                rank.insert(i, rank[&h]);
            }
            continue;
        }
        let busy_l = nbr[h].iter().any(|j| in_core.contains(j) && rank[j] < rank[&h]);
        let busy_r = nbr[h].iter().any(|j| in_core.contains(j) && rank[j] > rank[&h]);
        let pref_below = is_ground(k) || matches!(k, "fixed_support" | "vehicle_terrain");
        // slots: 0 up, 1 down, 2 left, 3 right
        let order: [u8; 4] = if pref_below { [1, 2, 0, 3] } else { [0, 3, 1, 2] };
        let free = |s: u8, taken: &BTreeMap<(usize, u8), bool>| !taken.contains_key(&(h, s)) && !(s == 2 && busy_l) && !(s == 3 && busy_r);
        let slot = order.iter().copied().find(|s| free(*s, &taken)).unwrap_or(order[0]);
        taken.insert((h, slot), true);
        match slot {
            2 | 3 => {
                let d = if slot == 2 { -1 } else { 1 };
                side.insert(i, d);
                rank.insert(i, rank[&h] + d);
            }
            _ => {
                above.insert(i, slot == 0);
                rank.insert(i, rank[&h]);
            }
        }
    }
    // controllers and satellites without a core neighbour were promoted to core earlier (so are in `core`)
    let hubs: Vec<usize> = members.iter().copied().filter(|i| role(*i) == 3).collect();
    let rmin = rank.values().copied().min().unwrap_or(0);
    let rmax = rank.values().copied().max().unwrap_or(0);
    let ncol = (rmax - rmin + 1) as usize;
    // items
    let mut items: Vec<It> = vec![];
    let mut item_of: HashMap<usize, usize> = HashMap::new();
    for &i in members {
        let Some(&r) = rank.get(&i) else { continue };
        let kind = match role(i) {
            1 => Ik::Ctrl,
            2 if !side.contains_key(&i) => Ik::Sat,
            _ => Ik::Core,
        };
        item_of.insert(i, items.len());
        items.push(It { comp: Some(i), kind, w: sizes[i][0], h: sizes[i][1], lane: lane[i] as u8 as f32, rank: r - rmin, host: None, above: above.get(&i).copied().unwrap_or(true), y: 0.0, auth: auth(i) });
    }
    for (i, h) in &host {
        if role(*i) == 2
            && !side.contains_key(i)
            && let (Some(a), Some(b)) = (item_of.get(i), item_of.get(h))
        {
            items[*a].host = Some(*b);
            items[*a].lane = items[*b].lane;
        }
    }
    let anchor = |it: usize, items: &Vec<It>| items[it].host.unwrap_or(it);
    // edges between items (via anchors), with dummies for long ones
    let mut edges: Vec<(usize, usize)> = vec![]; // between items (cross-column, after dummies) for ordering & relaxation
    let mut chains: Vec<(usize, Vec<usize>)> = vec![]; // connection index → dummy items from a to b
    for (ci, c) in p.connections.iter().enumerate() {
        let (Some(&ia), Some(&ib)) = (p.components.iter().position(|x| x.id == c.a.comp).and_then(|a| item_of.get(&a)), p.components.iter().position(|x| x.id == c.b.comp).and_then(|a| item_of.get(&a))) else { continue };
        let (aa, ab) = (anchor(ia, &items), anchor(ib, &items));
        if aa == ab {
            continue;
        }
        let (lo, hi) = if items[aa].rank <= items[ab].rank { (aa, ab) } else { (ab, aa) };
        let mut prev = lo;
        let mut ds: Vec<usize> = vec![];
        for r in items[lo].rank + 1..items[hi].rank {
            let t = (r - items[lo].rank) as f32 / (items[hi].rank - items[lo].rank) as f32;
            let d = items.len();
            items.push(It { comp: None, kind: Ik::Dummy, w: 8.0, h: 8.0, lane: items[lo].lane + (items[hi].lane - items[lo].lane) * t, rank: r, host: None, above: true, y: 0.0, auth: [0.0; 2] });
            edges.push((prev, d));
            ds.push(d);
            prev = d;
        }
        edges.push((prev, hi));
        let forward = lo == aa;
        if !forward {
            ds.reverse();
        }
        chains.push((ci, ds));
        let _ = ia;
    }
    // satellites hang on their host: edge (host, sat) in the same column for relaxation only
    // columns
    let mut cols: Vec<Vec<usize>> = vec![vec![]; ncol];
    for (k, it) in items.iter().enumerate() {
        if it.kind != Ik::Sat {
            cols[it.rank as usize].push(k);
        }
    }
    for c in cols.iter_mut() {
        c.sort_by(|a, b| (items[*a].lane, items[*a].auth[1]).partial_cmp(&(items[*b].lane, items[*b].auth[1])).unwrap());
    }
    // adjacency between consecutive columns (non-satellite items)
    let mut prev_n: Vec<Vec<usize>> = vec![vec![]; items.len()];
    let mut next_n: Vec<Vec<usize>> = vec![vec![]; items.len()];
    for (a, b) in &edges {
        let (lo, hi) = if items[*a].rank <= items[*b].rank { (*a, *b) } else { (*b, *a) };
        if items[lo].rank == items[hi].rank {
            continue;
        }
        if items[lo].kind != Ik::Sat && items[hi].kind != Ik::Sat {
            next_n[lo].push(hi);
            prev_n[hi].push(lo);
        }
    }
    // barycenter sweeps with the lane as primary key
    let mut posi: Vec<f32> = vec![0.0; items.len()];
    let refresh = |cols: &Vec<Vec<usize>>, posi: &mut Vec<f32>| {
        for c in cols {
            for (k, it) in c.iter().enumerate() {
                posi[*it] = (k as f32 + 0.5) / c.len() as f32;
            }
        }
    };
    refresh(&cols, &mut posi);
    for sweep in 0..16 {
        let down = sweep % 2 == 0;
        let order: Vec<usize> = if down { (1..ncol).collect() } else { (0..ncol.saturating_sub(1)).rev().collect() };
        for c in order {
            let nb = |it: usize| if down { &prev_n[it] } else { &next_n[it] };
            let mut keyed: Vec<(f32, f32, usize)> = cols[c]
                .iter()
                .map(|it| {
                    let ns = nb(*it);
                    let b = if ns.is_empty() { posi[*it] } else { ns.iter().map(|j| posi[*j]).sum::<f32>() / ns.len() as f32 };
                    (items[*it].lane, b, *it)
                })
                .collect();
            keyed.sort_by(|a, b| a.partial_cmp(b).unwrap());
            cols[c] = keyed.into_iter().map(|x| x.2).collect();
            refresh(&cols, &mut posi);
        }
    }
    // transposition: swap neighbours in a column while that removes line crossings
    for _ in 0..12 {
        let mut improved = false;
        for c in 0..ncol {
            for k in 0..cols[c].len().saturating_sub(1) {
                let (u, v) = (cols[c][k], cols[c][k + 1]);
                let (lu, lv) = (items[u].lane, items[v].lane);
                if (lu - lv).abs() > 1e-3 && items[u].kind != Ik::Dummy && items[v].kind != Ik::Dummy {
                    continue;
                }
                let cross = |a: usize, b: usize, posi: &Vec<f32>| -> usize {
                    // a above b: pairs of edges to the neighbouring columns that cross
                    let mut n = 0;
                    for (na, nb) in [(&prev_n[a], &prev_n[b]), (&next_n[a], &next_n[b])] {
                        for x in na {
                            for y in nb {
                                if posi[*x] > posi[*y] {
                                    n += 1;
                                }
                            }
                        }
                    }
                    n
                };
                if cross(v, u, &posi) < cross(u, v, &posi) {
                    cols[c].swap(k, k + 1);
                    refresh(&cols, &mut posi);
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
    // insert satellites next to their host
    let mut sat_order: Vec<usize> = (0..items.len()).filter(|k| items[*k].kind == Ik::Sat).collect();
    sat_order.sort_by_key(|k| (follows.contains_key(&items[*k].comp.unwrap()), *k));
    for k in sat_order {
        let Some(h) = items[k].host else { continue };
        let c = items[h].rank as usize;
        let at = cols[c].iter().position(|x| *x == h).unwrap();
        // several satellites of one host stack outward
        let mut at2 = at;
        if items[k].above {
            while at2 > 0 && items[cols[c][at2 - 1]].kind == Ik::Sat && items[cols[c][at2 - 1]].host == Some(h) {
                at2 -= 1;
            }
            cols[c].insert(at2, k);
        } else {
            at2 += 1;
            while at2 < cols[c].len() && items[cols[c][at2]].kind == Ik::Sat && items[cols[c][at2]].host == Some(h) {
                at2 += 1;
            }
            cols[c].insert(at2, k);
        }
    }
    // column x
    let mut cw = vec![0.0f32; ncol];
    for it in &items {
        if it.kind != Ik::Dummy {
            let comp = it.comp.unwrap();
            cw[it.rank as usize] = cw[it.rank as usize].max(it.w.max(name_w(&p.components[comp].name) - 24.0));
        }
    }
    let mut cx = vec![0.0f32; ncol];
    let mut x = 0.0;
    for c in 0..ncol {
        cx[c] = x + cw[c].max(8.0) / 2.0;
        x += cw[c].max(8.0) + COL_GAP;
    }
    // y relaxation
    let sep = |a: &It, b: &It| -> f32 {
        let gap = if a.kind == Ik::Dummy || b.kind == Ik::Dummy { 18.0 } else { ROW_GAP };
        (a.h + b.h) / 2.0 + gap
    };
    // all neighbours for relaxation
    let mut adj: Vec<Vec<usize>> = vec![vec![]; items.len()];
    for (a, b) in &edges {
        adj[*a].push(*b);
        adj[*b].push(*a);
    }
    for c in &cols {
        let mut y = 0.0f32;
        for (j, k) in c.iter().enumerate() {
            if j > 0 {
                y += sep(&items[c[j - 1]], &items[*k]);
            }
            let _ = k;
        }
        let tot = y;
        let mut y = -tot / 2.0;
        for (j, k) in c.iter().enumerate() {
            if j > 0 {
                y += sep(&items[c[j - 1]], &items[*k]);
            }
            items[*k].y = y;
        }
    }
    let weight = |it: &It| match it.kind {
        Ik::Core => 4.0,
        Ik::Ctrl => 2.0,
        Ik::Sat => 1.0,
        Ik::Dummy => 0.6,
    };
    for iter in 0..24 {
        let order: Vec<usize> = if iter % 2 == 0 { (0..ncol).collect() } else { (0..ncol).rev().collect() };
        for c in order {
            let col = &cols[c];
            let mut d = vec![];
            let mut w = vec![];
            let mut s = vec![];
            for (j, k) in col.iter().enumerate() {
                let it = &items[*k];
                let target = if it.kind == Ik::Sat {
                    let h = it.host.unwrap();
                    items[h].y + if it.above { -1.0 } else { 1.0 } * (items[h].h + it.h) / 2.0
                } else {
                    let ns: Vec<f32> = adj[*k].iter().filter(|j| items[**j].kind != Ik::Sat).map(|j| items[*j].y).collect();
                    // satellite pulls are ignored: a host stays on its line
                    if ns.is_empty() { it.y } else { ns.iter().sum::<f32>() / ns.len() as f32 }
                };
                d.push(target);
                w.push(weight(it));
                if j > 0 {
                    s.push(sep(&items[col[j - 1]], it));
                }
            }
            if d.is_empty() {
                continue;
            }
            let ys = place_col(&d, &w, &s);
            for (k, y) in col.iter().zip(ys) {
                items[*k].y = y;
            }
        }
    }
    // controllers that span many columns: widen later (size growth); positions
    let mut out: Vec<(usize, [f32; 2])> = vec![];
    for it in &items {
        if let Some(i) = it.comp {
            out.push((i, [cx[it.rank as usize], it.y]));
        }
    }
    let bends: Vec<(usize, Vec<[f32; 2]>)> = chains.iter().map(|(ci, ds)| (*ci, ds.iter().map(|k| [cx[items[*k].rank as usize], items[*k].y]).collect())).collect();
    // ground hubs: beneath the block, at the mean of their neighbours
    let low = out.iter().map(|(i, q)| q[1] + sizes[*i][1] / 2.0).fold(f32::NEG_INFINITY, f32::max);
    let mut hub_x: Vec<(usize, f32)> = hubs.iter().map(|h| {
        let xs: Vec<f32> = nbr[*h].iter().filter_map(|j| out.iter().find(|o| o.0 == *j)).map(|o| o.1[0]).collect();
        (*h, if xs.is_empty() { 0.0 } else { xs.iter().sum::<f32>() / xs.len() as f32 })
    }).collect();
    hub_x.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let mut last_r = f32::NEG_INFINITY;
    for (h, x) in hub_x {
        let w = sizes[h][0].max(name_w(&p.components[h].name));
        let x = x.max(last_r + w / 2.0 + 20.0);
        last_r = x + w / 2.0;
        out.push((h, [x, low + 70.0 + sizes[h][1] / 2.0]));
    }
    (out, bends)
}


/// 0 for the left and right sides of a box, 1 for the top and bottom.
pub fn side_axis(s: u8) -> u8 {
    // Sd as u8 in `growth_of` is the declaration order: L, R, T, B
    if s < 2 { 0 } else { 1 }
}

/// Removes bend points that lie on the straight line between their neighbours.
pub fn simplify(p: &mut Project) {
    let rects: HashMap<u32, Rc> = p.components.iter().map(|c| (c.id, rect_of(c))).collect();
    for c in p.connections.iter_mut() {
        if c.pts.is_empty() {
            continue;
        }
        let (Some(a), Some(b)) = (rects.get(&c.a.comp), rects.get(&c.b.comp)) else { continue };
        let mut v: Vec<[f32; 2]> = vec![[a.cx, a.cy]];
        v.extend(c.pts.iter().copied());
        v.push([b.cx, b.cy]);
        let mut keep: Vec<[f32; 2]> = vec![];
        for i in 1..v.len() - 1 {
            let (p0, p1, p2) = (keep.last().copied().unwrap_or(v[0]), v[i], v[i + 1]);
            let area = ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])).abs();
            let base = ((p2[0] - p0[0]).powi(2) + (p2[1] - p0[1]).powi(2)).sqrt().max(1.0);
            if area / base > 6.0 {
                keep.push(p1);
            }
        }
        c.pts = keep;
    }
}
