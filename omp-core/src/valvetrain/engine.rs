//! Lumped-parameter valvetrain dynamics.
//!
//! The valvetrain is a set of lumped masses (tappets, rockers, valves, spring coils) connected by springs, unilateral
//! contacts and hydraulic chambers, driven by one or more cams whose lift is a prescribed function of the camshaft
//! angle. Every coordinate is the motion along its own line of action, positive in the opening direction of the valve.
//!
//! Masses.   m_i·ẍ_i = Σ forces on node i
//! Links.    a link joins a source a (ground, a cam, or a node with the output ratio r_a = l_out/l_in of a rocker) with
//!           the node b. With the direction σ (+1: the source pushes b open from below, the contact of an opening
//!           chain; −1: the source limits b from above, the contact of a closing chain of a desmodromic valve or a
//!           spring) the compression is
//!               δ = σ·(r_a·x_a − x_b) − g + λ,      δ̇ = σ·(r_a·ẋ_a − ẋ_b)
//!           with the clearance g and the plunger extension λ of a hydraulic lash adjuster. The force F = F_e(δ) + c·δ̇
//!           (F_e = k·δ, or a spring law with preload; a contact transmits compression only, F ≥ 0) acts on b as σ·F and
//!           on the node a as −σ·r_a·F: the virtual work is conserved across the rocker ratio.
//! Cam.      The generalized force of the camshaft angle φ is Q = −σ·F·h′(φ) for a cam link, so the reaction torque of
//!           the valvetrain on the shaft is Q and the shaft power balance closes: Σ F·dh/dt equals the work of the drive.
//! Hydraulic chamber (lost-motion link, camless actuator). Oil of bulk modulus K in the volume V:
//!               dp/dt = (K/V)·(−dV/dt + Q_in − Q_out),   Q = C_d·A·sqrt(2/ρ)·Δp/sqrt(|Δp| + ε)
//!           integrated implicitly in p (the orifice conductances are linearized at the old pressure), which is stable
//!           for any step; the pistons act on the masses with p·A.
//!
//! Time integration. Contacts are stiff (10⁸…10⁹ N/m against masses of 0.01…0.2 kg: natural frequencies of 10⁴…10⁵ rad/s),
//! the cam is prescribed. Each study step is divided into equal sub-steps of at most 0.1/ω_max (ω_max: Gershgorin bound
//! of the largest natural frequency from the contact and spring stiffnesses, plus the damping rates) and 0.04° of cam
//! rotation, integrated by the symplectic Euler method (kick, then drift), which does not drift in energy for the stiff
//! contacts and needs no iteration for the unilateral conditions (penalty contacts with damping). The camshaft angle
//! over a study step follows the quadratic extrapolation of the shaft state at its start (angle, speed, acceleration).

use super::cam::{Geometry, Profile, hertz};
use crate::model::FnSpec;
use std::f64::consts::PI;

/// Samples of the valve lift over a study step handed to other solvers (gas dynamics): the lift at the step start and at
/// `TRACK_N` equally spaced instants.
pub const TRACK_N: usize = 24;
/// Bins of the lift-over-angle curves.
pub const BINS: usize = 360;
/// Lift above which the valve counts as off its seat [m].
const OFF_SEAT: f64 = 2e-5;
/// Regularization of the orifice flow near zero pressure difference [Pa].
const P_EPS: f64 = 5e3;

#[derive(Clone, Debug)]
pub struct Shaft {
    pub th0: f64,
    pub w0: f64,
    pub a0: f64,
    /// torque impulse of the valvetrain on the shaft over the current step [N·m·s]
    pub t_int: f64,
    /// (Chrono shaft, torque item) of a coupled shaft; None: turns at the given speed
    pub chrono: Option<(i32, Option<i32>)>,
}

impl Shaft {
    /// Angle and speed `tau` after the step start.
    pub fn at(&self, tau: f64) -> (f64, f64) {
        (self.th0 + self.w0 * tau + 0.5 * self.a0 * tau * tau, self.w0 + self.a0 * tau)
    }
}

#[derive(Clone, Debug)]
pub struct CamRt {
    pub comp: String,
    pub profile: Profile,
    pub geom: Option<Geometry>,
    pub shaft: usize,
    /// width of the contact [m] and effective modulus [Pa] (Hertz stress)
    pub width: f64,
    pub e_star: f64,
    pub links: Vec<usize>,
    // state of the current sub-step
    pub phi: f64,
    pub w: f64,
    pub h: f64,
    pub hv: f64,
    pub ha: f64,
    /// generalized force on the shaft in the current sub-step [N·m]
    pub q: f64,
    // statistics
    pub q_step: f64,
    pub q_peak: f64,
    pub q_sum: f64,
    pub hertz_step: f64,
    pub hertz_peak: f64,
    pub t_total: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Src {
    Ground,
    Cam(usize),
    Node(usize),
}

#[derive(Clone, Debug)]
pub struct Node {
    pub comp: String,
    /// mass referred to the coordinate of the node [kg]
    pub m: f64,
    pub x: f64,
    pub v: f64,
    pub acc: f64,
    /// ratio of the output side of the node (rocker: l_out/l_in), 1 for translating parts
    pub r_out: f64,
    /// constant force holding the node against the source of its chain (return spring, gravity) [N]
    pub hold: f64,
    /// +1 in an opening chain, −1 in a closing chain
    pub dir: f64,
    pub f: f64,
}

/// Force law of a link.
#[derive(Clone, Debug)]
pub enum Law {
    /// F = preload + k·δ
    Linear,
    /// total force over the compression, linear between the points
    Table(Vec<[f64; 2]>),
    /// gas spring: piston area, charge pressure (absolute), charge volume, polytropic exponent, ambient pressure
    Pneumatic { area: f64, p0: f64, v0: f64, gamma: f64, p_atm: f64 },
}

/// Hydraulic lash adjuster: the plunger extends to take up clearance and collapses slowly under load (leak-down).
#[derive(Clone, Debug)]
pub struct Hla {
    pub lam: f64,
    pub lam_max: f64,
    /// collapse speed per unit force [m/(s·N)]
    pub leak: f64,
    /// time constant and speed limit of the extension [s], [m/s]
    pub fill_tau: f64,
    pub fill_v: f64,
}

#[derive(Clone, Debug)]
pub struct Link {
    pub comp: String,
    pub a: Src,
    pub b: usize,
    pub sigma: f64,
    pub k: f64,
    pub c: f64,
    pub gap: f64,
    pub bilateral: bool,
    pub preload: f64,
    pub law: Law,
    /// coil bind: compression where it starts, extra stiffness
    pub bind: Option<(f64, f64)>,
    pub hla: Option<Hla>,
    /// valve node whose lift qualifies a loss of contact of this link as valve float
    pub watch: Option<usize>,
    /// axial stiffness of the pushrod in the link [N/m] (0: none) and its Euler buckling load [N]
    pub k_rod: f64,
    pub f_buckle: f64,
    // state
    pub delta: f64,
    pub force: f64,
    pub v_in: f64,
    pub f_step: f64,
    pub f_peak: f64,
}

fn interp(tab: &[[f64; 2]], x: f64) -> f64 {
    let n = tab.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return tab[0][1];
    }
    let i = tab.partition_point(|p| p[0] <= x).clamp(1, n - 1);
    let (a, b) = (tab[i - 1], tab[i]);
    let dx = (b[0] - a[0]).max(1e-30);
    a[1] + (b[1] - a[1]) * (x - a[0]) / dx
}

impl Link {
    pub fn elastic(&self, delta: f64) -> f64 {
        let f = match &self.law {
            Law::Linear => self.preload + self.k * delta,
            Law::Table(t) => interp(t, delta),
            Law::Pneumatic { area, p0, v0, gamma, p_atm } => {
                let v = (v0 - area * delta).max(0.05 * v0);
                area * (p0 * (v0 / v).powf(*gamma) - p_atm)
            }
        };
        match self.bind {
            Some((db, kb)) if delta > db => f + kb * (delta - db),
            _ => f,
        }
    }

    pub fn force_of(&self, delta: f64, ddot: f64) -> f64 {
        if !self.bilateral && delta <= 0.0 {
            return 0.0;
        }
        let f = self.elastic(delta) + self.c * ddot;
        if !self.bilateral && f < 0.0 { 0.0 } else { f }
    }

    /// Largest tangent stiffness [N/m] (time step bound).
    pub fn k_max(&self) -> f64 {
        let base = match &self.law {
            Law::Linear => self.k,
            Law::Table(t) => {
                t.windows(2).map(|w| ((w[1][1] - w[0][1]) / (w[1][0] - w[0][0]).max(1e-30)).abs()).fold(0.0, f64::max)
            }
            Law::Pneumatic { area, p0, v0, gamma, .. } => {
                let v = (v0 - area * 0.03).max(0.05 * v0);
                area * area * gamma * p0 * (v0 / v).powf(*gamma) / v
            }
        };
        base + self.bind.map_or(0.0, |b| b.1)
    }
}

/// Hydraulic lost-motion link between a source and a node: an input piston on the source, an output piston on the node,
/// an oil chamber with a spill valve (closed by a solenoid over a window of the cam angle) and a refill check valve.
#[derive(Clone, Debug)]
pub struct Hyd {
    pub comp: String,
    pub a: Src,
    pub b: usize,
    pub a_in: f64,
    pub a_out: f64,
    pub v0: f64,
    pub bulk: f64,
    pub rho: f64,
    pub cd: f64,
    pub a_spill: f64,
    pub a_chk: f64,
    /// gauge pressure of the oil gallery [Pa]
    pub p_gal: f64,
    /// lowest gauge pressure (cavitation) [Pa]
    pub p_min: f64,
    /// spill valve: solenoid closed from the first to the second cam angle [deg]; None: always closed (rigid transmission)
    pub sol: Option<(f64, f64)>,
    /// cam of the solenoid timing
    pub cam: Option<usize>,
    /// lift of the output piston below which the spill orifice is throttled (soft landing) [m] and the throttled fraction
    pub snub_lift: f64,
    pub snub_frac: f64,
    /// orifice area of the snubber of the output piston at the start of its range [m²]
    pub a_snub: f64,
    pub ya0: f64,
    pub xb0: f64,
    // state
    pub p: f64,
    pub spill_open: f64,
    pub f_out: f64,
    pub f_step: f64,
}

/// Camless electro-hydraulic valve actuator: a double-acting piston on the valve, a supply and a drain solenoid valve
/// (first-order spool dynamics) switched at crank angles.
#[derive(Clone, Debug)]
pub struct Act {
    pub comp: String,
    pub b: usize,
    pub area: f64,
    pub v0: f64,
    pub bulk: f64,
    pub rho: f64,
    pub cd: f64,
    pub p_supply: f64,
    pub p_return: f64,
    pub a_supply: f64,
    pub a_drain: f64,
    pub tau: f64,
    /// shaft of the timing, cycle length [deg], command window [deg]
    pub shaft: usize,
    pub period_deg: f64,
    pub t_on: f64,
    pub t_off: f64,
    pub snub_lift: f64,
    pub snub_frac: f64,
    // state
    pub p: f64,
    pub u: f64,
    pub cmd: f64,
    pub force: f64,
    pub f_step: f64,
}

#[derive(Clone, Debug)]
pub struct ValveRt {
    pub comp: String,
    pub node: usize,
    pub seat: usize,
    /// first link of the opening chain (from the cam) and the links into the valve
    pub cam_link: Option<usize>,
    pub tip_links: Vec<usize>,
    pub close_links: Vec<usize>,
    pub spring_links: Vec<usize>,
    /// equivalent single-link force laws of the springs (kinematic float speed)
    pub spring_eq: Vec<Link>,
    pub acts: Vec<usize>,
    /// hydraulic lost-motion links into the valve
    pub hyds: Vec<usize>,
    /// cam of the opening chain
    pub cam: Option<usize>,
    /// (ratio applied to the incoming lift, clearance net of the lash adjuster) per link of the opening chain
    pub kin: Vec<(f64, f64)>,
    /// nodes of the opening chain from the cam to (excluding) the valve and of the closing chain: (node, ratio, clearance)
    pub chain: Vec<(usize, f64, f64)>,
    pub chain_close: Vec<(usize, f64, f64)>,
    pub gas_force: Option<FnSpec>,
    /// valve head projected area A_head = (π/4)·d_head² [m²]
    pub head_area: f64,
    /// whether coupled cylinder-to-port gas pressure loads the valve head when wired to a gas cylinder
    pub gas_pressure_load: bool,
    /// coupled gas pressure force along the opening (+x) direction from the last gas step:
    /// `F_gas_open = -(p_cyl - p_port) * A_head` [N] (negative when p_cyl > p_port, opposing inward opening)
    pub gas_pressure_force: f64,
    /// nominal maximum lift [m]
    pub lift_nom: f64,
    /// timing reference of the curves: shaft and cycle length [rad]
    pub ang: Option<(usize, f64)>,
    pub period_deg: f64,
    /// lift track of the study step (see [`TRACK_N`])
    pub track: Vec<f64>,
    pub x_kin: f64,
    // statistics
    pub seat_prev: bool,
    pub seat_v: f64,
    pub seat_v_max: f64,
    pub seat_events: u32,
    pub bounces: u32,
    pub armed: bool,
    /// A drive force (cam, closing arm, hydraulic link, actuator) acted on the valve since it last landed.
    pub driven: bool,
    pub x_max: f64,
    pub v_max: f64,
    pub a_max: f64,
    pub sep_steps: usize,
    pub sep_frac: f64,
    pub sep_time: f64,
    pub sep_prev: bool,
    pub sep_events: u32,
    pub f_spring_peak: f64,
    pub bin_lift: Vec<f64>,
    pub bin_kin: Vec<f64>,
    pub bin_force: Vec<f64>,
    pub bin_spring: Vec<f64>,
    bin_last: usize,
}

impl ValveRt {
    pub fn new(comp: &str, node: usize, seat: usize) -> ValveRt {
        ValveRt {
            comp: comp.to_string(),
            node,
            seat,
            cam_link: None,
            tip_links: vec![],
            close_links: vec![],
            spring_links: vec![],
            spring_eq: vec![],
            acts: vec![],
            hyds: vec![],
            cam: None,
            kin: vec![],
            chain: vec![],
            chain_close: vec![],
            gas_force: None,
            head_area: 0.0,
            gas_pressure_load: true,
            gas_pressure_force: 0.0,
            lift_nom: 0.0,
            ang: None,
            period_deg: 360.0,
            track: vec![0.0; TRACK_N + 1],
            x_kin: 0.0,
            seat_prev: false,
            seat_v: 0.0,
            seat_v_max: 0.0,
            seat_events: 0,
            bounces: 0,
            armed: false,
            driven: false,
            x_max: 0.0,
            v_max: 0.0,
            a_max: 0.0,
            sep_steps: 0,
            sep_frac: 0.0,
            sep_time: 0.0,
            sep_prev: false,
            sep_events: 0,
            f_spring_peak: 0.0,
            bin_lift: vec![0.0; BINS],
            bin_kin: vec![0.0; BINS],
            bin_force: vec![0.0; BINS],
            bin_spring: vec![0.0; BINS],
            bin_last: usize::MAX,
        }
    }
}

/// Result channel kinds.
#[derive(Clone, Copy, Debug)]
pub enum Ch {
    CamAngle(usize),
    CamSpeed(usize),
    CamLift(usize),
    CamVel(usize),
    CamAcc(usize),
    CamTorque(usize),
    CamForce(usize),
    CamHertz(usize),
    NodeLift(usize),
    NodeVel(usize),
    NodeAcc(usize),
    LinkForce(usize),
    LinkClear(usize),
    LinkLam(usize),
    LinkCompr(usize),
    LinkBuckle(usize),
    LinkSpringDefl(usize),
    HydP(usize),
    HydForce(usize),
    HydSpill(usize),
    ActP(usize),
    ActForce(usize),
    ActCmd(usize),
    ActOpen(usize),
    ValveLift(usize),
    ValveVel(usize),
    ValveAcc(usize),
    ValveKin(usize),
    ValveSeatForce(usize),
    ValveSeatVel(usize),
    ValveBounces(usize),
    ValveSep(usize),
    ValveTip(usize),
    ValveClose(usize),
    ValveSpring(usize),
    ValveGasLoad(usize),
}

pub struct Runtime {
    pub shafts: Vec<Shaft>,
    pub cams: Vec<CamRt>,
    pub nodes: Vec<Node>,
    pub links: Vec<Link>,
    pub hyds: Vec<Hyd>,
    pub acts: Vec<Act>,
    pub valves: Vec<ValveRt>,
    pub t: f64,
    pub h_max: f64,
    pub chans: Vec<(String, String, String, Ch)>,
    pub out: Vec<f64>,
    pub substeps: u64,
    pub last_dt: f64,
}

impl Default for Runtime {
    fn default() -> Self {
        Runtime::new()
    }
}

impl Runtime {
    pub fn new() -> Runtime {
        Runtime {
            shafts: vec![],
            cams: vec![],
            nodes: vec![],
            links: vec![],
            hyds: vec![],
            acts: vec![],
            valves: vec![],
            t: 0.0,
            h_max: 1e-5,
            chans: vec![],
            out: vec![],
            substeps: 0,
            last_dt: 0.0,
        }
    }

    /// Largest stable sub-step from the stiffnesses and damping rates (call after the model is complete).
    pub fn prepare(&mut self) {
        let n = self.nodes.len();
        let mut kk = vec![0.0; n];
        let mut cc = vec![0.0; n];
        for lk in &self.links {
            let k = lk.k_max();
            if let Src::Node(ni) = lk.a {
                let r2 = self.nodes[ni].r_out * self.nodes[ni].r_out;
                kk[ni] += k * r2;
                cc[ni] += lk.c * r2;
            }
            kk[lk.b] += k;
            cc[lk.b] += lk.c;
        }
        for hy in &self.hyds {
            let kh = hy.bulk * hy.a_out * hy.a_out / (0.1 * hy.v0).max(1e-12);
            kk[hy.b] += kh;
            if let Src::Node(ni) = hy.a {
                let r = self.nodes[ni].r_out;
                kk[ni] += kh * (hy.a_in / hy.a_out).powi(2) * r * r;
            }
        }
        for a in &self.acts {
            kk[a.b] += a.bulk * a.area * a.area / (0.1 * a.v0).max(1e-12);
        }
        let mut om2: f64 = 1.0;
        for i in 0..n {
            let m = self.nodes[i].m.max(1e-9);
            om2 = om2.max(2.0 * kk[i] / m + (cc[i] / m).powi(2));
        }
        self.h_max = (0.1 / om2.sqrt()).clamp(1e-8, 2e-5);
    }

    /// Positions of the nodes consistent with the cam angle at the start (lash and lash adjusters taken up, the valve
    /// on its seat under the spring preload).
    pub fn init_state(&mut self) {
        for c in self.cams.iter_mut() {
            let th = self.shafts[c.shaft].th0;
            let e = c.profile.eval(th);
            c.phi = th;
            c.w = self.shafts[c.shaft].w0;
            c.h = e[0];
            c.hv = e[1];
            c.ha = e[2];
        }
        for vi in 0..self.valves.len() {
            let v = self.valves[vi].clone();
            let h0 = v.cam.map_or(0.0, |c| self.cams[c].h);
            // opening chain: each node rests on its source (clearance taken up)
            let mut x = h0;
            for (ni, r, g) in &v.chain {
                x = (r * x - g).max(0.0);
                self.nodes[*ni].x = x;
                self.nodes[*ni].v = 0.0;
            }
            let g_valve = v.kin.last().map_or(0.0, |k| k.1);
            let x_open = match v.chain.last() {
                Some((ni, _, _)) => (self.nodes[*ni].r_out * self.nodes[*ni].x - g_valve).max(0.0),
                None => (h0 - g_valve).max(0.0),
            };
            let f0: f64 = v.spring_eq.iter().map(|l| l.elastic(0.0)).sum();
            let kseat = self.links[v.seat].k.max(1.0);
            self.nodes[v.node].x = if x_open > 0.0 { x_open } else { -f0.max(0.0) / kseat };
            self.nodes[v.node].v = 0.0;
        }
        // closing chains rest against their cam
        for vi in 0..self.valves.len() {
            let v = self.valves[vi].clone();
            let mut x = f64::NAN;
            for (ni, r, g) in &v.chain_close {
                x = if x.is_nan() { self.close_cam_of(*ni).map_or(0.0, |c| self.cams[c].h) + g } else { r * x + g };
                self.nodes[*ni].x = x;
                self.nodes[*ni].v = 0.0;
            }
        }
        for h in self.hyds.iter_mut() {
            h.p = h.p_gal;
        }
        for vi in 0..self.valves.len() {
            let x = self.nodes[self.valves[vi].node].x;
            for k in self.valves[vi].track.iter_mut() {
                *k = x;
            }
        }
        // hydraulic lash adjusters start with the clearance taken up
        for li in 0..self.links.len() {
            if self.links[li].hla.is_none() {
                continue;
            }
            let ya = match self.links[li].a {
                Src::Ground => 0.0,
                Src::Cam(ci) => self.cams[ci].h,
                Src::Node(ni) => self.nodes[ni].r_out * self.nodes[ni].x,
            };
            let xb = self.nodes[self.links[li].b].x;
            let lk = &mut self.links[li];
            let need = lk.gap - lk.sigma * (ya - xb);
            if let Some(hla) = lk.hla.as_mut() {
                hla.lam = need.clamp(0.0, hla.lam_max);
            }
        }
        for h in self.hyds.iter_mut() {
            h.ya0 = match h.a {
                Src::Ground => 0.0,
                Src::Cam(ci) => self.cams[ci].h,
                Src::Node(ni) => self.nodes[ni].r_out * self.nodes[ni].x,
            };
            h.xb0 = self.nodes[h.b].x;
        }
    }

    /// The cam that feeds the first node of a closing chain.
    fn close_cam_of(&self, node: usize) -> Option<usize> {
        self.links
            .iter()
            .find(|l| l.b == node && l.sigma < 0.0)
            .and_then(|l| if let Src::Cam(c) = l.a { Some(c) } else { None })
    }

    /// Advances the valvetrain over one study step. The shaft states (`th0`, `w0`, `a0`) are those of the step start.
    pub fn advance(&mut self, dt: f64) -> Result<(), String> {
        self.last_dt = dt;
        let wmax = self.shafts.iter().map(|s| s.w0.abs().max((s.w0 + s.a0 * dt).abs())).fold(0.0, f64::max);
        let h_cam = if wmax > 1e-9 { 0.04_f64.to_radians() / wmax } else { f64::INFINITY };
        let h_max = self.h_max.min(h_cam);
        let n = (dt / h_max).ceil().max(1.0);
        if n > 5.0e6 {
            return Err(format!(
                "valvetrain: {n:.0} sub-steps per study step: the stiffness or the camshaft speed is too high for this step (decrease the study step or the contact stiffness)"
            ));
        }
        let n = n as usize;
        let h = dt / n as f64;
        for s in self.shafts.iter_mut() {
            s.t_int = 0.0;
        }
        for c in self.cams.iter_mut() {
            c.q_step = 0.0;
            c.hertz_step = 0.0;
        }
        for l in self.links.iter_mut() {
            l.f_step = 0.0;
        }
        for hy in self.hyds.iter_mut() {
            hy.f_step = 0.0;
        }
        for a in self.acts.iter_mut() {
            a.f_step = 0.0;
        }
        for v in self.valves.iter_mut() {
            v.sep_steps = 0;
            v.track[0] = self.nodes[v.node].x;
        }
        let mut k_done = 0usize;
        for s in 0..n {
            self.substep(s as f64 * h, h);
            let k_hi = (((s + 1) * TRACK_N) / n).min(TRACK_N);
            while k_done < k_hi {
                k_done += 1;
                for v in self.valves.iter_mut() {
                    v.track[k_done] = self.nodes[v.node].x;
                }
            }
        }
        self.substeps += n as u64;
        self.t += dt;
        for v in self.valves.iter_mut() {
            v.sep_frac = v.sep_steps as f64 / n as f64;
            v.sep_time += v.sep_steps as f64 * h;
        }
        for c in self.cams.iter_mut() {
            c.q_sum += c.q_step;
            c.t_total += dt;
            c.q_peak = c.q_peak.max((c.q_step / dt).abs());
            c.hertz_peak = c.hertz_peak.max(c.hertz_step);
        }
        self.outputs();
        Ok(())
    }

    fn substep(&mut self, tau: f64, h: f64) {
        for ci in 0..self.cams.len() {
            let (th, w) = self.shafts[self.cams[ci].shaft].at(tau);
            let e = self.cams[ci].profile.eval(th);
            let c = &mut self.cams[ci];
            c.phi = th;
            c.w = w;
            c.h = e[0];
            c.hv = e[1];
            c.ha = e[2];
            c.q = 0.0;
        }
        for n in self.nodes.iter_mut() {
            n.f = -n.dir * n.hold;
        }
        // links: contacts, springs, adjusters
        for li in 0..self.links.len() {
            let (ya, yda, ra, cam_i) = match self.links[li].a {
                Src::Ground => (0.0, 0.0, 0.0, None),
                Src::Cam(ci) => {
                    let c = &self.cams[ci];
                    (c.h, c.hv * c.w, 0.0, Some(ci))
                }
                Src::Node(ni) => {
                    let n = &self.nodes[ni];
                    (n.r_out * n.x, n.r_out * n.v, n.r_out, None)
                }
            };
            let b = self.links[li].b;
            let (xb, vb) = (self.nodes[b].x, self.nodes[b].v);
            let lk = &mut self.links[li];
            let sg = lk.sigma;
            let lam = lk.hla.as_ref().map_or(0.0, |x| x.lam);
            let d0 = sg * (ya - xb) - lk.gap;
            let delta = d0 + lam;
            let ddot = sg * (yda - vb);
            let f = lk.force_of(delta, ddot);
            lk.delta = delta;
            lk.force = f;
            lk.v_in = vb;
            if f > lk.f_step {
                lk.f_step = f;
            }
            if f > lk.f_peak {
                lk.f_peak = f;
            }
            if let Some(hla) = lk.hla.as_mut() {
                if f > 1e-3 {
                    hla.lam = (hla.lam - h * hla.leak * f).max(0.0);
                } else if delta < -1e-9 {
                    let rate = hla.fill_v.min(-delta / hla.fill_tau.max(1e-9));
                    hla.lam = (hla.lam + h * rate).min(hla.lam_max);
                }
            }
            self.nodes[b].f += sg * f;
            if let Src::Node(ni) = lk.a {
                self.nodes[ni].f -= sg * ra * f;
            }
            if let Some(ci) = cam_i {
                let c = &mut self.cams[ci];
                let q = -sg * f * c.hv;
                c.q += q;
                if let Some(g) = &c.geom {
                    let idx = c.profile.index(c.phi);
                    let s = hertz(f, c.width, c.e_star, g.rho_eff[idx]);
                    if s > c.hertz_step {
                        c.hertz_step = s;
                    }
                }
            }
        }
        // hydraulic lost-motion links
        for hi in 0..self.hyds.len() {
            let (ya, yda, ra, cam_i) = match self.hyds[hi].a {
                Src::Ground => (0.0, 0.0, 0.0, None),
                Src::Cam(ci) => {
                    let c = &self.cams[ci];
                    (c.h, c.hv * c.w, 0.0, Some(ci))
                }
                Src::Node(ni) => {
                    let n = &self.nodes[ni];
                    (n.r_out * n.x, n.r_out * n.v, n.r_out, None)
                }
            };
            let b = self.hyds[hi].b;
            let (xb, vb) = (self.nodes[b].x, self.nodes[b].v);
            let ang = self.hyds[hi].cam.map_or(0.0, |c| self.cams[c].phi.to_degrees().rem_euclid(360.0));
            let hy = &mut self.hyds[hi];
            let vol = (hy.v0 - hy.a_in * (ya - hy.ya0) + hy.a_out * (xb - hy.xb0)).max(0.05 * hy.v0);
            let dvdt = -hy.a_in * yda + hy.a_out * vb;
            let open = match hy.sol {
                None => false,
                Some((on, off)) => {
                    let closed = if on <= off { ang >= on && ang < off } else { ang >= on || ang < off };
                    !closed
                }
            };
            hy.spill_open = if open { 1.0 } else { 0.0 };
            let snub = if hy.snub_lift > 0.0 { (xb / hy.snub_lift).clamp(hy.snub_frac, 1.0) } else { 1.0 };
            let c0 = hy.cd * (2.0 / hy.rho).sqrt();
            let g_s = if open { c0 * hy.a_spill * snub / ((hy.p - hy.p_gal).abs() + P_EPS).sqrt() } else { 0.0 };
            let g_c = if hy.p < hy.p_gal { c0 * hy.a_chk / ((hy.p_gal - hy.p) + P_EPS).sqrt() } else { 0.0 };
            let kv = hy.bulk / vol;
            let p_new = (hy.p + h * kv * (-dvdt + (g_s + g_c) * hy.p_gal)) / (1.0 + h * kv * (g_s + g_c));
            hy.p = p_new.max(hy.p_min);
            hy.f_out = hy.p * hy.a_out;
            if hy.f_out.abs() > hy.f_step {
                hy.f_step = hy.f_out.abs();
            }
            self.nodes[b].f += hy.p * hy.a_out;
            if hy.snub_lift > 0.0 {
                // hydraulic snubber of the output piston: the oil displaced by the piston leaves through an orifice that closes
                // towards the seat, Δp = ρ/2·(Q/(C_d·A_s))² with Q = A_out·v and A_s = A_snub·clamp(x/x_snub, frac, 1)
                let a_s = hy.a_snub * (xb / hy.snub_lift).clamp(hy.snub_frac.max(1e-3), 1.0);
                let k = 0.5 * hy.rho * (hy.a_out / (hy.cd * a_s)).powi(2);
                self.nodes[b].f -= hy.a_out * k * vb * vb.abs();
            }
            if let Src::Node(ni) = hy.a {
                self.nodes[ni].f -= ra * hy.p * hy.a_in;
            }
            if let Some(ci) = cam_i {
                let c = &mut self.cams[ci];
                c.q += -hy.p * hy.a_in * c.hv;
            }
        }
        // camless actuators
        for ai in 0..self.acts.len() {
            let b = self.acts[ai].b;
            let (xb, vb) = (self.nodes[b].x, self.nodes[b].v);
            let (th, _) = self.shafts[self.acts[ai].shaft].at(tau);
            let a = &mut self.acts[ai];
            let ang = th.to_degrees().rem_euclid(a.period_deg);
            let on = if a.t_on <= a.t_off { ang >= a.t_on && ang < a.t_off } else { ang >= a.t_on || ang < a.t_off };
            a.cmd = if on { 1.0 } else { 0.0 };
            a.u += h * (a.cmd - a.u) / a.tau.max(1e-9);
            a.u = a.u.clamp(0.0, 1.0);
            let snub = if a.snub_lift > 0.0 { (xb / a.snub_lift).clamp(a.snub_frac, 1.0) } else { 1.0 };
            let c0 = a.cd * (2.0 / a.rho).sqrt();
            let g_s = c0 * a.a_supply * a.u / ((a.p_supply - a.p).abs() + P_EPS).sqrt();
            let g_r = c0 * a.a_drain * (1.0 - a.u) * snub / ((a.p - a.p_return).abs() + P_EPS).sqrt();
            let vol = a.v0 + a.area * xb.max(0.0);
            let kv = a.bulk / vol;
            let p_new =
                (a.p + h * kv * (-a.area * vb + g_s * a.p_supply + g_r * a.p_return)) / (1.0 + h * kv * (g_s + g_r));
            a.p = p_new.max(a.p_return.min(0.0) - 1e5);
            a.force = (a.p - a.p_return) * a.area;
            if a.force.abs() > a.f_step {
                a.f_step = a.force.abs();
            }
            self.nodes[b].f += a.force;
        }
        // gas force on the valves: coupled cylinder-to-port pressure load F_open = -(p_cyl - p_port)·A_head
        // (from the last gas step when wired to a gas cylinder and `gas_pressure_load` is enabled) plus any
        // user-prescribed `gas_force(cam_angle)` function (+ opens the valve)
        for vi in 0..self.valves.len() {
            let mut fg = self.valves[vi].gas_pressure_force;
            if let (Some(f), Some(ci)) = (&self.valves[vi].gas_force, self.valves[vi].cam) {
                let deg = self.cams[ci].phi.to_degrees().rem_euclid(360.0);
                fg += f.eval(deg);
            }
            if fg != 0.0 {
                let ni = self.valves[vi].node;
                self.nodes[ni].f += fg;
            }
        }
        // torque of the valvetrain on the camshafts
        for c in self.cams.iter_mut() {
            self.shafts[c.shaft].t_int += c.q * h;
            c.q_step += c.q * h;
        }
        // valve diagnostics at the forces of this sub-step
        for vi in 0..self.valves.len() {
            let node = self.valves[vi].node;
            let x = self.nodes[node].x;
            let seat = &self.links[self.valves[vi].seat];
            let seated = seat.force > 0.0;
            let v_in = seat.v_in;
            let drive: f64 = self.valves[vi]
                .tip_links
                .iter()
                .chain(self.valves[vi].close_links.iter())
                .map(|l| self.links[*l].force)
                .sum::<f64>()
                + self.valves[vi].acts.iter().map(|a| self.acts[*a].force.abs()).sum::<f64>()
                + self.valves[vi].hyds.iter().map(|h| self.hyds[*h].f_out.max(0.0)).sum::<f64>();
            let close_f: f64 = self.valves[vi].close_links.iter().map(|l| self.links[*l].force).sum();
            let spilled = self.valves[vi].hyds.iter().any(|h| self.hyds[*h].spill_open > 0.0);
            let cam_f = self.valves[vi].cam_link.map_or(1.0, |l| self.links[l].force);
            let spring: f64 = self.valves[vi].spring_links.iter().map(|l| self.links[*l].force).sum();
            let v = &mut self.valves[vi];
            if seated && !v.seat_prev {
                v.seat_v = v_in;
                v.seat_v_max = v.seat_v_max.max(v_in.abs());
                v.seat_events += 1;
                v.armed = true;
                v.driven = false;
            }
            v.seat_prev = seated;
            if v.armed && drive > 0.0 {
                v.driven = true;
            }
            if v.armed && x > OFF_SEAT {
                if !v.driven {
                    v.bounces += 1;
                }
                v.armed = false;
            }
            let float = cam_f <= 0.0 && close_f <= 0.0 && !spilled && x > OFF_SEAT && v.cam_link.is_some();
            if float {
                v.sep_steps += 1;
                if !v.sep_prev {
                    v.sep_events += 1;
                }
            }
            v.sep_prev = float;
            v.x_max = v.x_max.max(x);
            v.f_spring_peak = v.f_spring_peak.max(spring);
        }
        // symplectic Euler
        for n in self.nodes.iter_mut() {
            n.acc = n.f / n.m;
            n.v += h * n.acc;
            n.x += h * n.v;
        }
        // kinematics and curves (after the update: positions at the end of the sub-step)
        for vi in 0..self.valves.len() {
            let node = self.valves[vi].node;
            let (x, v, a) = (self.nodes[node].x, self.nodes[node].v, self.nodes[node].acc);
            let kin = match self.valves[vi].cam {
                Some(ci) => {
                    let mut y = self.cams[ci].h;
                    for (r, g) in &self.valves[vi].kin {
                        y = (r * y - g).max(0.0);
                    }
                    y
                }
                None => 0.0,
            };
            let ang = self.valves[vi].ang.map(|(si, per)| self.shafts[si].at(tau + h).0.rem_euclid(per) / per);
            let cam_f = self.valves[vi].cam_link.map_or(0.0, |l| self.links[l].force);
            let spring: f64 = self.valves[vi].spring_links.iter().map(|l| self.links[*l].force).sum();
            let vr = &mut self.valves[vi];
            vr.x_kin = kin;
            vr.v_max = vr.v_max.max(v.abs());
            vr.a_max = vr.a_max.max(a.abs());
            if let Some(f) = ang {
                let b = ((f * BINS as f64) as usize).min(BINS - 1);
                if b != vr.bin_last {
                    vr.bin_last = b;
                    vr.bin_force[b] = cam_f;
                    vr.bin_spring[b] = spring;
                } else {
                    vr.bin_force[b] = vr.bin_force[b].max(cam_f);
                    vr.bin_spring[b] = vr.bin_spring[b].max(spring);
                }
                vr.bin_lift[b] = x;
                vr.bin_kin[b] = kin;
            }
        }
    }

    fn value(&self, ch: &Ch) -> f64 {
        let dt = self.last_dt.max(1e-12);
        match *ch {
            Ch::CamAngle(i) => self.cams[i].phi.to_degrees().rem_euclid(360.0),
            Ch::CamSpeed(i) => self.cams[i].w * 30.0 / PI,
            Ch::CamLift(i) => self.cams[i].h * 1e3,
            Ch::CamVel(i) => self.cams[i].hv * self.cams[i].w,
            Ch::CamAcc(i) => self.cams[i].ha * self.cams[i].w * self.cams[i].w,
            Ch::CamTorque(i) => -self.cams[i].q_step / dt,
            Ch::CamForce(i) => self.cams[i].links.iter().map(|l| self.links[*l].f_step).sum(),
            Ch::CamHertz(i) => self.cams[i].hertz_step * 1e-6,
            Ch::NodeLift(i) => self.nodes[i].x * 1e3,
            Ch::NodeVel(i) => self.nodes[i].v,
            Ch::NodeAcc(i) => self.nodes[i].acc,
            Ch::LinkForce(i) => self.links[i].f_step,
            Ch::LinkClear(i) => (-self.links[i].delta).max(0.0) * 1e3,
            Ch::LinkLam(i) => self.links[i].hla.as_ref().map_or(0.0, |h| h.lam) * 1e3,
            Ch::LinkCompr(i) => {
                let l = &self.links[i];
                if l.k_rod > 0.0 { l.f_step / l.k_rod * 1e3 } else { 0.0 }
            }
            Ch::LinkBuckle(i) => {
                let l = &self.links[i];
                if l.f_buckle > 0.0 { l.f_step / l.f_buckle } else { 0.0 }
            }
            Ch::LinkSpringDefl(i) => self.links[i].delta * 1e3,
            Ch::HydP(i) => self.hyds[i].p * 1e-5,
            Ch::HydForce(i) => self.hyds[i].f_step,
            Ch::HydSpill(i) => self.hyds[i].spill_open,
            Ch::ActP(i) => self.acts[i].p * 1e-5,
            Ch::ActForce(i) => self.acts[i].f_step,
            Ch::ActCmd(i) => self.acts[i].cmd,
            Ch::ActOpen(i) => self.acts[i].u,
            Ch::ValveLift(i) => self.nodes[self.valves[i].node].x * 1e3,
            Ch::ValveVel(i) => self.nodes[self.valves[i].node].v,
            Ch::ValveAcc(i) => self.nodes[self.valves[i].node].acc,
            Ch::ValveKin(i) => self.valves[i].x_kin * 1e3,
            Ch::ValveSeatForce(i) => self.links[self.valves[i].seat].f_step,
            Ch::ValveSeatVel(i) => self.valves[i].seat_v.abs(),
            Ch::ValveBounces(i) => self.valves[i].bounces as f64,
            Ch::ValveSep(i) => self.valves[i].sep_frac,
            Ch::ValveTip(i) => {
                self.valves[i].tip_links.iter().map(|l| self.links[*l].f_step).sum::<f64>()
                    + self.valves[i].hyds.iter().map(|h| self.hyds[*h].f_step).sum::<f64>()
            }
            Ch::ValveClose(i) => self.valves[i].close_links.iter().map(|l| self.links[*l].f_step).sum(),
            Ch::ValveSpring(i) => self.valves[i].spring_links.iter().map(|l| self.links[*l].force).sum(),
            Ch::ValveGasLoad(i) => -self.valves[i].gas_pressure_force,
        }
    }

    /// Refreshes the result channels.
    pub fn outputs(&mut self) {
        let v: Vec<f64> = self.chans.iter().map(|c| self.value(&c.3)).collect();
        self.out = v;
    }

    /// Lowest cam speed [rad/s] at which the spring can no longer keep the rigid valvetrain on the cam (the kinematic float
    /// speed): over the cam angle with a negative valve acceleration, ω² = F_spring(x)/(m_eff·|x″|) with the effective
    /// mass m_eff of all moving parts referred to the valve and the lift x = (ratio product)·h − clearances.
    pub fn float_speed(&self, vi: usize) -> Option<f64> {
        let v = &self.valves[vi];
        let ci = v.cam?;
        let r_tot: f64 = v.kin.iter().map(|k| k.0).product();
        let mut m_eff = self.nodes[v.node].m;
        let mut p = 1.0;
        for (k, (ni, _, _)) in v.chain.iter().enumerate() {
            p *= v.kin[k].0;
            let q = p / r_tot;
            m_eff += self.nodes[*ni].m * q * q;
        }
        let g: f64 = v.kin.iter().map(|k| k.1).sum();
        let prof = &self.cams[ci].profile;
        let mut best: Option<f64> = None;
        for i in 0..prof.len() {
            let x = r_tot * prof.h[i] - g;
            let xpp = r_tot * prof.a[i];
            if x <= 0.0 || xpp >= -1e-9 {
                continue;
            }
            let fs: f64 = v.spring_eq.iter().map(|l| l.elastic(x)).sum();
            if fs <= 0.0 {
                continue;
            }
            let w2 = fs / (m_eff * -xpp);
            best = Some(best.map_or(w2, |b: f64| b.min(w2)));
        }
        best.map(|w2| w2.sqrt())
    }
}
