//! Dynamic refrigerant loop: refrigerant mass and energy stored in finite volumes, pressure drops
//! between them, and mass flows that follow from the pressures.
//!
//! The loop is a ring of control volumes (the cells of the heat exchangers and of the internal heat
//! exchanger, one volume per receiver and accumulator) joined by flow links. Every volume has the
//! balances of Cantera's `Reactor` with a pure fluid, dm/dt = ṁ_in − ṁ_out and
//! dU/dt = ṁ_in·h_in − ṁ_out·h_out + Q, with the state (p, h) and the properties of Cantera's equations
//! of state ([`super::fluid`]). Unlike a `Reactor`:
//!
//! * two-phase cells of the heat exchangers store mass and energy with the Zivi void fraction (slip
//!   between the phases), consistent with the charge of the quasi-steady solver;
//! * receivers and accumulators separate the phases: liquid leaves a receiver and vapor leaves an
//!   accumulator while they hold some;
//! * the heat capacity of a heat exchanger wall (at the refrigerant temperature) adds to the cell energy.
//!
//! Links: a pressure drop Δp = R·ṁ·|ṁ|/ρ_upstream (R from the rated drop of the component), the
//! expansion device (the same law in series, 1/(2·(C_d·A)²); reverse flow allowed, so the pressures
//! equalize through it while the compressor stands), and the compressor (positive displacement while
//! turning; stopped, its check valve closes except for a leak area).
//!
//! With gravity, every link also carries the static head of the pipe between the elevations of its
//! two components, filled with the mean density of its end volumes (through the expansion device and
//! the compressor: each side with the density of its own volume). The loop's net head then drives or
//! opposes the flow (thermosiphons, liquid risers). The potential energy g·Δz is neglected in the
//! energy balances.
//!
//! Time integration is backward Euler with adaptive sub-steps. Unknowns per volume: ln p, h and the
//! temperature of the secondary stream entering the cell. The Newton matrix of the ring is banded when
//! the volumes are numbered from both ends alternately; the counter-flow coupling of the two sides of
//! an internal heat exchanger widens the band to the distance between the partner cells (the matrix
//! is then nearly full, which is cheap for the few tens of volumes of a loop). Valve controllers act
//! between sub-steps.

use super::cycle::{Arr, Elem, HS, Hx, Loop, Sec, VMode};
use super::fluid::{Fluid, NEAR_CRIT, State, root};
use std::sync::Arc;

/// Scale of the secondary temperature unknown [K].
const TS: f64 = 100.0;
/// Unknowns per volume.
const NU: usize = 3;
/// Smallest pressure difference below which a link turns from the square-root to a linear law [Pa].
const DP_LIN: f64 = 20.0;
/// Finite-difference steps of the unknowns.
const FD: [f64; NU] = [1e-9, 1e-8, 1e-8];
/// Cells per side of an internal heat exchanger.
const IHX_CELLS: usize = 4;

/// Attributes of one loop element that only the dynamic model uses.
#[derive(Clone, Copy, Debug)]
pub struct ElemSpec {
    /// pressure drop [Pa] at the rated mass flow and density
    pub dp: f64,
    /// rated mass flow [kg/s]; 0: that of the design cycle
    pub dp_mdot: f64,
    /// rated density [kg/m³]; 0: that of the design cycle in the element
    pub dp_rho: f64,
    /// internal volume [m³] (vessels, one side of an internal heat exchanger)
    pub vol: f64,
    /// heat capacity of the wall [J/K]
    pub cw: f64,
    /// liquid volume fraction of a receiver in the design cycle
    pub fill: f64,
    /// elevation, measured against gravity [m]
    pub z: f64,
}

impl Default for ElemSpec {
    fn default() -> Self {
        ElemSpec { dp: 0.0, dp_mdot: 0.0, dp_rho: 0.0, vol: 0.0, cw: 0.0, fill: 0.3, z: 0.0 }
    }
}

/// Attributes of the loop for the dynamic model.
#[derive(Clone, Copy, Debug)]
pub struct DynSpec {
    /// start from the steady cycle instead of at rest
    pub start_running: bool,
    /// leak area of the stopped compressor [m²]
    pub leak: f64,
    /// largest internal time step [s]
    pub h_max: f64,
    /// controlled valves: sensor time constant [s], gain, integral time [s], flow area when closed [m²]
    pub tau: f64,
    pub kp: f64,
    pub ti: f64,
    pub bleed: f64,
    /// magnitude of the gravity acting on the refrigerant [m/s²]; 0: no static head
    pub g: f64,
    /// elevation of the compressor [m]
    pub z_comp: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// cell `k` of heat exchanger `i`
    Hx(usize, usize),
    Receiver(usize),
    Accum(usize),
    /// cell `k` of the hot side of internal heat exchanger `i`
    IhxHot(usize, usize),
    IhxCold(usize, usize),
}

#[derive(Clone, Copy, Debug)]
struct Node {
    kind: Kind,
    /// volume [m³]
    vol: f64,
    /// wall heat capacity [J/K]
    cw: f64,
    /// resistance of the outlet link: Δp = r·ṁ²/ρ
    r: f64,
    /// pressure difference below which the outlet link is linear (a tenth of its rated drop) [Pa]
    lin: f64,
    /// the partner cell of an internal heat exchanger
    pair: Option<usize>,
    /// elevation [m]
    z: f64,
}

/// State of a volume at the unknowns.
#[derive(Clone, Copy, Debug)]
struct Props {
    st: State,
    /// stored mass [kg] and energy [J]
    m: f64,
    e: f64,
    /// enthalpy and density of the fluid leaving through the outlet
    h_out: f64,
    rho_out: f64,
    /// secondary temperature entering the cell [K]
    ts: f64,
    /// heat into the refrigerant [W] and its conductance [W/K]
    q: f64,
    k: f64,
    /// latent part of that heat [W] (condensation / frost of moist air)
    ql: f64,
}

impl Props {
    fn zero() -> Self {
        Self {
            st: State { p: 0.0, h: 0.0, t: 0.0, v: 1.0, s: 0.0, x: 0.0, tsat: 0.0, tsat_l: 0.0, sub: false },
            m: 0.0,
            e: 0.0,
            h_out: 0.0,
            rho_out: 0.0,
            ts: 0.0,
            q: 0.0,
            k: 0.0,
            ql: 0.0,
        }
    }
}

/// Flow of a link, positive from its volume to the next one.
#[derive(Clone, Copy, Debug, Default)]
struct Flow {
    mdot: f64,
    /// enthalpy taken from the upstream end and delivered to the downstream end
    h_from: f64,
    h_to: f64,
}

/// Inputs held over a sub-step.
#[derive(Clone, Copy, Debug)]
struct Inputs {
    /// flow area of the expansion device [m²]
    area: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct CompNow {
    mdot: f64,
    p_s: f64,
    h_s: f64,
    h_d: f64,
    eta_v: f64,
    power: f64,
    eta_is: f64,
}

/// Immutable topology and parameters of a dynamic refrigerant loop, split out of [`Dynamic`] so
/// solver loops can borrow `&self.model` and `&mut self.scratch` simultaneously without cloning.
struct DynModel {
    spec: DynSpec,
    nodes: Vec<Node>,
    /// link through the expansion device (from this volume to the next)
    valve_link: usize,
    /// elevation of the expansion device [m]
    z_valve: f64,
    /// conductance of every internal heat exchanger [W/K]
    ihx_g: Vec<f64>,
    /// design mass flow [kg/s] and flow area of the expansion device [m²]
    mdot_ref: f64,
    area_ref: f64,
}

/// Preallocated scratch buffers persisted on [`Dynamic`] to eliminate per-substep and per-Newton
/// heap allocations.
struct DynScratch {
    jac: Band,
    rhs: Vec<f64>,
    step: Vec<[f64; NU]>,
    old: Vec<Props>,
    y: Vec<[f64; NU]>,
    pr: Vec<Props>,
    fl: Vec<Flow>,
    r: Vec<[f64; NU]>,
    y_try: Vec<[f64; NU]>,
    pr_try: Vec<Props>,
    fl_try: Vec<Flow>,
    r_try: Vec<[f64; NU]>,
    y_best: Vec<[f64; NU]>,
    pr_best: Vec<Props>,
    fl_best: Vec<Flow>,
    r_best: Vec<[f64; NU]>,
    q_acc: Vec<f64>,
    ql_acc: Vec<f64>,
    qi_acc: Vec<f64>,
    pass: Vec<f64>,
}

impl DynScratch {
    fn new(nodes: &[Node], nhx: usize, nihx: usize) -> Self {
        let n = nodes.len();
        let pos = |i: usize| if i <= (n - 1) / 2 { 2 * i } else { 2 * (n - 1 - i) + 1 };
        let kb = {
            let mut span = 2;
            for (i, nd) in nodes.iter().enumerate() {
                for j in [(i + n - 1) % n, (i + 1) % n].into_iter().chain(nd.pair) {
                    span = span.max(pos(i).abs_diff(pos(j)));
                }
            }
            NU * span + NU - 1
        };
        Self {
            jac: Band::new(NU * n, kb),
            rhs: vec![0.0; NU * n],
            step: vec![[0.0; NU]; n],
            old: vec![Props::zero(); n],
            y: vec![[0.0; NU]; n],
            pr: vec![Props::zero(); n],
            fl: vec![Flow::default(); n],
            r: vec![[0.0; NU]; n],
            y_try: vec![[0.0; NU]; n],
            pr_try: vec![Props::zero(); n],
            fl_try: vec![Flow::default(); n],
            r_try: vec![[0.0; NU]; n],
            y_best: vec![[0.0; NU]; n],
            pr_best: vec![Props::zero(); n],
            fl_best: vec![Flow::default(); n],
            r_best: vec![[0.0; NU]; n],
            q_acc: vec![0.0; nhx],
            ql_acc: vec![0.0; nhx],
            qi_acc: vec![0.0; nihx],
            pass: vec![1.0; nhx],
        }
    }
}

pub struct Dynamic {
    model: DynModel,
    /// unknowns of every volume
    y: Vec<[f64; NU]>,
    /// converged thermodynamic properties carried across steps/substeps as warm-start base state
    cached_props: Vec<Props>,
    /// preallocated Newton, Jacobian, line-search, and accumulator scratch buffers
    scratch: DynScratch,
    /// controller state: opening (fraction of the design area), its integral part, the sensed value
    u: f64,
    u_i: f64,
    sensed: f64,
    h_cur: f64,
    was_running: bool,
    /// the suction pressure came down to the floor of the property table
    pub floored: bool,
    /// total refrigerant charge [kg]
    pub charge: f64,
    /// mass flow of the expansion device [kg/s] and its opening
    pub valve_mdot: f64,
    pub opening: f64,
    /// stepper position of an electronic expansion valve [stroke fraction, continuous]
    eev_pos: f64,
    /// opening command of an external controller (fraction of the design flow area); None: the valve controls itself
    pub ext: Option<f64>,
    /// internal time steps taken
    pub substeps: usize,
    /// When `false`, skips the 9 `f.h_ps(p, s)` compressor p-h curve root-finds on publish.
    record_curves: bool,
    /// Cached `(p_s, h_s, p_dis, eta_is)` for skipping redundant p-h curve root-finds when unchanged.
    last_path_state: Option<[f64; 4]>,
}

/// Banded matrix with room for the fill-in of row pivoting.
struct Band {
    n: usize,
    /// half bandwidth
    kb: usize,
    a: Vec<f64>,
    piv: Vec<usize>,
    /// Elimination multipliers stored in elimination order (`k * kb + (r - k - 1)`) so forward
    /// substitution replays partial pivoting identically without swapping `L` entries out of band.
    l_mults: Vec<f64>,
}

impl Band {
    fn new(n: usize, kb: usize) -> Band {
        Band { n, kb, a: vec![0.0; n * (3 * kb + 1)], piv: vec![0; n], l_mults: vec![0.0; n * kb] }
    }

    #[inline]
    fn zero(&mut self) {
        self.a.fill(0.0);
    }

    #[inline]
    fn at(&mut self, i: usize, j: usize) -> &mut f64 {
        let w = 3 * self.kb + 1;
        &mut self.a[i * w + j + self.kb - i]
    }

    #[inline]
    fn get(&self, i: usize, j: usize) -> f64 {
        let w = 3 * self.kb + 1;
        self.a[i * w + j + self.kb - i]
    }

    /// In-place banded LU factorization with partial pivoting; `false` when singular.
    /// Stores row pivot indices in `self.piv` and elimination multipliers in `self.l_mults` so
    /// chord-Newton steps can reuse the factor via [`Band::solve_factored`].
    fn factor(&mut self) -> bool {
        let (n, kb) = (self.n, self.kb);
        for k in 0..n {
            let last_row = (k + kb).min(n - 1);
            let last_col = (k + 2 * kb).min(n - 1);
            let mut piv = k;
            let mut best = self.get(k, k).abs();
            for r in k + 1..=last_row {
                let v = self.get(r, k).abs();
                if v > best {
                    (piv, best) = (r, v);
                }
            }
            if best.is_nan() || best < 1e-300 {
                return false;
            }
            self.piv[k] = piv;
            if piv != k {
                for j in k..=last_col {
                    let (x, y) = (self.get(piv, j), self.get(k, j));
                    *self.at(piv, j) = y;
                    *self.at(k, j) = x;
                }
            }
            let d = self.get(k, k);
            let row_base = k * kb;
            for r in k + 1..=last_row {
                let f = self.get(r, k) / d;
                self.l_mults[row_base + (r - k - 1)] = f;
                if f == 0.0 {
                    continue;
                }
                for j in k..=last_col {
                    let v = self.get(k, j);
                    *self.at(r, j) -= f * v;
                }
            }
        }
        true
    }

    /// Forward/back substitution using the LU factor stored by [`Band::factor`].
    fn solve_factored(&self, b: &mut [f64]) -> bool {
        let (n, kb) = (self.n, self.kb);
        for k in 0..n {
            let piv = self.piv[k];
            if piv != k {
                b.swap(piv, k);
            }
            let bk = b[k];
            let last_row = (k + kb).min(n - 1);
            let row_base = k * kb;
            for r in k + 1..=last_row {
                let f = self.l_mults[row_base + (r - k - 1)];
                if f != 0.0 {
                    b[r] -= f * bk;
                }
            }
        }
        for i in (0..n).rev() {
            let mut s = b[i];
            let end = (i + 2 * kb).min(n - 1);
            for j in (i + 1)..=end {
                s -= self.get(i, j) * b[j];
            }
            let v = s / self.get(i, i);
            if !v.is_finite() {
                return false;
            }
            b[i] = v;
        }
        true
    }
}

fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Signed mass flow through a resistance, Δp = r·ṁ·|ṁ|/ρ, linear for |Δp| well below `lin`.
fn flow_law(dp: f64, rho: f64, r: f64, lin: f64) -> f64 {
    (rho / r).sqrt() * dp / (dp * dp + lin * lin).powf(0.25)
}

/// Bidirectional pressure-driven refrigerant line flow result (isenthalpic throttling / pipe resistance).
///
/// Governing equations:
/// * $\Delta p = p_a - p_b$ [Pa]
/// * Smooth upwind donor weight $w = \text{smoothstep}(\tfrac{1}{2} + \tfrac{1}{2}\Delta p / \Delta p_{\text{lin}})$,
///   giving $\rho_{\text{up}} = \rho_b + w(\rho_a - \rho_b)$ [kg/m³] and
///   $h_{\text{up}} = h_b + w(h_a - h_b)$ [J/kg]
/// * Signed mass flow $\dot{m} = \sqrt{\rho_{\text{up}} / R}\,\Delta p / (\Delta p^2 + \Delta p_{\text{lin}}^2)^{1/4}$ [kg/s],
///   which approaches $\operatorname{sgn}(\Delta p)\sqrt{\rho_{\text{up}}|\Delta p|/R}$ for $|\Delta p| \gg \Delta p_{\text{lin}}$,
///   is $C^1$-smooth through $\Delta p = 0$, and is exactly antisymmetric ($\dot{m} \mapsto -\dot{m}$,
///   donor $a \leftrightarrow b$) under swapping ports `a` and `b`.
#[derive(Clone, Copy, Debug)]
pub struct ReversibleLineFlow {
    /// Signed mass flow rate $\dot{m}$ [kg/s] (positive from port `a` to port `b`).
    pub mdot: f64,
    /// Upwind transported specific enthalpy $h_{\text{up}}$ [J/kg] (isenthalpic: $h_{\text{from}} = h_{\text{to}} = h_{\text{up}}$).
    pub h_upwind: f64,
    /// Upwind donor density $\rho_{\text{up}}$ [kg/m³].
    pub rho_upwind: f64,
}

/// Evaluates a reversible pressure-driven refrigerant line element between ports `a` and `b`
/// with resistance $R$ [m⁻⁴] ($\Delta p = R\,\dot{m}|\dot{m}|/\rho_{\text{up}}$) and linear-transition
/// pressure scale `lin` [Pa].
pub fn reversible_line_flow(
    pa: f64,
    pb: f64,
    rho_a: f64,
    h_a: f64,
    rho_b: f64,
    h_b: f64,
    r: f64,
    lin: f64,
) -> ReversibleLineFlow {
    let dp = pa - pb;
    let lin = lin.max(1e-6);
    let r = r.max(1e-30);
    let w = smoothstep(0.5 + 0.5 * dp / lin);
    let rho_upwind = (rho_b + w * (rho_a - rho_b)).max(1e-9);
    let h_upwind = h_b + w * (h_a - h_b);
    let mdot = flow_law(dp, rho_upwind, r, lin);
    ReversibleLineFlow { mdot, h_upwind, rho_upwind }
}

/// Superheat of a state (negative inside the dome: enthalpy deficit over 2 kJ/(kg·K)).
fn superheat(f: &Fluid, p: f64, h: f64) -> f64 {
    let sat = f.sat(p);
    if h >= sat.hv { f.state(p, h).t - sat.t } else { (h - sat.hv) / 2000.0 }
}

/// Mass and internal energy per volume of a heat exchanger cell: two-phase states with the void
/// fraction of the charge density.
fn stored_slip(f: &Fluid, st: &State) -> (f64, f64) {
    if !st.two_phase() {
        return (st.rho(), st.rho() * st.h - st.p);
    }
    let sat = f.sat(st.p);
    let (rl, rv) = (1.0 / sat.vl, 1.0 / sat.vv);
    // the void fraction of `Fluid::rho_charge`, written to reach 0 and 1 exactly at the saturation lines
    let alpha = st.x / (st.x + (1.0 - st.x) * (rv / rl).powf(2.0 / 3.0));
    (alpha * rv + (1.0 - alpha) * rl, alpha * rv * sat.hv + (1.0 - alpha) * rl * sat.hl - st.p)
}

/// Uniform state at temperature `t0` that holds the charge `m` (the loop at rest) in the volumes of
/// the heat exchangers (`v_hx`, two-phase storage with slip) and of the others (`v_other`).
fn rest_state(f: &Fluid, t0: f64, m: f64, v_hx: f64, v_other: f64) -> (f64, f64) {
    let mass = |p: f64, h: f64| {
        let st = f.state(p, h);
        v_hx * stored_slip(f, &st).0 + v_other * st.rho()
    };
    let vol = (v_hx + v_other).max(1e-12);
    if t0 < f.tc - 0.5 {
        let p = f.psat(t0);
        let sat = f.sat(p);
        if m >= vol / sat.vv {
            if f.glide {
                // blend: the two-phase temperature at rest lies between the bubble and dew points of the
                // pressure, so the pressure lies between the dew and bubble pressures of t0; it is the one
                // where the enthalpy that holds the charge has the temperature t0
                let pb = f.psat_bubble(t0).max(p);
                let hm = |p: f64| {
                    let s = f.sat(p);
                    if m >= vol / s.vl {
                        return s.hl;
                    }
                    root(&|h: f64| m - mass(p, h), s.hl, s.hv, 1e-3).clamp(s.hl, s.hv)
                };
                let lp = root(&|lp: f64| f.state(lp.exp(), hm(lp.exp())).t - t0, p.ln(), pb.ln(), 1e-9);
                let pr = lp.exp().clamp(p, pb);
                return (pr, hm(pr));
            }
            if m >= vol / sat.vl {
                return (p, sat.hl);
            }
            let h = root(&|h: f64| m - mass(p, h), sat.hl, sat.hv, 1e-3);
            return (p, h.clamp(sat.hl, sat.hv));
        }
    }
    // single phase: the pressure that gives the density at t0
    let hi = if t0 < f.tc - 0.5 { f.psat(t0) * 0.9999 } else { f.p_max * 0.98 };
    let lp = root(&|lp: f64| mass(lp.exp(), f.h_pt(lp.exp(), t0)) - m, (f.p_min * 1.05).ln(), hi.ln(), 1e-9);
    let p = lp.exp().clamp(f.p_min * 1.05, hi);
    (p, f.h_pt(p, t0))
}

impl Dynamic {
    /// Builds the volumes and links of a loop whose steady design cycle has just been solved (`lp`
    /// holds its states) and sets the initial state. `elems` are aligned with `lp.seq`.
    pub fn new(lp: &Loop, elems: &[ElemSpec], spec: DynSpec) -> Result<Dynamic, String> {
        let f: Arc<Fluid> = lp.fluid.clone();
        let mdot_ref = lp.comp.mdot.max(1e-6);
        let (pl, ph) = (lp.p_low, lp.p_high);
        let mut nodes: Vec<Node> = vec![];
        let mut init: Vec<(f64, f64)> = vec![];
        let mut valve_link = None;
        let mut z_valve = 0.0;
        let mut p = ph;
        // enthalpy along the design cycle
        let mut h = lp.comp.dis.map(|s| s.h).unwrap_or_else(|| f.sat(ph).hv);
        let mut mass = 0.0;
        let mut hx_mass = 0.0;
        let mut has_receiver = false;
        for (e, s) in lp.seq.iter().zip(elems) {
            // rated resistance of an element split over its `n` volumes
            let resist = |n: usize, rho_design: f64| -> f64 {
                let m = if s.dp_mdot > 0.0 { s.dp_mdot } else { mdot_ref };
                let rho = if s.dp_rho > 0.0 { s.dp_rho } else { rho_design };
                s.dp.max(50.0) * rho.max(1e-3) / (m * m) / n as f64
            };
            let lin = |n: usize| (0.1 * s.dp.max(50.0) / n as f64).max(DP_LIN);
            match *e {
                Elem::Hx(i) => {
                    let hx = &lp.hxs[i];
                    let n = hx.nseg;
                    if hx.vol <= 0.0 {
                        return Err(format!("{}: the dynamic model needs an internal volume above zero", hx.comp));
                    }
                    let states: Vec<(f64, f64)> =
                        (0..n).map(|k| (p, hx.path.get(k + 1).map(|x| x.1).unwrap_or(h))).collect();
                    // harmonic mean: the drop of the design cycle equals the rated drop
                    let inv = states.iter().map(|(p, h)| f.state(*p, *h).v).sum::<f64>() / n as f64;
                    let r = resist(n, 1.0 / inv.max(1e-9));
                    for (k, st) in states.iter().enumerate() {
                        nodes.push(Node {
                            kind: Kind::Hx(i, k),
                            vol: hx.vol / n as f64,
                            cw: s.cw / n as f64,
                            r,
                            lin: lin(n),
                            pair: None,
                            z: s.z,
                        });
                        init.push(*st);
                    }
                    hx_mass += hx.mass;
                    h = hx.h_out;
                }
                Elem::Valve => {
                    if nodes.is_empty() {
                        return Err(format!(
                            "{}: the dynamic model needs a volume (condenser, receiver, …) between the compressor and the valve",
                            lp.valve.comp
                        ));
                    }
                    valve_link = Some(nodes.len() - 1);
                    z_valve = s.z;
                    p = pl;
                }
                Elem::Receiver(k) => {
                    has_receiver = true;
                    let sat = f.sat(p);
                    let (rl, rv) = (1.0 / sat.vl, 1.0 / sat.vv);
                    let m = s.vol * (s.fill * rl + (1.0 - s.fill) * rv);
                    // mixture enthalpy at the design liquid fraction
                    let x = (1.0 - s.fill) * rv * s.vol / m.max(1e-12);
                    nodes.push(Node {
                        kind: Kind::Receiver(k),
                        vol: s.vol,
                        cw: s.cw,
                        r: resist(1, rl),
                        lin: lin(1),
                        pair: None,
                        z: s.z,
                    });
                    init.push((p, sat.hl + x * (sat.hv - sat.hl)));
                    mass += m;
                    h = sat.hl;
                }
                Elem::Accum(k) => {
                    let sat = f.sat(p);
                    nodes.push(Node {
                        kind: Kind::Accum(k),
                        vol: s.vol,
                        cw: s.cw,
                        r: resist(1, 1.0 / sat.vv),
                        lin: lin(1),
                        pair: None,
                        z: s.z,
                    });
                    init.push((p, sat.hv));
                    mass += s.vol / sat.vv;
                    h = sat.hv;
                }
                Elem::IhxHot(k) | Elem::IhxCold(k) => {
                    let hot = matches!(e, Elem::IhxHot(_));
                    let dh = lp.ihx[k].q / mdot_ref * if hot { -1.0 } else { 1.0 };
                    let r = resist(IHX_CELLS, f.state(p, h + 0.5 * dh).rho());
                    for c in 0..IHX_CELLS {
                        let hc = h + dh * (c + 1) as f64 / IHX_CELLS as f64;
                        let v = s.vol.max(1e-7) / IHX_CELLS as f64;
                        nodes.push(Node {
                            kind: if hot { Kind::IhxHot(k, c) } else { Kind::IhxCold(k, c) },
                            vol: v,
                            cw: s.cw / IHX_CELLS as f64,
                            r,
                            lin: lin(IHX_CELLS),
                            pair: None,
                            z: s.z,
                        });
                        init.push((p, hc));
                        mass += v * f.state(p, hc).rho();
                    }
                    h += dh;
                }
            }
        }
        let valve_link = valve_link.ok_or("the loop has no expansion valve")?;
        if valve_link + 1 >= nodes.len() {
            return Err(format!(
                "{}: the dynamic model needs a volume (evaporator, …) between the valve and the compressor",
                lp.valve.comp
            ));
        }
        // counter-flow pairs of the internal heat exchangers, and their conductances from the design cycle
        for i in 0..nodes.len() {
            if let Kind::IhxHot(k, c) = nodes[i].kind {
                let j = nodes
                    .iter()
                    .position(|n| n.kind == Kind::IhxCold(k, IHX_CELLS - 1 - c))
                    .ok_or("internal heat exchanger without a cold side")?;
                nodes[i].pair = Some(j);
                nodes[j].pair = Some(i);
            }
        }
        let ihx_g = lp
            .ihx
            .iter()
            .map(|ix| {
                let t = |p: f64, h: f64| f.state(p, h).t;
                let (th, tc) = (t(ix.hot_in.0, ix.hot_in.1), t(ix.cold_in.0, ix.cold_in.1));
                let a = th - t(ix.cold_in.0, ix.cold_in.1 + ix.q / mdot_ref);
                let b = t(ix.hot_in.0, ix.hot_in.1 - ix.q / mdot_ref) - tc;
                let lmtd = if a > 0.1 && b > 0.1 {
                    if (a - b).abs() < 1e-3 { a } else { (a - b) / (a / b).ln() }
                } else {
                    0.0
                };
                if lmtd > 0.1 && ix.q > 0.0 {
                    ix.q / lmtd
                } else {
                    // design cycle without a usable temperature difference: ε of a balanced exchanger
                    let e = ix.eps.min(0.95);
                    e / (1.0 - e) * mdot_ref * 1000.0
                }
            })
            .collect();
        // refrigerant charge: the heat exchanger charge of the compressor, or that of the design cycle
        let charge = match lp.closure {
            super::cycle::HiClosure::Charge(m) if !has_receiver => m + mass,
            _ => hx_mass + mass,
        };
        let area_ref = match lp.valve.mode {
            VMode::Orifice(a) => a,
            _ => lp.valve.cda,
        };
        if area_ref <= 0.0 || !area_ref.is_finite() {
            return Err(format!(
                "{}: no flow area (check C_d·A, or that the design cycle has a pressure difference)",
                lp.valve.comp
            ));
        }
        if !spec.start_running {
            let v_hx: f64 = nodes.iter().filter(|n| matches!(n.kind, Kind::Hx(..))).map(|n| n.vol).sum();
            let v_other = nodes.iter().map(|n| n.vol).sum::<f64>() - v_hx;
            let t0 = lp.hxs.iter().map(|h| h.t_sec).sum::<f64>() / lp.hxs.len().max(1) as f64;
            let s = rest_state(&f, t0, charge, v_hx, v_other);
            init.iter_mut().for_each(|x| *x = s);
        }
        let y: Vec<[f64; 3]> = init
            .iter()
            .zip(&nodes)
            .map(|((p, h), n)| {
                let ts = match n.kind {
                    Kind::Hx(i, _) => lp.hxs[i].t_sec,
                    _ => 0.0,
                };
                [p.ln(), h / HS, ts / TS]
            })
            .collect();
        let sensed = match lp.valve.mode {
            VMode::Txv(sh) => sh,
            _ => 0.0,
        };
        let u = if spec.start_running { 1.0 } else { 0.0 };
        let eev_pos = match (&lp.valve.eev, spec.start_running) {
            (Some(ev), true) => ev.position_for(area_ref).ok_or_else(|| {
                format!(
                    "{}: the design cycle needs C_d·A = {:.3} mm², more than the valve passes fully open ({:.3} mm²)",
                    lp.valve.comp,
                    area_ref * 1e6,
                    ev.cda_max * 1e6
                )
            })?,
            _ => 0.0,
        };
        let scratch = DynScratch::new(&nodes, lp.hxs.len(), lp.ihx.len());
        let model = DynModel { spec, nodes, valve_link, z_valve, ihx_g, mdot_ref, area_ref };
        let cached_props: Vec<Props> = (0..model.nodes.len()).map(|i| model.props(lp, i, &y[i])).collect();
        let charge_init: f64 = cached_props.iter().map(|p| p.m).sum();
        let mut d = Dynamic {
            model,
            y,
            cached_props,
            scratch,
            u,
            u_i: 1.0,
            sensed,
            h_cur: spec.h_max,
            was_running: spec.start_running,
            floored: false,
            charge: charge_init,
            valve_mdot: 0.0,
            opening: u,
            eev_pos,
            ext: None,
            substeps: 0,
            record_curves: true,
            last_path_state: None,
        };
        if lp.valve.eev.is_some() {
            d.opening = d.eev_pos;
        }
        Ok(d)
    }

    /// Number of control volumes.
    /// Enables or disables computing the 9-point isentropic compressor p–h curve on publish.
    pub fn set_record_curves(&mut self, on: bool) {
        self.record_curves = on;
    }

    pub fn volumes(&self) -> usize {
        self.model.nodes.len()
    }

    /// Flow area of the expansion device at the current opening [m²].
    fn area(&self, lp: &Loop) -> f64 {
        match lp.valve.mode {
            VMode::Orifice(a) => a,
            _ => (self.model.area_ref * self.u).max(self.model.spec.bleed),
        }
    }

    /// Refreshes only the secondary heat-exchange terms `(q, k, ql)` of `cached_props` when
    /// external boundary inputs (`t_sec`, `fan_now`, `ua`, `moist`) may have changed, reusing the
    /// converged thermodynamic `State`, mass, and internal energy from the prior step.
    fn refresh_hx_heat(&mut self, lp: &Loop) {
        for (i, n) in self.model.nodes.iter().enumerate() {
            if let Kind::Hx(j, _) = n.kind {
                let hx = &lp.hxs[j];
                let p = &mut self.cached_props[i];
                let (q, k, ql) = hx_heat(hx, &p.st, p.ts);
                p.q = q;
                p.k = k;
                p.ql = ql;
            }
        }
    }

    /// One backward Euler step of length `h` from the current state: updates `self.y` and
    /// `self.cached_props` on convergence and returns the Newton iteration count, or `None` when
    /// it does not converge (leaving `self.y` and `self.cached_props` unchanged).
    fn newton(&mut self, lp: &Loop, inp: &Inputs, h: f64) -> Option<usize> {
        let model = &self.model;
        let sc = &mut self.scratch;
        let n = model.nodes.len();
        let f = &lp.fluid;

        // Reuse converged thermodynamic properties from the end of the prior step/substep for
        // both `old` and the initial evaluation at `y == self.y` (zero initial EOS lookups!).
        sc.old.copy_from_slice(&self.cached_props);
        sc.y.copy_from_slice(&self.y);
        sc.pr.copy_from_slice(&sc.old);
        for i in 0..n {
            sc.fl[i] = model.link(lp, i, &sc.pr, inp);
        }
        let mut nr = 0.0_f64;
        for i in 0..n {
            let ri = model.residual(lp, i, &sc.pr, &sc.fl, &sc.old, h);
            sc.r[i] = ri;
            for v in ri {
                nr = if v.is_finite() { nr.max(v.abs()) } else { f64::INFINITY };
            }
        }

        // position of a volume in the matrix: both ends of the ring alternately
        let pos = |i: usize| if i <= (n - 1) / 2 { 2 * i } else { 2 * (n - 1 - i) + 1 };
        let merit = |r: &[[f64; NU]]| r.iter().flatten().map(|v| v * v).sum::<f64>();

        let mut has_jac = false;
        let mut prev_nr = f64::INFINITY;
        let mut jac_reuse = 0usize;

        for it in 0..18 {
            if nr < 1e-7 {
                std::mem::swap(&mut self.y, &mut sc.y);
                std::mem::swap(&mut self.cached_props, &mut sc.pr);
                return Some(it);
            }
            // Chord-Newton: reuse the factored banded Jacobian when residual dropped >= 4x.
            let reuse_jac = has_jac && jac_reuse < 4 && nr <= 0.25 * prev_nr;
            if reuse_jac {
                jac_reuse += 1;
            } else {
                jac_reuse = 0;
                sc.jac.zero();
                for j in 0..n {
                    let (jm, jp) = ((j + n - 1) % n, (j + 1) % n);
                    let mut rows = [0usize; 4];
                    let mut n_rows = 0usize;
                    for cand in [jm, j, jp].into_iter().chain(model.nodes[j].pair) {
                        if !rows[..n_rows].contains(&cand) {
                            rows[n_rows] = cand;
                            n_rows += 1;
                        }
                    }
                    for c in 0..NU {
                        // the perturbation in pressure stays far below the pressure differences of the links
                        let d = FD[c];
                        let mut yj = sc.y[j];
                        yj[c] += d;
                        let (keep, km, kj) = (sc.pr[j], sc.fl[jm], sc.fl[j]);
                        sc.pr[j] = model.props(lp, j, &yj);
                        sc.fl[jm] = model.link(lp, jm, &sc.pr, inp);
                        sc.fl[j] = model.link(lp, j, &sc.pr, inp);
                        for &i in &rows[..n_rows] {
                            let rn = model.residual(lp, i, &sc.pr, &sc.fl, &sc.old, h);
                            for q in 0..NU {
                                *sc.jac.at(NU * pos(i) + q, NU * pos(j) + c) = (rn[q] - sc.r[i][q]) / d;
                            }
                        }
                        (sc.pr[j], sc.fl[jm], sc.fl[j]) = (keep, km, kj);
                    }
                }
                if !sc.jac.factor() {
                    return None;
                }
                has_jac = true;
            }
            for i in 0..n {
                for q in 0..NU {
                    sc.rhs[NU * pos(i) + q] = -sc.r[i][q];
                }
            }
            if !sc.jac.solve_factored(&mut sc.rhs) || sc.rhs.iter().any(|v| !v.is_finite()) {
                return None;
            }
            prev_nr = nr;
            // step limits per unknown: 15 % in pressure, 40 kJ/kg in enthalpy, 20 K
            for i in 0..n {
                let k = NU * pos(i);
                sc.step[i] = [
                    sc.rhs[k].clamp(-0.15, 0.15),
                    sc.rhs[k + 1].clamp(-0.4, 0.4),
                    sc.rhs[k + 2].clamp(-0.2, 0.2),
                ];
            }
            // backtracking on the sum of squared residuals; the best trial when none decreases it
            let cur_merit = merit(&sc.r);
            let mut lam = 1.0;
            let mut have_best = false;
            let mut best_merit = f64::INFINITY;
            let mut best_nr = f64::INFINITY;
            for _ in 0..5 {
                for i in 0..n {
                    let mut v = [0.0; NU];
                    for q in 0..NU {
                        v[q] = sc.y[i][q] + lam * sc.step[i][q];
                    }
                    DynModel::clamp(f, &mut v);
                    DynModel::stop_at_saturation(f, &sc.y[i], &mut v);
                    sc.y_try[i] = v;
                }
                let try_nr = model.eval_into(
                    lp,
                    &sc.y_try,
                    &sc.old,
                    inp,
                    h,
                    &mut sc.pr_try,
                    &mut sc.fl_try,
                    &mut sc.r_try,
                );
                let m = if try_nr.is_finite() { merit(&sc.r_try) } else { f64::INFINITY };
                let enough = m < cur_merit;
                if enough || !have_best || m < best_merit {
                    std::mem::swap(&mut sc.y_best, &mut sc.y_try);
                    std::mem::swap(&mut sc.pr_best, &mut sc.pr_try);
                    std::mem::swap(&mut sc.fl_best, &mut sc.fl_try);
                    std::mem::swap(&mut sc.r_best, &mut sc.r_try);
                    best_merit = m;
                    best_nr = try_nr;
                    have_best = true;
                }
                if enough {
                    break;
                }
                lam *= 0.5;
            }
            if !have_best {
                return None;
            }
            let moved = sc
                .y_best
                .iter()
                .zip(&sc.y)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).abs()))
                .fold(0.0, f64::max);
            std::mem::swap(&mut sc.y, &mut sc.y_best);
            std::mem::swap(&mut sc.pr, &mut sc.pr_best);
            std::mem::swap(&mut sc.fl, &mut sc.fl_best);
            std::mem::swap(&mut sc.r, &mut sc.r_best);
            nr = best_nr;
            if moved < 1e-9 && nr < 1e-4 {
                std::mem::swap(&mut self.y, &mut sc.y);
                std::mem::swap(&mut self.cached_props, &mut sc.pr);
                return Some(it + 1);
            }
        }
        if nr < 1e-5 {
            std::mem::swap(&mut self.y, &mut sc.y);
            std::mem::swap(&mut self.cached_props, &mut sc.pr);
            Some(18)
        } else {
            None
        }
    }

    /// Valve controller over a step of length `h`. An electronic expansion valve follows the commanded
    /// flow area (controller output, or the stroke fraction of an external command) with its stepper:
    /// limited speed and whole steps.
    fn control(&mut self, lp: &Loop, h: f64) {
        let Some(ev) = lp.valve.eev.as_ref() else {
            return self.control_law(lp, h);
        };
        let running = lp.comp.n > 1.0;
        let target = if let Some(cmd) = self.ext {
            cmd.clamp(0.0, 1.0)
        } else {
            self.control_law(lp, h);
            if running { ev.stroke(self.u * self.model.area_ref / ev.cda_max).clamp(ev.pos_min, 1.0) } else { 0.0 }
        };
        self.eev_pos = ev.advance(self.eev_pos, target, h);
        let x = ev.quantize(self.eev_pos);
        self.u = ev.area(x) / self.model.area_ref;
        self.opening = x;
    }

    /// Control law of the controlled valves over a step of length `h` (sets the opening `u`).
    fn control_law(&mut self, lp: &Loop, h: f64) {
        let running = lp.comp.n > 1.0;
        let starting = running && !self.was_running;
        self.was_running = running;
        let lag = |tau: f64| if tau > 0.0 { (-h / tau).exp() } else { 0.0 };
        // opening commanded from outside: the valve actuator follows it
        if let Some(cmd) = self.ext {
            self.u = cmd + (self.u - cmd) * lag(2.0);
            self.opening = self.u;
            return;
        }
        // error that opens the valve when positive
        let err = match lp.valve.mode {
            VMode::Orifice(_) => {
                self.opening = 1.0;
                return;
            }
            VMode::Txv(set) => {
                let Some(bulb) = lp.bulb else { return };
                let Some(i) = self.model.nodes.iter().position(|n| n.kind == Kind::Hx(bulb, lp.hxs[bulb].nseg - 1))
                else {
                    return;
                };
                let sh = superheat(&lp.fluid, self.y[i][0].exp(), self.y[i][1] * HS);
                self.sensed = sh + (self.sensed - sh) * lag(self.model.spec.tau);
                self.sensed - set
            }
            VMode::HighP(_) => (self.y[0][0].exp() - lp.valve.p_set) / lp.valve.p_set,
        };
        if running {
            let (lo, hi) = (0.1, 5.0);
            if starting {
                // a restart begins near the design opening, whatever the controller did before the stop
                self.u_i = self.u_i.clamp(0.7, 1.5);
                self.u = self.u_i;
            }
            let free = self.u_i + self.model.spec.kp * err;
            // anti-windup: no integration further into a saturated opening
            if !(free <= lo && err < 0.0 || free >= hi && err > 0.0) {
                self.u_i =
                    (self.u_i + self.model.spec.kp * err * h / self.model.spec.ti.max(1e-3)).clamp(0.2, hi);
            }
            let target = (self.u_i + self.model.spec.kp * err).clamp(lo, hi);
            // the valve moves with the time constant of its actuator
            self.u = target + (self.u - target) * lag(2.0);
        } else {
            self.u *= lag(5.0);
            if self.u < 1e-3 {
                self.u = 0.0;
            }
        }
        self.opening = self.u;
    }

    /// Advances the loop by `dt` at the inputs held in `lp` and writes the results into it: states at
    /// the end of the step, heat flows, power and torque averaged over it.
    pub fn advance(&mut self, lp: &mut Loop, dt: f64) -> Result<(), String> {
        self.refresh_hx_heat(lp);
        self.scratch.q_acc.fill(0.0);
        self.scratch.ql_acc.fill(0.0);
        self.scratch.qi_acc.fill(0.0);
        let (mut power, mut done) = (0.0, 0.0);
        while done < dt * (1.0 - 1e-9) {
            let h = self.h_cur.min(self.model.spec.h_max).min(dt - done);
            let inp = Inputs { area: self.area(lp) };
            let Some(it) = self.newton(lp, &inp, h) else {
                self.h_cur = 0.5 * h;
                if self.h_cur < 1e-7 {
                    return Err(format!(
                        "{}: the dynamic refrigerant loop did not converge (time step below 1e-7 s); check the volumes, pressure drops and flow areas",
                        lp.comp.comp
                    ));
                }
                continue;
            };
            let pr = &self.cached_props;
            for (i, n) in self.model.nodes.iter().enumerate() {
                match n.kind {
                    Kind::Hx(j, _) => {
                        self.scratch.q_acc[j] += pr[i].q * h;
                        self.scratch.ql_acc[j] += pr[i].ql * h;
                    }
                    Kind::IhxCold(k, _) => self.scratch.qi_acc[k] += self.model.heat(i, pr) * h,
                    _ => {}
                }
            }
            power += self.model.compressor(lp, pr).1.power * h;
            let suction = pr[pr.len() - 1].st.p;
            self.floored |= lp.comp.n > 1.0 && suction < 1.15 * lp.fluid.p_min;
            done += h;
            self.substeps += 1;
            if it <= 4 {
                self.h_cur = (self.h_cur.max(h) * 1.6).min(self.model.spec.h_max);
            } else if it <= 8 {
                self.h_cur = (self.h_cur.max(h) * 1.15).min(self.model.spec.h_max);
            }
            self.control(lp, h);
        }
        let dt = dt.max(1e-300);
        self.publish_cached(lp);
        for ((hx, &q), &ql) in lp.hxs.iter_mut().zip(&self.scratch.q_acc).zip(&self.scratch.ql_acc) {
            hx.q = q / dt;
            hx.q_lat = ql / dt;
        }
        for (ix, &q) in lp.ihx.iter_mut().zip(&self.scratch.qi_acc) {
            ix.q = q / dt;
        }
        lp.comp.p_shaft = power / dt;
        let w = lp.comp.n * std::f64::consts::TAU / 60.0;
        lp.comp.torque = if lp.comp.n > 1.0 { lp.comp.p_shaft / w } else { 0.0 };
        Ok(())
    }

    /// Writes the current state into the loop (states, flows and heat flows of this instant).
    pub fn publish(&mut self, lp: &mut Loop) {
        self.refresh_hx_heat(lp);
        self.publish_cached(lp);
    }

    fn publish_cached(&mut self, lp: &mut Loop) {
        let f = lp.fluid.clone();
        let n = self.model.nodes.len();
        let inp = Inputs { area: self.area(lp) };
        let pr = &self.cached_props;
        for i in 0..n {
            self.scratch.fl[i] = self.model.link(lp, i, pr, &inp);
        }
        let fl = &self.scratch.fl;
        let now = self.model.compressor(lp, pr).1;
        let running = lp.comp.n > 1.0;
        // discharge pressure at the elevation of the compressor
        let p_dis = pr[0].st.p + self.model.heads(n - 1, pr).1;
        lp.p_high = pr[0].st.p;
        lp.p_low = now.p_s;
        lp.comp.mdot = now.mdot;
        lp.comp.eta_v_now = now.eta_v;
        lp.comp.eta_is_now = now.eta_is;
        lp.comp.p_shaft = now.power;
        lp.comp.torque = if running { now.power / (lp.comp.n * std::f64::consts::TAU / 60.0) } else { 0.0 };
        lp.comp.suc = running.then(|| f.state(now.p_s, now.h_s));
        lp.comp.dis = running.then(|| f.state(p_dis, now.h_d));
        if !running {
            lp.comp_path.clear();
            self.last_path_state = None;
        } else if self.record_curves {
            let key = [now.p_s, now.h_s, p_dis, now.eta_is];
            let unchanged = self.last_path_state.is_some_and(|prev| {
                !lp.comp_path.is_empty()
                    && (0..4).all(|k| (key[k] - prev[k]).abs() <= 1e-4 * prev[k].abs().max(1.0))
            });
            if !unchanged {
                let s = f.state(now.p_s, now.h_s).s;
                lp.comp_path = (0..=8)
                    .map(|i| {
                        let p = (now.p_s.ln() + (p_dis.ln() - now.p_s.ln()) * i as f64 / 8.0).exp();
                        (
                            p,
                            now.h_s
                                + (1.0 - lp.comp.f_loss) * (f.h_ps(p, s) - now.h_s).max(0.0) / now.eta_is.max(0.05),
                        )
                    })
                    .collect();
                self.last_path_state = Some(key);
            }
        } else {
            lp.comp_path.clear();
            self.last_path_state = None;
        }
        let mut hx_total = 0.0;
        for hx in lp.hxs.iter_mut() {
            hx.mass = 0.0;
            hx.q = 0.0;
            hx.q_lat = 0.0;
            hx.g = 0.0;
            hx.path.clear();
        }
        for ix in lp.ihx.iter_mut() {
            ix.q = 0.0;
        }
        // fraction of a temperature change of the secondary at the inlet that reaches its outlet (stream
        // through the cells in series: each cell passes 1 − k/C of it)
        self.scratch.pass.fill(1.0);
        for (i, node) in self.model.nodes.iter().enumerate() {
            let p = &pr[i];
            match node.kind {
                Kind::Hx(j, k) => {
                    let hx = &mut lp.hxs[j];
                    if let Sec::Stream { c, .. } = hx.sec
                        && c * hx.fan_now > 1e-9
                    {
                        self.scratch.pass[j] *= (1.0 - p.k / (c * hx.fan_now)).clamp(0.0, 1.0);
                    }
                    if k == 0 {
                        let up = fl[(i + n - 1) % n];
                        hx.h_in = up.h_to;
                        hx.path.push((p.st.p, up.h_to));
                    }
                    hx.path.push((p.st.p, p.st.h));
                    hx.mass += p.m;
                    hx.q += p.q;
                    hx.q_lat += p.ql;
                    hx.g += p.k;
                    hx_total += p.m;
                    if k + 1 == hx.nseg {
                        hx.h_out = p.st.h;
                        hx.out = Some(p.st);
                    }
                }
                Kind::Receiver(k) => lp.receivers[k].1 = Some(p.st),
                Kind::Accum(k) => lp.accums[k].1 = Some(p.st),
                Kind::IhxCold(k, _) => lp.ihx[k].q += self.model.heat(i, pr),
                Kind::IhxHot(..) => {}
            }
        }
        for (hx, &pass) in lp.hxs.iter_mut().zip(&self.scratch.pass) {
            match hx.sec {
                Sec::Stream { c, arr } => {
                    let c = c * hx.fan_now;
                    hx.g = if c <= 1e-9 {
                        0.0
                    } else if arr == Arr::Cross {
                        hx.g
                    } else {
                        c * (1.0 - pass)
                    };
                    hx.t_sec_out = if c > 1e-9 { hx.t_sec - (hx.q - hx.q_lat) / c } else { hx.t_sec };
                }
                Sec::Wall => hx.t_sec_out = hx.t_sec,
            }
        }
        lp.charge = hx_total;
        self.charge = pr.iter().map(|p| p.m).sum();
        let v = self.model.valve_link;
        self.valve_mdot = fl[v].mdot;
        lp.valve.inlet = Some(f.state(pr[v].st.p, pr[v].h_out));
        lp.valve.outlet = Some(f.state(pr[v + 1].st.p, fl[v].h_to));
        lp.valve.cda = inp.area;
    }

    /// Inlet and outlet pressure of heat exchanger `j` [Pa] (the inlet is that of its first cell).
    pub fn hx_pressures(&self, _lp: &Loop, j: usize) -> (f64, f64) {
        let n = self.model.nodes.len();
        let first = self.model.nodes.iter().position(|x| matches!(x.kind, Kind::Hx(i, 0) if i == j));
        let Some(a) = first else { return (0.0, 0.0) };
        let cells = self.model.nodes.iter().filter(|x| matches!(x.kind, Kind::Hx(i, _) if i == j)).count();
        let b = a + cells - 1;
        // the outlet is behind the resistance of the last cell: the pressure of the next volume
        // (before the valve or the compressor: that of the last cell)
        let out = if b == self.model.valve_link || b + 1 >= n { b } else { b + 1 };
        // without the static head of the pipe to the next volume
        let head = if out != b { self.model.heads(b, &self.cached_props).0 } else { 0.0 };
        (self.y[a][0].exp(), self.y[out][0].exp() - head)
    }

    /// Pressure difference across the expansion device [Pa].
    pub fn valve_dp(&self, _lp: &Loop) -> f64 {
        let v = self.model.valve_link;
        let (ha, hb) = self.model.heads(v, &self.cached_props);
        (self.y[v][0].exp() + ha) - (self.y[v + 1][0].exp() + hb)
    }

    /// Liquid volume fraction and refrigerant mass of a receiver (`accum` false) or accumulator.
    pub fn vessel(&self, lp: &Loop, accum: bool, k: usize) -> (f64, f64) {
        let want = if accum { Kind::Accum(k) } else { Kind::Receiver(k) };
        let Some(i) = self.model.nodes.iter().position(|x| x.kind == want) else { return (0.0, 0.0) };
        let p = &self.cached_props[i];
        let level = if p.st.two_phase() {
            let sat = lp.fluid.sat(p.st.p);
            (1.0 - p.st.x * sat.vv / p.st.v).clamp(0.0, 1.0)
        } else if p.st.x <= 0.0 {
            1.0
        } else {
            0.0
        };
        (level, p.m)
    }

    /// p–h path of the present state in flow order.
    pub fn diagram(&self, lp: &Loop) -> Vec<(f64, f64)> {
        let mut d = lp.comp_path.clone();
        for y in &self.y {
            d.push((y[0].exp(), y[1] * HS));
        }
        if let Some(first) = lp.comp_path.first() {
            d.push(*first);
        }
        d
    }
}

impl DynModel {
    /// Properties, storage and heat of volume `i` at the unknowns `y` (the heat of an internal heat
    /// exchanger cell is added by [`Self::heat`]).
    fn props(&self, lp: &Loop, i: usize, y: &[f64; NU]) -> Props {
        let f = &lp.fluid;
        let n = &self.nodes[i];
        let (p, h) = (y[0].exp(), y[1] * HS);
        let st = f.state(p, h);
        let ts = y[2] * TS;
        let mut h_out = h;
        let (rho, u) = match n.kind {
            Kind::Hx(..) => stored_slip(f, &st),
            _ => (st.rho(), st.rho() * h - p),
        };
        if matches!(n.kind, Kind::Receiver(_) | Kind::Accum(_)) && st.two_phase() {
            let sat = f.sat(p);
            // vapor volume fraction of the separated phases
            let alpha = (st.x * sat.vv / st.v).clamp(0.0, 1.0);
            h_out = match n.kind {
                Kind::Receiver(_) => h + smoothstep((1.0 - alpha) / 0.05) * (sat.hl - h),
                _ => h + smoothstep(alpha / 0.05) * (sat.hv - h),
            };
        }
        let rho_out = if h_out == h { st.rho() } else { f.state(p, h_out).rho() };
        let (mut q, mut k, mut ql) = (0.0, 0.0, 0.0);
        if let Kind::Hx(j, _) = n.kind {
            let hx = &lp.hxs[j];
            (q, k, ql) = hx_heat(hx, &st, ts);
        }
        Props { st, m: n.vol * rho, e: n.vol * u + n.cw * st.t, h_out, rho_out, ts, q, k, ql }
    }

    /// Heat into the refrigerant of volume `i` [W].
    fn heat(&self, i: usize, pr: &[Props]) -> f64 {
        match (self.nodes[i].kind, self.nodes[i].pair) {
            (Kind::IhxHot(k, _), Some(j)) | (Kind::IhxCold(k, _), Some(j)) => {
                self.ihx_g[k] / IHX_CELLS as f64 * (pr[j].st.t - pr[i].st.t)
            }
            _ => pr[i].q,
        }
    }

    /// Static heads of link `i` (from volume i to the next) as pressures to add to those of its
    /// upstream and downstream volume to get the pressures at a common elevation: that of the
    /// compressor or the expansion device on their links, else that of the downstream volume (the
    /// whole head on the upstream side, with the mean density of the two ends).
    fn heads(&self, i: usize, pr: &[Props]) -> (f64, f64) {
        let g = self.spec.g;
        if g == 0.0 {
            return (0.0, 0.0);
        }
        let n = self.nodes.len();
        let j = (i + 1) % n;
        let (za, zb) = (self.nodes[i].z, self.nodes[j].z);
        let (ra, rb) = (pr[i].rho_out, pr[j].st.rho());
        let mid = if i == n - 1 {
            Some(self.spec.z_comp)
        } else if i == self.valve_link {
            Some(self.z_valve)
        } else {
            None
        };
        match mid {
            Some(z) => (ra * g * (za - z), rb * g * (zb - z)),
            None => (0.5 * (ra + rb) * g * (za - zb), 0.0),
        }
    }

    /// Compressor from the last volume (suction) to the first (discharge).
    fn compressor(&self, lp: &Loop, pr: &[Props]) -> (Flow, CompNow) {
        let f = &lp.fluid;
        let c = &lp.comp;
        let last = self.nodes.len() - 1;
        let (a, b) = (&pr[last], &pr[0]);
        // pressures at the elevation of the compressor
        let (ha, hb) = self.heads(last, pr);
        let (pa, pb, h) = ((a.st.p + ha).max(f.p_min * 1.01), (b.st.p + hb).max(f.p_min * 1.01), a.h_out);
        let mut now = CompNow { mdot: 0.0, p_s: pa, h_s: h, h_d: h, eta_v: 0.0, power: 0.0, eta_is: c.eta_is };
        if c.n > 1.0 && c.disp > 0.0 {
            let swept = c.disp * c.n / 60.0;
            // suction pressure after the drop of the last volume
            let m0 = match &c.map {
                Some(_) => c.flow_work(f, &f.state(pa, h), pb).0,
                None => c.eta_v_at(pb / pa) * a.rho_out * swept,
            };
            let p_s = (pa - self.nodes[last].r * m0 * m0 / a.rho_out.max(1e-9)).max(0.5 * pa).max(f.p_min * 1.01);
            let suc = f.state(p_s, h);
            let (mdot_free, w_free, eta_v, eta_is) = c.flow_work(f, &suc, pb);
            // the flow fades out just above the lowest pressure of the property table
            let floor = smoothstep((pa / f.p_min - 1.03) / 0.12);
            let mdot = mdot_free * floor;
            let w = w_free.max(0.0);
            let h_d = h + (1.0 - c.f_loss) * w;
            now = CompNow { mdot, p_s, h_s: h, h_d, eta_v, power: mdot * w, eta_is };
            (Flow { mdot, h_from: h, h_to: h_d }, now)
        } else {
            let fl = if self.spec.leak > 0.0 {
                let r = self.nodes[last].r + 0.5 / (self.spec.leak * self.spec.leak);
                reversible_line_flow(pa, pb, a.rho_out, h, b.st.rho(), b.st.h, r, self.nodes[last].lin)
            } else {
                ReversibleLineFlow { mdot: 0.0, h_upwind: h, rho_upwind: a.rho_out }
            };
            now.mdot = fl.mdot;
            (Flow { mdot: fl.mdot, h_from: fl.h_upwind, h_to: fl.h_upwind }, now)
        }
    }

    /// Flow of link `i` (from volume i to the next).
    fn link(&self, lp: &Loop, i: usize, pr: &[Props], inp: &Inputs) -> Flow {
        let n = self.nodes.len();
        if i == n - 1 {
            return self.compressor(lp, pr).0;
        }
        let (a, b) = (&pr[i], &pr[i + 1]);
        let (ha, hb) = self.heads(i, pr);
        let mut r = self.nodes[i].r;
        if i == self.valve_link {
            r += 0.5 / (inp.area * inp.area).max(1e-30);
        }
        // bidirectional pressure-driven flow with smooth upwind density and enthalpy donor swapping
        let fl = reversible_line_flow(
            a.st.p + ha,
            b.st.p + hb,
            a.rho_out,
            a.h_out,
            b.st.rho(),
            b.st.h,
            r,
            self.nodes[i].lin,
        );
        Flow { mdot: fl.mdot, h_from: fl.h_upwind, h_to: fl.h_upwind }
    }

    /// Scaled residuals of volume `i` over the step `h` from the old states.
    fn residual(&self, lp: &Loop, i: usize, pr: &[Props], fl: &[Flow], old: &[Props], h: f64) -> [f64; NU] {
        let n = self.nodes.len();
        let (inl, out) = (fl[(i + n - 1) % n], fl[i]);
        let (p, o) = (&pr[i], &old[i]);
        let rm = p.m - o.m - h * (inl.mdot - out.mdot);
        let re = p.e - o.e - h * (inl.mdot * inl.h_to - out.mdot * out.h_from + self.heat(i, pr));
        let sm = o.m + h * self.mdot_ref;
        let se = sm * 1e4 + self.nodes[i].cw * 0.1;
        let rt = match self.nodes[i].kind {
            Kind::Hx(j, k) => {
                let hx = &lp.hxs[j];
                match hx.sec {
                    Sec::Stream { c, arr } if arr != Arr::Cross && c * hx.fan_now > 1e-9 => {
                        // the stream enters at the refrigerant inlet (parallel) or outlet (counter)
                        let up = if arr == Arr::Parallel {
                            (k > 0).then(|| i - 1)
                        } else {
                            (k + 1 < hx.nseg).then(|| i + 1)
                        };
                        let ts = up.map(|u| pr[u].ts - pr[u].q / (c * hx.fan_now)).unwrap_or(hx.t_sec);
                        (p.ts - ts) / TS
                    }
                    _ => (p.ts - hx.t_sec) / TS,
                }
            }
            _ => p.ts / TS,
        };
        // the energy residual relative to the old enthalpy (conditioning)
        [rm / sm, (re - o.st.h * rm) / se, rt]
    }

    fn clamp(f: &Fluid, y: &mut [f64; NU]) {
        y[0] = y[0].clamp((f.p_min * 1.02).ln(), (f.p_max * 0.98).ln());
        let (lo, hi) = f.h_range(y[0].exp());
        y[1] = y[1].clamp(lo / HS, hi / HS);
    }

    /// Compressibility changes by orders of magnitude across the saturation lines: a Newton step that
    /// would cross one stops just beyond it, so the next matrix sees the other side.
    fn stop_at_saturation(f: &Fluid, old: &[f64; NU], new: &mut [f64; NU]) {
        let (p0, p1) = (old[0].exp(), new[0].exp());
        if p0 >= NEAR_CRIT * f.pc || p1 >= NEAR_CRIT * f.pc {
            return;
        }
        let (a, b) = (f.sat(p0), f.sat(p1));
        let beyond = 2e-3 * (b.hv - b.hl);
        let (h0, h1) = (old[1] * HS, new[1] * HS);
        for (line0, line1) in [(a.hl, b.hl), (a.hv, b.hv)] {
            let (s0, s1) = (h0 - line0, h1 - line1);
            if s0 * s1 < 0.0 && s1.abs() > beyond && s0.abs() > 1e-6 * (b.hv - b.hl) {
                new[1] = (line1 + beyond * s1.signum()) / HS;
                return;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_into(
        &self,
        lp: &Loop,
        y: &[[f64; NU]],
        old: &[Props],
        inp: &Inputs,
        h: f64,
        pr: &mut [Props],
        fl: &mut [Flow],
        r: &mut [[f64; NU]],
    ) -> f64 {
        let n = self.nodes.len();
        for i in 0..n {
            pr[i] = self.props(lp, i, &y[i]);
        }
        for i in 0..n {
            fl[i] = self.link(lp, i, pr, inp);
        }
        let mut norm = 0.0_f64;
        for i in 0..n {
            let ri = self.residual(lp, i, pr, fl, old, h);
            r[i] = ri;
            for v in ri {
                norm = if v.is_finite() { norm.max(v.abs()) } else { f64::INFINITY };
            }
        }
        norm
    }
}

/// Heat into the refrigerant of one heat exchanger cell and its conductance, with the secondary
/// entering the cell at `ts`.
fn hx_heat(hx: &Hx, st: &State, ts: f64) -> (f64, f64, f64) {
    let n = hx.nseg as f64;
    // share of the two-phase conductance, blended across the saturation lines
    let w = 0.02;
    let two = if st.sub { smoothstep((st.x + w) / (2.0 * w)) * smoothstep((1.0 + w - st.x) / (2.0 * w)) } else { 0.0 };
    let ua = hx.ua / n * (two + (1.0 - two) * hx.ua1);
    let k = match hx.sec {
        Sec::Wall => ua,
        Sec::Stream { c, arr } => {
            let c = c * hx.fan_now / if arr == Arr::Cross { n } else { 1.0 };
            if c > 1e-9 { c * (1.0 - (-ua / c).exp()) } else { 0.0 }
        }
    };
    // moist air: the latent potential adds to the driving temperature difference
    let dlat = match (&hx.moist, hx.sec) {
        (Some(m), Sec::Stream { .. }) => m.wet(ts, st.t, k, n).0,
        _ => 0.0,
    };
    (k * (ts + dlat - st.t), k, k * dlat)
}
