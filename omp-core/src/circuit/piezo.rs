//! Piezoelectric stack actuator (`el_piezo`) as an equivalent circuit of existing circuit elements.
//!
//! Linear constitutive law of a multilayer stack along its axis (IEEE Std 176-1987, lumped over the stack):
//!
//! ```text
//!   F_act = n·V − k·x        (force on the load, stroke x, voltage V)
//!   q     = C₀·V + n·x       (terminal charge)
//! ```
//!
//! with the electromechanical transformer ratio n [N/V] = F_block/V_nom (blocking force at the nominal voltage) and
//! the stack stiffness k [N/m] = F_block/x_free (free stroke x_free at V_nom: x = n·V/k). The capacitance a datasheet
//! gives is the small-signal capacitance of the free stack, C = C₀ + n²/k; the clamped capacitance C₀ follows. With
//! the effective moving mass m (a third of the stack mass plus the end mass) and a damping ratio ζ the stack obeys
//!
//! ```text
//!   m·ẍ + c·ẋ + k·x = n·V − F_load,    c = 2·ζ·√(k·m),    i = C₀·dV/dt + n·ẋ
//! ```
//!
//! (Goldfarb & Celanovic 1997, "Modeling piezoelectric stack actuators for control of micromanipulation", IEEE
//! Control Systems 17(3); the force–voltage analogy of Mason's equivalent circuit). In the circuit this is the
//! capacitor C₀ between `p` and `n` and an ideal transformer (ratio n) into a mechanical loop in which a voltage is
//! a force [N] and a current a velocity [m/s]: an inductor m with the series resistance c, a capacitor 1/k (its
//! charge is the stroke x, its voltage the elastic force k·x), an optional load spring 1/k_load, a source for the
//! external load force F_ext(t) and a source for the force of a coupled injector needle (set by the hydraulics
//! after every step). The transformer is lossless (V·i_n = F·ẋ), so the electrical work of the terminals equals the
//! mechanical work plus the change of the stored energies. Creep of the stack is not modelled.
//!
//! Hysteresis (optional, off by default): the rate-independent Bouc–Wen model of a piezo actuator (Low & Guo 1995,
//! "Modeling of a three-layer piezoelectric bimorph beam with hysteresis", J. Microelectromech. Syst. 4(4),
//! 230–237; Rakotondrabe 2011, "Bouc–Wen modeling and inverse multiplicative structure to compensate hysteresis
//! nonlinearity in piezoelectric actuators", IEEE Trans. Autom. Sci. Eng. 8(2), 428–431) subtracts a hysteretic
//! displacement h [m] from the piezoelectric one,
//!
//! ```text
//!   m·ẍ + c·ẋ + k·x = k·(d·V − h) − F_load,    d = n/k = x_free/V_nom
//!   ḣ = α·d·V̇ − β·|V̇|·h − γ·V̇·|h|
//! ```
//!
//! (α [-], β and γ [1/V]; bounded loops for β > 0 and |γ| ≤ β). In the circuit h enters as a force source k·h in
//! the mechanical loop against the extension. The law is rate independent, so h is integrated over the change of
//! the stack voltage of each study step (exactly, piecewise exponential in V on each branch of the sign of h and
//! of dV) and the force is applied over the next step: a one-step lag, small while the study step resolves the
//! drive. Over one zero-mean drive cycle the loop encloses the hysteresis loss ∮k·h dx ≥ 0. The DC operating point
//! uses the linear law (h starts at 0: a virgin stack at 0 V).

use super::engine::{Elem, Ind, Kind, Node, Src};
use super::waveform::Waveform;
use crate::assemble::P;
use crate::library::{boolean, func, interface, num, Cat, CompDef, Dim, Domain, Side};
use crate::model::FnSpec;

/// Tag of the stack spring capacitor (its charge is the stroke) and of the load spring capacitor.
pub const STACK: &str = "stack";
pub const LOAD: &str = "load";
/// Tag of the force source of a coupled needle (set by the hydraulics) and of the external load.
const NEEDLE: &str = "piezo needle";
const EXT: &str = "piezo external";
/// Tag of the force source k·h of the Bouc–Wen hysteresis.
const HYST: &str = "piezo hysteresis";

/// Library definition.
pub fn def() -> CompDef {
    CompDef {
        kind: "el_piezo",
        name: "Piezo Stack Actuator",
        dim: Dim::D0,
        cat: Cat::Electric,
        also: &[],
        icon: "▥",
        chrono: "Circuit engine: piezoelectric stack as an equivalent circuit (clamped capacitance, ideal transformer into a mass–damper–spring loop of the force–voltage analogy)",
        description: "Multilayer piezo stack actuator with electrical pins p, n. Linear law F = n·V − k·x with n = F_block/V_nom and k = F_block/x_free: at the nominal voltage the free stack extends by x_free and a rigidly clamped stack pushes with F_block. The terminal current is i = C₀·dV/dt + n·ẋ with the clamped capacitance C₀ = C − n²/k (C the datasheet capacitance of the free stack). The stack mass and damping give the mechanical resonance f₀ = √(k/m)/2π: the study step must resolve it (about 1/20 of the period). Load: an optional spring k_load and an external force F_ext(t) against the extension; wire 'act' to the 'act' interface of a hydraulic Injector Nozzle and the stack drives the needle, the needle force loading the stack (one-step exchange). Channels: stack stroke [µm], stack velocity [mm/s], stack elastic force k·x [N], load force [N] (with a load spring), the voltage and current of C₀. Hysteresis (optional, group Hysteresis): Bouc–Wen, F = n·V − k·(x + h) with ḣ = α·d·V̇ − β·|V̇|·h − γ·V̇·|h|, d = x_free/V_nom; the stroke then lags the voltage along a loop (soft PZT: 10–15 % of the stroke wide).",
        interfaces: vec![interface("p", Domain::Electric, false, Side::Left), interface("n", Domain::Electric, false, Side::Right), interface("act", Domain::Signal, false, Side::Top)],
        params: vec![
            num("v_nom", "Nominal voltage", "Main", "V", 160.0).help("Rated operating voltage V_nom [V] at which x_free and F_block are specified; sets the electromechanical transformer ratio n = F_block / V_nom [N/V]."),
            num("x_free", "Free stroke at the nominal voltage", "Main", "µm", 40.0).help("Unloaded (zero-force) axial extension x_free [µm] at V_nom; together with F_block it sets the stack stiffness k = F_block / x_free and coefficient d = x_free / V_nom."),
            num("f_block", "Blocking force at the nominal voltage", "Main", "N", 3000.0).help("Force F_block [N] developed by a rigidly clamped stack (x = 0) at V_nom; sets both n = F_block / V_nom and k = F_block / x_free."),
            num("c", "Capacitance (free stack, small signal)", "Main", "µF", 6.0).help("Datasheet capacitance. The clamped capacitance C₀ = C − n²/k must stay positive (n²/k = F_block·x_free/V_nom²)."),
            num("m_eff", "Effective moving mass", "Dynamics", "g", 5.0).help("A third of the stack mass plus the mass the stack moves."),
            num("zeta", "Damping ratio", "Dynamics", "-", 0.1).help("Dimensionless mechanical damping ratio ζ of the stack mode: c = 2·ζ·√(k·m_eff). Typical multilayer PZT stacks have ζ ≈ 0.02–0.15."),
            num("k_load", "Load spring", "Load", "N/m", 0.0).help("Spring against the extension (0: none). A very stiff spring clamps the stack: its force is the blocking force."),
            func("f_ext", "External force against the extension", "Load", "t [s]", "N", FnSpec::Const { v: 0.0 }).help("Time-varying external load force F_ext(t) [N] opposing stack extension (positive compresses the stack). Added to any load spring and coupled actuator force."),
            boolean("hyst", "Bouc–Wen hysteresis", "Hysteresis", false).help("Rate-independent hysteresis of the stroke against the voltage: m·ẍ + c·ẋ + k·x = k·(d·V − h) − F_load with ḣ = α·d·V̇ − β·|V̇|·h − γ·V̇·|h| and d = x_free/V_nom (Low & Guo 1995, Bouc–Wen). Off: the linear law. The hysteresis force follows the stack voltage with a lag of one study step."),
            num("bw_alpha", "Hysteresis gain α", "Hysteresis", "-", 0.3).when("hyst", &["true"]).help("Share of the piezoelectric stroke that turns hysteretic. Soft PZT stacks (150–200 V): α ≈ 0.1–0.5. The defaults (α 0.3, β = γ = 0.01 1/V) give a loop about 11 % of the stroke wide over 0 … 160 V, typical of soft PZT (10–15 %); hard PZT has a few percent."),
            num("bw_beta", "Hysteresis shape β", "Hysteresis", "1/V", 0.01).when("hyst", &["true"]).help("Rate at which h saturates after a reversal (≈ 1/(β + γ) volts to settle); typical 0.005–0.02 1/V for 150–200 V stacks. Must be positive."),
            num("bw_gamma", "Hysteresis shape γ", "Hysteresis", "1/V", 0.01).when("hyst", &["true"]).help("Asymmetry between the loading and unloading branches (γ = β: the branch toward zero h runs straight); |γ| ≤ β keeps the loop bounded."),
        ],
    }
}

/// Parameters in SI units.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// transformer ratio [N/V], stack stiffness [N/m], clamped capacitance [F], mass [kg], damping [N·s/m], load spring [N/m]
    pub n: f64,
    pub k: f64,
    pub c0: f64,
    pub m: f64,
    pub c: f64,
    pub k_load: f64,
    /// Bouc–Wen hysteresis (None: linear law)
    pub hyst: Option<BoucWen>,
}

/// Bouc–Wen parameters: α [-], β and γ [1/V].
#[derive(Clone, Copy, Debug)]
pub struct BoucWen {
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
}

impl BoucWen {
    pub fn new(alpha: f64, beta: f64, gamma: f64) -> Result<BoucWen, String> {
        if !(alpha >= 0.0 && beta > 0.0 && gamma.abs() <= beta) {
            return Err(format!("Bouc–Wen hysteresis needs α ≥ 0, β > 0 and |γ| ≤ β (bounded loops); got α = {alpha}, β = {beta} 1/V, γ = {gamma} 1/V"));
        }
        Ok(BoucWen { alpha, beta, gamma })
    }

    /// Hysteretic displacement after the voltage changed by `dv` [V] from the state `h` [m], with the piezoelectric
    /// coefficient `d` [m/V]: exact solution of dh/dV = α·d − β·sgn(dV)·h − γ·|h| along a monotonic voltage path.
    /// On each branch (sign of dV, sign of h) the law is linear in h, dh/du = s·α·d − κ·h with u = |V − V₀|,
    /// s = sgn(dV), κ = β + γ·s·sgn(h), solved as h_eq + (h − h_eq)·e^(−κ·u); the path is split where h crosses zero.
    pub fn advance(&self, h: f64, dv: f64, d: f64) -> f64 {
        if dv == 0.0 {
            return h;
        }
        let s = dv.signum();
        let src = s * self.alpha * d;
        let (mut h, mut u) = (h, dv.abs());
        for _ in 0..3 {
            // at h = 0 the drive pushes h toward sgn(dV)
            let sh = if h > 0.0 { 1.0 } else if h < 0.0 { -1.0 } else { s };
            let kappa = self.beta + self.gamma * s * sh;
            // h moves toward sgn(dV): it can cross zero only from the other side
            if h * s < 0.0 && src != 0.0 {
                let u0 = if kappa.abs() < 1e-14 {
                    -h / src
                } else {
                    let heq = src / kappa;
                    let arg = heq / (heq - h);
                    if arg > 0.0 && arg < 1.0 { -arg.ln() / kappa } else { f64::INFINITY }
                };
                if u0 < u {
                    h = 0.0;
                    u -= u0;
                    continue;
                }
            }
            return if kappa.abs() * u < 1e-12 { h + (src - kappa * h) * u } else { src / kappa + (h - src / kappa) * (-kappa * u).exp() };
        }
        h
    }
}

impl Params {
    pub fn from_data(v_nom: f64, x_free: f64, f_block: f64, c_free: f64, m: f64, zeta: f64, k_load: f64) -> Result<Params, String> {
        if v_nom <= 0.0 || x_free <= 0.0 || f_block <= 0.0 || m <= 0.0 {
            return Err("the nominal voltage, free stroke, blocking force and mass must be positive".into());
        }
        let n = f_block / v_nom;
        let k = f_block / x_free;
        let c0 = c_free - n * n / k;
        if c0 <= 0.0 {
            return Err(format!("the capacitance {:.3} µF is below the motional capacitance n²/k = {:.3} µF of the free stack: raise C or check F_block, x_free, V_nom", c_free * 1e6, n * n / k * 1e6));
        }
        Ok(Params { n, k, c0, m, c: 2.0 * zeta.max(0.0) * (k * m).sqrt(), k_load: k_load.max(0.0), hyst: None })
    }

    pub fn read(p: &P) -> Result<Params, String> {
        let mut par = Params::from_data(p.num("v_nom")?, p.num("x_free")? * 1e-6, p.num("f_block")?, p.num("c")? * 1e-6, p.num("m_eff")? * 1e-3, p.num("zeta")?, p.num("k_load")?)?;
        if p.boolean("hyst") {
            par.hyst = Some(BoucWen::new(p.num("bw_alpha")?, p.num("bw_beta")?, p.num("bw_gamma")?)?);
        }
        Ok(par)
    }

    /// Piezoelectric coefficient d = n/k [m/V] (free stroke per volt).
    pub fn d(&self) -> f64 {
        self.n / self.k
    }

    /// Natural frequency of the stack (with the load spring) [Hz].
    pub fn f0(&self) -> f64 {
        ((self.k + self.k_load) / self.m).sqrt() / (2.0 * std::f64::consts::PI)
    }
}

fn cap(a: Node, b: Node, c: f64) -> Kind {
    Kind::C { a, b, c, ic: 0.0, v0: 0.0, vm: 0.0, i0: 0.0, i: 0.0 }
}

fn vsrc(p: Node, n: Node, wave: Waveform) -> Kind {
    let last = wave.eval(0.0);
    Kind::V(Src { p, n, wave, ac_mag: 0.0, ac_phase: 0.0, last, e_del: 0.0, p_prev: 0.0 })
}

/// Elements of a stack `comp` between the pins `p`, `n`, with internal nodes from `first` on. Returns the elements
/// and the number of internal nodes used. Only C₀ and the stack / load springs emit channels.
pub fn elements(comp: &str, par: &Params, f_ext: FnSpec, p: Node, n: Node, first: Node) -> (Vec<Elem>, usize) {
    // mechanical loop: m0 –[m, c]– m1 –[1/k]– m2 (–[1/k_load]– m3) –[F_ext]– mx –[F_needle]– ground
    let mut node = first;
    let mut next = || {
        let k = node;
        node += 1;
        k
    };
    let (m0, m1, m2) = (next(), next(), next());
    let mut out: Vec<Elem> = vec![];
    let mut add = |tag: &str, kind: Kind, emit: bool| {
        let mut e = Elem::new(comp, tag, kind);
        e.emit = emit;
        out.push(e);
    };
    add("", cap(p, n, par.c0), true);
    add("piezo transformer", Kind::Xfmr { p1: m0, n1: 0, p2: p, n2: n, ratio: par.n }, false);
    add("piezo mass", Kind::Ind(Ind { p: [m0, 0], n: [m1, 0], nw: 1, l: [[par.m, 0.0], [0.0, 0.0]], r: [par.c, 0.0], ic: [0.0; 2], i0: [0.0; 2], im: [0.0; 2], vl0: [0.0; 2], r0: [par.c, 0.0], heat: None }), false);
    add(STACK, cap(m1, m2, 1.0 / par.k), true);
    let mut tail = m2;
    if par.k_load > 0.0 {
        let m3 = next();
        add(LOAD, cap(m2, m3, 1.0 / par.k_load), true);
        tail = m3;
    }
    if par.hyst.is_some() {
        let mh = next();
        add(HYST, vsrc(tail, mh, Waveform::Dc(0.0)), false);
        tail = mh;
    }
    let mx = next();
    add(EXT, vsrc(tail, mx, Waveform::Func(f_ext)), false);
    add(NEEDLE, vsrc(mx, 0, Waveform::Dc(0.0)), false);
    let used = node - first;
    (out, used)
}

/// Channels of the stack spring and the load spring capacitors (called from the circuit output for the tags
/// [`STACK`] and [`LOAD`]): voltage `v` [V ≙ N] and current `i` [A ≙ m/s] of the capacitor of capacitance `c`.
pub fn emit(tag: &str, c: f64, v: f64, i: f64, f: &mut dyn FnMut(&str, &str, f64)) -> bool {
    match tag {
        STACK => {
            f("stroke", "µm", c * v * 1e6);
            f("velocity", "mm/s", i * 1e3);
            f("elastic force", "N", v);
            true
        }
        LOAD => {
            f("force", "N", v);
            true
        }
        _ => false,
    }
}

/// Stroke [m] and stroke velocity [m/s] of the stack `comp` at the end of the last circuit step.
pub fn stroke(elems: &[Elem], comp: &str) -> Option<(f64, f64)> {
    elems.iter().find(|e| e.comp == comp && e.tag == STACK).and_then(|e| match &e.kind {
        Kind::C { c, v0, i, .. } => Some((c * v0, *i)),
        _ => None,
    })
}

/// Sets the force [N] a coupled needle exerts against the extension of the stack `comp` for the next circuit step.
pub fn set_load(elems: &mut [Elem], comp: &str, force: f64) -> bool {
    match elems.iter_mut().find(|e| e.comp == comp && e.tag == NEEDLE) {
        Some(Elem { kind: Kind::V(s), .. }) => {
            s.wave = Waveform::Dc(force);
            true
        }
        _ => false,
    }
}

/// Bouc–Wen state of one stack (kept by the circuit runtime, updated after every circuit step).
#[derive(Clone, Debug)]
pub struct Hyst {
    comp: String,
    bw: BoucWen,
    /// piezoelectric coefficient [m/V], stack stiffness [N/m]
    d: f64,
    k: f64,
    /// hysteretic displacement [m], stack voltage of the last update [V]
    pub h: f64,
    v_prev: f64,
}

impl Hyst {
    /// State of the stack `comp` if its hysteresis is on.
    pub fn new(comp: &str, par: &Params) -> Option<Hyst> {
        par.hyst.map(|bw| Hyst { comp: comp.to_string(), bw, d: par.d(), k: par.k, h: 0.0, v_prev: 0.0 })
    }
}

/// After a circuit step: advances the hysteresis of every stack over the change of its voltage (across C₀) and sets
/// the force k·h of its hysteresis source for the next step.
pub fn hysteresis_step(states: &mut [Hyst], elems: &mut [Elem]) {
    for s in states.iter_mut() {
        let v = elems.iter().find(|e| e.comp == s.comp && e.tag.is_empty()).and_then(|e| match &e.kind {
            Kind::C { v0, .. } => Some(*v0),
            _ => None,
        });
        let Some(v) = v else { continue };
        s.h = s.bw.advance(s.h, v - s.v_prev, s.d);
        s.v_prev = v;
        if let Some(Elem { kind: Kind::V(src), .. }) = elems.iter_mut().find(|e| e.comp == s.comp && e.tag == HYST) {
            src.wave = Waveform::Dc(s.k * s.h);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn datasheet_to_circuit() {
        let p = Params::from_data(160.0, 40e-6, 3000.0, 6e-6, 5e-3, 0.1, 0.0).unwrap();
        assert!((p.n - 18.75).abs() < 1e-12);
        assert!((p.k - 7.5e7).abs() < 1e-3);
        // free stroke at the nominal voltage
        assert!((p.n * 160.0 / p.k - 40e-6).abs() < 1e-15);
        // C₀ = C − n²/k
        assert!((p.c0 - (6e-6 - 18.75f64.powi(2) / 7.5e7)).abs() < 1e-15);
        assert!(Params::from_data(160.0, 40e-6, 3000.0, 1e-6, 5e-3, 0.1, 0.0).is_err());
    }

    /// Steady loop of a zero-mean ±80 V cycle with β = γ: closed form (on the rising branch h grows linearly at
    /// α·d while h < 0, then h = h_eq·(1 − e^(−2β(V − V₁))) with h_eq = α·d/(2β)); width at V = 0 is 2·h_up(0).
    #[test]
    fn bouc_wen_loop_width() {
        let bw = BoucWen::new(0.3, 0.01, 0.01).unwrap();
        let d = 40e-6 / 160.0;
        let (mut h, mut v) = (0.0, 0.0);
        let mut at0 = (0.0, 0.0);
        for k in 1..=3 * 4000 {
            let vn = 80.0 * (2.0 * std::f64::consts::PI * k as f64 / 4000.0).sin();
            h = bw.advance(h, vn - v, d);
            v = vn;
            if k == 2 * 4000 {
                at0.0 = h;
            }
            if k == 2 * 4000 + 2000 {
                at0.1 = h;
            }
        }
        // h_up(0) from the closed form
        let (a, b, amp) = (0.3 * d, 0.01, 80.0);
        let heq = a / (2.0 * b);
        let mut hm = 0.5 * heq;
        for _ in 0..200 {
            hm = heq * (1.0 - (-2.0 * b * (2.0 * amp - hm / a)).exp());
        }
        let v1 = -amp + hm / a;
        let h_up0 = heq * (1.0 - (-2.0 * b * (0.0 - v1)).exp());
        assert!((at0.0 - h_up0).abs() < 1e-3 * h_up0, "{} vs {h_up0}", at0.0);
        assert!((at0.1 + h_up0).abs() < 1e-3 * h_up0, "{} vs {}", at0.1, -h_up0);
        // a step split in two gives the same state (exact along a monotonic path)
        let h1 = bw.advance(bw.advance(1e-6, 30.0, d), 50.0, d);
        let h2 = bw.advance(1e-6, 80.0, d);
        assert!((h1 - h2).abs() < 1e-12);
        assert!(BoucWen::new(0.3, 0.01, 0.02).is_err());
    }
}
