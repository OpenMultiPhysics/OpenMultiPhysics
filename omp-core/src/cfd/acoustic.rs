//! Tonal rotor noise from the CFD loads: steady blade loading and blade thickness noise at the blade
//! passing harmonics, from compact rotating sources.
//!
//! Two models of the same physics (a rotor in a medium at rest, steady loads in the rotating frame):
//!
//! * [`gutin`]: Gutin's far-field formula for the loading noise, thrust and torque lumped at 0.8 R
//!   (Gutin 1936; Goldstein, *Aeroacoustics*, 1976, ch. 4). RMS pressure of harmonic m of the blade
//!   passing frequency (B blades, Ω rad/s) at distance r and angle θ from the thrust axis:
//!
//!   p_m = m·B·Ω / (2√2·π·c·r) · | −T·cos θ + Q·c / (Ω·R_e²) | · J_{mB}(m·B·Ω·R_e·sin θ / c)
//!
//! * [`RotorSource`]: the Ffowcs Williams–Hawkings equation with compact blade elements (one per annulus
//!   and blade): loading noise by Farassat's Formulation 1A for a point force, thickness noise of the
//!   displaced volume V of each element, p_T = ρ₀ ∂²/∂t² [V / (4π r |1 − M_r|)]_ret (Farassat 2007,
//!   NASA/TM-2007-214853; Brentner & Farassat 2003, Prog. Aerosp. Sci. 39, compact source forms). Evaluated at
//!   the retarded times of each element over one blade passing period and Fourier transformed, it gives
//!   the complex amplitude of every harmonic at any observer, near field included; in the far field it
//!   reduces to Gutin's formula summed over the annuli (loading) plus the thickness term
//!   ρ₀·B·V·ω_m²·J_{mB}(k_m r_e sin θ) / (2π r), which is in quadrature with the loading term.
//!   A rigid plane (floor, wall) is an image observer. [`RotorSource::equivalent_sources`] turns
//!   harmonic m into point monopoles (rings of monopoles and monopole pairs) for a wave based model
//!   with scatterers.
//!
//! Conventions: complex amplitudes P with p(t) = Re(P e^{+iωt}) (the time convention of the WBM crate),
//! loads of all blades together, the thrust along the thrust axis (a force on the blades, so it is
//! negative when the rotor turns the wrong way for its blades), the tangential force on the blades
//! positive along the direction of rotation (a drag torque Q gives ftan = −Q/r; a rotor turning against
//! the sense of its blades, `spin` = −1, has its tangential force counted along that reversed motion).
//!
//! Several rotors: [`combine_tones`] evaluates every rotor at one microphone (the centroid of their own
//! microphones) and adds the complex harmonic amplitudes of rotors whose line frequencies agree, so
//! rotors at the same speed interfere and rotors at different speeds do not (their lines add in power
//! and beat in the time signal, which is the sum of the rotors' pressures).
//!
//! Audio: the blade angle φ (about the thrust axis, signed) is the phase variable of the synthesis, p(t) =
//! Σ_m Re(Q̃_m e^{i m B φ(t)}). A rotor that reverses turns φ back, its tones pass through zero frequency
//! (and through zero amplitude, the loads being proportional to the speed squared) without a jump.

use num_complex::Complex64 as C64;
use std::f64::consts::PI;

/// Bessel function of the first kind J_n(x), n ≥ 0 (power series below x = 25, asymptotic above).
pub fn bessel_j(n: u32, x: f64) -> f64 {
    let x = x.abs();
    if x == 0.0 {
        return if n == 0 { 1.0 } else { 0.0 };
    }
    if x < 25.0 + 0.5 * n as f64 {
        // term_k = (−1)^k (x/2)^(2k+n) / (k! (k+n)!)
        let h = 0.5 * x;
        let mut ln_t0 = n as f64 * h.ln();
        for i in 1..=n {
            ln_t0 -= (i as f64).ln();
        }
        let mut term = ln_t0.exp();
        let mut sum = term;
        for k in 0..200 {
            term *= -h * h / ((k + 1) as f64 * (k + 1 + n) as f64);
            sum += term;
            if term.abs() < 1e-17 * sum.abs().max(1e-300) {
                break;
            }
        }
        sum
    } else {
        (2.0 / (PI * x)).sqrt() * (x - 0.5 * n as f64 * PI - 0.25 * PI).cos()
    }
}

/// Tonal noise of a rotor: RMS pressure [Pa] of the first `harmonics` blade passing harmonics. `torque`
/// is the drag torque in the sense in which the rotor turns (positive when the shaft drives it, the
/// aerodynamic torque opposing the motion), `thrust` the force on the rotor along the thrust axis.
pub fn gutin(
    blades: usize,
    omega: f64,
    radius: f64,
    thrust: f64,
    torque: f64,
    dist: f64,
    theta: f64,
    c0: f64,
    harmonics: usize,
) -> Vec<f64> {
    let w = omega.abs();
    if w < 1e-6 || dist <= 0.0 {
        return vec![0.0; harmonics];
    }
    let re = 0.8 * radius;
    (1..=harmonics)
        .map(|m| {
            let mb = (m * blades) as f64;
            let load = (-thrust * theta.cos() + torque * c0 / (w * re * re)).abs();
            mb * w / (2.0 * 2f64.sqrt() * PI * c0 * dist)
                * load
                * bessel_j(mb as u32, mb * w * re * theta.sin() / c0).abs()
        })
        .collect()
}

/// Sound pressure level [dB re 20 µPa] of an RMS pressure.
pub fn spl(p_rms: f64) -> f64 {
    20.0 * (p_rms.max(1e-12) / 2e-5).log10()
}

/// Overall level of several tones [dB].
pub fn oaspl(p: &[f64]) -> f64 {
    spl(p.iter().map(|x| x * x).sum::<f64>().sqrt())
}

/// Displaced volume [m³] of one blade element of chord `chord`, thickness ratio `tc` and span `dr`
/// with NACA 4-digit symmetric sections (section area 0.685·t·c).
pub fn blade_volume(chord: f64, tc: f64, dr: f64) -> f64 {
    0.685 * tc * chord * chord * dr
}

/// One annulus of a rotor as a compact source: radius [m], thrust of all blades [N] (along the thrust
/// axis), tangential force on all blades [N] (along the direction of rotation; negative: drag) and the
/// displaced volume of the element of one blade [m³].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Element {
    pub r: f64,
    pub thrust: f64,
    pub ftan: f64,
    pub volume: f64,
}

/// A rigid (or partly reflecting) plane: a point on it, its normal and the pressure reflection factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mirror {
    pub point: [f64; 3],
    pub normal: [f64; 3],
    pub refl: f64,
}

impl Mirror {
    /// Mirror image of a point.
    pub fn image(&self, x: [f64; 3]) -> [f64; 3] {
        let n = unit(self.normal);
        let d = dot(sub(x, self.point), n);
        sub(x, scale(n, 2.0 * d))
    }
}

/// A rotor with steady loads in the rotating frame, as compact rotating sources (one per element and
/// blade) in a medium at rest.
#[derive(Clone, Debug)]
pub struct RotorSource {
    pub blades: usize,
    /// rotor center [m]
    pub hub: [f64; 3],
    /// thrust direction (unit)
    pub axis: [f64; 3],
    /// azimuth reference direction, normal to the axis (unit)
    pub ref_dir: [f64; 3],
    /// azimuth of blade 0 at t = 0 [rad], from `ref_dir`, right-handed about `axis`
    pub phase: f64,
    /// +1: the blades turn right-handed about the thrust axis, −1: left-handed
    pub spin: f64,
    pub elems: Vec<Element>,
    /// speed of sound [m/s] and density [kg/m³] of the medium
    pub c0: f64,
    pub rho0: f64,
}

impl RotorSource {
    /// A rotor with its loads lumped at the effective radius 0.8 R (Gutin): thrust [N], drag torque [N·m]
    /// (positive: the shaft drives the rotor) and the displaced volume of one blade [m³].
    pub fn compact(
        blades: usize,
        hub: [f64; 3],
        axis: [f64; 3],
        radius: f64,
        thrust: f64,
        torque: f64,
        blade_vol: f64,
        c0: f64,
        rho0: f64,
    ) -> RotorSource {
        let re = 0.8 * radius;
        let elems = vec![Element { r: re, thrust, ftan: -torque / re.max(1e-12), volume: blade_vol }];
        RotorSource {
            blades,
            hub,
            axis: unit(axis),
            ref_dir: normal_to(unit(axis)),
            phase: 0.0,
            spin: 1.0,
            elems,
            c0,
            rho0,
        }
    }

    fn frame(&self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let e3 = unit(self.axis);
        let e1 = unit(sub(self.ref_dir, scale(e3, dot(self.ref_dir, e3))));
        let e1 = if norm(e1).is_finite() && norm(e1) > 0.5 { e1 } else { normal_to(e3) };
        (e1, cross(e3, e1), e3)
    }

    /// Highest blade-element Mach number at the angular speed `omega` [rad/s].
    pub fn tip_mach(&self, omega: f64) -> f64 {
        self.elems.iter().map(|e| e.r).fold(0.0, f64::max) * omega.abs() / self.c0
    }

    /// Loading pressure [Pa] and thickness kernel Σ V/(4π r |1 − M_r|) [m²] at observer `x` and the
    /// observer times `t` (compact FW-H, Farassat 1A), for the angular speed `omega` [rad/s].
    fn signals(&self, omega: f64, x: [f64; 3], t: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (e1, e2, e3) = self.frame();
        let w = omega.abs();
        let s = if self.spin < 0.0 { -1.0 } else { 1.0 };
        let c = self.c0;
        let nb = self.blades.max(1);
        let mut pl = vec![0.0; t.len()];
        let mut g = vec![0.0; t.len()];
        let d0 = norm(sub(x, self.hub));
        for b in 0..nb {
            let phi_b = self.phase + 2.0 * PI * b as f64 / nb as f64;
            for el in &self.elems {
                let (ta, fa) = (el.thrust / nb as f64, el.ftan / nb as f64);
                let state = |tau: f64| {
                    let ph = phi_b + s * w * tau;
                    let (sn, cs) = ph.sin_cos();
                    let er = add(scale(e1, cs), scale(e2, sn));
                    let ep = sub(scale(e2, cs), scale(e1, sn));
                    (add(self.hub, scale(er, el.r)), scale(ep, s * w * el.r), scale(er, -w * w * el.r), er, ep)
                };
                let mut tau = -d0 / c;
                for (j, &tj) in t.iter().enumerate() {
                    // retarded time: t − τ − |x − y(τ)| / c = 0 (Newton; one root for subsonic elements)
                    if j == 0 {
                        tau = tj - d0 / c;
                    } else {
                        tau += tj - t[j - 1];
                    }
                    for _ in 0..60 {
                        let (y, v, ..) = state(tau);
                        let d = sub(x, y);
                        let r = norm(d).max(1e-12);
                        let f = tj - tau - r / c;
                        let df = -1.0 + dot(d, v) / (r * c);
                        let step = f / df;
                        tau -= step;
                        if step.abs() < 1e-15 * (1.0 + tau.abs()) {
                            break;
                        }
                    }
                    let (y, v, a, er, ep) = state(tau);
                    let d = sub(x, y);
                    let r = norm(d).max(1e-12);
                    let rh = scale(d, 1.0 / r);
                    let m = scale(v, 1.0 / c);
                    let mr = dot(m, rh);
                    let mdr = dot(a, rh) / c;
                    let m2 = dot(m, m);
                    // force of the element on the fluid and its rate (the tangential direction turns with the blade)
                    let l = sub(scale(e3, -ta), scale(ep, fa * s));
                    let ld = scale(er, fa * w);
                    let (lr, lm, ldr) = (dot(l, rh), dot(l, m), dot(ld, rh));
                    let om = 1.0 - mr;
                    pl[j] += (ldr / (c * r * om * om)
                        + (lr - lm) / (r * r * om * om)
                        + lr * (r * mdr + c * (mr - m2)) / (c * r * r * om * om * om))
                        / (4.0 * PI);
                    g[j] += el.volume / (4.0 * PI * r * om.abs());
                }
            }
        }
        (pl, g)
    }

    /// Complex amplitudes P_m [Pa] (p = Re Σ P_m e^{i m B Ω t}, t = 0 when blade 0 is at `phase`) of the
    /// first `harmonics` blade passing harmonics at the observer `x`, near field included; with a mirror
    /// plane the image observer adds its reflection.
    pub fn harmonics(&self, omega: f64, x: [f64; 3], harmonics: usize, mirror: Option<&Mirror>) -> Vec<C64> {
        let w = omega.abs();
        if w < 1e-6 || harmonics == 0 || self.elems.is_empty() {
            return vec![C64::new(0.0, 0.0); harmonics];
        }
        let mut p = self.harmonics_free(w, x, harmonics);
        if let Some(mi) = mirror {
            for (a, b) in p.iter_mut().zip(self.harmonics_free(w, mi.image(x), harmonics)) {
                *a += b * mi.refl;
            }
        }
        p
    }

    fn harmonics_free(&self, w: f64, x: [f64; 3], harmonics: usize) -> Vec<C64> {
        let wb = w * self.blades.max(1) as f64;
        // the signal is smooth and periodic: its DFT converges spectrally (8 samples per harmonic: ~1e-11)
        let n = 8 * harmonics + 16;
        let period = 2.0 * PI / wb;
        let t: Vec<f64> = (0..n).map(|j| j as f64 * period / n as f64).collect();
        let (pl, g) = self.signals(w, x, &t);
        (1..=harmonics)
            .map(|m| {
                let wm = m as f64 * wb;
                let (mut a, mut b) = (C64::new(0.0, 0.0), C64::new(0.0, 0.0));
                for ((&tj, &plj), &gj) in t.iter().zip(&pl).zip(&g) {
                    let e = C64::from_polar(2.0 / n as f64, -wm * tj);
                    a += e * plj;
                    b += e * gj;
                }
                // thickness: ρ₀ ∂²/∂t² of the kernel → −ρ₀ ω_m²
                a - b * (self.rho0 * wm * wm)
            })
            .collect()
    }

    /// Far-field amplitudes |P_m| [Pa] (peak) at distance `dist` and angle `theta` from the thrust axis:
    /// Gutin's loading term summed over the elements, and the thickness term in quadrature.
    pub fn far_field(&self, omega: f64, dist: f64, theta: f64, harmonics: usize) -> Vec<f64> {
        let w = omega.abs();
        if w < 1e-6 || dist <= 0.0 {
            return vec![0.0; harmonics];
        }
        let nb = self.blades.max(1) as f64;
        (1..=harmonics)
            .map(|m| {
                let mb = m as f64 * nb;
                let k = mb * w / self.c0;
                let (mut pl, mut pt) = (0.0, 0.0);
                for e in &self.elems {
                    let j = bessel_j(mb as u32, k * e.r * theta.sin());
                    let q = -e.ftan * e.r;
                    pl += (-e.thrust * theta.cos() + q * mb / (k * e.r * e.r)) * j;
                    pt += e.volume * j;
                }
                let pl = k / (2.0 * PI * dist) * pl;
                let pt = self.rho0 * nb * (k * self.c0).powi(2) / (2.0 * PI * dist) * pt;
                pl.hypot(pt)
            })
            .collect()
    }

    /// Point monopoles equivalent to harmonic `m` (frequency m·B·Ω): (position [m], amplitude A [Pa·m]
    /// of p = A e^{−ikr}/r). Each element becomes a ring of N points with the azimuthal phase
    /// e^{−i·s·mB·φ}; at every point a monopole for the thickness and a pair of opposite monopoles
    /// (separation 0.05/k) along the force for the loading. The ring aliases into azimuthal orders
    /// N − mB and higher, which N = 2mB + 8 + ⌈2kR⌉ keeps negligible; the pair adds a relative
    /// error of order (k·h)² ≈ 1e-3 near the rotor.
    pub fn equivalent_sources(&self, omega: f64, m: usize) -> Vec<([f64; 3], C64)> {
        let w = omega.abs();
        let nb = self.blades.max(1);
        if w < 1e-6 || m == 0 || self.elems.is_empty() {
            return vec![];
        }
        let (e1, e2, e3) = self.frame();
        let s = if self.spin < 0.0 { -1.0 } else { 1.0 };
        let mb = (m * nb) as f64;
        let wm = mb * w;
        let k = wm / self.c0;
        let h = 0.05 / k;
        let r_max = self.elems.iter().map(|e| e.r).fold(0.0, f64::max);
        let n = (2.0 * mb + 8.0 + (2.0 * k * r_max).ceil()) as usize;
        let mut out = Vec::with_capacity(3 * n * self.elems.len());
        for el in &self.elems {
            for j in 0..n {
                let ph = 2.0 * PI * j as f64 / n as f64;
                let (sn, cs) = ph.sin_cos();
                let er = add(scale(e1, cs), scale(e2, sn));
                let ep = sub(scale(e2, cs), scale(e1, sn));
                let y = add(self.hub, scale(er, el.r));
                let e = C64::from_polar(1.0, -s * mb * (ph - self.phase));
                // thickness: −ω² ρ₀ V B line density on the ring, per point 2/N of it (with G = e^{−ikr}/(4πr))
                let q = e * (-2.0 * wm * wm * self.rho0 * el.volume * nb as f64 / n as f64);
                out.push((y, q / (4.0 * PI)));
                // loading: dipole of moment 2B/N · L(φ) (L the force of one blade element on the fluid)
                let l = sub(scale(e3, -el.thrust / nb as f64), scale(ep, el.ftan / nb as f64 * s));
                let lm = norm(l);
                if lm > 0.0 {
                    let dh = scale(l, 1.0 / lm);
                    let a = e * (2.0 * nb as f64 / n as f64 * lm / h / (4.0 * PI));
                    out.push((add(y, scale(dh, 0.5 * h)), a));
                    out.push((sub(y, scale(dh, 0.5 * h)), -a));
                }
            }
        }
        out
    }
}

/// Free-field pressure [Pa] of point monopoles (p = A e^{−ikr}/r) at `x`.
pub fn monopole_field(src: &[([f64; 3], C64)], k: f64, x: [f64; 3]) -> C64 {
    src.iter()
        .map(|(y, a)| {
            let r = norm(sub(x, *y)).max(1e-12);
            a * C64::from_polar(1.0 / r, -k * r)
        })
        .sum()
}

/// Instantaneous pressure [Pa] of harmonic amplitudes P_m at the blade passing phase `psi` = B·Ω·t [rad].
pub fn signal(p: &[C64], psi: f64) -> f64 {
    p.iter().enumerate().map(|(m, a)| (a * C64::from_polar(1.0, (m + 1) as f64 * psi)).re).sum()
}

/// RMS pressures [Pa] of complex (peak) amplitudes.
pub fn rms(p: &[C64]) -> Vec<f64> {
    p.iter().map(|a| a.norm() / 2f64.sqrt()).collect()
}

// ------------------------------------------------------------------------------------ run records

/// A rotor as the source of a wave based acoustic model at the end of a run: the compact sources with the
/// loads averaged over the second half of the run and the mean shaft speed.
#[derive(Clone, Debug)]
pub struct RotorTones {
    /// name of the CFD rotor component
    pub comp: String,
    pub src: RotorSource,
    /// mean angular speed [rad/s]
    pub omega: f64,
    /// number of blade passing harmonics the rotor reports
    pub harmonics: usize,
}

impl RotorTones {
    /// Frequency [Hz] of blade passing harmonic `m` (m·B·Ω / 2π).
    pub fn freq(&self, m: usize) -> f64 {
        m as f64 * self.src.blades.max(1) as f64 * self.omega.abs() / (2.0 * PI)
    }
}

/// The state of a rotor's tonal source at one exchange of the CFD run.
#[derive(Clone, Debug)]
pub struct ToneState {
    /// time of the blade position the harmonics refer to [s]
    pub t: f64,
    pub src: RotorSource,
    /// shaft speed [rad/s] (signed: positive turns the rotor the way it produces thrust)
    pub omega: f64,
    /// complex harmonic amplitudes P_m [Pa] at the rotor's microphone (floor included), t = 0 at the blade
    /// position `src.phase`
    pub p: Vec<C64>,
    /// the rotor's microphone [m] and its rigid floor
    pub mic: [f64; 3],
    pub floor: Option<Mirror>,
    /// the same harmonics at the combined microphone of all rotors ([`combine_tones`]; empty with one rotor)
    pub p_common: Vec<C64>,
}

/// What a CFD rotor keeps of its tonal source: the last exchange (audio synthesis) and the loads averaged
/// over a window (wave based acoustics).
#[derive(Clone, Debug, Default)]
pub struct TonalLog {
    pub last: Option<ToneState>,
    sum_thrust: Vec<f64>,
    sum_ftan: Vec<f64>,
    sum_omega: f64,
    count: usize,
}

impl TonalLog {
    pub fn record(&mut self, state: ToneState) {
        self.last = Some(state);
    }

    /// Adds the loads of the last exchange to the averaging window.
    pub fn accumulate(&mut self) {
        let Some(l) = &self.last else { return };
        let n = l.src.elems.len();
        // a new window when the elements change or the rotor reverses (the loads of the two senses of rotation
        // are not averaged: the harmonics follow the last one)
        if self.sum_thrust.len() != n || (self.count > 0 && self.sum_omega * l.omega < 0.0) {
            self.sum_thrust = vec![0.0; n];
            self.sum_ftan = vec![0.0; n];
            self.sum_omega = 0.0;
            self.count = 0;
        }
        for (i, e) in l.src.elems.iter().enumerate() {
            self.sum_thrust[i] += e.thrust;
            self.sum_ftan[i] += e.ftan;
        }
        self.sum_omega += l.omega;
        self.count += 1;
    }

    /// The source with the loads and the speed averaged over the window (the last exchange when nothing was
    /// accumulated), `None` before the first exchange.
    pub fn mean(&self) -> Option<(RotorSource, f64)> {
        let l = self.last.as_ref()?;
        if self.count == 0 {
            return Some((l.src.clone(), l.omega));
        }
        let c = self.count as f64;
        let mut s = l.src.clone();
        for (e, (t, f)) in s.elems.iter_mut().zip(self.sum_thrust.iter().zip(&self.sum_ftan)) {
            e.thrust = t / c;
            e.ftan = f / c;
        }
        Some((s, self.sum_omega / c))
    }
}

// ------------------------------------------------------------------------------------ audio synthesis

/// One knot of the tonal audio synthesis: the harmonic amplitudes of a rotor at the microphone for the blade
/// angle φ = 0, the angle φ of the blades [rad, unwrapped, signed: the azimuth of blade 0 about the thrust
/// axis, right-handed] and its rate at time `t`.
#[derive(Clone, Debug)]
pub struct ToneKnot {
    pub t: f64,
    /// signed azimuth of blade 0 [rad], continuous through a reversal of the rotation
    pub psi: f64,
    /// dφ/dt [rad/s]: positive when the blades turn right-handed about the thrust axis, so ±|Ω|
    pub w: f64,
    /// Q̃_m [Pa]: pressure of harmonic m is Re(Q̃_m e^{i m B φ})
    pub q: Vec<C64>,
}

impl ToneKnot {
    /// The knot of an exchange (the harmonics at the rotor's own microphone).
    pub fn from_state(st: &ToneState) -> ToneKnot {
        ToneKnot::from_pressure(st, &st.p)
    }

    /// The knot of an exchange for the harmonics `p` of the rotor at some microphone. The harmonics P_m refer to
    /// the blade position `src.phase` = φ₀ (blade 0 at azimuth φ₀ when t = 0) and the signal is p(t) = Re Σ P_m
    /// e^{i m B |Ω| t}. For the rotor turning right-handed (s = +1) the azimuth is φ = φ₀ + |Ω|t, so
    /// e^{i m B |Ω| t} = e^{i m B (φ − φ₀)}. Turning the other way (s = −1, φ = φ₀ − |Ω|t) the signal is
    /// Re Σ conj(P_m) e^{−i m B φ₀} e^{i m B φ}, a real signal being the real part of its conjugate. So
    /// Q̃_m = P_m^(s) e^{−i m B φ₀} with P^(+) = P and P^(−) = conj(P): φ is the phase variable of both senses
    /// and does not jump when the rotor reverses, while the sign of its rate gives the sign of the frequency of
    /// every tone.
    pub fn from_pressure(st: &ToneState, p: &[C64]) -> ToneKnot {
        let b = st.src.blades.max(1) as f64;
        let s = if st.src.spin < 0.0 { -1.0 } else { 1.0 };
        let phi = st.src.phase;
        let q = p
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let a = if s < 0.0 { p.conj() } else { *p };
                a * C64::from_polar(1.0, -((i + 1) as f64) * b * phi)
            })
            .collect();
        ToneKnot { t: st.t, psi: phi, w: s * st.omega.abs(), q }
    }
}

/// Sound pressure [Pa] at the audio sample rate `fs` from the first to the last knot (sample j at
/// t₀ + j/fs): p(t) = Σ_m Re(Q̃_m(t) e^{i m B φ(t)}), the blade angle φ interpolated between the knots by the
/// cubic Hermite polynomial through the angles and their rates (the integral of the signed speed, so a rotor
/// that speeds up sweeps its tones in frequency, and one that reverses turns φ back: the phase stays
/// continuous, the tones go down to zero frequency and come up again) and the amplitudes Q̃_m linearly
/// (quasi-steady loads). Harmonics above `f_max` [Hz] (the audible band, at most 0.45 fs) are left out.
pub fn synthesize_tones(knots: &[ToneKnot], blades: usize, fs: f64, f_max: f64) -> Vec<f32> {
    if knots.len() < 2 || fs <= 0.0 {
        return vec![];
    }
    let b = blades.max(1) as f64;
    let f_max = f_max.min(0.45 * fs);
    let (t0, t1) = (knots[0].t, knots[knots.len() - 1].t);
    let n = ((t1 - t0) * fs).floor().max(0.0) as usize + 1;
    let nh = knots.iter().map(|k| k.q.len()).min().unwrap_or(0);
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    for j in 0..n {
        let t = t0 + j as f64 / fs;
        while i + 2 < knots.len() && knots[i + 1].t < t {
            i += 1;
        }
        let (a, c) = (&knots[i], &knots[i + 1]);
        let h = (c.t - a.t).max(1e-12);
        let u = ((t - a.t) / h).clamp(0.0, 1.0);
        let (u2, u3) = (u * u, u * u * u);
        let psi = (2.0 * u3 - 3.0 * u2 + 1.0) * a.psi
            + (u3 - 2.0 * u2 + u) * h * a.w
            + (-2.0 * u3 + 3.0 * u2) * c.psi
            + (u3 - u2) * h * c.w;
        let w = (a.w + (c.w - a.w) * u).abs();
        let mut p = 0.0;
        for m in 1..=nh {
            if m as f64 * b * w / (2.0 * PI) > f_max {
                break;
            }
            let q = a.q[m - 1] * (1.0 - u) + c.q[m - 1] * u;
            let (s, co) = (m as f64 * b * psi).sin_cos();
            p += q.re * co - q.im * s;
        }
        out.push(p as f32);
    }
    out
}

// ------------------------------------------------------------------------------------ several rotors

/// Relative difference of two line frequencies below which the lines of two rotors are one coherent line:
/// rotors at (nearly) the same speed interfere, and their relative phase (the angle each has turned through)
/// decides whether the tone doubles or cancels; further apart the lines are separate tones that beat.
const COHERENT_TOL: f64 = 0.02;

/// The sound of all rotors at the combined microphone at one exchange.
#[derive(Clone, Debug, Default)]
pub struct Combined {
    /// the combined microphone [m]: the centroid of the rotors' own microphones
    pub mic: [f64; 3],
    pub rotors: usize,
    /// sound pressure [Pa] now: the sum over the rotors of the sums of their harmonics
    pub p_sig: f64,
    /// RMS pressure [Pa] of blade passing harmonic m (index m − 1) of all rotors
    pub rms: Vec<f64>,
}

impl Combined {
    pub fn new(harmonics: usize) -> Combined {
        Combined { rms: vec![0.0; harmonics], ..Default::default() }
    }
}

/// Adds the harmonics of several rotors at one microphone. Every rotor is evaluated by its own compact source
/// (its position and axis, its blade angle, the retarded time to the microphone, its floor) at the centroid of
/// the rotors' own microphones (the common microphone when they coincide) and stores the result in
/// `ToneState::p_common` (for the audio of the combined signal). The rotors must share the exchange time;
/// without it (or with a single rotor) nothing is combined and `None` comes back.
///
/// Per harmonic index m the lines of rotors whose frequencies agree within [`COHERENT_TOL`] are added as complex
/// amplitudes (each already carries the angle its rotor has turned through, its geometry and its retarded
/// time), lines further apart add in power: two identical rotors in phase at the same speed give +6.02 dB,
/// in antiphase (half a blade passing period) the odd harmonics cancel and the even ones give +6.02 dB.
pub fn combine_tones(logs: &mut [&mut TonalLog], harmonics: usize) -> Option<Combined> {
    let states: Vec<&ToneState> = logs.iter().filter_map(|l| l.last.as_ref()).collect();
    let t = states.first().map(|s| s.t);
    let aligned = t.is_some_and(|t| {
        states.len() >= 2
            && states.len() == logs.len()
            && states.iter().all(|s| (s.t - t).abs() <= 1e-9 * (1.0 + t.abs()))
    });
    if !aligned {
        for l in logs.iter_mut() {
            if let Some(s) = l.last.as_mut() {
                s.p_common.clear();
            }
        }
        return None;
    }
    let n = states.len();
    let mic = scale(states.iter().fold([0.0; 3], |a, s| add(a, s.mic)), 1.0 / n as f64);
    let mut out = Combined { mic, rotors: n, p_sig: 0.0, rms: vec![0.0; harmonics] };
    for l in logs.iter_mut() {
        let Some(s) = l.last.as_mut() else { continue };
        s.p_common = s.src.harmonics(s.omega, mic, s.p.len(), s.floor.as_ref());
        out.p_sig += signal(&s.p_common, 0.0);
    }
    for (m, rms) in out.rms.iter_mut().enumerate() {
        // lines (frequency, amplitude) of harmonic m of the rotors that turn
        let mut lines: Vec<(f64, C64)> = logs
            .iter()
            .filter_map(|l| l.last.as_ref())
            .filter(|s| s.omega.abs() > 1e-6 && s.p_common.len() > m)
            .map(|s| ((m + 1) as f64 * s.src.blades.max(1) as f64 * s.omega.abs() / (2.0 * PI), s.p_common[m]))
            .collect();
        lines.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut power, mut i) = (0.0, 0);
        while i < lines.len() {
            let (f0, mut sum) = lines[i];
            i += 1;
            while i < lines.len() && lines[i].0 <= f0 * (1.0 + COHERENT_TOL) {
                sum += lines[i].1;
                i += 1;
            }
            power += sum.norm_sqr() / 2.0;
        }
        *rms = power.sqrt();
    }
    Some(out)
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: [f64; 3]) -> [f64; 3] {
    let n = norm(a);
    if n > 0.0 { scale(a, 1.0 / n) } else { [0.0, 0.0, 1.0] }
}
/// A unit vector normal to the unit vector `a`.
fn normal_to(a: [f64; 3]) -> [f64; 3] {
    let t = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    unit(sub(t, scale(a, dot(t, a))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bessel_values() {
        assert!((bessel_j(0, 1.0) - 0.765_197_686_6).abs() < 1e-9);
        assert!((bessel_j(2, 3.0) - 0.486_091_260_6).abs() < 1e-9);
        assert!((bessel_j(10, 5.0) - 0.001_467_802_647).abs() < 1e-10);
    }

    /// The propeller example: 10 in two-blade propeller at 6000 rpm, thrust and torque of the CFD run,
    /// twelve annuli with an illustrative load distribution (checked against an independent Python calculation).
    fn example_rotor() -> (RotorSource, f64) {
        let (r_tip, r_hub, nb) = (0.127, 0.015, 12);
        let w = (r_tip - r_hub) / nb as f64;
        let (mut el, mut sum_s, mut sum_sr) = (vec![], 0.0, 0.0);
        let mut shape = vec![];
        for i in 0..nb {
            let r = r_hub + (i as f64 + 0.5) * w;
            let s = (r - r_hub) / (r_tip - r_hub);
            let chord = (0.025 + (0.012 - 0.025) * s) * (1.0 - 0.7 * s.powi(8)).max(0.3);
            let sh = chord * r * r * ((1.0 - s.powi(6)).max(0.0) + 1e-3).sqrt();
            sum_s += sh;
            sum_sr += sh * r;
            shape.push((r, chord, sh));
        }
        for (r, chord, sh) in shape {
            el.push(Element {
                r,
                thrust: 2.814 * sh / sum_s,
                ftan: -0.03244 * sh / sum_sr,
                volume: blade_volume(chord, 0.1, w),
            });
        }
        let rs = RotorSource {
            blades: 2,
            hub: [0.0; 3],
            axis: [1.0, 0.0, 0.0],
            ref_dir: [0.0, 1.0, 0.0],
            phase: 0.0,
            spin: 1.0,
            elems: el,
            c0: 343.0,
            rho0: 1.204,
        };
        (rs, 6000.0 * PI / 30.0)
    }

    fn obs(r: f64, theta_deg: f64) -> [f64; 3] {
        let t = theta_deg.to_radians();
        [r * t.cos(), r * t.sin(), 0.0]
    }

    #[test]
    fn far_field_matches_gutin_and_thickness() {
        // compact FW-H in the time domain at 100 m against the closed-form far field (independent Python calculation: 9e-6)
        // loading and thickness separately: their phase difference is 90° only up to O(1/kr) (0.1° here)
        let (rs, w) = example_rotor();
        let (mut lo, mut th) = (rs.clone(), rs.clone());
        for e in &mut lo.elems {
            e.volume = 0.0;
        }
        for e in &mut th.elems {
            e.thrust = 0.0;
            e.ftan = 0.0;
        }
        for part in [&lo, &th] {
            let p = part.harmonics(w, obs(100.0, 100.0), 4, None);
            let f = part.far_field(w, 100.0, 100f64.to_radians(), 4);
            for m in 0..4 {
                assert!((p[m].norm() / f[m] - 1.0).abs() < 1e-4, "harmonic {}: {} vs {}", m + 1, p[m].norm(), f[m]);
            }
        }
        let f = rs.far_field(w, 100.0, 100f64.to_radians(), 4);
        // independent Python values (peak Pa at 100 m): BPF1 loading 2.0103e-4, thickness 9.376e-5
        assert!((f[0] - 2.010305e-4f64.hypot(9.375932e-5)).abs() < 1e-8);
    }

    #[test]
    fn compact_rotor_reproduces_gutin() {
        // one element at 0.8 R without thickness: Gutin's lumped formula (57.56 dB at 1 m, 100°)
        let w = 6000.0 * PI / 30.0;
        let rs = RotorSource::compact(2, [0.0; 3], [1.0, 0.0, 0.0], 0.127, 2.814, 0.03244, 0.0, 343.0, 1.204);
        let g = gutin(2, w, 0.127, 2.814, 0.03244, 1.0, 100f64.to_radians(), 343.0, 4);
        let f = rs.far_field(w, 1.0, 100f64.to_radians(), 4);
        for m in 0..4 {
            assert!((f[m] / 2f64.sqrt() / g[m] - 1.0).abs() < 1e-12);
        }
        assert!((spl(g[0]) - 57.56).abs() < 0.01, "{}", spl(g[0]));
        // the time-domain model at 50 m approaches it as 1/(kr)
        let p = rs.harmonics(w, obs(50.0, 100.0), 1, None);
        assert!((p[0].norm() / 2f64.sqrt() * 50.0 / g[0] - 1.0).abs() < 2e-3);
    }

    #[test]
    fn spectral_convergence_and_near_field() {
        let (rs, w) = example_rotor();
        // 1 m: near-field terms raise BPF1 by 10 % over the far-field formula (Python calculation: ratio 1.1043, loading only)
        let mut lo = rs.clone();
        for e in &mut lo.elems {
            e.volume = 0.0;
        }
        let p = lo.harmonics(w, obs(1.0, 100.0), 2, None);
        let f = lo.far_field(w, 1.0, 100f64.to_radians(), 2);
        assert!((p[0].norm() / f[0] - 1.1043).abs() < 2e-3, "{}", p[0].norm() / f[0]);
        // on the axis the steady tones vanish (J_mB(0) = 0)
        let a = rs.harmonics(w, obs(1.0, 0.0), 2, None);
        assert!(a[0].norm() < 1e-12);
    }

    #[test]
    fn rigid_floor_doubles_pressure_on_it() {
        let (rs, w) = example_rotor();
        let mi = Mirror { point: [0.0, 0.0, -0.5], normal: [0.0, 0.0, 1.0], refl: 1.0 };
        let x = [0.2, 0.9, -0.5];
        let free = rs.harmonics(w, x, 3, None);
        let both = rs.harmonics(w, x, 3, Some(&mi));
        for m in 0..3 {
            assert!((both[m] - free[m] * 2.0).norm() < 1e-9 * free[m].norm().max(1e-300));
        }
    }

    #[test]
    fn equivalent_sources_reproduce_time_domain_field() {
        // complex field of the monopole rings against the compact FW-H (Python calculation: 1e-4 at 1 m, 3e-3 at 0.25 m)
        let (mut rs, w) = example_rotor();
        rs.phase = 0.3;
        for (x, tol) in [(obs(1.0, 100.0), 1e-3), (obs(1.0, 30.0), 1e-3), (obs(0.3, 60.0), 2e-3)] {
            let p = rs.harmonics(w, x, 4, None);
            for m in 1..=4 {
                let k = (m * rs.blades) as f64 * w / rs.c0;
                let q = monopole_field(&rs.equivalent_sources(w, m), k, x);
                assert!((q - p[m - 1]).norm() / p[m - 1].norm() < tol, "m {m} at {x:?}: {q} vs {}", p[m - 1]);
            }
        }
    }

    #[test]
    fn tone_synthesis_follows_the_blade_angle() {
        // constant speed: p(t) = Re Σ P_m e^{i m B Ω t} for harmonics taken at the blade position φ₀ = 0.7
        let (mut rs, w) = example_rotor();
        rs.phase = 0.7;
        let x = obs(1.0, 100.0);
        let knots: Vec<ToneKnot> = (0..40)
            .map(|k| {
                // the exchange at time t sees the blades turned through w·t from the start (azimuth 0)
                let t = k as f64 * 2.5e-4;
                let mut s = rs.clone();
                s.phase = w * t;
                let st = ToneState {
                    t,
                    src: s.clone(),
                    omega: w,
                    p: s.harmonics(w, x, 3, None),
                    mic: x,
                    floor: None,
                    p_common: vec![],
                };
                ToneKnot::from_state(&st)
            })
            .collect();
        let fs = 48_000.0;
        let y = synthesize_tones(&knots, rs.blades, fs, 20_000.0);
        assert!(y.len() > 400);
        // the same signal from the harmonics of the exchange at t = 0 (phase 0): p(t) = signal(P(0), B Ω t)
        let mut r0 = rs.clone();
        r0.phase = 0.0;
        let p0 = r0.harmonics(w, x, 3, None);
        for j in (0..y.len()).step_by(37) {
            let t = j as f64 / fs;
            let want = signal(&p0, rs.blades as f64 * w * t);
            assert!((y[j] as f64 - want).abs() < 2e-4 * p0[0].norm() + 1e-9, "t {t}: {} vs {want}", y[j]);
        }
    }

    #[test]
    fn tone_synthesis_of_a_rotor_turning_the_other_way() {
        // spin −1: the blades turn left-handed, azimuth φ = φ₀ − Ω t; the harmonics of the exchange at t = 0 still give
        // p(t) = Re Σ P_m e^{i m B Ω t}
        let (mut rs, w) = example_rotor();
        rs.spin = -1.0;
        let x = obs(1.0, 100.0);
        let phi0 = 0.7;
        let knots: Vec<ToneKnot> = (0..40)
            .map(|k| {
                let t = k as f64 * 2.5e-4;
                let mut s = rs.clone();
                s.phase = phi0 - w * t;
                let st = ToneState {
                    t,
                    src: s.clone(),
                    omega: -w,
                    p: s.harmonics(w, x, 3, None),
                    mic: x,
                    floor: None,
                    p_common: vec![],
                };
                ToneKnot::from_state(&st)
            })
            .collect();
        assert!(knots.iter().all(|k| k.w < 0.0));
        let fs = 48_000.0;
        let y = synthesize_tones(&knots, rs.blades, fs, 20_000.0);
        let mut r0 = rs.clone();
        r0.phase = phi0;
        let p0 = r0.harmonics(w, x, 3, None);
        for j in (0..y.len()).step_by(29) {
            let t = j as f64 / fs;
            let want = signal(&p0, rs.blades as f64 * w * t);
            assert!((y[j] as f64 - want).abs() < 2e-4 * p0[0].norm() + 1e-9, "t {t}: {} vs {want}", y[j]);
        }
    }

    #[test]
    fn tone_synthesis_through_a_reversal_keeps_the_phase() {
        // speed ramp Ω(t) = Ω₀ (1 − 2t/T) through zero: φ(t) = φ₀ + Ω₀ (t − t²/T) is a quadratic, which the cubic
        // Hermite interpolation of the knots reproduces; p = Re Σ Q̃_m e^{i m B φ} has no jump and no frequency fold
        let (b, w0, t_end) = (2usize, 400.0, 0.1);
        let q = [C64::new(1.0, 0.0), C64::new(0.0, 0.4)];
        let phi = |t: f64| 0.3 + w0 * (t - t * t / t_end);
        let knots: Vec<ToneKnot> = (0..=40)
            .map(|k| {
                let t = k as f64 * t_end / 40.0;
                ToneKnot { t, psi: phi(t), w: w0 * (1.0 - 2.0 * t / t_end), q: q.to_vec() }
            })
            .collect();
        let fs = 48_000.0;
        let y = synthesize_tones(&knots, b, fs, 20_000.0);
        let mut worst = 0.0f64;
        let mut step = 0.0f64;
        for (j, v) in y.iter().enumerate() {
            let t = j as f64 / fs;
            let want: f64 = q
                .iter()
                .enumerate()
                .map(|(m, a)| (a * C64::from_polar(1.0, (m + 1) as f64 * b as f64 * phi(t))).re)
                .sum();
            worst = worst.max((*v as f64 - want).abs());
            if j > 0 {
                step = step.max((*v as f64 - y[j - 1] as f64).abs());
            }
        }
        assert!(worst < 1e-5, "{worst}");
        // no sample-to-sample jump beyond what the fastest tone allows: Σ|Q_m|·m·B·Ω₀/fs
        assert!(step < 1.1 * (1.0 * 2.0 * w0 + 0.4 * 4.0 * w0) / fs, "{step}");
        // the speed passes through zero at T/2: the signal there is that of a standstill (no tone at the fold)
        let j = (0.5 * t_end * fs) as usize;
        assert!((y[j] as f64 - y[j + 1] as f64).abs() < 1e-3 * (1.0 + y[j].abs() as f64));
    }

    /// A mirror pair about the plane y = 0 (counter-rotating: spin +1 and −1, blade azimuth φ and −φ from the
    /// mirrored reference direction), microphone in the plane of symmetry; `shift` turns the second rotor by that angle.
    fn mirror_pair(shift: f64) -> (Vec<TonalLog>, f64) {
        let (mut a, w) = example_rotor();
        a.hub = [0.0, 0.3, 0.0];
        a.phase = 0.4;
        let mut b = a.clone();
        b.hub = [0.0, -0.3, 0.0];
        b.ref_dir = [0.0, -1.0, 0.0];
        b.spin = -1.0;
        b.phase = -0.4 + shift;
        let mic = [1.5, 0.0, 0.5];
        let logs = [(a, w), (b, -w)]
            .into_iter()
            .map(|(s, om)| {
                let mut l = TonalLog::default();
                let p = s.harmonics(om, mic, 4, None);
                l.record(ToneState { t: 0.0, src: s, omega: om, p, mic, floor: None, p_common: vec![] });
                l
            })
            .collect();
        (logs, w)
    }

    #[test]
    fn two_identical_rotors_add_coherently() {
        // in phase: +6.02 dB on every harmonic; half a blade passing period apart (shift π/B): the odd harmonics cancel,
        // the even ones are +6.02 dB again
        let (mut logs, _) = mirror_pair(0.0);
        let one: Vec<f64> = rms(&logs[0].last.as_ref().unwrap().p);
        let mut refs: Vec<&mut TonalLog> = logs.iter_mut().collect();
        let c = combine_tones(&mut refs, 4).unwrap();
        assert_eq!(c.rotors, 2);
        for m in 0..4 {
            assert!(
                (spl(c.rms[m]) - spl(one[m]) - 6.0206).abs() < 1e-3,
                "harmonic {}: {} vs {}",
                m + 1,
                spl(c.rms[m]),
                spl(one[m])
            );
        }
        let (mut logs, _) = mirror_pair(PI / 2.0);
        let one: Vec<f64> = rms(&logs[0].last.as_ref().unwrap().p);
        let mut refs: Vec<&mut TonalLog> = logs.iter_mut().collect();
        let c = combine_tones(&mut refs, 4).unwrap();
        for m in 0..4 {
            if m % 2 == 0 {
                assert!(c.rms[m] < 1e-6 * one[m], "odd harmonic {}: {}", m + 1, c.rms[m] / one[m]);
            } else {
                assert!((spl(c.rms[m]) - spl(one[m]) - 6.0206).abs() < 1e-3, "even harmonic {}", m + 1);
            }
        }
        // the combined time signal is the sum of the rotors' signals
        let l = &logs[1].last.as_ref().unwrap();
        assert!(
            (c.p_sig - signal(&logs[0].last.as_ref().unwrap().p_common, 0.0) - signal(&l.p_common, 0.0)).abs() < 1e-15
        );
    }

    #[test]
    fn rotors_at_different_speeds_add_in_power() {
        let (mut logs, w) = mirror_pair(0.0);
        // the second rotor 30 % faster: its lines are 30 % away, no interference
        let mic = [1.5, 0.0, 0.5];
        {
            let st = logs[1].last.as_mut().unwrap();
            st.omega = -1.3 * w;
            st.p = st.src.harmonics(1.3 * w, mic, 4, None);
        }
        let (own_a, own_b) = (rms(&logs[0].last.as_ref().unwrap().p), rms(&logs[1].last.as_ref().unwrap().p));
        let mut refs: Vec<&mut TonalLog> = logs.iter_mut().collect();
        let c = combine_tones(&mut refs, 4).unwrap();
        for m in 0..4 {
            assert!((c.rms[m] - own_a[m].hypot(own_b[m])).abs() < 1e-12 * c.rms[m].max(1e-300), "harmonic {}", m + 1);
        }
    }

    #[test]
    fn signal_is_the_sum_of_harmonics() {
        let p = [C64::new(1.0, 0.0), C64::new(0.0, 0.5)];
        let psi = 0.4f64;
        assert!((signal(&p, psi) - (psi.cos() - 0.5 * (2.0 * psi).sin())).abs() < 1e-15);
        assert!((rms(&p)[0] - 1.0 / 2f64.sqrt()).abs() < 1e-15);
    }
}
