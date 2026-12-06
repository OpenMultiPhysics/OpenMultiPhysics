//! Compressible multi-species Euler equations on the nozzle grid: cell-centred finite volumes, conserved
//! variables (ρY_k, ρu, ρv, ρw, ρE) with E = e(T, Y) + |u|²/2 (thermally perfect mixture, NASA polynomials
//! of the mechanism, energies including the heats of formation).
//!
//! * Reconstruction (MUSCL): weighted least-squares gradients of (ρ, u, v, w, p, Y_k) from the face
//!   neighbours and the Venkatakrishnan limiter (Venkatakrishnan 1995, AIAA J. 33(12)) with ε² = (K h/r_t)³ S²;
//!   reconstructed mass fractions are clamped to their range over the cell and its neighbours (no partial
//!   density turns negative)
//!   (S: the range of the variable in the domain, K = 3), so that smooth extrema keep second order; boundary
//!   faces are not limiter constraints (a slip wall must see the one-sided extrapolation of the interior, else
//!   the reconstruction is first order there). Face states are kept positive (ρ, p) and the mass fractions in
//!   [0, 1].
//! * Fluxes: HLLC with Einfeldt's wave-speed estimates (Toro 2009, Riemann Solvers and Numerical Methods for Fluid
//!   Dynamics, §10.4–10.6; species as passive scalars of the contact), switched to HLLE (Einfeldt 1988) on the
//!   faces of cells next to a strong pressure jump: HLLE does not form the carbuncle of a grid-aligned strong
//!   shock (Quirk 1994) and keeps ρ and e positive.
//! * Boundaries: subsonic inflow from the chamber stagnation state (p₀, T₀, Y₀: static pressure from the
//!   interior, frozen isentrope, total enthalpy), slip wall (mirror of the reconstructed face state), exit
//!   plane (the interior state while the back pressure is below the normal-shock pressure of the mass-flux-
//!   weighted exit state, as in the quasi-1D model: the shocks of an over-expanded plume stand outside; else
//!   subsonic outflow at the back pressure and backflow from the ambient at rest), wedge sides
//!   (pressure only).
//! * Time: SSP-RK2 (Shu & Osher 1988) with Δt = CFL · min 2V / Σ_f (|u·A_f| + c|A_f|); a step that gives a
//!   negative density or internal energy is repeated at first order in four sub-steps.

use super::grid::{lsq_apply, Bc, Grid, V3, BND, IDX, NBR};
use super::grid::{add, cross, dot, norm, scale, sub};
use crate::gas::thermo::{Mech, Mix, RU};
use rayon::prelude::*;
use std::sync::Arc;

/// Limiter constant K of Venkatakrishnan's ε² = (K h / L)³ S².
const K_VENKAT: f64 = 3.0;
/// Cap ε' of the limiter threshold, ε² ≤ ε'² S² (Wang 1996, AIAA 96-2091: ε = ε' times the variable's scale): on
/// coarse cells (K h / L)³ alone leaves the limiter nearly off and a captured normal shock does not settle.
const LIM_CAP: f64 = 0.05;
/// Cells next to a pressure ratio above 1 + this use HLLE.
const SHOCK_JUMP: f64 = 0.5;
/// Double flux: faces across which the element composition jumps by more than this fraction mark a contact
/// between different gases (shifting equilibrium changes the species, not the elements); the cells within two
/// cells of it use their frozen equation of state.
const DF_JUMP: f64 = 1e-3;
/// Reference temperature of the species energies ε_k of the frozen equation of state [K].
const T_EPS: f64 = 298.15;

/// Floating-point emulation and number formats (development switch for precision studies,
/// docs/design/nozzle_fv_mixed_precision.md §8, §14): with `work` the arithmetic stays f64, but the results a GPU
/// kernel would store are rounded to f32 — the primitive variables, gradients and limiters, face states, fluxes,
/// residuals and Courant limits — and with `state` also the conserved variables after every update. With `fixed`
/// the conserved state is held as scaled integers ([`Fixed`]). Selected once per solver by the environment
/// variable `OMP_NOZZLE_PREC`: `f32` (work and state), `mixed` (work only: f32 arithmetic with a double-length
/// state), `fixed` (integer cell amounts, f64 arithmetic); unset or anything else: off, and the solver is
/// bit-identical to the plain f64 code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prec {
    pub work: bool,
    pub state: bool,
    pub fixed: bool,
    /// development: the scheme before the fixes of docs/design/nozzle_fv_mixed_precision.md §14 (environment
    /// variable `OMP_NOZZLE_OLD` = `face`, `limiter` or `both`), to attribute changes of results to them
    pub old_face: bool,
    pub old_limiter: bool,
}

impl Prec {
    fn from_env() -> Prec {
        let p = match std::env::var("OMP_NOZZLE_PREC").as_deref() {
            Ok("f32") => Prec { work: true, state: true, ..Prec::default() },
            Ok("mixed") => Prec { work: true, ..Prec::default() },
            Ok("fixed") => Prec { fixed: true, ..Prec::default() },
            _ => Prec::default(),
        };
        let mut p = p;
        match std::env::var("OMP_NOZZLE_OLD").as_deref() {
            Ok("face") => p.old_face = true,
            Ok("limiter") => p.old_limiter = true,
            Ok("both") => (p.old_face, p.old_limiter) = (true, true),
            _ => {}
        }
        if p.old_face || p.old_limiter {
            static OLD: std::sync::Once = std::sync::Once::new();
            OLD.call_once(|| eprintln!("nozzle_fv: OMP_NOZZLE_OLD: face rule {}, limiter threshold {}", if p.old_face { "old" } else { "new" }, if p.old_limiter { "old" } else { "new" }));
        }
        if p.work || p.fixed {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                if p.fixed {
                    eprintln!("nozzle_fv: OMP_NOZZLE_PREC=fixed: scaled-integer conserved state (i64 cell amounts)")
                } else {
                    eprintln!("nozzle_fv: OMP_NOZZLE_PREC emulation on (work f32, state {})", if p.state { "f32" } else { "f64" })
                }
            });
        }
        p
    }
    /// Newton tolerance of the temperature recovery: 1e-9 relative is below the f32 resolution.
    #[inline]
    fn t_tol(self) -> f64 {
        if self.work {
            1e-5
        } else {
            1e-9
        }
    }
}

/// The constants and thresholds of the scheme, for the development dump of a run (`dump.rs`): another
/// implementation of the solver reproduces it from these values and the formulas named here.
pub fn scheme_constants() -> serde_json::Value {
    use serde_json::{json, Map, Value};
    let mut m = Map::new();
    let mut put = |k: &str, v: Value| {
        m.insert(k.into(), v);
    };
    put("K_VENKAT", json!(K_VENKAT));
    put("SHOCK_JUMP", json!(SHOCK_JUMP));
    put("DF_JUMP", json!(DF_JUMP));
    put("T_EPS", json!(T_EPS));
    put("T_FLOOR", json!(T_FLOOR));
    put("T_MAX", json!(T_MAX));
    put("MAX_NB", json!(MAX_NB));
    put("LIM_CAP", json!(LIM_CAP));
    put(
        "limiter",
        json!({
            "kind": "venkatakrishnan",
            "eps2": "min((K_VENKAT * h_c / l_ref)^3, LIM_CAP^2) * S_v,c^2",
            "S": "the cell's own scale: rho_c for rho, c_c (cell sound speed) for u, v, w, p_c for p, 0.2 for Y_k (no global ranges)",
            "psi": "(d1^2 + eps2 + 2 d1 d2) / (d1^2 + 2 d2^2 + d1 d2 + eps2), d2 = grad . (x_f - x_c), d1 = max - q_c (d2 > 0) or min - q_c; faces with |d2| < 1e-300 skipped; phi = clamp(min psi, 0, 1)",
            "faces": "interior faces; boundary faces except wedge sides only in shock cells",
            "lsq": "grad = lsq_inv * sum_o (x_o - x_c)/|x_o - x_c|^2 (q_o - q_c) over the interior neighbours",
        }),
    );
    put("shock_sensor", json!("max over interior neighbours |p_o - p_c| / min(p_o, p_c) > SHOCK_JUMP: HLLE on all faces of the cell"));
    put(
        "face_state",
        json!({
            "reconstruct": "q_f = q_c + phi grad . (x_f - x_c) for rho, u, v, w, p, Y_k",
            "fallback": "unless rho_f > 0.3 rho_c and p_f > 0.3 p_c and |v_f - v_c|^2 <= c_c^2: rho, p, v of the cell",
            "y": "clamp to [min, max] of the cell and its interior neighbours, then to [0, 1], divided by the sum (cell Y if the sum is 0)",
            "thermo": "the face mixture of the face mass fractions (Mech::rp_state: R = RU sum Y_k inv_w_k, T = p/(rho R), the coefficients of T's interval summed over the species, e = h - R T, gamma = cp/(cp - R)); when the face mass fractions equal the cell's exactly, the cell's Mix (same values up to round-off, cheaper); c = sqrt(gamma p / rho)",
        }),
    );
    put(
        "riemann",
        json!({
            "vacuum_rho": 1e-12,
            "speeds": "Einfeldt (Toro 2009 eqs. 10.51-10.53)",
            "hlle_when": "interior faces: first order or a shock cell on either side; boundary faces: first order",
            "hlle_den_min": 1e-300,
            "hlle_width_min": 1e-12,
        }),
    );
    put("wall_flux", json!("momentum only, p* = max(p - rho (S_L - u_n) u_n, 0), S_L = -|u_n| - c"));
    put(
        "newton",
        json!({"iters": 12, "tol": 1e-9, "tol_prec_emulation": 1e-5, "guess_clamp": [T_FLOOR, 9000.0], "step_clamp": "[0.5 T, 2 T] then [T_FLOOR, T_MAX]", "cv_min": 50.0, "residual": "|e(T) - e| <= 1e-6 (|e| + c_v T)", "bisection_iters": 60}),
    );
    put("retry", json!("a step with a non-physical state is repeated at first order (HLLE everywhere) in 4 sub-steps"));
    put("cfl", json!("dt = cfl * min_c 2 V / sum_f (|v . A_f| + c |A_f|) over the non-wedge faces"));
    Value::Object(m)
}

/// x rounded to f32 when `on` (else unchanged).
#[inline(always)]
fn q32(on: bool, x: f64) -> f64 {
    if on {
        x as f32 as f64
    } else {
        x
    }
}

#[inline(always)]
fn q32v(on: bool, v: V3) -> V3 {
    [q32(on, v[0]), q32(on, v[1]), q32(on, v[2])]
}

/// Headroom of the integer amounts over the bound of the cell mass (see [`Fixed::new`]): 2^8.
const FIX_HEADROOM: f64 = 256.0;
/// Lowest density bound of the scale [kg/m³]: above any rocket chamber and cold-gas state the solver meets, so that
/// a start-up that fills a near-vacuum domain cannot overflow.
const FIX_RHO_MIN: f64 = 10.0;
/// Bits of the largest amount: |M| ≤ 2^62 (one bit spare against overflow of a sum of increments).
const FIX_BITS: i32 = 62;
/// Momentum and energy scales relative to the mass scale: |u| < 2^15 m/s (above the speed cap) and
/// |E| < 2^28 J/kg (heats of formation plus the kinetic energy at the speed cap), so that every amount fits.
const FIX_P: f64 = 32768.0;
const FIX_E: f64 = 268435456.0;

/// Scaled-integer conserved state (`OMP_NOZZLE_PREC=fixed`): the cell AMOUNTS M_v = round(U_v V / s_v) as i64,
/// with one power-of-two scale for all species (exact cell and domain masses), one for the momentum and one for
/// the (signed) energy. Fluxes and thermodynamics stay f64; every face's flux is rounded once per stage to an
/// integer increment that is subtracted from the owner and added to the neighbour, and the update is the Heun
/// form of SSP-RK2, M = M⁰ + Σ round(Δt/2 (F⁰ + F¹)/s), so mass, species and (outside the double-flux, cap and
/// floor cells) energy are conserved exactly, independent of the summation order.
struct Fixed {
    /// scale of every conserved variable [kg], [kg m/s], [J] per unit
    s: Vec<f64>,
    m: Vec<i64>,
    m0: Vec<i64>,
    /// face fluxes of stage 1 (interior nf × (nv + 1), boundary nb × nv)
    ff0: Vec<f64>,
    fb0: Vec<f64>,
    /// integer increments of the current stage
    fi: Vec<i64>,
    bi: Vec<i64>,
    /// exact totals (units of the scales): species amount and energy that entered through the boundary faces,
    /// and the energy and mass changed in the cells by caps, floors, double-flux re-synchronization and
    /// composition steps
    bnd_m: i128,
    bnd_e: i128,
    mod_m: i128,
    mod_e: i128,
    /// domain amounts at the start
    m_start: i128,
    e_start: i128,
    /// an amount or increment left the integer range (the run stops)
    overflow: bool,
}

/// Integer amount of a value (f64 round half away from zero); None outside ±2^62.
#[inline]
fn fix_round(x: f64) -> Option<i64> {
    let r = x.round();
    if r.abs() < 4.611_686_018_427_388e18 {
        Some(r as i64)
    } else {
        None
    }
}

impl Fixed {
    /// Scales from a bound of the cell mass: the largest cell volume times the largest of the densities of the
    /// field, of the chamber stagnation state `rho_in`, of the ambient `rho_amb` and [`FIX_RHO_MIN`], with the
    /// headroom 2^8; independent of the initial field, so a domain that starts near vacuum and fills does not
    /// overflow (the price: a few bits of resolution in the largest cells).
    fn new(s: &Solver, rho_in: f64, rho_amb: f64) -> Fixed {
        let (ns, nv) = (s.ns, s.nv);
        let nc = s.g.nc;
        let rho_field = (0..nc).map(|c| s.u[c * nv..c * nv + ns].iter().sum::<f64>()).fold(0.0, f64::max);
        let v_max = s.g.vol.iter().fold(0.0, |a: f64, b| a.max(*b));
        let rho_b = rho_field.max(rho_in).max(rho_amb).max(FIX_RHO_MIN);
        let mmax = (rho_b * v_max).max(1e-300);
        let sm = (mmax * FIX_HEADROOM / 2f64.powi(FIX_BITS)).log2().ceil().exp2();
        let mut sc = vec![sm; nv];
        for d in 0..3 {
            sc[ns + d] = sm * FIX_P;
        }
        sc[ns + 3] = sm * FIX_E;
        let mut overflow = false;
        let m: Vec<i64> = (0..nc * nv)
            .map(|i| {
                fix_round(s.u[i] * s.g.vol[i / nv] / sc[i % nv]).unwrap_or_else(|| {
                    overflow = true;
                    0
                })
            })
            .collect();
        let m_start = (0..nc).map(|c| m[c * nv..c * nv + ns].iter().map(|x| *x as i128).sum::<i128>()).sum();
        let e_start = (0..nc).map(|c| m[c * nv + ns + 3] as i128).sum();
        Fixed {
            s: sc,
            m0: m.clone(),
            m,
            ff0: vec![],
            fb0: vec![],
            fi: vec![0; s.ff.len()],
            bi: vec![0; s.fb.len()],
            bnd_m: 0,
            bnd_e: 0,
            mod_m: 0,
            mod_e: 0,
            m_start,
            e_start,
            overflow,
        }
    }

    /// New integer amounts of a cell whose conserved values `u` were changed outside the flux update (clip,
    /// caps, floor, double-flux re-synchronization, composition step): only the changed entries are rounded
    /// again; the species keep the cell's integer mass exactly when only the composition changed (the
    /// remainder goes to the largest species). Returns the change of the (mass, energy) amounts, or None on
    /// overflow.
    fn pull(sc: &[f64], ns: usize, vol: f64, u: &[f64], before: &[f64], m: &mut [i64], keep_mass: bool) -> Option<(i128, i128)> {
        let nv = m.len();
        let m_old: i128 = m[..ns].iter().map(|x| *x as i128).sum();
        let e_old = m[nv - 1];
        let mut sp = false;
        for k in 0..nv {
            if u[k] != before[k] {
                m[k] = fix_round(u[k] * vol / sc[k])?;
                sp |= k < ns;
            }
        }
        if sp && keep_mass {
            let m_new: i128 = m[..ns].iter().map(|x| *x as i128).sum();
            let kmax = (0..ns).max_by_key(|k| m[*k]).unwrap_or(0);
            m[kmax] += (m_old - m_new) as i64;
        }
        let m_new: i128 = m[..ns].iter().map(|x| *x as i128).sum();
        Some((m_new - m_old, (m[nv - 1] - e_old) as i128))
    }
}

/// Chamber (stagnation) state of the inflow.
#[derive(Clone, Debug)]
pub struct Inflow {
    pub p0: f64,
    pub t0: f64,
    pub y: Vec<f64>,
    pub mix: Mix,
    pub h0: f64,
    pub rho0: f64,
}

impl Inflow {
    pub fn new(mech: &Mech, p0: f64, t0: f64, y: &[f64]) -> Inflow {
        let mix = mech.mix(y);
        Inflow { p0, t0, y: y.to_vec(), mix, h0: mix.h(t0), rho0: p0 / (mix.r * t0) }
    }
}

/// Ambient behind the exit plane: back pressure with a cosine asymmetry p_b (1 + δ cos φ), φ the azimuth from
/// the unit transverse direction `dir` (nozzle frame).
#[derive(Clone, Debug)]
pub struct Ambient {
    pub p: f64,
    pub t: f64,
    pub y: Vec<f64>,
    pub asym: f64,
    pub dir: V3,
    /// the back pressure exceeds the pressure behind a normal shock at the mass-flux-weighted exit state: the exit
    /// faces take the back pressure (supersonic faces the Rankine–Hugoniot state behind the shock that the jump to
    /// the back pressure sends upstream, which pushes a shock into the nozzle); else all exit faces are outflows
    /// of their interior state
    pub push: bool,
    /// velocity of the ambient (external region: far field and initial state) in the nozzle frame [m/s]
    pub vel: V3,
}

/// Boundary integrals of a study step (time integrals; divided by the step length for the means).
#[derive(Clone, Debug, Default)]
pub struct Acc {
    pub t: f64,
    /// mass into the domain at the inlet, out at the exit [kg]
    pub m_in: f64,
    pub m_out: f64,
    /// total enthalpy and species out at the exit [J], [kg]
    pub h_out: f64,
    pub y_out: Vec<f64>,
    /// momentum flux out through the inlet and wall faces (force of the gas on the hardware) [N·s] and its
    /// moment about the frame origin [N·m·s]
    pub force: V3,
    pub moment: V3,
    /// momentum flux out through the exit plane [N·s]
    pub exit: V3,
    /// mass, total enthalpy and species out through the far field of the external region (net) [kg], [J], [kg]
    pub m_far: f64,
    pub h_far: f64,
    pub y_far: Vec<f64>,
    pub steps: usize,
    pub retries: usize,
}

/// Face state with its thermodynamics.
#[derive(Clone, Copy)]
struct St {
    rho: f64,
    v: V3,
    p: f64,
    /// specific internal energy [J/kg]
    e: f64,
    c: f64,
}

/// Mixture of the normalized mass fractions `y` at density and pressure: (e, c, T).
#[inline]
fn thermo_rp(mech: &Mech, y: &[f64], rho: f64, p: f64) -> (f64, f64, f64, Mix) {
    let mix = mech.mix(y);
    let t = p / (rho * mix.r);
    let g = mix.gamma(t);
    (mix.e(t), (g * p / rho).max(1e-12).sqrt(), t, mix)
}

/// HLLC / HLLE flux through a face of unit normal n and area `a` (times the area) into `out`
/// (ns species, 3 momentum, energy).
#[allow(clippy::too_many_arguments)]
fn riemann(l: &St, yl: &[f64], r: &St, yr: &[f64], n: V3, a: f64, hlle: bool, out: &mut [f64]) {
    let ns = yl.len();
    // vacuum on both sides (near the far field of an under-expanded plume): no flux but the pressure
    if !(l.rho > 1e-12 && r.rho > 1e-12) || !(l.c.is_finite() && r.c.is_finite()) {
        out.iter_mut().for_each(|x| *x = 0.0);
        let pm = 0.5 * (l.p.max(0.0) + r.p.max(0.0));
        for d in 0..3 {
            out[ns + d] = a * pm * n[d];
        }
        return;
    }
    let (unl, unr) = (dot(l.v, n), dot(r.v, n));
    let el = l.rho * (l.e + 0.5 * dot(l.v, l.v));
    let er = r.rho * (r.e + 0.5 * dot(r.v, r.v));
    // Einfeldt's estimates (Einfeldt 1988; Toro 2009, eqs. 10.51–10.53): positively conservative
    let (ql, qr) = (l.rho.sqrt(), r.rho.sqrt());
    let ut = (ql * unl + qr * unr) / (ql + qr);
    let eta2 = 0.5 * ql * qr / ((ql + qr) * (ql + qr));
    let dt = ((ql * l.c * l.c + qr * r.c * r.c) / (ql + qr) + eta2 * (unr - unl) * (unr - unl)).sqrt();
    let sl = (unl - l.c).min(ut - dt);
    let sr = (unr + r.c).max(ut + dt);
    if sl >= 0.0 || sr <= 0.0 {
        // supersonic: upwind flux
        let (s, y, un, ee) = if sl >= 0.0 { (l, yl, unl, el) } else { (r, yr, unr, er) };
        let m = s.rho * un;
        for k in 0..ns {
            out[k] = a * m * y[k];
        }
        for d in 0..3 {
            out[ns + d] = a * (m * s.v[d] + s.p * n[d]);
        }
        out[ns + 3] = a * (ee + s.p) * un;
        return;
    }
    let den = l.rho * (sl - unl) - r.rho * (sr - unr);
    if hlle || !(den.abs() > 1e-300) {
        let w = 1.0 / (sr - sl).max(1e-12);
        let (ml, mr) = (l.rho * unl, r.rho * unr);
        for k in 0..ns {
            out[k] = a * w * (sr * ml * yl[k] - sl * mr * yr[k] + sl * sr * (r.rho * yr[k] - l.rho * yl[k]));
        }
        for d in 0..3 {
            let fl = ml * l.v[d] + l.p * n[d];
            let fr = mr * r.v[d] + r.p * n[d];
            out[ns + d] = a * w * (sr * fl - sl * fr + sl * sr * (r.rho * r.v[d] - l.rho * l.v[d]));
        }
        out[ns + 3] = a * w * (sr * (el + l.p) * unl - sl * (er + r.p) * unr + sl * sr * (er - el));
        return;
    }
    let sm = (r.p - l.p + l.rho * unl * (sl - unl) - r.rho * unr * (sr - unr)) / den;
    let (s, y, un, ee, sk) = if sm >= 0.0 { (l, yl, unl, el, sl) } else { (r, yr, unr, er, sr) };
    // F* = F + S (U* − U), U* = ρ (S − u)/(S − S*) [Y, u + (S* − u) n, E/ρ + (S* − u)(S* + p/(ρ(S − u)))]
    let m = s.rho * un;
    let f = s.rho * (sk - un) / (sk - sm);
    for k in 0..ns {
        out[k] = a * (m * y[k] + sk * (f * y[k] - s.rho * y[k]));
    }
    for d in 0..3 {
        let us = s.v[d] + (sm - un) * n[d];
        out[ns + d] = a * (m * s.v[d] + s.p * n[d] + sk * (f * us - s.rho * s.v[d]));
    }
    let es = f * (ee / s.rho + (sm - un) * (sm + s.p / (s.rho * (sk - un))));
    out[ns + 3] = a * ((ee + s.p) * un + sk * (es - ee));
}

/// Lowest temperature of the flow [K] (the NASA polynomials are extrapolated below their range, as in the
/// gas network; an expansion of the cold initial gas towards vacuum gets there in a start-up).
pub const T_FLOOR: f64 = 20.0;
/// Highest temperature of the flow [K]: above it a cell state counts as non-physical (the step is repeated at
/// first order). The NASA polynomials (ranges up to 3500–6000 K) are extrapolated up to here; far beyond,
/// c_p of the high-temperature fits turns negative.
pub const T_MAX: f64 = 8000.0;

/// Temperature with internal energy e (Newton, bisection fallback) and the specific heat c_p at it; None when e is
/// below e(T_FLOOR) or not finite. One evaluation of (e, c_p) per Newton iteration.
#[inline]
fn t_of_e(mix: &Mix, e: f64, guess: f64, tol: f64) -> Option<(f64, f64)> {
    if !e.is_finite() {
        return None;
    }
    let mut t = guess.clamp(T_FLOOR, 9000.0);
    let (mut et, mut cpt) = mix.e_cp(t);
    for _ in 0..12 {
        let f = et - e;
        let d = (cpt - mix.r).max(50.0);
        let tn = (t - f / d).clamp(0.5 * t, 2.0 * t).clamp(T_FLOOR, T_MAX);
        let (en, cpn) = mix.e_cp(tn);
        if (tn - t).abs() < tol * t {
            if (en - e).abs() <= 1e-6 * (e.abs() + (cpn - mix.r) * tn) {
                return Some((tn, cpn));
            }
            break;
        }
        t = tn;
        et = en;
        cpt = cpn;
    }
    // bisection on [T_FLOOR, T_MAX]
    let (mut lo, mut hi) = (T_FLOOR, T_MAX);
    if mix.e(lo) > e || mix.e(hi) < e {
        return None;
    }
    for _ in 0..60 {
        let m = 0.5 * (lo + hi);
        if mix.e(m) > e {
            hi = m;
        } else {
            lo = m;
        }
    }
    let t = 0.5 * (lo + hi);
    Some((t, mix.cp(t)))
}

/// Largest number of interior neighbours and limiter faces of a cell.
const MAX_NB: usize = 24;
/// Fewest cells (or faces) per parallel task: a pass over a task shorter than this costs less than handing it out.
const MIN_LEN: usize = 48;

/// Boundary integrals are saved at the start of a step (see [`Solver::step`]) without allocating.
impl Acc {
    fn assign_from(&mut self, o: &Acc) {
        self.t = o.t;
        self.m_in = o.m_in;
        self.m_out = o.m_out;
        self.h_out = o.h_out;
        self.y_out.clone_from(&o.y_out);
        self.force = o.force;
        self.moment = o.moment;
        self.exit = o.exit;
        self.m_far = o.m_far;
        self.h_far = o.h_far;
        self.y_far.clone_from(&o.y_far);
        self.steps = o.steps;
        self.retries = o.retries;
    }
}

/// Shared read-only data of the per-cell primitive-variable recovery ([`PrimCtx::cell`]).
struct PrimCtx<'a> {
    mech: &'a Mech,
    g: &'a Grid,
    ns: usize,
    nq: usize,
    wedge: bool,
    frozen: bool,
    v_cap: f64,
    t_cap: f64,
    gs: &'a [f64],
    e0s: &'a [f64],
    df: &'a [bool],
    eps: &'a [f64],
    bad: &'a std::sync::atomic::AtomicUsize,
    floored: &'a std::sync::atomic::AtomicUsize,
    capped: &'a std::sync::atomic::AtomicUsize,
    /// floating-point emulation (development switch)
    prec: Prec,
}

/// The state of one cell that the primitive-variable recovery reads and writes.
struct CellRef<'a> {
    u: &'a mut [f64],
    rho: &'a mut f64,
    vel: &'a mut V3,
    p: &'a mut f64,
    t: &'a mut f64,
    c: &'a mut f64,
    y: &'a mut [f64],
    mx: &'a mut Mix,
    /// contiguous reconstructed variables (ρ, u, v, w, p, Y_k)
    pq: &'a mut [f64],
    /// 2V / Σ_f(|u·A_f| + c|A_f|) of the cell
    dtc: &'a mut f64,
}

/// 2V / Σ_f(|u·A_f| + c|A_f|) of cell c over its flux faces (the Courant limit of the cell without the CFL number).
#[inline]
fn cell_dt(g: &Grid, c: usize, v: V3, cs: f64) -> f64 {
    let mut lam = 0.0;
    for &e in &g.cf[g.cf_ptr[c] as usize..g.cf_ptr[c + 1] as usize] {
        let i = (e & IDX) as usize;
        let a = if e & BND != 0 {
            if g.b_kind[i] == Bc::Wedge {
                continue;
            }
            g.b_a[i]
        } else {
            g.f_a[i]
        };
        lam += dot(v, a).abs() + cs * norm(a);
    }
    2.0 * g.vol[c] / lam.max(1e-300)
}

impl PrimCtx<'_> {
    /// Primitive variables of one cell from its conserved ones (the non-physical states are counted in `bad`
    /// and false is returned, the cell's primitive state is then left as it was); `want_dt` also stores the
    /// cell's Courant limit.
    fn cell(&self, ci: usize, w: &mut CellRef<'_>, want_dt: bool) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let (ns, nq) = (self.ns, self.nq);
        let (u, y) = (&mut *w.u, &mut *w.y);
        let eps = self.eps;
        // negative partial densities (overshoots of the species fluxes) are zeroed and the positive ones
        // rescaled to the cell density, so that the mass is conserved
        let r: f64 = u[..ns].iter().sum();
        if u[..ns].iter().any(|x| *x < 0.0) && r > 0.0 {
            let pos: f64 = u[..ns].iter().filter(|x| **x > 0.0).sum();
            let mut de = 0.0;
            for k in 0..ns {
                let nk = if u[k] > 0.0 { u[k] * r / pos } else { 0.0 };
                de += eps[k] * (nk - u[k]);
                u[k] = nk;
            }
            if self.frozen && self.df[ci] {
                // a double-flux cell keeps its frozen pressure through the change of composition
                u[ns + 3] += de;
            }
        }
        if self.wedge {
            u[ns + 2] = 0.0;
        }
        if !(r > 0.0) || !r.is_finite() {
            self.bad.fetch_add(1, Relaxed);
            return false;
        }
        if !u[ns + 3].is_finite() {
            self.bad.fetch_add(1, Relaxed);
            return false;
        }
        let q = self.prec.work;
        for k in 0..ns {
            y[k] = q32(q, u[k] / r);
        }
        let mut v = [u[ns] / r, u[ns + 1] / r, u[ns + 2] / r];
        let mix = self.mech.mix(y);
        let (tt, pp, cs);
        if self.frozen && self.df[ci] {
            // double flux: the pressure from the cell's frozen equation of state of this step,
            // p = (γ* − 1)(ρe − ρe₀*), and T from the ideal-gas law
            let ey: f64 = (0..ns).map(|k| eps[k] * u[k]).sum();
            pp = (self.gs[ci] - 1.0) * (u[ns + 3] - 0.5 * r * dot(v, v) - r * self.e0s[ci] - ey);
            tt = pp / (r * mix.r);
            if !(pp > 0.0) || !(tt > T_FLOOR) || !(tt < T_MAX) {
                self.bad.fetch_add(1, Relaxed);
                return false;
            }
            cs = (mix.gamma(tt) * mix.r * tt).sqrt();
        } else {
            // caps of near-vacuum cells (momentum and energy over a vanishing density): the speed is held below
            // v_cap (kinetic energy moved to internal), the temperature below t_cap (energy removed); counted
            let vv = dot(v, v);
            if vv > self.v_cap * self.v_cap {
                v = scale(v, self.v_cap / vv.sqrt());
                for d in 0..3 {
                    u[ns + d] = r * v[d];
                }
                self.capped.fetch_add(1, Relaxed);
            }
            let ec = mix.e(self.t_cap);
            if u[ns + 3] / r - 0.5 * dot(v, v) > ec {
                u[ns + 3] = r * (ec + 0.5 * dot(v, v));
                self.capped.fetch_add(1, Relaxed);
            }
            let e = q32(q, u[ns + 3] / r - 0.5 * dot(v, v));
            let (t_new, cp) = match t_of_e(&mix, e, *w.t, self.prec.t_tol()) {
                Some(x) => x,
                None if e.is_finite() && e < mix.e(T_FLOOR) => {
                    // temperature floor (near-vacuum cells, where the internal energy is the small difference of
                    // total and kinetic energy): the total energy is kept and the velocity reduced so that the
                    // internal energy is that of T_FLOOR; without kinetic energy to spare, the gas is at rest at
                    // T_FLOOR (counted)
                    let ef = mix.e(T_FLOOR);
                    let ke = u[ns + 3] / r - ef;
                    let k0 = 0.5 * dot(v, v);
                    if ke > 0.0 && k0 > 0.0 {
                        v = scale(v, (ke / k0).sqrt());
                    } else {
                        v = [0.0; 3];
                        u[ns + 3] = r * ef;
                    }
                    for d in 0..3 {
                        u[ns + d] = r * v[d];
                    }
                    self.floored.fetch_add(1, Relaxed);
                    (T_FLOOR, mix.cp(T_FLOOR))
                }
                None => {
                    self.bad.fetch_add(1, Relaxed);
                    return false;
                }
            };
            tt = t_new;
            pp = r * mix.r * tt;
            cs = (cp / (cp - mix.r) * mix.r * tt).sqrt();
        }
        let (r, v, tt, pp, cs) = (q32(q, r), q32v(q, v), q32(q, tt), q32(q, pp), q32(q, cs));
        *w.rho = r;
        *w.vel = v;
        *w.t = tt;
        *w.p = pp;
        *w.c = cs;
        *w.mx = mix;
        let pq = &mut *w.pq;
        pq[0] = r;
        pq[1] = v[0];
        pq[2] = v[1];
        pq[3] = v[2];
        pq[4] = pp;
        pq[5..nq].copy_from_slice(&y[..ns]);
        if want_dt {
            *w.dtc = q32(q, cell_dt(self.g, ci, v, cs));
        }
        true
    }
}

/// Per-thread buffers of the gradient pass.
struct GradScratch {
    nb: Vec<(usize, V3, V3)>,
    bx: Vec<f64>,
    by: Vec<f64>,
    bz: Vec<f64>,
    qmin: Vec<f64>,
    qmax: Vec<f64>,
}

impl GradScratch {
    fn new(nq: usize) -> GradScratch {
        GradScratch { nb: Vec::with_capacity(MAX_NB), bx: vec![0.0; nq], by: vec![0.0; nq], bz: vec![0.0; nq], qmin: vec![0.0; nq], qmax: vec![0.0; nq] }
    }
}

pub struct Solver {
    pub g: Grid,
    pub mech: Arc<Mech>,
    pub ns: usize,
    /// conserved variables per cell: ρY_k (ns), ρu, ρv, ρw, ρE
    pub nv: usize,
    /// reconstructed variables: ρ, u, v, w, p, Y_k
    nq: usize,
    pub u: Vec<f64>,
    pub rho: Vec<f64>,
    pub vel: Vec<V3>,
    pub p: Vec<f64>,
    pub t: Vec<f64>,
    pub c: Vec<f64>,
    pub y: Vec<f64>,
    /// the reconstructed variables of every cell contiguously (nc × nq: ρ, u, v, w, p, Y_k), a copy of the
    /// fields above made by [`Solver::prim`]
    pq: Vec<f64>,
    /// 2V / Σ_f(|u·A_f| + c|A_f|) of every cell for the current state, made by [`Solver::prim`]
    dtc: Vec<f64>,
    /// mixture of every cell (its composition)
    mix: Vec<Mix>,
    grad: Vec<V3>,
    phi: Vec<f64>,
    /// range (min, max) of every mass fraction over each cell and its neighbours (nc × ns × 2)
    ybound: Vec<f64>,
    shock: Vec<bool>,
    ff: Vec<f64>,
    fb: Vec<f64>,
    u0: Vec<f64>,
    /// temperature and boundary integrals at the start of a step (restored when the step is repeated)
    t_save: Vec<f64>,
    acc_save: Acc,
    pub cfl: f64,
    /// length scale of the limiter threshold (throat radius) [m]
    pub l_ref: f64,
    first_order: bool,
    /// double flux (Abgrall & Karni 2001): frozen γ* and e₀* of every cell for the current step
    /// (ρe = p/(γ* − 1) + ρe₀*), the cells that use them, and whether a step is under way
    gs: Vec<f64>,
    e0s: Vec<f64>,
    df: Vec<bool>,
    /// species energies ε_k = e_k(298.15 K) [J/kg] and element contents [kmol/kg] (rows: species)
    eps: Vec<f64>,
    elem: Vec<Vec<f64>>,
    in_step: bool,
    /// energy added by re-synchronizing the double-flux cells (cumulative, computed sector) [J] and the number
    /// of double-flux cell updates
    pub e_sync: f64,
    pub n_df: usize,
    /// double flux at contacts between gases (off by default: fully conservative everywhere)
    pub double_flux: bool,
    /// cells held at the temperature floor (cumulative)
    pub floored: usize,
    /// speed and temperature caps of near-vacuum cells (set from the chamber state) and the capped cell updates
    pub v_cap: f64,
    pub t_cap: f64,
    pub capped: usize,
    /// floating-point emulation (development switch for precision studies, [`Prec`]; off by default)
    pub prec: Prec,
    /// scaled-integer state (`Prec::fixed`), made at the first step
    fix: Option<Box<Fixed>>,
    /// thread pool scoped to the case's thread budget when smaller than the global rayon pool
    pool: Option<Arc<rayon::ThreadPool>>,
}

fn with_pool<R: Send>(pool: Option<&Arc<rayon::ThreadPool>>, f: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(p) if rayon::current_num_threads() > p.current_num_threads() => p.install(f),
        _ => f(),
    }
}

impl Solver {
    /// Uniform gas at rest.
    pub fn new(g: Grid, mech: Arc<Mech>, p: f64, t: f64, y: &[f64], cfl: f64, l_ref: f64) -> Solver {
        let ns = mech.n();
        let nv = ns + 4;
        let nq = ns + 5;
        let nc = g.nc;
        let nf = g.f_own.len();
        let nb = g.b_own.len();
        let budget = crate::run::thread_budget();
        let pool = if budget < rayon::current_num_threads() {
            rayon::ThreadPoolBuilder::new().num_threads(budget).build().ok().map(Arc::new)
        } else {
            None
        };
        let mut s = Solver {
            ns,
            nv,
            nq,
            u: vec![0.0; nc * nv],
            rho: vec![0.0; nc],
            vel: vec![[0.0; 3]; nc],
            p: vec![0.0; nc],
            t: vec![t; nc],
            c: vec![0.0; nc],
            y: vec![0.0; nc * ns],
            pq: vec![0.0; nc * nq],
            dtc: vec![f64::INFINITY; nc],
            mix: vec![mech.mix(y); nc],
            grad: vec![[0.0; 3]; nc * nq],
            phi: vec![1.0; nc * nq],
            ybound: vec![],
            shock: vec![false; nc],
            ff: vec![0.0; nf * (nv + 1)],
            fb: vec![0.0; nb * nv],
            u0: vec![],
            t_save: vec![],
            acc_save: Acc::default(),
            cfl,
            l_ref,
            first_order: false,
            gs: vec![1.4; nc],
            e0s: vec![0.0; nc],
            df: vec![false; nc],
            eps: (0..ns).map(|k| (mech.species[k].h_rt(T_EPS) - 1.0) * RU * T_EPS / mech.species[k].w).collect(),
            elem: {
                let mut names: Vec<String> = vec![];
                for sp in &mech.species {
                    for (e, _) in &sp.elems {
                        if !names.contains(e) {
                            names.push(e.clone());
                        }
                    }
                }
                mech.species.iter().map(|sp| names.iter().map(|e| sp.atoms(e) / sp.w).collect()).collect()
            },
            in_step: false,
            e_sync: 0.0,
            n_df: 0,
            double_flux: false,
            floored: 0,
            v_cap: 2.0e4,
            t_cap: 6000.0,
            capped: 0,
            prec: Prec::from_env(),
            fix: None,
            pool,
            g,
            mech,
        };
        for c in 0..nc {
            s.set_cell(c, p, t, [0.0; 3], y);
        }
        let _ = s.prim();
        s
    }

    /// Sets the state of a cell from (p, T, u, Y).
    pub fn set_cell(&mut self, c: usize, p: f64, t: f64, v: V3, y: &[f64]) {
        let mix = self.mech.mix(y);
        let rho = p / (mix.r * t);
        let nv = self.nv;
        let u = &mut self.u[c * nv..(c + 1) * nv];
        for k in 0..self.ns {
            u[k] = rho * y[k];
        }
        for d in 0..3 {
            u[self.ns + d] = rho * v[d];
        }
        u[self.ns + 3] = rho * (mix.e(t) + 0.5 * dot(v, v));
        self.t[c] = t;
    }

    /// Primitive variables from the conserved ones (and the Courant limit of every cell); the number of cells with
    /// a non-physical state.
    pub fn prim(&mut self) -> usize {
        let pool = self.pool.clone();
        with_pool(pool.as_ref(), || self.prim_inner())
    }

    fn prim_inner(&mut self) -> usize {
        let (ns, nv, nq) = (self.ns, self.nv, self.nq);
        let bad = std::sync::atomic::AtomicUsize::new(0);
        let floored = std::sync::atomic::AtomicUsize::new(0);
        let capped = std::sync::atomic::AtomicUsize::new(0);
        let ctx = PrimCtx {
            mech: &self.mech,
            g: &self.g,
            ns,
            nq,
            wedge: self.g.wedge,
            frozen: self.in_step,
            v_cap: self.v_cap,
            t_cap: self.t_cap,
            gs: &self.gs,
            e0s: &self.e0s,
            df: &self.df,
            eps: &self.eps,
            bad: &bad,
            floored: &floored,
            capped: &capped,
            prec: self.prec,
        };
        self.u
            .par_chunks_mut(nv)
            .zip(self.rho.par_iter_mut())
            .zip(self.vel.par_iter_mut())
            .zip(self.p.par_iter_mut())
            .zip(self.t.par_iter_mut())
            .zip(self.c.par_iter_mut())
            .zip(self.y.par_chunks_mut(ns))
            .zip(self.mix.par_iter_mut())
            .zip(self.pq.par_chunks_mut(nq))
            .zip(self.dtc.par_iter_mut())
            .enumerate()
            .with_min_len(MIN_LEN)
            .for_each(|(ci, (((((((((u, rho), vel), p), t), c), y), mx), pq), dtc))| {
                let mut w = CellRef { u, rho, vel, p, t, c, y, mx, pq, dtc };
                ctx.cell(ci, &mut w, true);
            });
        self.floored += floored.into_inner();
        self.capped += capped.into_inner();
        bad.into_inner()
    }

    /// Double flux (Abgrall & Karni 2001, J. Comput. Phys. 169; for thermally perfect mixtures Billet & Abgrall
    /// 2003, Comput. Fluids 32; Ma, Lv & Ihme 2017, J. Comput. Phys. 340): at the start of a step every cell gets
    /// the frozen equation of state ρe = p/(γ* − 1) + ρe₀* + Σ_k ε_k ρY_k of its state (γ* = c_p/c_v at T, ε_k the
    /// species energies at 298.15 K, e₀* = e − Σ ε_k Y_k − RT/(γ* − 1): the tangent of e(T) at fixed composition,
    /// linear in the conserved variables, so the heats of formation of the gas that flows in are carried exactly). Cells within two cells of a face where R jumps (a contact between
    /// different gases) keep it through the step: their pressure comes from it, and on each of their faces their
    /// energy flux is evaluated with it (the mass, momentum and species fluxes are shared). A moving contact then
    /// keeps uniform pressure and velocity; at the end of the step their energy is re-synchronized from (p, T, Y)
    /// (energy is not conserved there, the amount is counted). The other cells, and every face between two of
    /// them, are fully conservative.
    fn freeze(&mut self) {
        let g = &self.g;
        let nc = g.nc;
        if !self.double_flux {
            self.df.iter_mut().for_each(|d| *d = false);
            return;
        }
        let ns = self.ns;
        let (mix, t, y, eps, elem) = (&self.mix, &self.t, &self.y, &self.eps, &self.elem);
        self.gs.par_iter_mut().zip(self.e0s.par_iter_mut()).enumerate().for_each(|(c, (gs, e0))| {
            let m = &mix[c];
            let gam = m.gamma(t[c]);
            let ey: f64 = (0..ns).map(|k| eps[k] * y[c * ns + k]).sum();
            *gs = gam;
            *e0 = m.e(t[c]) - ey - m.r * t[c] / (gam - 1.0);
        });
        let ne = elem.first().map(|r| r.len()).unwrap_or(0);
        let b: Vec<Vec<f64>> = (0..nc).into_par_iter().map(|c| (0..ne).map(|j| (0..ns).map(|k| y[c * ns + k] * elem[k][j]).sum()).collect()).collect();
        let jump: Vec<bool> = (0..g.f_own.len())
            .into_par_iter()
            .map(|f| {
                let (bo, bn) = (&b[g.f_own[f] as usize], &b[g.f_nb[f] as usize]);
                let d: f64 = bo.iter().zip(bn).map(|(a, c)| (a - c).abs()).sum();
                let s: f64 = bo.iter().zip(bn).map(|(a, c)| a + c).sum();
                d > DF_JUMP * 0.5 * s
            })
            .collect();
        if !jump.iter().any(|j| *j) {
            self.df.iter_mut().for_each(|d| *d = false);
            return;
        }
        let near = |c: usize, mark: &dyn Fn(usize, usize) -> bool| -> bool {
            g.cf[g.cf_ptr[c] as usize..g.cf_ptr[c + 1] as usize].iter().any(|e| {
                if e & BND != 0 {
                    return false;
                }
                let f = (e & IDX) as usize;
                let o = if e & NBR != 0 { g.f_own[f] } else { g.f_nb[f] } as usize;
                mark(f, o)
            })
        };
        let mut df: Vec<bool> = (0..nc).into_par_iter().map(|c| near(c, &|f, _| jump[f])).collect();
        for _ in 0..2 {
            let prev = df.clone();
            df = (0..nc).into_par_iter().map(|c| prev[c] || near(c, &|_, o| prev[o])).collect();
        }
        self.n_df += df.iter().filter(|d| **d).count();
        self.df = df;
    }

    /// Least-squares gradients, Venkatakrishnan limiters and the shock sensor.
    fn gradients(&mut self) {
        let nq = self.nq;
        let nc = self.g.nc;
        // development (`OMP_NOZZLE_OLD`): the former threshold scale, the global ranges of the variables
        let old_lim = self.prec.old_limiter;
        let mut s_old = vec![0.0; if old_lim { nq } else { 0 }];
        if old_lim {
            let (mut lo, mut hi) = ([f64::INFINITY; 5], [f64::NEG_INFINITY; 5]);
            for row in self.pq.chunks_exact(nq) {
                for v in 0..5 {
                    lo[v] = lo[v].min(row[v]);
                    hi[v] = hi[v].max(row[v]);
                }
            }
            let cmax = self.c.iter().fold(0.0f64, |a, b| a.max(*b));
            s_old[0] = (hi[0] - lo[0]).max(1e-3 * hi[0]);
            for d in 1..4 {
                s_old[d] = cmax;
            }
            s_old[4] = (hi[4] - lo[4]).max(1e-3 * hi[4]);
            for v in 5..nq {
                s_old[v] = 0.2;
            }
        }
        let s_old = &s_old;
        let mut grad = std::mem::take(&mut self.grad);
        let mut phi = std::mem::take(&mut self.phi);
        let mut shock = std::mem::take(&mut self.shock);
        let first = self.first_order;
        let l_ref = self.l_ref;
        let ns = self.ns;
        let mut ybound = std::mem::take(&mut self.ybound);
        if ybound.len() != nc * 2 * ns {
            ybound = vec![0.0; nc * 2 * ns];
        }
        let this = &*self;
        let q = self.prec.work;
        grad.par_chunks_mut(nq)
            .zip(phi.par_chunks_mut(nq))
            .zip(shock.par_iter_mut())
            .zip(ybound.par_chunks_mut(2 * ns))
            .enumerate()
            .with_min_len(MIN_LEN)
            .for_each_init(
                || GradScratch::new(nq),
                |sc, (c, (((gr, ph), sh), yb))| {
                    let g = &this.g;
                    let pq = &this.pq;
                    let faces = &g.cf[g.cf_ptr[c] as usize..g.cf_ptr[c + 1] as usize];
                    let qc = &pq[c * nq..(c + 1) * nq];
                    // interior neighbours: cell, weighted offset w·d, face offset
                    sc.nb.clear();
                    let pc = qc[4];
                    let mut jump: f64 = 0.0;
                    for e in faces.iter().filter(|e| **e & BND == 0) {
                        if sc.nb.len() == MAX_NB {
                            break;
                        }
                        let f = (e & IDX) as usize;
                        let o = if e & NBR != 0 { g.f_own[f] } else { g.f_nb[f] } as usize;
                        let d = sub(g.cen[o], g.cen[c]);
                        sc.nb.push((o, scale(d, 1.0 / dot(d, d)), sub(g.f_c[f], g.cen[c])));
                        let po = pq[o * nq + 4];
                        jump = jump.max((po - pc).abs() / po.min(pc));
                    }
                    *sh = jump > SHOCK_JUMP;
                    // near a shock the boundary faces are limiter constraints too (an unlimited extrapolation to a wall
                    // there gives a spurious wall pressure)
                    let n_int = sc.nb.len();
                    if *sh {
                        for e in faces.iter().filter(|e| **e & BND != 0) {
                            if sc.nb.len() == MAX_NB {
                                break;
                            }
                            let f = (e & IDX) as usize;
                            if g.b_kind[f] != Bc::Wedge {
                                sc.nb.push((usize::MAX, [0.0; 3], sub(g.b_c[f], g.cen[c])));
                            }
                        }
                    }
                    if first {
                        ph.iter_mut().for_each(|x| *x = 0.0);
                        gr.iter_mut().for_each(|x| *x = [0.0; 3]);
                        for k in 0..ns {
                            let yc = qc[5 + k];
                            yb[2 * k] = yc;
                            yb[2 * k + 1] = yc;
                        }
                        return;
                    }
                    let GradScratch { nb, bx, by, bz, qmin, qmax } = sc;
                    let lim_faces = &nb[..];
                    let m = &g.lsq[c];
                    // Venkatakrishnan's threshold (K h / L)³, capped at ε'², times the square of the cell's own scale of
                    // each variable (ρ_c, c_c for the velocities, p_c, 0.2 for the mass fractions): the threshold is
                    // relative to the local state, so a shock at a low pressure (an internal shock in the bell, the
                    // plume) is limited as much as one in the chamber, and with the cap also on coarse cells
                    let eps_f = if old_lim { (K_VENKAT * g.h[c] / l_ref).powi(3) } else { (K_VENKAT * g.h[c] / l_ref).powi(3).min(LIM_CAP * LIM_CAP) };
                    let cc = this.c[c];
                    // right-hand sides Σ w d Δq and ranges of every variable, the neighbour rows read once
                    bx.iter_mut().for_each(|x| *x = 0.0);
                    by.iter_mut().for_each(|x| *x = 0.0);
                    bz.iter_mut().for_each(|x| *x = 0.0);
                    qmin.copy_from_slice(qc);
                    qmax.copy_from_slice(qc);
                    for (o, wd, _) in &lim_faces[..n_int] {
                        let qo = &pq[*o * nq..(*o + 1) * nq];
                        for v in 0..nq {
                            let dq = qo[v] - qc[v];
                            bx[v] += wd[0] * dq;
                            by[v] += wd[1] * dq;
                            bz[v] += wd[2] * dq;
                            let qn = qc[v] + dq;
                            qmin[v] = qmin[v].min(qn);
                            qmax[v] = qmax[v].max(qn);
                        }
                    }
                    for v in 0..nq {
                        let qcv = qc[v];
                        let gv = lsq_apply(m, [bx[v], by[v], bz[v]]);
                        let sv = if old_lim {
                            s_old[v]
                        } else {
                            match v {
                                0 => qcv,
                                1..=3 => cc,
                                4 => qcv,
                                _ => 0.2,
                            }
                        };
                        let e2 = eps_f * sv * sv;
                        let mut lim: f64 = 1.0;
                        for (_, _, df) in lim_faces {
                            let d2 = dot(gv, *df);
                            if d2.abs() < 1e-300 {
                                continue;
                            }
                            let d1 = if d2 > 0.0 { qmax[v] - qcv } else { qmin[v] - qcv };
                            let psi = (d1 * d1 + e2 + 2.0 * d1 * d2) / (d1 * d1 + 2.0 * d2 * d2 + d1 * d2 + e2);
                            lim = lim.min(psi);
                        }
                        gr[v] = q32v(q, gv);
                        ph[v] = q32(q, lim.clamp(0.0, 1.0));
                        if v >= 5 {
                            // range of the mass fraction over the cell and its neighbours (face values are clamped to it)
                            yb[2 * (v - 5)] = qmin[v];
                            yb[2 * (v - 5) + 1] = qmax[v];
                        }
                    }
                },
            );
        self.grad = grad;
        self.phi = phi;
        self.shock = shock;
        self.ybound = ybound;
    }

    /// Reconstructed state of cell c at point x (into `y`, normalized), positive.
    fn face_state(&self, c: usize, x: V3, y: &mut [f64]) -> St {
        let (ns, nq) = (self.ns, self.nq);
        let d = sub(x, self.g.cen[c]);
        let q = &self.pq[c * nq..(c + 1) * nq];
        let gr = &self.grad[c * nq..(c + 1) * nq];
        let ph = &self.phi[c * nq..(c + 1) * nq];
        let rec = |v: usize| q[v] + ph[v] * dot(gr[v], d);
        let (rho0, p0, vel0) = (q[0], q[4], [q[1], q[2], q[3]]);
        let mut rho = rec(0);
        let mut p = rec(4);
        let mut v = [rec(1), rec(2), rec(3)];
        let dv = sub(v, vel0);
        if !(rho > 0.3 * rho0) || !(p > 0.3 * p0) || dot(dv, dv) > self.c[c] * self.c[c] {
            rho = rho0;
            p = p0;
            v = vel0;
        }
        let mut sum = 0.0;
        // mass fractions clamped to their range over the cell and its neighbours: bounded like Barth–Jespersen (no
        // partial density turns negative, so no composition change outside the fluxes, which at a contact between
        // gases would disturb the pressure), but continuous, so symmetric flows stay symmetric to round-off
        let yb = &self.ybound[c * 2 * ns..(c + 1) * 2 * ns];
        for k in 0..ns {
            y[k] = rec(5 + k).clamp(yb[2 * k], yb[2 * k + 1]).clamp(0.0, 1.0);
            sum += y[k];
        }
        let yc = &q[5..];
        if sum > 0.0 {
            y.iter_mut().for_each(|x| *x /= sum);
        } else {
            y.copy_from_slice(yc);
        }
        // thermodynamics of the face state in its own mixture: with heats of formation, the energy of a nearby
        // composition is not close (ΔY = 1e-3 of H2O against N2 is 1.3e4 J/kg), and evaluating the face with the
        // cell's mixture made the scheme depend on the energy reference and drove temperature excursions at
        // contacts between gases; the cell's mixture only when the compositions are identical (a uniform gas)
        let same = if self.prec.old_face { y.iter().zip(yc).all(|(a, b)| (a - b).abs() < 1e-3) } else { y[..] == yc[..] };
        let (e, gam) = if same {
            let mix = &self.mix[c];
            let t = p / (rho * mix.r);
            let (e, cp) = mix.e_cp(t);
            (e, cp / (cp - mix.r))
        } else {
            let (_, _, e, gam) = self.mech.rp_state(y, rho, p);
            (e, gam)
        };
        let cs = (gam * p / rho).sqrt();
        let q = self.prec.work;
        if q {
            y.iter_mut().for_each(|x| *x = q32(q, *x));
        }
        St { rho: q32(q, rho), v: q32v(q, v), p: q32(q, p), e: q32(q, e), c: q32(q, cs) }
    }

    /// A face state with its internal energy from the frozen equation of state of cell k.
    #[inline]
    fn frozen_e(&self, s: &St, y: &[f64], k: usize) -> St {
        let ey: f64 = y.iter().zip(&self.eps).map(|(a, b)| a * b).sum();
        St { e: self.e0s[k] + ey + s.p / (s.rho * (self.gs[k] - 1.0)), ..*s }
    }

    /// Interior and boundary face fluxes of the current state.
    fn fluxes(&mut self, inflow: &Inflow, amb: &Ambient) {
        let (ns, nv) = (self.ns, self.nv);
        let mut ff = std::mem::take(&mut self.ff);
        let mut fb = std::mem::take(&mut self.fb);
        let this = &*self;
        let amb_mix = this.mech.mix(&amb.y);
        let amb_rho = amb.p / (amb_mix.r * amb.t);
        // the interior and the boundary faces are independent: one parallel region for both
        rayon::join(
            || {
                // interior faces: nv + 1 values, the last two the energy fluxes for the owner and for the neighbour
                ff.par_chunks_mut(nv + 1).enumerate().with_min_len(MIN_LEN).for_each_init(
                    || (vec![0.0; ns], vec![0.0; ns], vec![0.0; nv]),
                    |(yl, yr, tmp), (f, out)| {
                        let g = &this.g;
                        let (o, n) = (g.f_own[f] as usize, g.f_nb[f] as usize);
                        let a = norm(g.f_a[f]);
                        let nn = scale(g.f_a[f], 1.0 / a);
                        let l = this.face_state(o, g.f_c[f], yl);
                        let r = this.face_state(n, g.f_c[f], yr);
                        let hlle = this.first_order || this.shock[o] || this.shock[n];
                        riemann(&l, yl, &r, yr, nn, a, hlle, &mut out[..nv]);
                        out[nv] = out[nv - 1];
                        if this.in_step && (this.df[o] || this.df[n]) {
                            // double flux: each double-flux side gets the energy flux of its own frozen equation of state
                            // (the wave speeds, mass, momentum and species fluxes do not depend on it)
                            if this.df[o] {
                                riemann(&this.frozen_e(&l, yl, o), yl, &this.frozen_e(&r, yr, o), yr, nn, a, hlle, tmp);
                                out[nv - 1] = tmp[nv - 1];
                            }
                            if this.df[n] {
                                riemann(&this.frozen_e(&l, yl, n), yl, &this.frozen_e(&r, yr, n), yr, nn, a, hlle, tmp);
                                out[nv] = tmp[nv - 1];
                            }
                        }
                        if this.prec.work {
                            out.iter_mut().for_each(|x| *x = q32(true, *x));
                        }
                    },
                );
            },
            || {
                fb.par_chunks_mut(nv).enumerate().for_each_init(
                    || (vec![0.0; ns], vec![0.0; ns], vec![0.0; nv]),
                    |(yl, yr, tmp), (f, out)| {
                        let g = &this.g;
                        let o = g.b_own[f] as usize;
                        let a = norm(g.b_a[f]);
                        let nn = scale(g.b_a[f], 1.0 / a);
                        out.iter_mut().for_each(|x| *x = 0.0);
                        // Riemann flux; a double-flux owner takes the energy flux of its frozen equation of state
                        let bsolve = |l: &St, yl: &[f64], r: &St, yr: &[f64], out: &mut [f64], tmp: &mut [f64]| {
                            riemann(l, yl, r, yr, nn, a, this.first_order, out);
                            if this.in_step && this.df[o] {
                                riemann(&this.frozen_e(l, yl, o), yl, &this.frozen_e(r, yr, o), yr, nn, a, this.first_order, tmp);
                                out[nv - 1] = tmp[nv - 1];
                            }
                        };
                        match g.b_kind[f] {
                            Bc::Wedge => {
                                for d in 0..3 {
                                    out[ns + d] = this.p[o] * g.b_a[f][d];
                                }
                            }
                            Bc::Far => {
                                // far field: the ambient with its flow velocity (Riemann problem against it)
                                let l = this.face_state(o, g.b_c[f], yl);
                                yr.copy_from_slice(&amb.y);
                                let r = St { rho: amb_rho, v: amb.vel, p: amb.p, e: amb_mix.e(amb.t), c: amb_mix.sound(amb.t) };
                                bsolve(&l, yl, &r, yr, out, tmp);
                            }
                            Bc::Wall | Bc::Base => {
                                let l = this.face_state(o, g.b_c[f], yl);
                                let un = dot(l.v, nn);
                                let sl = -un.abs() - l.c;
                                let ps = (l.p - l.rho * (sl - un) * un).max(0.0);
                                for d in 0..3 {
                                    out[ns + d] = ps * g.b_a[f][d];
                                }
                            }
                            Bc::Inlet => {
                                let l = this.face_state(o, g.b_c[f], yl);
                                yr.copy_from_slice(&inflow.y);
                                let gh = if l.p < inflow.p0 {
                                    let tg = inflow.mix.t_isentropic(inflow.t0, inflow.p0, l.p);
                                    let rg = l.p / (inflow.mix.r * tg);
                                    let w = (2.0 * (inflow.h0 - inflow.mix.h(tg))).max(0.0).sqrt();
                                    St { rho: rg, v: scale(nn, -w), p: l.p, e: inflow.mix.e(tg), c: inflow.mix.sound(tg) }
                                } else {
                                    St { rho: inflow.rho0, v: [0.0; 3], p: inflow.p0, e: inflow.mix.e(inflow.t0), c: inflow.mix.sound(inflow.t0) }
                                };
                                bsolve(&l, yl, &gh, yr, out, tmp);
                            }
                            Bc::Outlet => {
                                let l = this.face_state(o, g.b_c[f], yl);
                                let un = dot(l.v, nn);
                                let x = g.b_c[f];
                                let rt = (x[1] * x[1] + x[2] * x[2]).sqrt();
                                let cphi = if rt > 1e-12 { (x[1] * amb.dir[1] + x[2] * amb.dir[2]) / rt } else { 0.0 };
                                let pb = amb.p * (1.0 + amb.asym * cphi);
                                // supersonic outflow unless the back pressure exceeds the pressure behind a normal shock at
                                // the mean exit state (then the subsonic condition pushes a shock into the nozzle); a test per
                                // face would pull the Mach disk of an over-expanded plume into the exit near the axis
                                if !amb.push && un < 0.0 {
                                    // started nozzle: nothing enters through the exit (a zero-gradient inflow would be
                                    // ill-posed and can pump mass in); the face reflects like a wall
                                    let sl = -un.abs() - l.c;
                                    let ps = (l.p - l.rho * (sl - un) * un).max(0.0);
                                    for d in 0..3 {
                                        out[ns + d] = ps * g.b_a[f][d];
                                    }
                                } else if !amb.push {
                                    // started nozzle, the shocks of the plume stand outside: every face is an outflow of
                                    // its interior state (a recirculation at the exit is washed out)
                                    yr.copy_from_slice(yl);
                                    let r = St { rho: l.rho, v: l.v, p: l.p, e: l.e, c: l.c };
                                    bsolve(&l, yl, &r, yr, out, tmp);
                                } else if un >= l.c && pb > l.p {
                                    // supersonic outflow against a higher back pressure: the Einfeldt speed of a state with the
                                    // interior velocity (S_L ≈ u − c) is positive up to p_b ≈ 2 M² p, so the back pressure
                                    // would act only far above the normal-shock pressure. Take the state behind the shock that
                                    // the jump p → p_b sends upstream (Rankine–Hugoniot, frozen γ = ρ c²/p of the interior,
                                    // π = p_b/p, W = c √(1 + (γ+1)(π−1)/(2γ)) the speed of the shock into the gas):
                                    //   ρ₂ = ρ ((γ+1)π + γ−1)/((γ−1)π + γ+1),  u₂ = u − (p_b − p)/(ρ W)
                                    // The Riemann problem between the interior and this state is the shock itself: its speed
                                    // u − W is positive for p_b below the normal-shock pressure (the flux is then the
                                    // interior's, supersonic extrapolation) and negative above it, when the face sees the
                                    // state at p_b and the shock enters the nozzle. The normal velocity is kept non-negative
                                    // (a piston faster than the gas would draw interior gas back in through the exit; the
                                    // face then carries only p_b).
                                    let gm = (l.rho * l.c * l.c / l.p).max(1.0 + 1e-6);
                                    let pi = pb / l.p;
                                    let w = l.c * (1.0 + 0.5 * (gm + 1.0) / gm * (pi - 1.0)).sqrt();
                                    let rho2 = l.rho * ((gm + 1.0) * pi + gm - 1.0) / ((gm - 1.0) * pi + gm + 1.0);
                                    let un2 = (un - (pb - l.p) / (l.rho * w)).max(0.0);
                                    yr.copy_from_slice(if un2 == 0.0 { &amb.y } else { yl });
                                    let (e, cs, _, _) = thermo_rp(&this.mech, yr, rho2, pb);
                                    let v2 = [l.v[0] + (un2 - un) * nn[0], l.v[1] + (un2 - un) * nn[1], l.v[2] + (un2 - un) * nn[2]];
                                    let r = St { rho: rho2, v: v2, p: pb, e, c: cs };
                                    bsolve(&l, yl, &r, yr, out, tmp);
                                } else if un >= 0.0 {
                                    yr.copy_from_slice(yl);
                                    let (e, cs, _, _) = thermo_rp(&this.mech, yr, l.rho, pb);
                                    let r = St { rho: l.rho, v: l.v, p: pb, e, c: cs };
                                    bsolve(&l, yl, &r, yr, out, tmp);
                                } else {
                                    yr.copy_from_slice(&amb.y);
                                    let rb = amb_rho * pb / amb.p;
                                    let r = St { rho: rb, v: [0.0; 3], p: pb, e: amb_mix.e(amb.t), c: amb_mix.sound(amb.t) };
                                    bsolve(&l, yl, &r, yr, out, tmp);
                                }
                            }
                        }
                        if this.prec.work {
                            out.iter_mut().for_each(|x| *x = q32(true, *x));
                        }
                    },
                );
            },
        );
        self.ff = ff;
        self.fb = fb;
    }

    /// Advances the conserved variables of every cell with the residual dU/dt of the face fluxes and recovers
    /// the cell's primitive variables, in one pass over the cells (the fluxes of the faces are complete). Stage 1
    /// (`stage2` false): U ← U + Δt R. Stage 2: U ← ½ (U⁰ + U + Δt R), the Courant limits of the new state are
    /// stored and the double-flux cells are re-synchronized. Returns the number of cells with a non-physical state
    /// and the energy added by the re-synchronization.
    fn update(&mut self, dt: f64, stage2: bool) -> (usize, f64) {
        let (ns, nv, nq) = (self.ns, self.nv, self.nq);
        let bad = std::sync::atomic::AtomicUsize::new(0);
        let floored = std::sync::atomic::AtomicUsize::new(0);
        let capped = std::sync::atomic::AtomicUsize::new(0);
        let ctx = PrimCtx {
            mech: &self.mech,
            g: &self.g,
            ns,
            nq,
            wedge: self.g.wedge,
            frozen: self.in_step,
            v_cap: self.v_cap,
            t_cap: self.t_cap,
            gs: &self.gs,
            e0s: &self.e0s,
            df: &self.df,
            eps: &self.eps,
            bad: &bad,
            floored: &floored,
            capped: &capped,
            prec: self.prec,
        };
        let (g, ff, fb, df) = (&self.g, &self.ff, &self.fb, &self.df);
        let (qw, qs) = (self.prec.work, self.prec.state);
        let de: f64 = self
            .u
            .par_chunks_mut(nv)
            .zip(self.u0.par_chunks(nv))
            .zip(self.rho.par_iter_mut())
            .zip(self.vel.par_iter_mut())
            .zip(self.p.par_iter_mut())
            .zip(self.t.par_iter_mut())
            .zip(self.c.par_iter_mut())
            .zip(self.y.par_chunks_mut(ns))
            .zip(self.mix.par_iter_mut())
            .zip(self.pq.par_chunks_mut(nq))
            .zip(self.dtc.par_iter_mut())
            .enumerate()
            .with_min_len(MIN_LEN)
            .map_init(
                || vec![0.0; nv],
                |r, (ci, ((((((((((u, u0), rho), vel), p), t), c), y), mx), pq), dtc))| -> f64 {
                    // residual of the cell from the fluxes of its faces
                    r.iter_mut().for_each(|x| *x = 0.0);
                    for &e in &g.cf[g.cf_ptr[ci] as usize..g.cf_ptr[ci + 1] as usize] {
                        let i = (e & IDX) as usize;
                        if e & BND != 0 {
                            let f = &fb[i * nv..(i + 1) * nv];
                            for v in 0..nv {
                                r[v] -= f[v];
                            }
                        } else {
                            let f = &ff[i * (nv + 1)..(i + 1) * (nv + 1)];
                            let s = if e & NBR != 0 { 1.0 } else { -1.0 };
                            for v in 0..nv - 1 {
                                r[v] += s * f[v];
                            }
                            // energy: the owner's or the neighbour's flux (they differ on double-flux faces)
                            r[nv - 1] += s * if e & NBR != 0 { f[nv] } else { f[nv - 1] };
                        }
                    }
                    let iv = 1.0 / g.vol[ci];
                    r.iter_mut().for_each(|x| *x = q32(qw, *x * iv));
                    if stage2 {
                        for k in 0..nv {
                            u[k] = q32(qs, 0.5 * (u0[k] + u[k] + q32(qw, dt * r[k])));
                        }
                    } else {
                        for k in 0..nv {
                            u[k] = q32(qs, u[k] + q32(qw, dt * r[k]));
                        }
                    }
                    let mut w = CellRef { u, rho, vel, p, t, c, y, mx, pq, dtc };
                    if !ctx.cell(ci, &mut w, stage2) {
                        return 0.0;
                    }
                    if stage2 && df[ci] {
                        // the double-flux cell takes the energy of its (p, T, Y) in the true equation of state
                        let e_new = *w.rho * (w.mx.e(*w.t) + 0.5 * dot(*w.vel, *w.vel));
                        let d = (e_new - w.u[ns + 3]) * g.vol[ci];
                        w.u[ns + 3] = q32(qs, e_new);
                        return d;
                    }
                    0.0
                },
            )
            .sum();
        self.floored += floored.into_inner();
        self.capped += capped.into_inner();
        (bad.into_inner(), de)
    }

    /// Shifting equilibrium of every cell at its density and internal energy ([`super::eqtab::EqTable::apply`]) and
    /// the primitive variables of the new composition, in one pass; the number of cells with a non-physical state
    /// and the number of cells that stayed frozen (outside the table).
    pub fn equilibrate(&mut self, tab: &super::eqtab::EqTable) -> (usize, usize) {
        let pool = self.pool.clone();
        with_pool(pool.as_ref(), || self.equilibrate_inner(tab))
    }

    fn equilibrate_inner(&mut self, tab: &super::eqtab::EqTable) -> (usize, usize) {
        let (ns, nv, nq) = (self.ns, self.nv, self.nq);
        let bad = std::sync::atomic::AtomicUsize::new(0);
        let floored = std::sync::atomic::AtomicUsize::new(0);
        let capped = std::sync::atomic::AtomicUsize::new(0);
        let n_frozen = std::sync::atomic::AtomicUsize::new(0);
        let ctx = PrimCtx {
            mech: &self.mech,
            g: &self.g,
            ns,
            nq,
            wedge: self.g.wedge,
            frozen: self.in_step,
            v_cap: self.v_cap,
            t_cap: self.t_cap,
            gs: &self.gs,
            e0s: &self.e0s,
            df: &self.df,
            eps: &self.eps,
            bad: &bad,
            floored: &floored,
            capped: &capped,
            prec: self.prec,
        };
        let mech = &*self.mech;
        self.u
            .par_chunks_mut(nv)
            .zip(self.rho.par_iter_mut())
            .zip(self.vel.par_iter_mut())
            .zip(self.p.par_iter_mut())
            .zip(self.t.par_iter_mut())
            .zip(self.c.par_iter_mut())
            .zip(self.y.par_chunks_mut(ns))
            .zip(self.mix.par_iter_mut())
            .zip(self.pq.par_chunks_mut(nq))
            .zip(self.dtc.par_iter_mut())
            .enumerate()
            .with_min_len(MIN_LEN)
            .for_each_init(
                || vec![0.0; ns],
                |yc, (ci, (((((((((u, rho), vel), p), t), c), y), mx), pq), dtc))| {
                    yc.copy_from_slice(y);
                    // emulation: the density of the conserved state, not the rounded primitive one (mass-exact)
                    let r0 = if ctx.prec.work { u[..ns].iter().sum() } else { *rho };
                    let e = u[ns + 3] / r0 - 0.5 * dot(*vel, *vel);
                    if tab.apply(mech, r0, e, yc, *t).is_none() {
                        n_frozen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    if ctx.prec.work {
                        // emulation: the composition came from rounded mass fractions; renormalized, the update
                        // keeps the mass of the state
                        let sum: f64 = yc.iter().sum();
                        yc.iter_mut().for_each(|x| *x /= sum);
                    }
                    for k in 0..ns {
                        u[k] = r0 * yc[k];
                    }
                    let mut w = CellRef { u, rho, vel, p, t, c, y, mx, pq, dtc };
                    ctx.cell(ci, &mut w, true);
                },
            );
        self.floored += floored.into_inner();
        self.capped += capped.into_inner();
        self.fix_pull_all();
        (bad.into_inner(), n_frozen.into_inner())
    }

    /// Stable time step [s] of the current state (the Courant limits of the cells are made by [`Solver::prim`]).
    pub fn dt_cfl(&self) -> f64 {
        self.dtc.iter().fold(f64::INFINITY, |a, b| a.min(*b)) * self.cfl
    }

    /// Boundary integrals of the current fluxes, weighted by w [s].
    fn accumulate(&self, acc: &mut Acc, w: f64) {
        let (ns, nv) = (self.ns, self.nv);
        if acc.y_out.len() != ns {
            acc.y_out = vec![0.0; ns];
        }
        if acc.y_far.len() != ns {
            acc.y_far = vec![0.0; ns];
        }
        let g = &self.g;
        // the exit plane inside the external region: its interior faces (owner: the nozzle cell)
        if g.ni_ext > 0 {
            for &f in &g.station[g.ni] {
                let fl = &self.ff[f as usize * (nv + 1)..(f as usize + 1) * (nv + 1)];
                acc.m_out += w * fl[..ns].iter().sum::<f64>();
                acc.h_out += w * fl[ns + 3];
                for k in 0..ns {
                    acc.y_out[k] += w * fl[k];
                }
                acc.exit = add(acc.exit, scale([fl[ns], fl[ns + 1], fl[ns + 2]], w));
            }
        }
        for (f, kind) in g.b_kind.iter().enumerate() {
            let fl = &self.fb[f * nv..(f + 1) * nv];
            let m: f64 = fl[..ns].iter().sum();
            let mom = [fl[ns], fl[ns + 1], fl[ns + 2]];
            match kind {
                Bc::Far => {
                    acc.m_far += w * m;
                    acc.h_far += w * fl[ns + 3];
                    for k in 0..ns {
                        acc.y_far[k] += w * fl[k];
                    }
                }
                Bc::Inlet | Bc::Wall | Bc::Base => {
                    if *kind == Bc::Inlet {
                        acc.m_in -= w * m;
                    }
                    acc.force = add(acc.force, scale(mom, w));
                    acc.moment = add(acc.moment, scale(cross(g.b_c[f], mom), w));
                }
                Bc::Outlet => {
                    acc.m_out += w * m;
                    acc.h_out += w * fl[ns + 3];
                    for k in 0..ns {
                        acc.y_out[k] += w * fl[k];
                        acc.y_far[k] += w * fl[k];
                    }
                    acc.exit = add(acc.exit, scale(mom, w));
                    acc.m_far += w * m;
                    acc.h_far += w * fl[ns + 3];
                }
                Bc::Wedge => {}
            }
        }
    }

    fn stage(&mut self, inflow: &Inflow, amb: &Ambient) {
        self.gradients();
        self.fluxes(inflow, amb);
    }

    /// One SSP-RK2 step of length dt (boundary integrals into `acc`); false when the state became
    /// non-physical (the caller restores and retries).
    fn rk2(&mut self, dt: f64, inflow: &Inflow, amb: &Ambient, acc: &mut Acc) -> bool {
        if self.prec.fixed {
            return self.rk2_fixed(dt, inflow, amb, acc);
        }
        self.u0.clone_from(&self.u);
        self.freeze();
        self.in_step = true;
        self.stage(inflow, amb);
        self.accumulate(acc, 0.5 * dt);
        // one pass over the cells per stage: residual from the face fluxes, update, primitive variables
        if self.update(dt, false).0 > 0 {
            self.in_step = false;
            return false;
        }
        self.stage(inflow, amb);
        self.accumulate(acc, 0.5 * dt);
        let (bad, de) = self.update(dt, true);
        let ok = bad == 0;
        if ok {
            self.e_sync += de;
        }
        self.in_step = false;
        ok
    }

    /// Advances by dt (one step, repeated at first order in sub-steps if it fails).
    pub fn step(&mut self, dt: f64, inflow: &Inflow, amb: &Ambient, acc: &mut Acc) -> Result<(), String> {
        let pool = self.pool.clone();
        with_pool(pool.as_ref(), || self.step_inner(dt, inflow, amb, acc))
    }

    fn step_inner(&mut self, dt: f64, inflow: &Inflow, amb: &Ambient, acc: &mut Acc) -> Result<(), String> {
        self.acc_save.assign_from(acc);
        self.t_save.clone_from(&self.t);
        if self.rk2(dt, inflow, amb, acc) {
            acc.steps += 1;
            acc.t += dt;
            return Ok(());
        }
        // restore and repeat at first order
        self.u.clone_from(&self.u0);
        self.t.clone_from(&self.t_save);
        acc.assign_from(&self.acc_save);
        acc.retries += 1;
        let _ = self.prim_inner();
        self.fix_pull_all();
        self.first_order = true;
        let n = 4;
        for _ in 0..n {
            let ok = self.rk2(dt / n as f64, inflow, amb, acc);
            if !ok {
                self.first_order = false;
                if self.fix.as_ref().is_some_and(|f| f.overflow) {
                    return Err("fixed-point state: a cell amount or face increment left the integer range (OMP_NOZZLE_PREC=fixed)".into());
                }
                let c = (0..self.g.nc).find(|c| !(self.u[c * self.nv..c * self.nv + self.ns].iter().sum::<f64>() > 0.0) || self.u[c * self.nv..(c + 1) * self.nv].iter().any(|v| !v.is_finite())).unwrap_or(0);
                let x = self.g.cen[c];
                let u = &self.u[c * self.nv..(c + 1) * self.nv];
                let r: f64 = u[..self.ns].iter().sum();
                let ns = self.ns;
                let mut nbs = String::new();
                for &e in &self.g.cf[self.g.cf_ptr[c] as usize..self.g.cf_ptr[c + 1] as usize] {
                    let i = (e & IDX) as usize;
                    if e & BND != 0 {
                        nbs += &format!(" [{:?}]", self.g.b_kind[i]);
                    } else {
                        let o = if e & NBR != 0 { self.g.f_own[i] } else { self.g.f_nb[i] } as usize;
                        nbs += &format!(" [ρ {:.3e} p {:.3e} T {:.0} |u| {:.0}]", self.rho[o], self.p[o], self.t[o], norm(self.vel[o]));
                    }
                }
                return Err(format!(
                    "the flow became non-physical even at first order, near x = {} m, r = {} m (cell {c}: ρ {:.3e}, ρu ({:.3e}, {:.3e}, {:.3e}), ρE {:.3e}; before the step ρ {:.3e} p {:.3e} T {:.0} |u| {:.0}; neighbours{nbs})",
                    crate::model::fmt_num(x[0]),
                    crate::model::fmt_num((x[1] * x[1] + x[2] * x[2]).sqrt()),
                    r,
                    u[ns],
                    u[ns + 1],
                    u[ns + 2],
                    u[ns + 3],
                    self.rho[c],
                    self.p[c],
                    self.t[c],
                    norm(self.vel[c])
                ));
            }
        }
        self.first_order = false;
        acc.steps += 1;
        acc.t += dt;
        Ok(())
    }

    /// Exact audit of the scaled-integer state (`Prec::fixed`): the residuals of mass and energy, Σ M − M_start
    /// − (boundary inflow) − (changes in the cells), in units of the scales (0 when exact), the scales [kg], [J],
    /// and the energy changed in the cells by caps, floors and double flux [J].
    pub fn fixed_audit(&self) -> Option<(i128, i128, f64, f64, f64)> {
        let f = self.fix.as_ref()?;
        let (ns, nv) = (self.ns, self.nv);
        let m: i128 = (0..self.g.nc).map(|c| f.m[c * nv..c * nv + ns].iter().map(|x| *x as i128).sum::<i128>()).sum();
        let e: i128 = (0..self.g.nc).map(|c| f.m[c * nv + ns + 3] as i128).sum();
        Some((m - f.m_start - f.bnd_m - f.mod_m, e - f.e_start - f.bnd_e - f.mod_e, f.s[0], f.s[ns + 3], f.mod_e as f64 * f.s[ns + 3]))
    }

    /// Brings the integer amounts in line with `u` after a change outside the flux update (no-op unless fixed).
    fn fix_pull_all(&mut self) {
        let Some(f) = self.fix.as_mut() else { return };
        let (ns, nv) = (self.ns, self.nv);
        let sc = f.s.clone();
        let vol = &self.g.vol;
        let u = &self.u;
        let r = f
            .m
            .par_chunks_mut(nv)
            .enumerate()
            .with_min_len(MIN_LEN)
            .map_init(
                || vec![0.0; nv],
                |before, (c, m)| {
                    for k in 0..nv {
                        before[k] = m[k] as f64 * sc[k] / vol[c];
                    }
                    Fixed::pull(&sc, ns, vol[c], &u[c * nv..(c + 1) * nv], before, m, true)
                },
            )
            .try_reduce(|| (0i128, 0i128), |a, b| Some((a.0 + b.0, a.1 + b.1)));
        match r {
            Some((dm, de)) => {
                f.mod_m += dm;
                f.mod_e += de;
            }
            None => f.overflow = true,
        }
        // the values of the integer state
        let fs = &f.s;
        let fm = &f.m;
        self.u.par_chunks_mut(nv).enumerate().with_min_len(MIN_LEN).for_each(|(c, u)| {
            for k in 0..nv {
                u[k] = fm[c * nv + k] as f64 * fs[k] / vol[c];
            }
        });
    }

    /// Integer increments of the face fluxes of the current stage: round(Δt F / s) in stage 1, round(Δt/2 (F⁰ +
    /// F¹) / s) in stage 2 (Heun form of SSP-RK2); stage 2 also books the exact boundary inflow. False on overflow.
    fn fix_increments(&mut self, dt: f64, stage2: bool) -> bool {
        let (ns, nv) = (self.ns, self.nv);
        let f = self.fix.as_mut().expect("fixed state");
        let sc = &f.s;
        let (ff, fb, ff0, fb0) = (&self.ff, &self.fb, &f.ff0, &f.fb0);
        let w = if stage2 { 0.5 * dt } else { dt };
        let ok_i = f.fi.par_chunks_mut(nv + 1).enumerate().with_min_len(MIN_LEN).all(|(i, out)| {
            for v in 0..=nv {
                let fl = if stage2 { ff0[i * (nv + 1) + v] + ff[i * (nv + 1) + v] } else { ff[i * (nv + 1) + v] };
                match fix_round(w * fl / sc[v.min(nv - 1)]) {
                    Some(x) => out[v] = x,
                    None => return false,
                }
            }
            true
        });
        let ok_b = f.bi.par_chunks_mut(nv).enumerate().all(|(i, out)| {
            for v in 0..nv {
                let fl = if stage2 { fb0[i * nv + v] + fb[i * nv + v] } else { fb[i * nv + v] };
                match fix_round(w * fl / sc[v]) {
                    Some(x) => out[v] = x,
                    None => return false,
                }
            }
            true
        });
        if !(ok_i && ok_b) {
            f.overflow = true;
            return false;
        }
        if stage2 {
            // what the boundary faces put into the domain (outward increments are subtracted from the cells)
            for i in 0..self.g.b_own.len() {
                let b = &f.bi[i * nv..(i + 1) * nv];
                f.bnd_m -= b[..ns].iter().map(|x| *x as i128).sum::<i128>();
                f.bnd_e -= b[ns + 3] as i128;
            }
            // double-flux faces: owner and neighbour take different energy increments
            for i in 0..self.g.f_own.len() {
                let x = &f.fi[i * (nv + 1)..(i + 1) * (nv + 1)];
                f.mod_e += x[nv] as i128 - x[nv - 1] as i128;
            }
        }
        true
    }

    /// One SSP-RK2 step on the scaled-integer state (Heun form; see [`Fixed`]).
    fn rk2_fixed(&mut self, dt: f64, inflow: &Inflow, amb: &Ambient, acc: &mut Acc) -> bool {
        if self.fix.is_none() {
            let amb_mix = self.mech.mix(&amb.y);
            let f = Fixed::new(self, inflow.rho0, amb.p / (amb_mix.r * amb.t));
            let over = f.overflow;
            self.fix = Some(Box::new(f));
            if over {
                return false;
            }
            self.fix_pull_all();
        }
        self.u0.clone_from(&self.u);
        {
            let f = self.fix.as_mut().expect("fixed state");
            f.m0.clone_from(&f.m);
        }
        let mod0 = self.fix.as_ref().map(|f| (f.mod_m, f.mod_e)).unwrap_or_default();
        self.freeze();
        self.in_step = true;
        self.stage(inflow, amb);
        self.accumulate(acc, 0.5 * dt);
        {
            let f = self.fix.as_mut().expect("fixed state");
            f.ff0.clone_from(&self.ff);
            f.fb0.clone_from(&self.fb);
        }
        let ok = self.fix_increments(dt, false) && self.update_fixed(false).0 == 0;
        let mut ok2 = false;
        let mut de = 0.0;
        if ok {
            // stage-1 changes in the cells do not enter the Heun update, which restarts from M⁰
            if let Some(f) = self.fix.as_mut() {
                (f.mod_m, f.mod_e) = mod0;
            }
            self.stage(inflow, amb);
            self.accumulate(acc, 0.5 * dt);
            if self.fix_increments(dt, true) {
                let (bad, d) = self.update_fixed(true);
                ok2 = bad == 0;
                de = d;
            }
        }
        self.in_step = false;
        if ok2 {
            self.e_sync += de;
            return true;
        }
        // restore the integer state (the caller restores u and repeats the step)
        if let Some(f) = self.fix.as_mut() {
            f.m.clone_from(&f.m0);
            (f.mod_m, f.mod_e) = mod0;
        }
        false
    }

    /// The cell pass of a stage on the integer state: M = M⁰ + Σ ± (face increments), u = M s / V, the primitive
    /// variables, and the changes the recovery makes to u booked back into M. Returns the cells with a
    /// non-physical state and the energy of the double-flux re-synchronization [J].
    fn update_fixed(&mut self, stage2: bool) -> (usize, f64) {
        let (ns, nv, nq) = (self.ns, self.nv, self.nq);
        let bad = std::sync::atomic::AtomicUsize::new(0);
        let floored = std::sync::atomic::AtomicUsize::new(0);
        let capped = std::sync::atomic::AtomicUsize::new(0);
        let ctx = PrimCtx {
            mech: &self.mech,
            g: &self.g,
            ns,
            nq,
            wedge: self.g.wedge,
            frozen: self.in_step,
            v_cap: self.v_cap,
            t_cap: self.t_cap,
            gs: &self.gs,
            e0s: &self.e0s,
            df: &self.df,
            eps: &self.eps,
            bad: &bad,
            floored: &floored,
            capped: &capped,
            prec: self.prec,
        };
        let f = self.fix.as_mut().expect("fixed state");
        let (g, df) = (&self.g, &self.df);
        let (sc, fi, bi, m0) = (&f.s, &f.fi, &f.bi, &f.m0);
        let (de, dm_mod, de_mod, over) = f
            .m
            .par_chunks_mut(nv)
            .zip(self.u.par_chunks_mut(nv))
            .zip(self.rho.par_iter_mut())
            .zip(self.vel.par_iter_mut())
            .zip(self.p.par_iter_mut())
            .zip(self.t.par_iter_mut())
            .zip(self.c.par_iter_mut())
            .zip(self.y.par_chunks_mut(ns))
            .zip(self.mix.par_iter_mut())
            .zip(self.pq.par_chunks_mut(nq))
            .zip(self.dtc.par_iter_mut())
            .enumerate()
            .with_min_len(MIN_LEN)
            .map_init(
                || vec![0.0; nv],
                |before, (ci, ((((((((((m, u), rho), vel), p), t), c), y), mx), pq), dtc))| -> (f64, i128, i128, bool) {
                    // M = M⁰ + the integer increments of the cell's faces (outward flux leaves the owner)
                    m.copy_from_slice(&m0[ci * nv..(ci + 1) * nv]);
                    for &e in &g.cf[g.cf_ptr[ci] as usize..g.cf_ptr[ci + 1] as usize] {
                        let i = (e & IDX) as usize;
                        if e & BND != 0 {
                            for v in 0..nv {
                                m[v] = m[v].wrapping_sub(bi[i * nv + v]);
                            }
                        } else {
                            let x = &fi[i * (nv + 1)..(i + 1) * (nv + 1)];
                            if e & NBR != 0 {
                                for v in 0..nv - 1 {
                                    m[v] = m[v].wrapping_add(x[v]);
                                }
                                m[nv - 1] = m[nv - 1].wrapping_add(x[nv]);
                            } else {
                                for v in 0..nv {
                                    m[v] = m[v].wrapping_sub(x[v]);
                                }
                            }
                        }
                    }
                    if m.iter().any(|x| x.unsigned_abs() > 1u64 << 62) {
                        return (0.0, 0, 0, true);
                    }
                    let vol = g.vol[ci];
                    for k in 0..nv {
                        u[k] = m[k] as f64 * sc[k] / vol;
                    }
                    before.copy_from_slice(u);
                    let mut w = CellRef { u, rho, vel, p, t, c, y, mx, pq, dtc };
                    if !ctx.cell(ci, &mut w, stage2) {
                        return (0.0, 0, 0, false);
                    }
                    let mut d = 0.0;
                    if stage2 && df[ci] {
                        let e_new = *w.rho * (w.mx.e(*w.t) + 0.5 * dot(*w.vel, *w.vel));
                        d = (e_new - w.u[ns + 3]) * vol;
                        w.u[ns + 3] = e_new;
                    }
                    match Fixed::pull(sc, ns, vol, w.u, before, m, true) {
                        Some((dm, de)) => (d, dm, de, false),
                        None => (0.0, 0, 0, true),
                    }
                },
            )
            .reduce(|| (0.0, 0i128, 0i128, false), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 || b.3));
        f.mod_m += dm_mod;
        f.mod_e += de_mod;
        if over {
            f.overflow = true;
            bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.floored += floored.into_inner();
        self.capped += capped.into_inner();
        (bad.into_inner(), de)
    }

    /// Mass in the domain [kg].
    pub fn mass(&self) -> f64 {
        if let Some(f) = &self.fix {
            let (ns, nv) = (self.ns, self.nv);
            let m: i128 = (0..self.g.nc).map(|c| f.m[c * nv..c * nv + ns].iter().map(|x| *x as i128).sum::<i128>()).sum();
            return m as f64 * f.s[0];
        }
        if self.prec.work {
            // emulation: the primitive density is rounded, the mass is that of the conserved state
            let (ns, nv) = (self.ns, self.nv);
            return (0..self.g.nc).map(|c| self.u[c * nv..c * nv + ns].iter().sum::<f64>() * self.g.vol[c]).sum();
        }
        (0..self.g.nc).map(|c| self.rho[c] * self.g.vol[c]).sum()
    }

    /// Re-derives the conserved species densities after the composition of cells changed (ρ, momentum and
    /// energy unchanged), then the primitive state.
    pub fn set_composition(&mut self, y: &[f64]) -> usize {
        let pool = self.pool.clone();
        with_pool(pool.as_ref(), || self.set_composition_inner(y))
    }

    fn set_composition_inner(&mut self, y: &[f64]) -> usize {
        let (ns, nv) = (self.ns, self.nv);
        let q = self.prec.work;
        self.u.par_chunks_mut(nv).zip(y.par_chunks(ns)).zip(self.rho.par_iter()).for_each(|((u, y), r)| {
            // emulation: the density of the conserved state, not the rounded primitive one (mass-exact)
            let r = if q { u[..ns].iter().sum() } else { *r };
            let sy: f64 = if q { y.iter().sum() } else { 1.0 };
            for k in 0..ns {
                u[k] = r * y[k] / sy;
            }
        });
        let bad = self.prim_inner();
        self.fix_pull_all();
        bad
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gas::nozzle::Contour;

    /// A contact between cold N2 and hot H2O moving at 100 m/s through a straight duct at 1 bar: the fully
    /// conservative scheme produces pressure and velocity oscillations of about 1 % at the contact (numpy
    /// prototype: 1.3e-2 / 2.5e-2 on 200 cells); double flux keeps them near 1e-3 or below (prototype 4e-4).
    #[test]
    fn contact_h2o_n2_double_flux() {
        let mech = crate::gas::thermo::load("h2o2.yaml", "").unwrap();
        let ns = mech.n();
        let (in2, ih2o) = (mech.index("N2").unwrap(), mech.index("H2O").unwrap());
        let mut y_n2 = vec![0.0; ns];
        y_n2[in2] = 1.0;
        let mut y_h2o = vec![0.0; ns];
        y_h2o[ih2o] = 1.0;
        let wall = Contour::new(&[[0.0, 0.05], [0.5, 0.05], [1.0, 0.05]]).unwrap();
        let run = |double: bool| -> (f64, f64) {
            let g = Grid::new(&wall, 200, 3, 8, true, None);
            let mut s = Solver::new(g, mech.clone(), 1e5, 300.0, &y_n2, 0.4, 0.05);
            s.double_flux = double;
            let (p0, u0) = (1e5, 100.0);
            for c in 0..s.g.nc {
                let x = s.g.cen[c][0];
                if (0.2..0.4).contains(&x) {
                    s.set_cell(c, p0, 1000.0, [u0, 0.0, 0.0], &y_h2o);
                } else {
                    s.set_cell(c, p0, 300.0, [u0, 0.0, 0.0], &y_n2);
                }
            }
            assert_eq!(s.prim(), 0);
            // inflow of N2 at 100 m/s and 1 bar (stagnation state of the frozen isentrope), outflow at 1 bar
            let mix = mech.mix(&y_n2);
            let t0 = mix.t_from_h(mix.h(300.0) + 0.5 * u0 * u0, 300.0);
            let pt = p0 * ((mix.s0(t0) - mix.s0(300.0)) / mix.r).exp();
            let inflow = Inflow::new(&mech, pt, t0, &y_n2);
            let amb = Ambient { p: p0, t: 300.0, y: y_n2.clone(), asym: 0.0, dir: [0.0, 1.0, 0.0], push: true, vel: [0.0; 3] };
            let mut acc = Acc::default();
            let mut t = 0.0;
            while t < 1e-3 {
                let dt = s.dt_cfl().min(1e-3 - t);
                s.step(dt, &inflow, &amb, &mut acc).unwrap();
                t += dt;
            }
            // the contacts are at x ≈ 0.3 and 0.5 now; away from the ends
            let (mut dp, mut du) = (0.0f64, 0.0f64);
            for c in 0..s.g.nc {
                let x = s.g.cen[c][0];
                if (0.15..0.7).contains(&x) {
                    dp = dp.max((s.p[c] - p0).abs() / p0);
                    du = du.max((s.vel[c][0] - u0).abs() / u0);
                }
            }
            (dp, du)
        };
        let (dp_c, du_c) = run(false);
        let (dp_d, du_d) = run(true);
        assert!(dp_c > 3e-3, "conservative: the contact should disturb the pressure ({dp_c})");
        assert!(dp_d < 0.2 * dp_c && dp_d < 3e-3, "double flux: pressure deviation {dp_d} (conservative {dp_c})");
        assert!(du_d < 0.2 * du_c, "double flux: velocity deviation {du_d} (conservative {du_c})");
    }
}
