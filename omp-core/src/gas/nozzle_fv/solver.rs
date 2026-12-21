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

use super::grid::{BND, Bc, Grid, IDX, NBR, V3, lsq_apply};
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

/// Floating-point emulation and number formats (development switch for precision studies): with `work` the arithmetic stays f64, but the results a GPU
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
    /// development: the scheme before the face-reconstruction and limiter fixes (environment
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
            OLD.call_once(|| {
                eprintln!(
                    "nozzle_fv: OMP_NOZZLE_OLD: face rule {}, limiter threshold {}",
                    if p.old_face { "old" } else { "new" },
                    if p.old_limiter { "old" } else { "new" }
                )
            });
        }
        if p.work || p.fixed {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                if p.fixed {
                    eprintln!("nozzle_fv: OMP_NOZZLE_PREC=fixed: scaled-integer conserved state (i64 cell amounts)")
                } else {
                    eprintln!(
                        "nozzle_fv: OMP_NOZZLE_PREC emulation on (work f32, state {})",
                        if p.state { "f32" } else { "f64" }
                    )
                }
            });
        }
        p
    }
    /// Newton tolerance of the temperature recovery: 1e-9 relative is below the f32 resolution.
    #[inline]
    fn t_tol(self) -> f64 {
        if self.work { 1e-5 } else { 1e-9 }
    }
}

/// The constants and thresholds of the scheme, for the development dump of a run (`dump.rs`): another
/// implementation of the solver reproduces it from these values and the formulas named here.
pub fn scheme_constants() -> serde_json::Value {
    use serde_json::{Map, Value, json};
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
            "lsq": "grad = lsq_inv * sum_o (x_o - x_c)/|x_o - x_c|^2 (q_o - q_c) over interior neighbours plus virtual slip-wall mirror ghosts (q_g = q_c for scalars, v_g = v_c - 2 (v_c . n) n for velocity; interior-only when old_face is set)",
        }),
    );
    put(
        "shock_sensor",
        json!("max over interior neighbours |p_o - p_c| / min(p_o, p_c) > SHOCK_JUMP: HLLE on all faces of the cell"),
    );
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
    put(
        "wall_flux",
        json!("momentum only, exact 1D Riemann mirror-wall pressure p* (symmetric shock for u_n > 0, symmetric isentropic rarefaction for u_n <= 0, 0 in vacuum)"),
    );
    put(
        "far_field",
        json!("subsonic homentropic far field: 1D Riemann invariants R+/R- when |u_n,l| < c_l, |u_n,amb| < c_amb, |s_l/s_amb - 1| < 0.02 and |gamma_l - gamma_amb| < 0.01; HLLC otherwise"),
    );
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
    if on { x as f32 as f64 } else { x }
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
    if r.abs() < 4.611_686_018_427_388e18 { Some(r as i64) } else { None }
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
    fn pull(
        sc: &[f64],
        ns: usize,
        vol: f64,
        u: &[f64],
        before: &[f64],
        m: &mut [i64],
        keep_mass: bool,
    ) -> Option<(i128, i128)> {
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

/// Flat, cache-friendly NASA-7 thermodynamic evaluator built once from `Mech::tables()`.
/// Stores only the 6 coefficients `[a2..a7]` used by `e(T)` and `cp(T)` (dropping unused `a0, a1, a8`),
/// avoiding `Vec<Vec>` indirection on reconstructed face states whose composition differs from the cell's.
struct FastThermo {
    n_int: usize,
    ns: usize,
    breaks: [f64; 8],
    inv_w: Vec<f64>,
    is_nasa7: bool,
    /// Flat `[interval * ns + species]` storing `[a2, a3, a4, a5, a6, a7] / W`.
    coef7: Vec<[f64; 6]>,
}

impl FastThermo {
    fn from_mech(mech: &Mech) -> FastThermo {
        let (br, coef, inv_w) = mech.tables();
        let n_int = coef.len();
        let ns = mech.n();
        let mut breaks = [f64::INFINITY; 8];
        for (i, &b) in br.iter().enumerate().take(8) {
            breaks[i] = b;
        }
        let is_nasa7 = coef.iter().all(|iv| iv.iter().all(|a| a[0] == 0.0 && a[1] == 0.0));
        let mut coef7 = Vec::new();
        if is_nasa7 {
            coef7.reserve(n_int * ns);
            for iv in coef {
                for a in iv {
                    coef7.push([a[2], a[3], a[4], a[5], a[6], a[7]]);
                }
            }
        }
        FastThermo { n_int, ns, breaks, inv_w: inv_w.to_vec(), is_nasa7, coef7 }
    }

    fn empty() -> FastThermo {
        FastThermo {
            n_int: 0,
            ns: 0,
            breaks: [f64::INFINITY; 8],
            inv_w: Vec::new(),
            is_nasa7: false,
            coef7: Vec::new(),
        }
    }

    /// `(R, T, e(T), gamma(T))` at `(y, rho, p)`, algebraically identical to `Mech::rp_state`.
    #[inline]
    fn rp_state(&self, mech: &Mech, y: &[f64], rho: f64, p: f64) -> (f64, f64, f64, f64) {
        if !self.is_nasa7 {
            return mech.rp_state(y, rho, p);
        }
        let mut sum_w = 0.0;
        for (k, &yk) in y.iter().enumerate() {
            if yk != 0.0 {
                sum_w += yk * self.inv_w[k];
            }
        }
        let r = RU * sum_w;
        let t = p / (rho * r);
        let mut i = 0;
        while i + 1 < self.n_int && t > self.breaks[i] {
            i += 1;
        }
        let slice = &self.coef7[i * self.ns..(i + 1) * self.ns];
        let mut c = [0.0f64; 6];
        for (k, &yk) in y.iter().enumerate() {
            if yk != 0.0 {
                let a = &slice[k];
                c[0] += yk * a[0];
                c[1] += yk * a[1];
                c[2] += yk * a[2];
                c[3] += yk * a[3];
                c[4] += yk * a[4];
                c[5] += yk * a[5];
            }
        }
        let cp_r = c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * c[4])));
        let h_r = t * (c[0] + t * (c[1] * 0.5 + t * (c[2] * (1.0 / 3.0) + t * (c[3] * 0.25 + t * c[4] * 0.2)))) + c[5];
        let cp = RU * cp_r;
        (r, t, RU * h_r - r * t, cp / (cp - r))
    }
}

/// Reduced 1-stream or 2-stream frozen mixture thermodynamics: `Y(Z) = Z * Y_A + (1 - Z) * Y_B`.
/// Because ideal-gas mixture NASA polynomials and `R` are strictly linear in mass fractions,
/// evaluating `(e, cp, R)` from the two L1-cached stream `Mix` objects is exact to machine precision
/// and eliminates all per-cell `Mix` storage and `mix_into` passes.
#[derive(Clone, Debug)]
pub struct TwoStream {
    pub mix_a: Mix,
    pub mix_b: Mix,
    pub one_stream: bool,
}

impl TwoStream {
    #[inline(always)]
    pub fn r(&self, z: f64) -> f64 {
        if self.one_stream || z == 1.0 {
            self.mix_a.r
        } else if z == 0.0 {
            self.mix_b.r
        } else {
            z * self.mix_a.r + (1.0 - z) * self.mix_b.r
        }
    }

    #[inline(always)]
    pub fn e_cp(&self, z: f64, t: f64) -> (f64, f64) {
        if self.one_stream || z == 1.0 {
            self.mix_a.e_cp(t)
        } else if z == 0.0 {
            self.mix_b.e_cp(t)
        } else {
            let (ea, cpa) = self.mix_a.e_cp(t);
            let (eb, cpb) = self.mix_b.e_cp(t);
            let zb = 1.0 - z;
            (z * ea + zb * eb, z * cpa + zb * cpb)
        }
    }

    #[inline(always)]
    pub fn e(&self, z: f64, t: f64) -> f64 {
        if self.one_stream || z == 1.0 {
            self.mix_a.e(t)
        } else if z == 0.0 {
            self.mix_b.e(t)
        } else {
            z * self.mix_a.e(t) + (1.0 - z) * self.mix_b.e(t)
        }
    }

    #[inline(always)]
    pub fn cp(&self, z: f64, t: f64) -> f64 {
        if self.one_stream || z == 1.0 {
            self.mix_a.cp(t)
        } else if z == 0.0 {
            self.mix_b.cp(t)
        } else {
            z * self.mix_a.cp(t) + (1.0 - z) * self.mix_b.cp(t)
        }
    }

    #[inline(always)]
    pub fn gamma(&self, z: f64, t: f64) -> f64 {
        let r = self.r(z);
        let cp = self.cp(z, t);
        cp / (cp - r)
    }

    #[inline(always)]
    pub fn rp_state(&self, z: f64, rho: f64, p: f64) -> (f64, f64, f64, f64) {
        let r = self.r(z);
        let t = p / (rho * r);
        let (e, cp) = self.e_cp(z, t);
        (r, t, e, cp / (cp - r))
    }

    /// Temperature with internal energy `e` at mixture fraction `z` (Newton + bisection fallback).
    #[inline]
    pub fn t_of_e(&self, z: f64, e: f64, guess: f64, tol: f64) -> Option<(f64, f64)> {
        if self.one_stream || z == 1.0 {
            return t_of_e(&self.mix_a, e, guess, tol);
        }
        if z == 0.0 {
            return t_of_e(&self.mix_b, e, guess, tol);
        }
        if !e.is_finite() {
            return None;
        }
        let r = z * self.mix_a.r + (1.0 - z) * self.mix_b.r;
        let mut t = guess.clamp(T_FLOOR, 9000.0);
        let (mut et, mut cpt) = self.e_cp(z, t);
        for _ in 0..12 {
            let f = et - e;
            let d = (cpt - r).max(50.0);
            let tn = (t - f / d).clamp(0.5 * t, 2.0 * t).clamp(T_FLOOR, T_MAX);
            let (en, cpn) = self.e_cp(z, tn);
            if (tn - t).abs() < tol * t {
                if (en - e).abs() <= 1e-6 * (e.abs() + (cpn - r) * tn) {
                    return Some((tn, cpn));
                }
                break;
            }
            t = tn;
            et = en;
            cpt = cpn;
        }
        let (mut lo, mut hi) = (T_FLOOR, T_MAX);
        if self.e(z, lo) > e || self.e(z, hi) < e {
            return None;
        }
        for _ in 0..60 {
            let m = 0.5 * (lo + hi);
            if self.e(z, m) > e {
                hi = m;
            } else {
                lo = m;
            }
        }
        let t = 0.5 * (lo + hi);
        Some((t, self.cp(z, t)))
    }
}

/// HLLC / HLLE flux through a face of unit normal `n` and area `a` (times the area) into `out`
/// (`ns` species, 3 momentum, energy), with optional single-pass double-flux frozen-EOS energy fluxes
/// for the owner (`df_o`) and/or neighbour (`df_n`) reusing the exact same wave speeds `(S_L, S_R, S_*)`.
/// Returns `(e_flux_owner, e_flux_neighbour)` and stores `e_flux_owner` in `out[ns + 3]`.
#[inline]
fn riemann_ex(
    l: &St,
    yl: &[f64],
    r: &St,
    yr: &[f64],
    n: V3,
    a: f64,
    hlle: bool,
    out: &mut [f64],
    df_o: Option<(f64, f64)>,
    df_n: Option<(f64, f64)>,
) -> (f64, f64) {
    let ns = yl.len();
    // vacuum on both sides (near the far field of an under-expanded plume): no flux but the pressure
    if !(l.rho > 1e-12 && r.rho > 1e-12) || !(l.c.is_finite() && r.c.is_finite()) {
        out.iter_mut().for_each(|x| *x = 0.0);
        let pm = 0.5 * (l.p.max(0.0) + r.p.max(0.0));
        for d in 0..3 {
            out[ns + d] = a * pm * n[d];
        }
        return (0.0, 0.0);
    }
    let (unl, unr) = (dot(l.v, n), dot(r.v, n));
    let ke_l = 0.5 * dot(l.v, l.v);
    let ke_r = 0.5 * dot(r.v, r.v);
    let el = l.rho * (l.e + ke_l);
    let er = r.rho * (r.e + ke_r);
    // Einfeldt's estimates (Einfeldt 1988; Toro 2009, eqs. 10.51–10.53): positively conservative
    let (ql, qr) = (l.rho.sqrt(), r.rho.sqrt());
    let inv_q = 1.0 / (ql + qr);
    let ut = (ql * unl + qr * unr) * inv_q;
    let eta2 = 0.5 * ql * qr * inv_q * inv_q;
    let du = unr - unl;
    let dt = ((ql * l.c * l.c + qr * r.c * r.c) * inv_q + eta2 * du * du).sqrt();
    let sl = (unl - l.c).min(ut - dt);
    let sr = (unr + r.c).max(ut + dt);
    if sl >= 0.0 || sr <= 0.0 {
        // supersonic: upwind flux
        let from_l = sl >= 0.0;
        let (s, y, un, ee, ke_s) = if from_l { (l, yl, unl, el, ke_l) } else { (r, yr, unr, er, ke_r) };
        let m = s.rho * un;
        let am = a * m;
        for k in 0..ns {
            out[k] = am * y[k];
        }
        for d in 0..3 {
            out[ns + d] = a * (m * s.v[d] + s.p * n[d]);
        }
        let e_cons = if df_o.is_some() && df_n.is_some() { 0.0 } else { a * (ee + s.p) * un };
        let e_o = match df_o {
            Some((elo, ero)) => a * (s.rho * (if from_l { elo } else { ero } + ke_s) + s.p) * un,
            None => e_cons,
        };
        let e_n = match df_n {
            Some((eln, ern)) => a * (s.rho * (if from_l { eln } else { ern } + ke_s) + s.p) * un,
            None => e_cons,
        };
        out[ns + 3] = e_o;
        return (e_o, e_n);
    }
    let den = l.rho * (sl - unl) - r.rho * (sr - unr);
    if hlle || !(den.abs() > 1e-300) {
        let w = 1.0 / (sr - sl).max(1e-12);
        let aw = a * w;
        let (ml, mr) = (l.rho * unl, r.rho * unr);
        let slsr = sl * sr;
        for k in 0..ns {
            out[k] = aw * (sr * ml * yl[k] - sl * mr * yr[k] + slsr * (r.rho * yr[k] - l.rho * yl[k]));
        }
        for d in 0..3 {
            let fl = ml * l.v[d] + l.p * n[d];
            let fr = mr * r.v[d] + r.p * n[d];
            out[ns + d] = aw * (sr * fl - sl * fr + slsr * (r.rho * r.v[d] - l.rho * l.v[d]));
        }
        let hlle_e = |elv: f64, erv: f64| aw * (sr * (elv + l.p) * unl - sl * (erv + r.p) * unr + slsr * (erv - elv));
        let e_cons = if df_o.is_some() && df_n.is_some() { 0.0 } else { hlle_e(el, er) };
        let e_o = match df_o {
            Some((elo, ero)) => hlle_e(l.rho * (elo + ke_l), r.rho * (ero + ke_r)),
            None => e_cons,
        };
        let e_n = match df_n {
            Some((eln, ern)) => hlle_e(l.rho * (eln + ke_l), r.rho * (ern + ke_r)),
            None => e_cons,
        };
        out[ns + 3] = e_o;
        return (e_o, e_n);
    }
    let sm = (r.p - l.p + l.rho * unl * (sl - unl) - r.rho * unr * (sr - unr)) / den;
    let from_l = sm >= 0.0;
    let (s, y, un, ee, sk, ke_s) = if from_l { (l, yl, unl, el, sl, ke_l) } else { (r, yr, unr, er, sr, ke_r) };
    // F* = F + S (U* − U), U* = ρ (S − u)/(S − S*) [Y, u + (S* − u) n, E/ρ + (S* − u)(S* + p/(ρ(S − u)))]
    let m = s.rho * un;
    let f = s.rho * (sk - un) / (sk - sm);
    let mf = a * (m + sk * (f - s.rho));
    for k in 0..ns {
        out[k] = mf * y[k];
    }
    for d in 0..3 {
        let us = s.v[d] + (sm - un) * n[d];
        out[ns + d] = a * (m * s.v[d] + s.p * n[d] + sk * (f * us - s.rho * s.v[d]));
    }
    let delta_e = (sm - un) * (sm + s.p / (s.rho * (sk - un)));
    let inv_rho = 1.0 / s.rho;
    let hllc_e = |eev: f64| {
        let es = f * (eev * inv_rho + delta_e);
        a * ((eev + s.p) * un + sk * (es - eev))
    };
    let e_cons = if df_o.is_some() && df_n.is_some() { 0.0 } else { hllc_e(ee) };
    let e_o = match df_o {
        Some((elo, ero)) => hllc_e(s.rho * (if from_l { elo } else { ero } + ke_s)),
        None => e_cons,
    };
    let e_n = match df_n {
        Some((eln, ern)) => hllc_e(s.rho * (if from_l { eln } else { ern } + ke_s)),
        None => e_cons,
    };
    out[ns + 3] = e_o;
    (e_o, e_n)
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
/// Fewest cells (or faces) per parallel task: sized to avoid tiny Rayon barriers on 2D and LTS subsets.
const MIN_LEN: usize = 128;
/// Below this item count, run cell/interior-face passes serially to avoid Rayon wakeup overhead.
const PAR_THRESH: usize = 256;
/// Below this boundary-face count, run boundary-face fluxes serially (avoids nested `rayon::join` on 2D).
const PAR_THRESH_BND: usize = 512;
/// Maximum power-of-2 local time stepping level (stride 2^5 = 32).
const LTS_MAX_LEVEL: usize = 5;

/// Disjoint-index raw pointer wrapper for parallel updates over deduplicated cell/face index lists.
#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
// SAFETY: only used when every parallel worker accesses strictly disjoint indices.
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}
impl<T> SyncMutPtr<T> {
    #[inline(always)]
    fn ptr(self) -> *mut T {
        self.0
    }
}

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

/// Cached equilibrium state of a cell for guarding redundant `EqTable::apply` evaluations.
#[derive(Clone, Copy, Default)]
struct EqCellState {
    /// 0 = unknown, 1 = equilibrated, 2 = frozen (outside table)
    kind: u8,
    t: f64,
    rho: f64,
    e: f64,
    yi: f64,
}

/// Shared read-only data of the per-cell primitive-variable recovery ([`PrimCtx::cell`]).
struct PrimCtx<'a> {
    mech: &'a Mech,
    g: &'a Grid,
    ns: usize,
    ny_rec: usize,
    wedge: bool,
    frozen: bool,
    any_df: bool,
    v_cap: f64,
    t_cap: f64,
    gs: &'a [f64],
    e0s: &'a [f64],
    df: &'a [bool],
    eps: &'a [f64],
    two_stream: Option<&'a TwoStream>,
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
    mx: Option<&'a mut Mix>,
    /// contiguous reconstructed variables (ρ, u, v, w, p, [Y_k or Z])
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
        let (a, area) = if e & BND != 0 {
            if g.b_kind[i] == Bc::Wedge {
                continue;
            }
            (g.b_a[i], g.b_area[i])
        } else {
            (g.f_a[i], g.f_area[i])
        };
        lam += dot(v, a).abs() + cs * area;
    }
    2.0 * g.vol[c] / lam.max(1e-300)
}

impl PrimCtx<'_> {
    /// Primitive variables of one cell from its conserved ones (the non-physical states are counted in `bad`
    /// and false is returned, the cell's primitive state is then left as it was); `want_dt` also stores the
    /// cell's Courant limit.
    #[inline]
    fn cell(&self, ci: usize, w: &mut CellRef<'_>, want_dt: bool) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let (ns, ny_rec) = (self.ns, self.ny_rec);
        let (u, y) = (&mut *w.u, &mut *w.y);
        let eps = self.eps;
        let is_df = self.frozen && self.any_df && self.df[ci];
        // negative partial densities (overshoots of the species fluxes) are zeroed and the positive ones
        // rescaled to the cell density, so that the mass is conserved
        let r: f64 = if ns == 1 {
            u[0]
        } else if ns == 2 {
            u[0] + u[1]
        } else {
            u[..ns].iter().sum()
        };
        if ns > 1 && r > 0.0 && u[..ns].iter().any(|x| *x < 0.0) {
            let pos: f64 = u[..ns].iter().filter(|x| **x > 0.0).sum();
            let mut de = 0.0;
            for k in 0..ns {
                let nk = if u[k] > 0.0 { u[k] * r / pos } else { 0.0 };
                de += eps[k] * (nk - u[k]);
                u[k] = nk;
            }
            if is_df {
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
        let inv_r = 1.0 / r;
        let mut v = [u[ns] * inv_r, u[ns + 1] * inv_r, u[ns + 2] * inv_r];
        let (tt, pp, cs);
        if let Some(ts) = self.two_stream {
            let z = if ts.one_stream {
                y[0] = 1.0;
                1.0
            } else {
                let z0 = q32(q, u[0] * inv_r);
                y[0] = z0;
                y[1] = q32(q, u[1] * inv_r);
                z0
            };
            let r_gas = ts.r(z);
            if is_df {
                let ey: f64 = (0..ns).map(|k| eps[k] * u[k]).sum();
                pp = (self.gs[ci] - 1.0) * (u[ns + 3] - 0.5 * r * dot(v, v) - r * self.e0s[ci] - ey);
                tt = pp / (r * r_gas);
                if !(pp > 0.0) || !(tt > T_FLOOR) || !(tt < T_MAX) {
                    self.bad.fetch_add(1, Relaxed);
                    return false;
                }
                cs = (ts.gamma(z, tt) * r_gas * tt).sqrt();
            } else {
                let vv = dot(v, v);
                if vv > self.v_cap * self.v_cap {
                    v = scale(v, self.v_cap / vv.sqrt());
                    for d in 0..3 {
                        u[ns + d] = r * v[d];
                    }
                    self.capped.fetch_add(1, Relaxed);
                }
                let ec = ts.e(z, self.t_cap);
                let ke = 0.5 * dot(v, v);
                if u[ns + 3] * inv_r - ke > ec {
                    u[ns + 3] = r * (ec + ke);
                    self.capped.fetch_add(1, Relaxed);
                }
                let e = q32(q, u[ns + 3] * inv_r - 0.5 * dot(v, v));
                let (t_new, cp) = match ts.t_of_e(z, e, *w.t, self.prec.t_tol()) {
                    Some(x) => x,
                    None if e.is_finite() && e < ts.e(z, T_FLOOR) => {
                        let ef = ts.e(z, T_FLOOR);
                        let ke_avail = u[ns + 3] * inv_r - ef;
                        let k0 = 0.5 * dot(v, v);
                        if ke_avail > 0.0 && k0 > 0.0 {
                            v = scale(v, (ke_avail / k0).sqrt());
                        } else {
                            v = [0.0; 3];
                            u[ns + 3] = r * ef;
                        }
                        for d in 0..3 {
                            u[ns + d] = r * v[d];
                        }
                        self.floored.fetch_add(1, Relaxed);
                        (T_FLOOR, ts.cp(z, T_FLOOR))
                    }
                    None => {
                        self.bad.fetch_add(1, Relaxed);
                        return false;
                    }
                };
                tt = t_new;
                pp = r * r_gas * tt;
                cs = (cp / (cp - r_gas) * r_gas * tt).sqrt();
            }
        } else {
            let mx = w.mx.as_deref_mut().expect("cell Mix");
            let mut y_same = mx.r > 0.0;
            for k in 0..ns {
                let yk = q32(q, u[k] * inv_r);
                if yk != y[k] {
                    y[k] = yk;
                    y_same = false;
                }
            }
            if !y_same {
                self.mech.mix_into(y, mx);
            }
            if is_df {
                // double flux: the pressure from the cell's frozen equation of state of this step,
                // p = (γ* − 1)(ρe − ρe₀*), and T from the ideal-gas law
                let ey: f64 = (0..ns).map(|k| eps[k] * u[k]).sum();
                pp = (self.gs[ci] - 1.0) * (u[ns + 3] - 0.5 * r * dot(v, v) - r * self.e0s[ci] - ey);
                tt = pp / (r * mx.r);
                if !(pp > 0.0) || !(tt > T_FLOOR) || !(tt < T_MAX) {
                    self.bad.fetch_add(1, Relaxed);
                    return false;
                }
                cs = (mx.gamma(tt) * mx.r * tt).sqrt();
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
                let ec = mx.e(self.t_cap);
                let ke = 0.5 * dot(v, v);
                if u[ns + 3] * inv_r - ke > ec {
                    u[ns + 3] = r * (ec + ke);
                    self.capped.fetch_add(1, Relaxed);
                }
                let e = q32(q, u[ns + 3] * inv_r - 0.5 * dot(v, v));
                let (t_new, cp) = match t_of_e(mx, e, *w.t, self.prec.t_tol()) {
                    Some(x) => x,
                    None if e.is_finite() && e < mx.e(T_FLOOR) => {
                        // temperature floor (near-vacuum cells, where the internal energy is the small difference of
                        // total and kinetic energy): the total energy is kept and the velocity reduced so that the
                        // internal energy is that of T_FLOOR; without kinetic energy to spare, the gas is at rest at
                        // T_FLOOR (counted)
                        let ef = mx.e(T_FLOOR);
                        let ke_avail = u[ns + 3] * inv_r - ef;
                        let k0 = 0.5 * dot(v, v);
                        if ke_avail > 0.0 && k0 > 0.0 {
                            v = scale(v, (ke_avail / k0).sqrt());
                        } else {
                            v = [0.0; 3];
                            u[ns + 3] = r * ef;
                        }
                        for d in 0..3 {
                            u[ns + d] = r * v[d];
                        }
                        self.floored.fetch_add(1, Relaxed);
                        (T_FLOOR, mx.cp(T_FLOOR))
                    }
                    None => {
                        self.bad.fetch_add(1, Relaxed);
                        return false;
                    }
                };
                tt = t_new;
                pp = r * mx.r * tt;
                cs = (cp / (cp - mx.r) * mx.r * tt).sqrt();
            }
        }
        let (r, v, tt, pp, cs) = (q32(q, r), q32v(q, v), q32(q, tt), q32(q, pp), q32(q, cs));
        *w.rho = r;
        *w.vel = v;
        *w.t = tt;
        *w.p = pp;
        *w.c = cs;
        let pq = &mut *w.pq;
        pq[0] = r;
        pq[1] = v[0];
        pq[2] = v[1];
        pq[3] = v[2];
        pq[4] = pp;
        if ny_rec > 0 {
            pq[5..5 + ny_rec].copy_from_slice(&y[..ny_rec]);
        }
        if want_dt {
            *w.dtc = q32(q, cell_dt(self.g, ci, v, cs));
        }
        true
    }
}

/// Equilibrates a single cell in place using `tab`, directly updating primitives from the returned `t_eq`
/// without rebuilding `Mix` twice or re-running Newton `t_of_e`, and skipping cells whose `(T, ρ, e, Y_inert)`
/// moved less than `5e-4` relative since their last equilibration. Returns `(bad, frozen)`.
#[inline]
fn equilibrate_one(
    ctx: &PrimCtx<'_>,
    tab: &super::eqtab::EqTable,
    ci: usize,
    w: &mut CellRef<'_>,
    eq_st: &mut EqCellState,
    yc: &mut [f64],
) -> (bool, bool) {
    let ns = ctx.ns;
    let r0 = if ctx.prec.work { w.u[..ns].iter().sum() } else { *w.rho };
    let v = *w.vel;
    let e = w.u[ns + 3] / r0 - 0.5 * dot(v, v);
    let cur_t = *w.t;
    let mut yi = 0.0;
    for &k in &tab.inert {
        yi += w.y[k];
    }
    if !ctx.prec.work
        && eq_st.kind == 1
        && (cur_t - eq_st.t).abs() <= 5e-4 * cur_t
        && (r0 - eq_st.rho).abs() <= 5e-4 * eq_st.rho
        && (e - eq_st.e).abs() <= 5e-4 * (e.abs() + 1e5)
        && (yi - eq_st.yi).abs() <= 1e-5
    {
        return (false, false);
    }
    yc.copy_from_slice(w.y);
    let Some(t_eq) = tab.apply(ctx.mech, r0, e, yc, cur_t) else {
        eq_st.kind = 2;
        return (false, true);
    };
    let q = ctx.prec.work;
    if q {
        let sum: f64 = yc.iter().sum();
        yc.iter_mut().for_each(|x| *x /= sum);
    }
    for k in 0..ns {
        w.u[k] = r0 * yc[k];
    }
    // Near the floor or temperature cap, delegate to the full recovery for exact capping/flooring.
    if t_eq <= T_FLOOR + 5.0 || t_eq >= ctx.t_cap - 5.0 {
        let ok = ctx.cell(ci, w, true);
        if ok {
            *eq_st = EqCellState { kind: 1, t: *w.t, rho: r0, e, yi };
        } else {
            eq_st.kind = 0;
        }
        return (!ok, false);
    }
    for k in 0..ns {
        w.y[k] = q32(q, yc[k]);
    }
    let mx = w.mx.as_deref_mut().expect("equilibrate Mix");
    ctx.mech.mix_into(w.y, mx);
    // One linearized polish step from `t_eq` corrects the bilinear-table interpolation error to O((dt/T)^2) < 1e-8.
    let (et, cpt) = mx.e_cp(t_eq);
    let cv = (cpt - mx.r).max(50.0);
    let dt_cor = (et - e) / cv;
    let (tt, cp) = if dt_cor.abs() < 1e-4 * t_eq {
        ((t_eq - dt_cor).clamp(T_FLOOR, T_MAX), cpt)
    } else {
        match t_of_e(mx, e, t_eq, ctx.prec.t_tol()) {
            Some(x) => x,
            None => {
                let ok = ctx.cell(ci, w, true);
                eq_st.kind = if ok { 1 } else { 0 };
                return (!ok, false);
            }
        }
    };
    let pp = r0 * mx.r * tt;
    let cs = (cp / (cp - mx.r) * mx.r * tt).sqrt();
    let (r, tt, pp, cs) = (q32(q, r0), q32(q, tt), q32(q, pp), q32(q, cs));
    *w.rho = r;
    *w.t = tt;
    *w.p = pp;
    *w.c = cs;
    w.pq[0] = r;
    w.pq[4] = pp;
    w.pq[5..5 + ctx.ny_rec].copy_from_slice(&w.y[..ctx.ny_rec]);
    *w.dtc = q32(q, cell_dt(ctx.g, ci, v, cs));
    *eq_st = EqCellState { kind: 1, t: tt, rho: r0, e, yi };
    (false, false)
}

/// Per-thread buffers of the gradient pass.
struct GradScratch {
    bx: Vec<f64>,
    by: Vec<f64>,
    bz: Vec<f64>,
    qmin: Vec<f64>,
    qmax: Vec<f64>,
}

impl GradScratch {
    fn new(nq: usize) -> GradScratch {
        GradScratch {
            bx: vec![0.0; nq],
            by: vec![0.0; nq],
            bz: vec![0.0; nq],
            qmin: vec![0.0; nq],
            qmax: vec![0.0; nq],
        }
    }
}

/// Per-level cell and face index lists for conservative power-of-2 local time stepping.
#[derive(Default)]
struct LtsLevel {
    /// Cells assigned to this level (sorted unique).
    cells: Vec<u32>,
    /// Level-`L` cells within graph distance 2 of level `L - 1`, updated to midpoint `U_mid`
    /// between the two fine sub-steps of level `L - 1` (sorted unique).
    mid_cells: Vec<u32>,
    /// Cells needing gradients before evaluating `faces` / `bfaces`: `cells` plus direct level-(L+1)
    /// neighbours across `iface_up` (deduplicated).
    grad_cells: Vec<u32>,
    /// Interior faces with `min(lvl[own], lvl[nb]) == L` (strict partition of `0..nf`).
    faces: Vec<u32>,
    /// Upper-interface subset of `faces` where one side has level `L + 1`: `(face, coarse_cell, coarse_is_nb)`.
    iface_up: Vec<(u32, u32, bool)>,
    /// Boundary faces whose owner has level `L` (strict partition of `0..nb`).
    bfaces: Vec<u32>,
    /// Exit-station interior faces (external domain only) whose `min(lvl[own], lvl[nb]) == L`.
    exit_faces: Vec<u32>,
}

/// Persistent scratch and schedule for conservative power-of-2 multi-rate SSP-RK2 (zero per-step allocations).
struct LtsScratch {
    enabled: bool,
    cooldown: usize,
    ring_lvl: Vec<u8>,
    ring_dt: Vec<f64>,
    ring_shock: Vec<bool>,
    ring_shock2: Vec<bool>,
    cell_lvl: Vec<u8>,
    mark: Vec<u32>,
    stamp: u32,
    levels: Vec<LtsLevel>,
    /// Saved conserved state at the start of each cell's level step (`nc * nv`).
    u0_lvl: Vec<f64>,
    /// Stage-1 flux rate from same/coarser/boundary faces for level `> 0` cells (`nc * nv`).
    m_st1: Vec<f64>,
    /// Exact time-integrated flux register accumulated from finer interface faces (`nc * nv`).
    f_reg: Vec<f64>,
    /// Macro-step conserved state backup (`nc * nv`) for exact rollback on retry.
    u_macro: Vec<f64>,
}

impl LtsScratch {
    fn new(nc: usize, nv: usize, n_rings: usize) -> LtsScratch {
        let enabled = match std::env::var("OMP_NOZZLE_LTS").as_deref() {
            Ok("0") | Ok("off") | Ok("false") => false,
            Ok("1") | Ok("on") | Ok("true") => true,
            _ => nc >= 5000,
        };
        LtsScratch {
            enabled,
            cooldown: 1,
            ring_lvl: vec![0; n_rings],
            ring_dt: vec![f64::INFINITY; n_rings],
            ring_shock: vec![false; n_rings],
            ring_shock2: vec![false; n_rings],
            cell_lvl: vec![0; nc],
            mark: vec![0; nc],
            stamp: 0,
            levels: (0..=LTS_MAX_LEVEL).map(|_| LtsLevel::default()).collect(),
            u0_lvl: vec![0.0; nc * nv],
            m_st1: vec![0.0; nc * nv],
            f_reg: vec![0.0; nc * nv],
            u_macro: Vec::new(),
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }
}

pub struct Solver {
    pub g: Grid,
    pub mech: Arc<Mech>,
    pub ns: usize,
    /// conserved variables per cell: ρY_k (ns), ρu, ρv, ρw, ρE
    pub nv: usize,
    /// number of reconstructed composition scalars (0 in 1-stream, 1 in 2-stream, ns in full/subset)
    ny_rec: usize,
    /// reconstructed variables: ρ, u, v, w, p, [composition scalars]
    nq: usize,
    pub u: Vec<f64>,
    pub rho: Vec<f64>,
    pub vel: Vec<V3>,
    pub p: Vec<f64>,
    pub t: Vec<f64>,
    pub c: Vec<f64>,
    pub y: Vec<f64>,
    /// the reconstructed variables of every cell contiguously (nc × nq: ρ, u, v, w, p, ...)
    pq: Vec<f64>,
    /// 2V / Σ_f(|u·A_f| + c|A_f|) of every cell for the current state, made by [`Solver::prim`]
    dtc: Vec<f64>,
    /// mixture of every cell (empty in 1-stream / 2-stream mode where `two_stream` holds the L1-cached streams)
    mix: Vec<Mix>,
    /// fast flat NASA-7 evaluator for face states in full/subset mode
    thermo: FastThermo,
    /// optional 1-stream / 2-stream frozen mixture-fraction reduction
    pub two_stream: Option<TwoStream>,
    grad: Vec<V3>,
    phi: Vec<f64>,
    /// range (min, max) of every reconstructed composition scalar over each cell and its neighbours (nc × ny_rec × 2)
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
    any_df: bool,
    /// persistent flat scratch buffers for `freeze()` (zero per-step heap allocations)
    df_b: Vec<f64>,
    df_jump: Vec<bool>,
    df_tmp: Vec<bool>,
    /// species energies ε_k = e_k(298.15 K) [J/kg] and flat element contents [kmol/kg] (`ns * ne_elem`)
    eps: Vec<f64>,
    elem_flat: Vec<f64>,
    ne_elem: usize,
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
    /// per-cell shifting-equilibrium state cache
    eq_st: Vec<EqCellState>,
    /// conservative power-of-2 local time stepping scratch & schedule
    lts: LtsScratch,
    /// thread pool scoped to the case's thread budget when smaller than the global rayon pool
    pool: Option<Arc<rayon::ThreadPool>>,
}

fn with_pool<R: Send>(pool: Option<&Arc<rayon::ThreadPool>>, f: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(p) if rayon::current_num_threads() > p.current_num_threads() => p.install(f),
        _ => f(),
    }
}

/// Flattened element contents `[species * ne + elem]` [kmol/kg] for `mech`.
fn build_elem_table(mech: &Mech) -> (usize, Vec<f64>) {
    let mut names: Vec<String> = vec![];
    for sp in &mech.species {
        for (e, _) in &sp.elems {
            if !names.contains(e) {
                names.push(e.clone());
            }
        }
    }
    let ne = names.len();
    let mut flat = Vec::with_capacity(mech.n() * ne);
    for sp in &mech.species {
        for e in &names {
            flat.push(sp.atoms(e) / sp.w);
        }
    }
    (ne, flat)
}

impl Solver {
    /// Uniform gas at rest.
    pub fn new(g: Grid, mech: Arc<Mech>, p: f64, t: f64, y: &[f64], cfl: f64, l_ref: f64) -> Solver {
        let ns = mech.n();
        let nv = ns + 4;
        let ny_rec = ns;
        let nq = 5 + ny_rec;
        let nc = g.nc;
        let nf = g.f_own.len();
        let nb = g.b_own.len();
        let n_rings = g.n_rings;
        let budget = crate::run::thread_budget();
        let pool = if budget < rayon::current_num_threads() {
            rayon::ThreadPoolBuilder::new().num_threads(budget).build().ok().map(Arc::new)
        } else {
            None
        };
        let (ne_elem, elem_flat) = build_elem_table(&mech);
        let thermo = FastThermo::from_mech(&mech);
        let eps = (0..ns).map(|k| (mech.species[k].h_rt(T_EPS) - 1.0) * RU * T_EPS / mech.species[k].w).collect();
        let mix_init = mech.mix(y);
        let mut s = Solver {
            ns,
            nv,
            ny_rec,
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
            mix: vec![mix_init; nc],
            thermo,
            two_stream: None,
            grad: vec![[0.0; 3]; nc * nq],
            phi: vec![1.0; nc * nq],
            ybound: vec![0.0; nc * 2 * ny_rec],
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
            any_df: false,
            df_b: vec![0.0; nc * ne_elem],
            df_jump: vec![false; nf],
            df_tmp: vec![false; nc],
            eps,
            elem_flat,
            ne_elem,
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
            eq_st: vec![EqCellState::default(); nc],
            lts: LtsScratch::new(nc, nv, n_rings),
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

    /// Frozen 1-stream (`one_stream = true`, `nv = 5`, `nq = 5`) or 2-stream (`nv = 6`, `nq = 6`)
    /// mixture-fraction solver transporting `(ρ)` or `(ρZ, ρ(1 - Z))` for `Y(Z) = Z Y_A + (1 - Z) Y_B`.
    pub fn new_two_stream(
        g: Grid,
        mech: Arc<Mech>,
        y_a: &[f64],
        y_b: &[f64],
        one_stream: bool,
        p: f64,
        t: f64,
        z0: f64,
        cfl: f64,
        l_ref: f64,
    ) -> Solver {
        let ns = if one_stream { 1 } else { 2 };
        let nv = ns + 4;
        let ny_rec = if one_stream { 0 } else { 1 };
        let nq = 5 + ny_rec;
        let nc = g.nc;
        let nf = g.f_own.len();
        let nb = g.b_own.len();
        let n_rings = g.n_rings;
        let budget = crate::run::thread_budget();
        let pool = if budget < rayon::current_num_threads() {
            rayon::ThreadPoolBuilder::new().num_threads(budget).build().ok().map(Arc::new)
        } else {
            None
        };
        let mix_a = mech.mix(y_a);
        let mix_b = if one_stream { mix_a } else { mech.mix(y_b) };
        let eps_full: Vec<f64> =
            (0..mech.n()).map(|k| (mech.species[k].h_rt(T_EPS) - 1.0) * RU * T_EPS / mech.species[k].w).collect();
        let eps_a: f64 = y_a.iter().zip(&eps_full).map(|(a, b)| a * b).sum();
        let eps_b: f64 = if one_stream { eps_a } else { y_b.iter().zip(&eps_full).map(|(a, b)| a * b).sum() };
        let eps = if one_stream { vec![eps_a] } else { vec![eps_a, eps_b] };
        let (ne_elem, full_elem) = build_elem_table(&mech);
        let mut elem_flat = vec![0.0; ns * ne_elem];
        for j in 0..ne_elem {
            let mut ea = 0.0;
            let mut eb = 0.0;
            for k in 0..mech.n() {
                let ekj = full_elem[k * ne_elem + j];
                ea += y_a[k] * ekj;
                if !one_stream {
                    eb += y_b[k] * ekj;
                }
            }
            elem_flat[j] = ea;
            if !one_stream {
                elem_flat[ne_elem + j] = eb;
            }
        }
        let mut s = Solver {
            ns,
            nv,
            ny_rec,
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
            mix: Vec::new(),
            thermo: FastThermo::empty(),
            two_stream: Some(TwoStream { mix_a, mix_b, one_stream }),
            grad: vec![[0.0; 3]; nc * nq],
            phi: vec![1.0; nc * nq],
            ybound: vec![0.0; nc * 2 * ny_rec],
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
            any_df: false,
            df_b: vec![0.0; nc * ne_elem],
            df_jump: vec![false; nf],
            df_tmp: vec![false; nc],
            eps,
            elem_flat,
            ne_elem,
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
            eq_st: vec![EqCellState::default(); nc],
            lts: LtsScratch::new(nc, nv, n_rings),
            pool,
            g,
            mech,
        };
        let y_init: &[f64] = if one_stream { &[1.0] } else { &[z0, 1.0 - z0] };
        for c in 0..nc {
            s.set_cell(c, p, t, [0.0; 3], y_init);
        }
        let _ = s.prim();
        s
    }

    /// Promotes a 1-stream solver (`nv = 5`) to a 2-stream solver (`nv = 6`) in place, preserving all cell states
    /// (`Z = 1.0` everywhere) without rebuilding the grid.
    pub fn promote_to_two_stream(&mut self, y_a: &[f64], y_b: &[f64]) {
        if !self.two_stream.as_ref().is_some_and(|ts| ts.one_stream) {
            return;
        }
        let nc = self.g.nc;
        let nf = self.g.f_own.len();
        let nb = self.g.b_own.len();
        let mix_a = self.mech.mix(y_a);
        let mix_b = self.mech.mix(y_b);
        let eps_full: Vec<f64> = (0..self.mech.n())
            .map(|k| (self.mech.species[k].h_rt(T_EPS) - 1.0) * RU * T_EPS / self.mech.species[k].w)
            .collect();
        let eps_a: f64 = y_a.iter().zip(&eps_full).map(|(a, b)| a * b).sum();
        let eps_b: f64 = y_b.iter().zip(&eps_full).map(|(a, b)| a * b).sum();
        let (ne_elem, full_elem) = build_elem_table(&self.mech);
        let mut elem_flat = vec![0.0; 2 * ne_elem];
        for j in 0..ne_elem {
            let (mut ea, mut eb) = (0.0, 0.0);
            for k in 0..self.mech.n() {
                let ekj = full_elem[k * ne_elem + j];
                ea += y_a[k] * ekj;
                eb += y_b[k] * ekj;
            }
            elem_flat[j] = ea;
            elem_flat[ne_elem + j] = eb;
        }
        let old_u = std::mem::take(&mut self.u);
        let mut new_u = vec![0.0; nc * 6];
        for c in 0..nc {
            new_u[c * 6] = old_u[c * 5];
            new_u[c * 6 + 1] = 0.0;
            new_u[c * 6 + 2] = old_u[c * 5 + 1];
            new_u[c * 6 + 3] = old_u[c * 5 + 2];
            new_u[c * 6 + 4] = old_u[c * 5 + 3];
            new_u[c * 6 + 5] = old_u[c * 5 + 4];
        }
        self.ns = 2;
        self.nv = 6;
        self.ny_rec = 1;
        self.nq = 6;
        self.u = new_u;
        self.y = vec![0.0; nc * 2];
        self.pq = vec![0.0; nc * 6];
        self.grad = vec![[0.0; 3]; nc * 6];
        self.phi = vec![1.0; nc * 6];
        self.ybound = vec![0.0; nc * 2];
        self.ff = vec![0.0; nf * 7];
        self.fb = vec![0.0; nb * 6];
        self.u0.clear();
        self.eps = vec![eps_a, eps_b];
        self.elem_flat = elem_flat;
        self.ne_elem = ne_elem;
        self.two_stream = Some(TwoStream { mix_a, mix_b, one_stream: false });
        self.lts = LtsScratch::new(nc, 6, self.g.n_rings);
        let _ = self.prim();
    }

    /// Expands a 1-stream or 2-stream solver in place into a full/subset multi-species solver on `new_mech`,
    /// preserving exact conserved mass, species, momentum, and energy without rebuilding the grid.
    pub fn expand_from_two_stream(&mut self, new_mech: Arc<Mech>, y_a_sub: &[f64], y_b_sub: &[f64]) {
        let nc = self.g.nc;
        let nf = self.g.f_own.len();
        let nb = self.g.b_own.len();
        let old_ns = self.ns;
        let old_nv = self.nv;
        let one_stream = self.two_stream.as_ref().is_some_and(|ts| ts.one_stream);
        let old_u = std::mem::take(&mut self.u);
        let ns = new_mech.n();
        let nv = ns + 4;
        let ny_rec = ns;
        let nq = 5 + ny_rec;
        let (ne_elem, elem_flat) = build_elem_table(&new_mech);
        let thermo = FastThermo::from_mech(&new_mech);
        let eps =
            (0..ns).map(|k| (new_mech.species[k].h_rt(T_EPS) - 1.0) * RU * T_EPS / new_mech.species[k].w).collect();
        let mut new_u = vec![0.0; nc * nv];
        for c in 0..nc {
            let ou = &old_u[c * old_nv..(c + 1) * old_nv];
            let nu = &mut new_u[c * nv..(c + 1) * nv];
            if one_stream {
                let rho = ou[0];
                for k in 0..ns {
                    nu[k] = rho * y_a_sub[k];
                }
            } else {
                let (ra, rb) = (ou[0], ou[1]);
                for k in 0..ns {
                    nu[k] = ra * y_a_sub[k] + rb * y_b_sub[k];
                }
            }
            for d in 0..4 {
                nu[ns + d] = ou[old_ns + d];
            }
        }
        let mix_init = new_mech.mix(y_a_sub);
        self.ns = ns;
        self.nv = nv;
        self.ny_rec = ny_rec;
        self.nq = nq;
        self.u = new_u;
        self.y = vec![0.0; nc * ns];
        self.pq = vec![0.0; nc * nq];
        self.mix = vec![mix_init; nc];
        self.thermo = thermo;
        self.two_stream = None;
        self.grad = vec![[0.0; 3]; nc * nq];
        self.phi = vec![1.0; nc * nq];
        self.ybound = vec![0.0; nc * 2 * ny_rec];
        self.ff = vec![0.0; nf * (nv + 1)];
        self.fb = vec![0.0; nb * nv];
        self.u0.clear();
        self.df_b = vec![0.0; nc * ne_elem];
        self.eps = eps;
        self.elem_flat = elem_flat;
        self.ne_elem = ne_elem;
        self.eq_st = vec![EqCellState::default(); nc];
        self.lts = LtsScratch::new(nc, nv, self.g.n_rings);
        self.mech = new_mech;
        let _ = self.prim();
    }

    /// Expands a subset solver in place to a larger mechanism `new_mech`, copying old species `k` into `old_to_new[k]`
    /// without rebuilding the grid.
    pub fn remap_subset(&mut self, new_mech: Arc<Mech>, old_to_new: &[usize]) {
        let nc = self.g.nc;
        let nf = self.g.f_own.len();
        let nb = self.g.b_own.len();
        let old_ns = self.ns;
        let old_nv = self.nv;
        let old_u = std::mem::take(&mut self.u);
        let ns = new_mech.n();
        let nv = ns + 4;
        let ny_rec = ns;
        let nq = 5 + ny_rec;
        let (ne_elem, elem_flat) = build_elem_table(&new_mech);
        let thermo = FastThermo::from_mech(&new_mech);
        let eps =
            (0..ns).map(|k| (new_mech.species[k].h_rt(T_EPS) - 1.0) * RU * T_EPS / new_mech.species[k].w).collect();
        let mut new_u = vec![0.0; nc * nv];
        for c in 0..nc {
            let ou = &old_u[c * old_nv..(c + 1) * old_nv];
            let nu = &mut new_u[c * nv..(c + 1) * nv];
            for k in 0..old_ns {
                nu[old_to_new[k]] = ou[k];
            }
            for d in 0..4 {
                nu[ns + d] = ou[old_ns + d];
            }
        }
        let y_zero = vec![0.0; ns];
        let mix_init = new_mech.mix(&y_zero);
        self.ns = ns;
        self.nv = nv;
        self.ny_rec = ny_rec;
        self.nq = nq;
        self.u = new_u;
        self.y = vec![0.0; nc * ns];
        self.pq = vec![0.0; nc * nq];
        self.mix = vec![mix_init; nc];
        self.thermo = thermo;
        self.two_stream = None;
        self.grad = vec![[0.0; 3]; nc * nq];
        self.phi = vec![1.0; nc * nq];
        self.ybound = vec![0.0; nc * 2 * ny_rec];
        self.ff = vec![0.0; nf * (nv + 1)];
        self.fb = vec![0.0; nb * nv];
        self.u0.clear();
        self.df_b = vec![0.0; nc * ne_elem];
        self.eps = eps;
        self.elem_flat = elem_flat;
        self.ne_elem = ne_elem;
        self.eq_st = vec![EqCellState::default(); nc];
        self.lts = LtsScratch::new(nc, nv, self.g.n_rings);
        self.mech = new_mech;
        let _ = self.prim();
    }

    /// Invalidates the per-cell shifting-equilibrium cache (called whenever the equilibrium table is rebuilt).
    pub fn reset_eq_cache(&mut self) {
        self.eq_st.fill(EqCellState::default());
    }

    /// Sets the state of a cell from (p, T, u, Y) (in reduced 1-/2-stream mode, `y` is `[1.0]` or `[Z, 1 - Z]`).
    pub fn set_cell(&mut self, c: usize, p: f64, t: f64, v: V3, y: &[f64]) {
        let (r_gas, e_int) = if let Some(ts) = &self.two_stream {
            let z = if ts.one_stream { 1.0 } else { y[0] };
            (ts.r(z), ts.e(z, t))
        } else {
            let mix = self.mech.mix(y);
            (mix.r, mix.e(t))
        };
        let rho = p / (r_gas * t);
        let nv = self.nv;
        let u = &mut self.u[c * nv..(c + 1) * nv];
        for k in 0..self.ns {
            u[k] = rho * y[k];
        }
        for d in 0..3 {
            u[self.ns + d] = rho * v[d];
        }
        u[self.ns + 3] = rho * (e_int + 0.5 * dot(v, v));
        self.t[c] = t;
    }

    /// Primitive variables from the conserved ones (and the Courant limit of every cell); the number of cells with
    /// a non-physical state.
    pub fn prim(&mut self) -> usize {
        let pool = self.pool.clone();
        with_pool(pool.as_ref(), || self.prim_inner())
    }

    fn prim_inner(&mut self) -> usize {
        let (ns, nv, ny_rec, nq) = (self.ns, self.nv, self.ny_rec, self.nq);
        let nc = self.g.nc;
        let bad = std::sync::atomic::AtomicUsize::new(0);
        let floored = std::sync::atomic::AtomicUsize::new(0);
        let capped = std::sync::atomic::AtomicUsize::new(0);
        let ctx = PrimCtx {
            mech: &self.mech,
            g: &self.g,
            ns,
            ny_rec,
            wedge: self.g.wedge,
            frozen: self.in_step,
            any_df: self.any_df,
            v_cap: self.v_cap,
            t_cap: self.t_cap,
            gs: &self.gs,
            e0s: &self.e0s,
            df: &self.df,
            eps: &self.eps,
            two_stream: self.two_stream.as_ref(),
            bad: &bad,
            floored: &floored,
            capped: &capped,
            prec: self.prec,
        };
        if self.two_stream.is_some() {
            if nc < PAR_THRESH {
                for ci in 0..nc {
                    let mut w = CellRef {
                        u: &mut self.u[ci * nv..(ci + 1) * nv],
                        rho: &mut self.rho[ci],
                        vel: &mut self.vel[ci],
                        p: &mut self.p[ci],
                        t: &mut self.t[ci],
                        c: &mut self.c[ci],
                        y: &mut self.y[ci * ns..(ci + 1) * ns],
                        mx: None,
                        pq: &mut self.pq[ci * nq..(ci + 1) * nq],
                        dtc: &mut self.dtc[ci],
                    };
                    ctx.cell(ci, &mut w, true);
                }
            } else {
                self.u
                    .par_chunks_mut(nv)
                    .zip(self.rho.par_iter_mut())
                    .zip(self.vel.par_iter_mut())
                    .zip(self.p.par_iter_mut())
                    .zip(self.t.par_iter_mut())
                    .zip(self.c.par_iter_mut())
                    .zip(self.y.par_chunks_mut(ns))
                    .zip(self.pq.par_chunks_mut(nq))
                    .zip(self.dtc.par_iter_mut())
                    .enumerate()
                    .with_min_len(MIN_LEN)
                    .for_each(|(ci, ((((((((u, rho), vel), p), t), c), y), pq), dtc))| {
                        let mut w = CellRef { u, rho, vel, p, t, c, y, mx: None, pq, dtc };
                        ctx.cell(ci, &mut w, true);
                    });
            }
        } else if nc < PAR_THRESH {
            for ci in 0..nc {
                let mut w = CellRef {
                    u: &mut self.u[ci * nv..(ci + 1) * nv],
                    rho: &mut self.rho[ci],
                    vel: &mut self.vel[ci],
                    p: &mut self.p[ci],
                    t: &mut self.t[ci],
                    c: &mut self.c[ci],
                    y: &mut self.y[ci * ns..(ci + 1) * ns],
                    mx: Some(&mut self.mix[ci]),
                    pq: &mut self.pq[ci * nq..(ci + 1) * nq],
                    dtc: &mut self.dtc[ci],
                };
                ctx.cell(ci, &mut w, true);
            }
        } else {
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
                    let mut w = CellRef { u, rho, vel, p, t, c, y, mx: Some(mx), pq, dtc };
                    ctx.cell(ci, &mut w, true);
                });
        }
        self.floored += floored.into_inner();
        self.capped += capped.into_inner();
        bad.into_inner()
    }

    /// Double flux (Abgrall & Karni 2001, J. Comput. Phys. 169; for thermally perfect mixtures Billet & Abgrall
    /// 2003, Comput. Fluids 32; Ma, Lv & Ihme 2017, J. Comput. Phys. 340): detects contact faces where the
    /// element composition jumps by more than `DF_JUMP`, marks cells within two cells of them using persistent
    /// flat scratch buffers (zero heap allocations), and computes the frozen EOS `(γ*, e₀*)` only on marked cells.
    /// Returns whether any cell is active for double flux.
    fn freeze(&mut self) -> bool {
        let g = &self.g;
        let nc = g.nc;
        let nf = g.f_own.len();
        if !self.double_flux {
            if self.any_df {
                self.df.fill(false);
                self.any_df = false;
            }
            return false;
        }
        let ns = self.ns;
        let ne = self.ne_elem;
        if ne == 0 {
            if self.any_df {
                self.df.fill(false);
                self.any_df = false;
            }
            return false;
        }
        let (y, elem_flat) = (&self.y, &self.elem_flat);
        if nc < PAR_THRESH {
            for c in 0..nc {
                let yc = &y[c * ns..(c + 1) * ns];
                let bc = &mut self.df_b[c * ne..(c + 1) * ne];
                bc.fill(0.0);
                for k in 0..ns {
                    let yk = yc[k];
                    if yk != 0.0 {
                        let erow = &elem_flat[k * ne..(k + 1) * ne];
                        for j in 0..ne {
                            bc[j] += yk * erow[j];
                        }
                    }
                }
            }
        } else {
            self.df_b.par_chunks_mut(ne).enumerate().with_min_len(MIN_LEN).for_each(|(c, bc)| {
                let yc = &y[c * ns..(c + 1) * ns];
                bc.fill(0.0);
                for k in 0..ns {
                    let yk = yc[k];
                    if yk != 0.0 {
                        let erow = &elem_flat[k * ne..(k + 1) * ne];
                        for j in 0..ne {
                            bc[j] += yk * erow[j];
                        }
                    }
                }
            });
        }
        let df_b = &self.df_b;
        let any_jump = if nf < PAR_THRESH {
            let mut any = false;
            for f in 0..nf {
                let bo = &df_b[g.f_own[f] as usize * ne..(g.f_own[f] as usize + 1) * ne];
                let bn = &df_b[g.f_nb[f] as usize * ne..(g.f_nb[f] as usize + 1) * ne];
                let (mut d, mut s) = (0.0, 0.0);
                for j in 0..ne {
                    d += (bo[j] - bn[j]).abs();
                    s += bo[j] + bn[j];
                }
                let jflag = d > DF_JUMP * 0.5 * s;
                self.df_jump[f] = jflag;
                any |= jflag;
            }
            any
        } else {
            let any = std::sync::atomic::AtomicBool::new(false);
            self.df_jump.par_iter_mut().enumerate().with_min_len(MIN_LEN).for_each(|(f, jf)| {
                let bo = &df_b[g.f_own[f] as usize * ne..(g.f_own[f] as usize + 1) * ne];
                let bn = &df_b[g.f_nb[f] as usize * ne..(g.f_nb[f] as usize + 1) * ne];
                let (mut d, mut s) = (0.0, 0.0);
                for j in 0..ne {
                    d += (bo[j] - bn[j]).abs();
                    s += bo[j] + bn[j];
                }
                let jflag = d > DF_JUMP * 0.5 * s;
                *jf = jflag;
                if jflag {
                    any.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
            any.into_inner()
        };
        if !any_jump {
            if self.any_df {
                self.df.fill(false);
                self.any_df = false;
            }
            return false;
        }
        // Mark cells touching a jump face, then expand by 2 cells using persistent buffers.
        let df_jump = &self.df_jump;
        if nc < PAR_THRESH {
            for c in 0..nc {
                let mut m = false;
                for &e in &g.cf[g.cf_ptr[c] as usize..g.cf_ptr[c + 1] as usize] {
                    if e & BND == 0 && df_jump[(e & IDX) as usize] {
                        m = true;
                        break;
                    }
                }
                self.df[c] = m;
            }
            for _ in 0..2 {
                for c in 0..nc {
                    let mut m = self.df[c];
                    if !m {
                        for &o in &g.lsq_nb[g.lsq_ptr[c] as usize..g.lsq_ptr[c + 1] as usize] {
                            if self.df[o as usize] {
                                m = true;
                                break;
                            }
                        }
                    }
                    self.df_tmp[c] = m;
                }
                std::mem::swap(&mut self.df, &mut self.df_tmp);
            }
        } else {
            self.df.par_iter_mut().enumerate().with_min_len(MIN_LEN).for_each(|(c, out)| {
                let mut m = false;
                for &e in &g.cf[g.cf_ptr[c] as usize..g.cf_ptr[c + 1] as usize] {
                    if e & BND == 0 && df_jump[(e & IDX) as usize] {
                        m = true;
                        break;
                    }
                }
                *out = m;
            });
            for _ in 0..2 {
                let prev = &self.df;
                self.df_tmp.par_iter_mut().enumerate().with_min_len(MIN_LEN).for_each(|(c, out)| {
                    let mut m = prev[c];
                    if !m {
                        for &o in &g.lsq_nb[g.lsq_ptr[c] as usize..g.lsq_ptr[c + 1] as usize] {
                            if prev[o as usize] {
                                m = true;
                                break;
                            }
                        }
                    }
                    *out = m;
                });
                std::mem::swap(&mut self.df, &mut self.df_tmp);
            }
        }
        // Compute frozen EOS (γ*, e₀*) ONLY on marked double-flux cells using single-pass e_cp.
        let mut count = 0usize;
        let (t, y, eps, mix, ts) = (&self.t, &self.y, &self.eps, &self.mix, self.two_stream.as_ref());
        for c in 0..nc {
            if !self.df[c] {
                continue;
            }
            count += 1;
            let tc = t[c];
            let mut ey = 0.0;
            for k in 0..ns {
                ey += eps[k] * y[c * ns + k];
            }
            let (e_int, cp, r_gas) = if let Some(ts) = ts {
                let z = if ts.one_stream { 1.0 } else { y[c * ns] };
                let (e_i, cp_i) = ts.e_cp(z, tc);
                (e_i, cp_i, ts.r(z))
            } else {
                let m = &mix[c];
                let (e_i, cp_i) = m.e_cp(tc);
                (e_i, cp_i, m.r)
            };
            let gam = cp / (cp - r_gas);
            self.gs[c] = gam;
            self.e0s[c] = e_int - ey - r_gas * tc / (gam - 1.0);
        }
        self.n_df += count;
        self.any_df = count > 0;
        self.any_df
    }

    /// Computes least-squares gradients, Venkatakrishnan limiters and the shock sensor for one cell
    /// using the static LSQ neighbour table precomputed in `Grid::new`.
    #[inline]
    fn gradients_cell(
        g: &Grid,
        pq: &[f64],
        cs_arr: &[f64],
        nq: usize,
        ny_rec: usize,
        first: bool,
        l_ref: f64,
        old_lim: bool,
        s_old: &[f64],
        qw: bool,
        use_wall_lsq: bool,
        sc: &mut GradScratch,
        c: usize,
        gr: &mut [V3],
        ph: &mut [f64],
        sh: &mut bool,
        yb: &mut [f64],
    ) {
        let qc = &pq[c * nq..(c + 1) * nq];
        let s0 = g.lsq_ptr[c] as usize;
        let s1 = g.lsq_ptr[c + 1] as usize;
        let nbs = &g.lsq_nb[s0..s1];
        let wds = &g.lsq_wd[s0..s1];
        let dfs = &g.lsq_df[s0..s1];
        let pc = qc[4];
        let mut jump: f64 = 0.0;
        for &o_u32 in nbs {
            let po = pq[o_u32 as usize * nq + 4];
            jump = jump.max((po - pc).abs() / po.min(pc));
        }
        *sh = jump > SHOCK_JUMP;
        if first {
            ph.fill(0.0);
            gr.fill([0.0; 3]);
            for k in 0..ny_rec {
                let yc = qc[5 + k];
                yb[2 * k] = yc;
                yb[2 * k + 1] = yc;
            }
            return;
        }
        let GradScratch { bx, by, bz, qmin, qmax } = sc;
        let m = if use_wall_lsq { &g.lsq_wall[c] } else { &g.lsq[c] };
        // Venkatakrishnan's threshold (K h / L)³, capped at ε'², times the square of the cell's own scale.
        let eps_f = if old_lim {
            (K_VENKAT * g.h[c] / l_ref).powi(3)
        } else {
            (K_VENKAT * g.h[c] / l_ref).powi(3).min(LIM_CAP * LIM_CAP)
        };
        let cc = cs_arr[c];
        bx.fill(0.0);
        by.fill(0.0);
        bz.fill(0.0);
        qmin.copy_from_slice(qc);
        qmax.copy_from_slice(qc);
        for idx in 0..nbs.len() {
            let o = nbs[idx] as usize;
            let wd = wds[idx];
            let qo = &pq[o * nq..(o + 1) * nq];
            for v in 0..nq {
                let qn = qo[v];
                let dq = qn - qc[v];
                bx[v] += wd[0] * dq;
                by[v] += wd[1] * dq;
                bz[v] += wd[2] * dq;
                qmin[v] = qmin[v].min(qn);
                qmax[v] = qmax[v].max(qn);
            }
        }
        if use_wall_lsq {
            let ws0 = g.lsq_wptr[c] as usize;
            let ws1 = g.lsq_wptr[c + 1] as usize;
            for idx in ws0..ws1 {
                let wd = g.lsq_wwd[idx];
                let nn = g.lsq_wn[idx];
                // Virtual mirror ghost: scalars satisfy q_g = q_c (dq = 0), velocity reflects
                // v_g = v_c - 2 (v_c . n) n (dv_g = -2 (v_c . n) n).
                let un = qc[1] * nn[0] + qc[2] * nn[1] + qc[3] * nn[2];
                let fac = -2.0 * un;
                for d in 0..3 {
                    let v = 1 + d;
                    let dv = fac * nn[d];
                    bx[v] += wd[0] * dv;
                    by[v] += wd[1] * dv;
                    bz[v] += wd[2] * dv;
                    let vg = qc[v] + dv;
                    qmin[v] = qmin[v].min(vg);
                    qmax[v] = qmax[v].max(vg);
                }
            }
        }
        let bdfs: &[V3] = if *sh { &g.lsq_bdf[g.lsq_bptr[c] as usize..g.lsq_bptr[c + 1] as usize] } else { &[] };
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
            for df in dfs {
                let d2 = dot(gv, *df);
                if d2.abs() < 1e-300 {
                    continue;
                }
                let d1 = if d2 > 0.0 { qmax[v] - qcv } else { qmin[v] - qcv };
                let psi = (d1 * d1 + e2 + 2.0 * d1 * d2) / (d1 * d1 + 2.0 * d2 * d2 + d1 * d2 + e2);
                lim = lim.min(psi);
            }
            for df in bdfs {
                let d2 = dot(gv, *df);
                if d2.abs() < 1e-300 {
                    continue;
                }
                let d1 = if d2 > 0.0 { qmax[v] - qcv } else { qmin[v] - qcv };
                let psi = (d1 * d1 + e2 + 2.0 * d1 * d2) / (d1 * d1 + 2.0 * d2 * d2 + d1 * d2 + e2);
                lim = lim.min(psi);
            }
            gr[v] = q32v(qw, gv);
            ph[v] = q32(qw, lim.clamp(0.0, 1.0));
            if v >= 5 {
                yb[2 * (v - 5)] = qmin[v];
                yb[2 * (v - 5) + 1] = qmax[v];
            }
        }
    }

    fn old_lim_scales(&self) -> Vec<f64> {
        let nq = self.nq;
        if !self.prec.old_limiter {
            return Vec::new();
        }
        let mut s_old = vec![0.0; nq];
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
        s_old
    }

    /// Least-squares gradients, Venkatakrishnan limiters and the shock sensor on all cells.
    fn gradients(&mut self) {
        let (nq, ny_rec, nc) = (self.nq, self.ny_rec, self.g.nc);
        let old_lim = self.prec.old_limiter;
        let s_old = self.old_lim_scales();
        let first = self.first_order;
        let l_ref = self.l_ref;
        let qw = self.prec.work;
        let use_wall_lsq = !self.prec.old_face;
        if self.ybound.len() != nc * 2 * ny_rec {
            self.ybound = vec![0.0; nc * 2 * ny_rec];
        }
        let (g, pq, cs_arr) = (&self.g, &self.pq, &self.c);
        if nc < PAR_THRESH {
            let mut sc = GradScratch::new(nq);
            for c in 0..nc {
                let yb: &mut [f64] =
                    if ny_rec > 0 { &mut self.ybound[c * 2 * ny_rec..(c + 1) * 2 * ny_rec] } else { &mut [] };
                Self::gradients_cell(
                    g,
                    pq,
                    cs_arr,
                    nq,
                    ny_rec,
                    first,
                    l_ref,
                    old_lim,
                    &s_old,
                    qw,
                    use_wall_lsq,
                    &mut sc,
                    c,
                    &mut self.grad[c * nq..(c + 1) * nq],
                    &mut self.phi[c * nq..(c + 1) * nq],
                    &mut self.shock[c],
                    yb,
                );
            }
            return;
        }
        let grad_p = SyncMutPtr(self.grad.as_mut_ptr());
        let phi_p = SyncMutPtr(self.phi.as_mut_ptr());
        let sh_p = SyncMutPtr(self.shock.as_mut_ptr());
        let yb_p = SyncMutPtr(self.ybound.as_mut_ptr());
        (0..nc).into_par_iter().with_min_len(MIN_LEN).for_each_init(
            || GradScratch::new(nq),
            |sc, c| {
                // SAFETY: `c` ranges over unique indices `0..nc`.
                unsafe {
                    let gr = std::slice::from_raw_parts_mut(grad_p.ptr().add(c * nq), nq);
                    let ph = std::slice::from_raw_parts_mut(phi_p.ptr().add(c * nq), nq);
                    let sh = &mut *sh_p.ptr().add(c);
                    let yb = if ny_rec > 0 {
                        std::slice::from_raw_parts_mut(yb_p.ptr().add(c * 2 * ny_rec), 2 * ny_rec)
                    } else {
                        &mut []
                    };
                    Self::gradients_cell(
                        g,
                        pq,
                        cs_arr,
                        nq,
                        ny_rec,
                        first,
                        l_ref,
                        old_lim,
                        &s_old,
                        qw,
                        use_wall_lsq,
                        sc,
                        c,
                        gr,
                        ph,
                        sh,
                        yb,
                    );
                }
            },
        );
    }

    /// Least-squares gradients, Venkatakrishnan limiters and the shock sensor on a deduplicated cell subset.
    fn gradients_subset(&mut self, cells: &[u32]) {
        if cells.is_empty() {
            return;
        }
        let (nq, ny_rec, nc) = (self.nq, self.ny_rec, self.g.nc);
        let old_lim = self.prec.old_limiter;
        let s_old = self.old_lim_scales();
        let first = self.first_order;
        let l_ref = self.l_ref;
        let qw = self.prec.work;
        let use_wall_lsq = !self.prec.old_face;
        if self.ybound.len() != nc * 2 * ny_rec {
            self.ybound = vec![0.0; nc * 2 * ny_rec];
        }
        let (g, pq, cs_arr) = (&self.g, &self.pq, &self.c);
        if cells.len() < PAR_THRESH {
            let mut sc = GradScratch::new(nq);
            for &cu in cells {
                let c = cu as usize;
                let yb: &mut [f64] =
                    if ny_rec > 0 { &mut self.ybound[c * 2 * ny_rec..(c + 1) * 2 * ny_rec] } else { &mut [] };
                Self::gradients_cell(
                    g,
                    pq,
                    cs_arr,
                    nq,
                    ny_rec,
                    first,
                    l_ref,
                    old_lim,
                    &s_old,
                    qw,
                    use_wall_lsq,
                    &mut sc,
                    c,
                    &mut self.grad[c * nq..(c + 1) * nq],
                    &mut self.phi[c * nq..(c + 1) * nq],
                    &mut self.shock[c],
                    yb,
                );
            }
            return;
        }
        let grad_p = SyncMutPtr(self.grad.as_mut_ptr());
        let phi_p = SyncMutPtr(self.phi.as_mut_ptr());
        let sh_p = SyncMutPtr(self.shock.as_mut_ptr());
        let yb_p = SyncMutPtr(self.ybound.as_mut_ptr());
        cells.par_iter().with_min_len(MIN_LEN).for_each_init(
            || GradScratch::new(nq),
            |sc, &cu| {
                let c = cu as usize;
                // SAFETY: `cells` contains strictly unique indices in `0..nc`.
                unsafe {
                    let gr = std::slice::from_raw_parts_mut(grad_p.ptr().add(c * nq), nq);
                    let ph = std::slice::from_raw_parts_mut(phi_p.ptr().add(c * nq), nq);
                    let sh = &mut *sh_p.ptr().add(c);
                    let yb = if ny_rec > 0 {
                        std::slice::from_raw_parts_mut(yb_p.ptr().add(c * 2 * ny_rec), 2 * ny_rec)
                    } else {
                        &mut []
                    };
                    Self::gradients_cell(
                        g,
                        pq,
                        cs_arr,
                        nq,
                        ny_rec,
                        first,
                        l_ref,
                        old_lim,
                        &s_old,
                        qw,
                        use_wall_lsq,
                        sc,
                        c,
                        gr,
                        ph,
                        sh,
                        yb,
                    );
                }
            },
        );
    }

    /// Reconstructed state of cell `c` at precomputed offset `d = x_f - cen[c]` (into `y`, normalized), positive.
    #[inline]
    fn face_state_d(&self, c: usize, d: V3, y: &mut [f64]) -> St {
        let (ns, nq) = (self.ns, self.nq);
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
        let qw = self.prec.work;
        if let Some(ts) = &self.two_stream {
            let z = if ts.one_stream {
                y[0] = 1.0;
                1.0
            } else {
                let yb = &self.ybound[c * 2..(c + 1) * 2];
                let zf = rec(5).clamp(yb[0], yb[1]).clamp(0.0, 1.0);
                y[0] = zf;
                y[1] = 1.0 - zf;
                zf
            };
            let (_, _, e, gam) = ts.rp_state(z, rho, p);
            let cs = (gam * p / rho).sqrt();
            if qw {
                y.iter_mut().for_each(|x| *x = q32(qw, *x));
            }
            return St { rho: q32(qw, rho), v: q32v(qw, v), p: q32(qw, p), e: q32(qw, e), c: q32(qw, cs) };
        }
        let mut sum = 0.0;
        // mass fractions clamped to their range over the cell and its neighbours: bounded like Barth–Jespersen
        let yb = &self.ybound[c * 2 * ns..(c + 1) * 2 * ns];
        for k in 0..ns {
            y[k] = rec(5 + k).clamp(yb[2 * k], yb[2 * k + 1]).clamp(0.0, 1.0);
            sum += y[k];
        }
        let yc = &q[5..];
        if sum > 0.0 {
            let inv_s = 1.0 / sum;
            for x in y.iter_mut() {
                *x *= inv_s;
            }
        } else {
            y.copy_from_slice(yc);
        }
        let same =
            if self.prec.old_face { y.iter().zip(yc).all(|(a, b)| (a - b).abs() < 1e-3) } else { y[..] == yc[..] };
        let (e, gam) = if same {
            let mix = &self.mix[c];
            let t = p / (rho * mix.r);
            let (e, cp) = mix.e_cp(t);
            (e, cp / (cp - mix.r))
        } else {
            let (_, _, e, gam) = self.thermo.rp_state(&self.mech, y, rho, p);
            (e, gam)
        };
        let cs = (gam * p / rho).sqrt();
        if qw {
            y.iter_mut().for_each(|x| *x = q32(qw, *x));
        }
        St { rho: q32(qw, rho), v: q32v(qw, v), p: q32(qw, p), e: q32(qw, e), c: q32(qw, cs) }
    }

    /// Specific internal energy and speed of sound of composition `y` at `(rho, p)`.
    #[inline]
    fn rp_e_c(&self, y: &[f64], rho: f64, p: f64) -> (f64, f64) {
        let (_, _, e, gam) = if let Some(ts) = &self.two_stream {
            let z = if ts.one_stream { 1.0 } else { y[0] };
            ts.rp_state(z, rho, p)
        } else {
            self.thermo.rp_state(&self.mech, y, rho, p)
        };
        (e, (gam * p / rho).max(1e-12).sqrt())
    }

    /// Frozen-EOS internal energy `e*(p, rho, y)` for cell `k` (used in single-pass double-flux Riemann).
    #[inline(always)]
    fn frozen_e_val(&self, s: &St, y: &[f64], k: usize) -> f64 {
        let mut ey = 0.0;
        for (a, b) in y.iter().zip(&self.eps) {
            ey += a * b;
        }
        self.e0s[k] + ey + s.p / (s.rho * (self.gs[k] - 1.0))
    }

    /// Ambient `(R, e, c)` computed once per flux pass (supports both full/subset and 1-/2-stream modes).
    #[inline]
    fn amb_thermo(&self, amb: &Ambient) -> (f64, f64, f64) {
        if let Some(ts) = &self.two_stream {
            let z = if ts.one_stream { 1.0 } else { amb.y[0] };
            let r = ts.r(z);
            let (e, cp) = ts.e_cp(z, amb.t);
            let c = (cp / (cp - r) * r * amb.t).max(1e-6).sqrt();
            (r, e, c)
        } else {
            let m = self.mech.mix(&amb.y);
            (m.r, m.e(amb.t), m.sound(amb.t))
        }
    }

    /// Evaluates one interior face flux `f` into `out` (`nv + 1` values: species, momentum, owner energy, neighbour energy).
    #[inline]
    fn flux_interior_one(&self, f: usize, yl: &mut [f64], yr: &mut [f64], out: &mut [f64]) {
        let g = &self.g;
        let nv = self.nv;
        let (o, n) = (g.f_own[f] as usize, g.f_nb[f] as usize);
        let a = g.f_area[f];
        let nn = g.f_n[f];
        let l = self.face_state_d(o, g.f_do[f], yl);
        let r = self.face_state_d(n, g.f_dn[f], yr);
        let hlle = self.first_order || self.shock[o] || self.shock[n];
        let (df_o, df_n) = if self.in_step && self.any_df && (self.df[o] || self.df[n]) {
            let dfo =
                if self.df[o] { Some((self.frozen_e_val(&l, yl, o), self.frozen_e_val(&r, yr, o))) } else { None };
            let dfn =
                if self.df[n] { Some((self.frozen_e_val(&l, yl, n), self.frozen_e_val(&r, yr, n))) } else { None };
            (dfo, dfn)
        } else {
            (None, None)
        };
        let (e_o, e_n) = riemann_ex(&l, yl, &r, yr, nn, a, hlle, &mut out[..nv], df_o, df_n);
        out[nv - 1] = e_o;
        out[nv] = e_n;
        if self.prec.work {
            out.iter_mut().for_each(|x| *x = q32(true, *x));
        }
    }

    /// Evaluates one boundary face flux `f` into `out` (`nv` values).
    #[inline]
    fn flux_boundary_one(
        &self,
        f: usize,
        inflow: &Inflow,
        amb: &Ambient,
        amb_rho: f64,
        amb_e: f64,
        amb_c: f64,
        yl: &mut [f64],
        yr: &mut [f64],
        out: &mut [f64],
    ) {
        let g = &self.g;
        let (ns, nv) = (self.ns, self.nv);
        let o = g.b_own[f] as usize;
        let a = g.b_area[f];
        let nn = g.b_n[f];
        out.fill(0.0);
        let bsolve = |l: &St, yl: &[f64], r: &St, yr: &[f64], out: &mut [f64]| {
            let df_o = if self.in_step && self.any_df && self.df[o] {
                Some((self.frozen_e_val(l, yl, o), self.frozen_e_val(r, yr, o)))
            } else {
                None
            };
            let (e_o, _) = riemann_ex(l, yl, r, yr, nn, a, self.first_order, out, df_o, None);
            out[nv - 1] = e_o;
        };
        match g.b_kind[f] {
            Bc::Wedge => {
                for d in 0..3 {
                    out[ns + d] = self.p[o] * g.b_a[f][d];
                }
            }
            Bc::Far => {
                let l = self.face_state_d(o, g.b_do[f], yl);
                let un_l = dot(l.v, nn);
                let un_amb = dot(amb.vel, nn);
                if l.rho > 1e-12
                    && amb_rho > 1e-12
                    && l.p > 0.0
                    && amb.p > 0.0
                    && l.c.is_finite()
                    && amb_c.is_finite()
                    && l.c > 0.0
                    && amb_c > 0.0
                    && un_l.abs() < l.c
                    && un_amb.abs() < amb_c
                {
                    let gam_l = (l.c * l.c * l.rho / l.p).clamp(1.05, 1.67);
                    let gam_amb = (amb_c * amb_c * amb_rho / amb.p).clamp(1.05, 1.67);
                    let gam = (0.5 * (gam_l + gam_amb)).clamp(1.05, 1.67);
                    let gm1 = gam - 1.0;
                    let s_l = l.p / l.rho.powf(gam);
                    let s_amb = amb.p / amb_rho.powf(gam);
                    // Characteristic Riemann-invariant BC assumes homentropic flow across the far
                    // boundary; hot plumes / contacts fall through to HLLC to avoid spurious jets.
                    if (gam_l - gam_amb).abs() < 0.01 && s_amb > 0.0 && (s_l / s_amb - 1.0).abs() < 0.02 {
                        let rp = un_l + 2.0 * l.c / gm1;
                        let rm = un_amb - 2.0 * amb_c / gm1;
                        let un_s = 0.5 * (rp + rm);
                        let c_s = 0.25 * gm1 * (rp - rm);
                        if c_s > 1e-6 && un_s.abs() < c_s {
                            let (s_ref, v_src, un_src) = if un_s >= 0.0 {
                                yr.copy_from_slice(yl);
                                (s_l, l.v, un_l)
                            } else {
                                yr.copy_from_slice(&amb.y);
                                (s_amb, amb.vel, un_amb)
                            };
                            let rho_s = (c_s * c_s / (gam * s_ref)).max(1e-30).powf(1.0 / gm1);
                            let p_s = (rho_s * c_s * c_s / gam).max(0.0);
                            if rho_s.is_finite() && rho_s > 1e-12 && p_s.is_finite() {
                                let v_s = [
                                    v_src[0] + (un_s - un_src) * nn[0],
                                    v_src[1] + (un_s - un_src) * nn[1],
                                    v_src[2] + (un_s - un_src) * nn[2],
                                ];
                                let (e_s, _) = self.rp_e_c(yr, rho_s, p_s);
                                let s_star = St { rho: rho_s, v: v_s, p: p_s, e: e_s, c: c_s };
                                let e_o = if self.in_step && self.any_df && self.df[o] {
                                    self.frozen_e_val(&s_star, yr, o)
                                } else {
                                    e_s
                                };
                                let m = rho_s * un_s;
                                let am = a * m;
                                for k in 0..ns {
                                    out[k] = am * yr[k];
                                }
                                for d in 0..3 {
                                    out[ns + d] = a * (m * v_s[d] + p_s * nn[d]);
                                }
                                out[nv - 1] = a * (rho_s * (e_o + 0.5 * dot(v_s, v_s)) + p_s) * un_s;
                                return;
                            }
                        }
                    }
                }
                yr.copy_from_slice(&amb.y);
                let r = St { rho: amb_rho, v: amb.vel, p: amb.p, e: amb_e, c: amb_c };
                bsolve(&l, yl, &r, yr, out);
            }
            Bc::Wall | Bc::Base => {
                let l = self.face_state_d(o, g.b_do[f], yl);
                let ps = if l.rho <= 1e-12 || !l.c.is_finite() || l.c <= 0.0 || l.p <= 0.0 {
                    0.0
                } else {
                    let un = dot(l.v, nn);
                    let gam = (l.c * l.c * l.rho / l.p.max(1e-30)).clamp(1.05, 1.67);
                    if un > 0.0 {
                        // Exact symmetric two-shock normal-impact pressure (Toro 2009, Ch. 4).
                        let a_s = 0.25 * (gam + 1.0) * un;
                        l.p + l.rho * un * (a_s + (a_s * a_s + l.c * l.c).sqrt())
                    } else {
                        // Exact symmetric two-rarefaction isentropic pressure (vacuum-clamped).
                        let arg = (1.0 + 0.5 * (gam - 1.0) * un / l.c).max(0.0);
                        l.p * arg.powf(2.0 * gam / (gam - 1.0))
                    }
                };
                for d in 0..3 {
                    out[ns + d] = ps * g.b_a[f][d];
                }
            }
            Bc::Inlet => {
                let l = self.face_state_d(o, g.b_do[f], yl);
                yr.copy_from_slice(&inflow.y);
                let gh = if l.p < inflow.p0 {
                    let tg = inflow.mix.t_isentropic(inflow.t0, inflow.p0, l.p);
                    let rg = l.p / (inflow.mix.r * tg);
                    let w = (2.0 * (inflow.h0 - inflow.mix.h(tg))).max(0.0).sqrt();
                    let (eg, cpg) = inflow.mix.e_cp(tg);
                    let cg = (cpg / (cpg - inflow.mix.r) * inflow.mix.r * tg).max(1e-6).sqrt();
                    St { rho: rg, v: scale(nn, -w), p: l.p, e: eg, c: cg }
                } else {
                    let (e0, cp0) = inflow.mix.e_cp(inflow.t0);
                    let c0 = (cp0 / (cp0 - inflow.mix.r) * inflow.mix.r * inflow.t0).max(1e-6).sqrt();
                    St { rho: inflow.rho0, v: [0.0; 3], p: inflow.p0, e: e0, c: c0 }
                };
                bsolve(&l, yl, &gh, yr, out);
            }
            Bc::Outlet => {
                let l = self.face_state_d(o, g.b_do[f], yl);
                let un = dot(l.v, nn);
                let x = g.b_c[f];
                let rt = (x[1] * x[1] + x[2] * x[2]).sqrt();
                let cphi = if rt > 1e-12 { (x[1] * amb.dir[1] + x[2] * amb.dir[2]) / rt } else { 0.0 };
                let pb = amb.p * (1.0 + amb.asym * cphi);
                if !amb.push && un < 0.0 {
                    let sl = -un.abs() - l.c;
                    let ps = (l.p - l.rho * (sl - un) * un).max(0.0);
                    for d in 0..3 {
                        out[ns + d] = ps * g.b_a[f][d];
                    }
                } else if !amb.push {
                    yr.copy_from_slice(yl);
                    let r = St { rho: l.rho, v: l.v, p: l.p, e: l.e, c: l.c };
                    bsolve(&l, yl, &r, yr, out);
                } else if un >= l.c && pb > l.p {
                    let gm = (l.rho * l.c * l.c / l.p).max(1.0 + 1e-6);
                    let pi = pb / l.p;
                    let w = l.c * (1.0 + 0.5 * (gm + 1.0) / gm * (pi - 1.0)).sqrt();
                    let rho2 = l.rho * ((gm + 1.0) * pi + gm - 1.0) / ((gm - 1.0) * pi + gm + 1.0);
                    let un2 = (un - (pb - l.p) / (l.rho * w)).max(0.0);
                    yr.copy_from_slice(if un2 == 0.0 { &amb.y } else { yl });
                    let (e, cs) = self.rp_e_c(yr, rho2, pb);
                    let v2 = [l.v[0] + (un2 - un) * nn[0], l.v[1] + (un2 - un) * nn[1], l.v[2] + (un2 - un) * nn[2]];
                    let r = St { rho: rho2, v: v2, p: pb, e, c: cs };
                    bsolve(&l, yl, &r, yr, out);
                } else if un >= 0.0 {
                    yr.copy_from_slice(yl);
                    let (e, cs) = self.rp_e_c(yr, l.rho, pb);
                    let r = St { rho: l.rho, v: l.v, p: pb, e, c: cs };
                    bsolve(&l, yl, &r, yr, out);
                } else {
                    yr.copy_from_slice(&amb.y);
                    let rb = amb_rho * pb / amb.p;
                    let r = St { rho: rb, v: [0.0; 3], p: pb, e: amb_e, c: amb_c };
                    bsolve(&l, yl, &r, yr, out);
                }
            }
        }
        if self.prec.work {
            out.iter_mut().for_each(|x| *x = q32(true, *x));
        }
    }

    /// Interior and boundary face fluxes of the current state (all faces).
    fn fluxes(&mut self, inflow: &Inflow, amb: &Ambient) {
        let (ns, nv) = (self.ns, self.nv);
        let nf = self.g.f_own.len();
        let nb = self.g.b_own.len();
        let mut ff = std::mem::take(&mut self.ff);
        let mut fb = std::mem::take(&mut self.fb);
        let this = &*self;
        let (amb_r, amb_e, amb_c) = this.amb_thermo(amb);
        let amb_rho = amb.p / (amb_r * amb.t);
        let mut run_int = || {
            if nf < PAR_THRESH {
                let (mut yl, mut yr) = (vec![0.0; ns], vec![0.0; ns]);
                for (f, out) in ff.chunks_exact_mut(nv + 1).enumerate() {
                    this.flux_interior_one(f, &mut yl, &mut yr, out);
                }
            } else {
                ff.par_chunks_mut(nv + 1).enumerate().with_min_len(MIN_LEN).for_each_init(
                    || (vec![0.0; ns], vec![0.0; ns]),
                    |(yl, yr), (f, out)| {
                        this.flux_interior_one(f, yl, yr, out);
                    },
                );
            }
        };
        let mut run_bnd = || {
            if nb < PAR_THRESH_BND {
                let (mut yl, mut yr) = (vec![0.0; ns], vec![0.0; ns]);
                for (f, out) in fb.chunks_exact_mut(nv).enumerate() {
                    this.flux_boundary_one(f, inflow, amb, amb_rho, amb_e, amb_c, &mut yl, &mut yr, out);
                }
            } else {
                fb.par_chunks_mut(nv).enumerate().with_min_len(MIN_LEN).for_each_init(
                    || (vec![0.0; ns], vec![0.0; ns]),
                    |(yl, yr), (f, out)| {
                        this.flux_boundary_one(f, inflow, amb, amb_rho, amb_e, amb_c, yl, yr, out);
                    },
                );
            }
        };
        if nf >= PAR_THRESH && nb >= PAR_THRESH_BND {
            rayon::join(run_int, run_bnd);
        } else {
            run_int();
            run_bnd();
        }
        self.ff = ff;
        self.fb = fb;
    }

    /// Interior and boundary face fluxes on deduplicated face subsets (used by LTS per level).
    fn fluxes_subset(&mut self, faces: &[u32], bfaces: &[u32], inflow: &Inflow, amb: &Ambient) {
        let (ns, nv) = (self.ns, self.nv);
        let mut ff = std::mem::take(&mut self.ff);
        let mut fb = std::mem::take(&mut self.fb);
        let this = &*self;
        let (amb_r, amb_e, amb_c) = this.amb_thermo(amb);
        let amb_rho = amb.p / (amb_r * amb.t);
        let ff_p = SyncMutPtr(ff.as_mut_ptr());
        let fb_p = SyncMutPtr(fb.as_mut_ptr());
        let run_int = || {
            if faces.len() < PAR_THRESH {
                let (mut yl, mut yr) = (vec![0.0; ns], vec![0.0; ns]);
                for &fu in faces {
                    let f = fu as usize;
                    // SAFETY: `faces` contains strictly unique indices in `0..nf`.
                    let out = unsafe { std::slice::from_raw_parts_mut(ff_p.ptr().add(f * (nv + 1)), nv + 1) };
                    this.flux_interior_one(f, &mut yl, &mut yr, out);
                }
            } else {
                faces.par_iter().with_min_len(MIN_LEN).for_each_init(
                    || (vec![0.0; ns], vec![0.0; ns]),
                    |(yl, yr), &fu| {
                        let f = fu as usize;
                        // SAFETY: `faces` contains strictly unique indices in `0..nf`.
                        let out = unsafe { std::slice::from_raw_parts_mut(ff_p.ptr().add(f * (nv + 1)), nv + 1) };
                        this.flux_interior_one(f, yl, yr, out);
                    },
                );
            }
        };
        let run_bnd = || {
            if bfaces.len() < PAR_THRESH_BND {
                let (mut yl, mut yr) = (vec![0.0; ns], vec![0.0; ns]);
                for &bu in bfaces {
                    let f = bu as usize;
                    // SAFETY: `bfaces` contains strictly unique indices in `0..nb`.
                    let out = unsafe { std::slice::from_raw_parts_mut(fb_p.ptr().add(f * nv), nv) };
                    this.flux_boundary_one(f, inflow, amb, amb_rho, amb_e, amb_c, &mut yl, &mut yr, out);
                }
            } else {
                bfaces.par_iter().with_min_len(MIN_LEN).for_each_init(
                    || (vec![0.0; ns], vec![0.0; ns]),
                    |(yl, yr), &bu| {
                        let f = bu as usize;
                        // SAFETY: `bfaces` contains strictly unique indices in `0..nb`.
                        let out = unsafe { std::slice::from_raw_parts_mut(fb_p.ptr().add(f * nv), nv) };
                        this.flux_boundary_one(f, inflow, amb, amb_rho, amb_e, amb_c, yl, yr, out);
                    },
                );
            }
        };
        if faces.len() >= PAR_THRESH && bfaces.len() >= PAR_THRESH_BND {
            rayon::join(run_int, run_bnd);
        } else {
            run_int();
            run_bnd();
        }
        self.ff = ff;
        self.fb = fb;
    }

    /// Advances the conserved variables of every cell with the residual dU/dt of the face fluxes and recovers
    /// the cell's primitive variables, in one pass over the cells (the fluxes of the faces are complete). Stage 1
    /// (`stage2` false): U ← U + Δt R. Stage 2: U ← ½ (U⁰ + U + Δt R), the Courant limits of the new state are
    /// stored and the double-flux cells are re-synchronized. Returns the number of cells with a non-physical state
    /// and the energy added by the re-synchronization.
    fn update(&mut self, dt: f64, stage2: bool) -> (usize, f64) {
        let (ns, nv, ny_rec, nq) = (self.ns, self.nv, self.ny_rec, self.nq);
        let nc = self.g.nc;
        let bad = std::sync::atomic::AtomicUsize::new(0);
        let floored = std::sync::atomic::AtomicUsize::new(0);
        let capped = std::sync::atomic::AtomicUsize::new(0);
        let ctx = PrimCtx {
            mech: &self.mech,
            g: &self.g,
            ns,
            ny_rec,
            wedge: self.g.wedge,
            frozen: self.in_step,
            any_df: self.any_df,
            v_cap: self.v_cap,
            t_cap: self.t_cap,
            gs: &self.gs,
            e0s: &self.e0s,
            df: &self.df,
            eps: &self.eps,
            two_stream: self.two_stream.as_ref(),
            bad: &bad,
            floored: &floored,
            capped: &capped,
            prec: self.prec,
        };
        let (g, ff, fb, df, u0_all) = (&self.g, &self.ff, &self.fb, &self.df, &self.u0);
        let (qw, qs) = (self.prec.work, self.prec.state);
        let any_df = self.any_df;
        let has_mix = self.two_stream.is_none();
        let u_p = SyncMutPtr(self.u.as_mut_ptr());
        let rho_p = SyncMutPtr(self.rho.as_mut_ptr());
        let vel_p = SyncMutPtr(self.vel.as_mut_ptr());
        let p_p = SyncMutPtr(self.p.as_mut_ptr());
        let t_p = SyncMutPtr(self.t.as_mut_ptr());
        let c_p = SyncMutPtr(self.c.as_mut_ptr());
        let y_p = SyncMutPtr(self.y.as_mut_ptr());
        let mx_p = SyncMutPtr(self.mix.as_mut_ptr());
        let pq_p = SyncMutPtr(self.pq.as_mut_ptr());
        let dtc_p = SyncMutPtr(self.dtc.as_mut_ptr());

        let do_cell = |r: &mut [f64], ci: usize| -> f64 {
            r.fill(0.0);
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
                    r[nv - 1] += s * if e & NBR != 0 { f[nv] } else { f[nv - 1] };
                }
            }
            let iv = g.inv_vol[ci];
            if qw {
                for x in r.iter_mut() {
                    *x = q32(true, *x * iv);
                }
            } else {
                for x in r.iter_mut() {
                    *x *= iv;
                }
            }
            // SAFETY: each `ci` in `0..nc` is accessed exclusively by one worker.
            unsafe {
                let u = std::slice::from_raw_parts_mut(u_p.ptr().add(ci * nv), nv);
                let u0 = &u0_all[ci * nv..(ci + 1) * nv];
                if stage2 {
                    for k in 0..nv {
                        u[k] = q32(qs, 0.5 * (u0[k] + u[k] + q32(qw, dt * r[k])));
                    }
                } else {
                    for k in 0..nv {
                        u[k] = q32(qs, u[k] + q32(qw, dt * r[k]));
                    }
                }
                let mut w = CellRef {
                    u,
                    rho: &mut *rho_p.ptr().add(ci),
                    vel: &mut *vel_p.ptr().add(ci),
                    p: &mut *p_p.ptr().add(ci),
                    t: &mut *t_p.ptr().add(ci),
                    c: &mut *c_p.ptr().add(ci),
                    y: std::slice::from_raw_parts_mut(y_p.ptr().add(ci * ns), ns),
                    mx: if has_mix { Some(&mut *mx_p.ptr().add(ci)) } else { None },
                    pq: std::slice::from_raw_parts_mut(pq_p.ptr().add(ci * nq), nq),
                    dtc: &mut *dtc_p.ptr().add(ci),
                };
                if !ctx.cell(ci, &mut w, stage2) {
                    return 0.0;
                }
                if stage2 && any_df && df[ci] {
                    let e_int = if let Some(ts) = ctx.two_stream {
                        ts.e(if ts.one_stream { 1.0 } else { w.y[0] }, *w.t)
                    } else {
                        w.mx.as_deref().expect("df mix").e(*w.t)
                    };
                    let e_new = *w.rho * (e_int + 0.5 * dot(*w.vel, *w.vel));
                    let d = (e_new - w.u[ns + 3]) * g.vol[ci];
                    w.u[ns + 3] = q32(qs, e_new);
                    return d;
                }
                0.0
            }
        };

        let de: f64 = if nc < PAR_THRESH {
            let mut r = vec![0.0; nv];
            let mut sum = 0.0;
            for ci in 0..nc {
                sum += do_cell(&mut r, ci);
            }
            sum
        } else {
            (0..nc).into_par_iter().with_min_len(MIN_LEN).map_init(|| vec![0.0; nv], |r, ci| do_cell(r, ci)).sum()
        };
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
        let (ns, nv, ny_rec, nq) = (self.ns, self.nv, self.ny_rec, self.nq);
        let nc = self.g.nc;
        let bad = std::sync::atomic::AtomicUsize::new(0);
        let floored = std::sync::atomic::AtomicUsize::new(0);
        let capped = std::sync::atomic::AtomicUsize::new(0);
        let n_frozen = std::sync::atomic::AtomicUsize::new(0);
        let ctx = PrimCtx {
            mech: &self.mech,
            g: &self.g,
            ns,
            ny_rec,
            wedge: self.g.wedge,
            frozen: self.in_step,
            any_df: self.any_df,
            v_cap: self.v_cap,
            t_cap: self.t_cap,
            gs: &self.gs,
            e0s: &self.e0s,
            df: &self.df,
            eps: &self.eps,
            two_stream: self.two_stream.as_ref(),
            bad: &bad,
            floored: &floored,
            capped: &capped,
            prec: self.prec,
        };
        if nc < PAR_THRESH {
            let mut yc = vec![0.0; ns];
            for ci in 0..nc {
                let mut w = CellRef {
                    u: &mut self.u[ci * nv..(ci + 1) * nv],
                    rho: &mut self.rho[ci],
                    vel: &mut self.vel[ci],
                    p: &mut self.p[ci],
                    t: &mut self.t[ci],
                    c: &mut self.c[ci],
                    y: &mut self.y[ci * ns..(ci + 1) * ns],
                    mx: Some(&mut self.mix[ci]),
                    pq: &mut self.pq[ci * nq..(ci + 1) * nq],
                    dtc: &mut self.dtc[ci],
                };
                let (b, fr) = equilibrate_one(&ctx, tab, ci, &mut w, &mut self.eq_st[ci], &mut yc);
                if b {
                    bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if fr {
                    n_frozen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        } else {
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
                .zip(self.eq_st.par_iter_mut())
                .enumerate()
                .with_min_len(MIN_LEN)
                .for_each_init(
                    || vec![0.0; ns],
                    |yc, (ci, ((((((((((u, rho), vel), p), t), c), y), mx), pq), dtc), eq_st))| {
                        let mut w = CellRef { u, rho, vel, p, t, c, y, mx: Some(mx), pq, dtc };
                        let (b, fr) = equilibrate_one(&ctx, tab, ci, &mut w, eq_st, yc);
                        if b {
                            bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        if fr {
                            n_frozen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    },
                );
        }
        self.floored += floored.into_inner();
        self.capped += capped.into_inner();
        self.fix_pull_all();
        (bad.into_inner(), n_frozen.into_inner())
    }

    /// Stable time step [s] of the current state (the Courant limits of the cells are made by [`Solver::prim`]).
    pub fn dt_cfl(&self) -> f64 {
        self.dtc.iter().fold(f64::INFINITY, |a, b| a.min(*b)) * self.cfl
    }

    /// Boundary integrals of the current fluxes, weighted by `w` [s] (all boundary faces).
    fn accumulate(&self, acc: &mut Acc, w: f64) {
        let (ns, nv) = (self.ns, self.nv);
        if acc.y_out.len() != ns {
            acc.y_out = vec![0.0; ns];
        }
        if acc.y_far.len() != ns {
            acc.y_far = vec![0.0; ns];
        }
        let g = &self.g;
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
            self.accumulate_bnd_one(f, *kind, acc, w);
        }
    }

    /// Boundary integrals on a single level's boundary and exit-station faces, weighted by `w` [s].
    fn accumulate_subset(&self, bfaces: &[u32], exit_faces: &[u32], acc: &mut Acc, w: f64) {
        let (ns, nv) = (self.ns, self.nv);
        if acc.y_out.len() != ns {
            acc.y_out = vec![0.0; ns];
        }
        if acc.y_far.len() != ns {
            acc.y_far = vec![0.0; ns];
        }
        let g = &self.g;
        for &f in exit_faces {
            let fl = &self.ff[f as usize * (nv + 1)..(f as usize + 1) * (nv + 1)];
            acc.m_out += w * fl[..ns].iter().sum::<f64>();
            acc.h_out += w * fl[ns + 3];
            for k in 0..ns {
                acc.y_out[k] += w * fl[k];
            }
            acc.exit = add(acc.exit, scale([fl[ns], fl[ns + 1], fl[ns + 2]], w));
        }
        for &bu in bfaces {
            let f = bu as usize;
            self.accumulate_bnd_one(f, g.b_kind[f], acc, w);
        }
    }

    #[inline(always)]
    fn accumulate_bnd_one(&self, f: usize, kind: Bc, acc: &mut Acc, w: f64) {
        let (ns, nv) = (self.ns, self.nv);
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
                if kind == Bc::Inlet {
                    acc.m_in -= w * m;
                }
                acc.force = add(acc.force, scale(mom, w));
                acc.moment = add(acc.moment, scale(cross(self.g.b_c[f], mom), w));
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

    fn stage(&mut self, inflow: &Inflow, amb: &Ambient) {
        self.gradients();
        self.fluxes(inflow, amb);
    }

    /// One SSP-RK2 step of length dt (boundary integrals into `acc`); false when the state became
    /// non-physical (the caller restores and retries).
    fn rk2(&mut self, dt: f64, inflow: &Inflow, amb: &Ambient, acc: &mut Acc, pre_frozen: bool) -> bool {
        if self.prec.fixed {
            return self.rk2_fixed(dt, inflow, amb, acc);
        }
        self.u0.clone_from(&self.u);
        if !pre_frozen {
            self.freeze();
        }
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
        with_pool(pool.as_ref(), || self.step_inner_ex(dt, inflow, amb, acc, false))
    }

    fn step_inner_ex(
        &mut self,
        dt: f64,
        inflow: &Inflow,
        amb: &Ambient,
        acc: &mut Acc,
        pre_frozen: bool,
    ) -> Result<(), String> {
        self.acc_save.assign_from(acc);
        self.t_save.clone_from(&self.t);
        if self.rk2(dt, inflow, amb, acc, pre_frozen) {
            acc.steps += 1;
            acc.t += dt;
            return Ok(());
        }
        // restore and repeat at first order
        self.u.clone_from(&self.u0);
        self.t.clone_from(&self.t_save);
        acc.assign_from(&self.acc_save);
        acc.retries += 1;
        self.reset_eq_cache();
        let _ = self.prim_inner();
        self.fix_pull_all();
        self.first_order = true;
        let n = 4;
        for _ in 0..n {
            let ok = self.rk2(dt / n as f64, inflow, amb, acc, false);
            if !ok {
                self.first_order = false;
                if self.fix.as_ref().is_some_and(|f| f.overflow) {
                    return Err("fixed-point state: a cell amount or face increment left the integer range (OMP_NOZZLE_PREC=fixed)".into());
                }
                let c = (0..self.g.nc)
                    .find(|c| {
                        !(self.u[c * self.nv..c * self.nv + self.ns].iter().sum::<f64>() > 0.0)
                            || self.u[c * self.nv..(c + 1) * self.nv].iter().any(|v| !v.is_finite())
                    })
                    .unwrap_or(0);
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
                        nbs += &format!(
                            " [ρ {:.3e} p {:.3e} T {:.0} |u| {:.0}]",
                            self.rho[o],
                            self.p[o],
                            self.t[o],
                            norm(self.vel[o])
                        );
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

    /// Assigns ring-uniform power-of-2 LTS levels `0..=l_eff` with 25% CFL headroom on coarse levels,
    /// shock-zone protection (shock rings + 1-ring buffer forced to level 0), and strict 2:1 grading
    /// across all interior faces. Returns `(l_eff, h_0)`.
    fn build_lts_plan(&mut self, dt_rem: f64, l_cap: usize) -> (usize, f64) {
        let dt_min = self.dt_cfl();
        if !(dt_min > 0.0) || !dt_min.is_finite() {
            return (0, dt_rem.min(dt_min));
        }
        if !self.lts.enabled
            || self.prec.fixed
            || self.first_order
            || l_cap == 0
            || self.lts.cooldown > 0
            || dt_rem < 2.0 * dt_min
        {
            return (0, dt_min.min(dt_rem));
        }
        let max_l = l_cap.min(LTS_MAX_LEVEL).min((dt_rem / dt_min).log2().floor().max(0.0) as usize);
        if max_l == 0 {
            return (0, dt_min.min(dt_rem));
        }
        let g = &self.g;
        let nc = g.nc;
        let n_rings = g.n_rings;
        self.lts.ring_dt.fill(f64::INFINITY);
        self.lts.ring_shock.fill(false);
        for c in 0..nc {
            let r = g.cell_ring[c] as usize;
            let d = self.dtc[c];
            if d < self.lts.ring_dt[r] {
                self.lts.ring_dt[r] = d;
            }
            if self.shock[c] {
                self.lts.ring_shock[r] = true;
            }
        }
        // Dilate shock protection by 1 ring so shocks always step synchronously at level 0.
        self.lts.ring_shock2.copy_from_slice(&self.lts.ring_shock);
        for &(ra, rb) in &g.ring_edges {
            if self.lts.ring_shock[ra as usize] {
                self.lts.ring_shock2[rb as usize] = true;
            }
            if self.lts.ring_shock[rb as usize] {
                self.lts.ring_shock2[ra as usize] = true;
            }
        }
        // 25% CFL headroom for L >= 1 so moving waves cannot violate CFL during a coarse macro step.
        let scale_dt = 0.75 * self.cfl / dt_min;
        for r in 0..n_rings {
            if self.lts.ring_shock2[r] {
                self.lts.ring_lvl[r] = 0;
            } else {
                let ratio = self.lts.ring_dt[r] * scale_dt;
                let l = if ratio >= 2.0 { (ratio.log2().floor() as usize).min(max_l) } else { 0 };
                self.lts.ring_lvl[r] = l as u8;
            }
        }
        // Strict 2:1 grading across ring_edges guarantees |lvl[o] - lvl[n]| <= 1 on every interior face.
        for _ in 0..max_l {
            let mut changed = false;
            for &(ra, rb) in &g.ring_edges {
                let (a, b) = (ra as usize, rb as usize);
                let (la, lb) = (self.lts.ring_lvl[a], self.lts.ring_lvl[b]);
                if la > lb + 1 {
                    self.lts.ring_lvl[a] = lb + 1;
                    changed = true;
                } else if lb > la + 1 {
                    self.lts.ring_lvl[b] = la + 1;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let l_eff = self.lts.ring_lvl.iter().copied().max().unwrap_or(0) as usize;
        if l_eff == 0 {
            return (0, dt_min.min(dt_rem));
        }
        // Only activate LTS when multi-rate reduces cell-update count by at least 15%.
        let mut work_lts = 0u64;
        for c in 0..nc {
            let l = self.lts.ring_lvl[g.cell_ring[c] as usize];
            self.lts.cell_lvl[c] = l;
            work_lts += 1u64 << (l_eff - l as usize);
        }
        let work_global = (nc as u64) << l_eff;
        if work_lts * 100 > work_global * 85 {
            return (0, dt_min.min(dt_rem));
        }
        // Partition cells, faces, boundary faces, exit faces, and upper interfaces per level.
        for l in 0..=l_eff {
            let lv = &mut self.lts.levels[l];
            lv.cells.clear();
            lv.mid_cells.clear();
            lv.grad_cells.clear();
            lv.faces.clear();
            lv.iface_up.clear();
            lv.bfaces.clear();
            lv.exit_faces.clear();
        }
        for c in 0..nc {
            let l = self.lts.cell_lvl[c] as usize;
            self.lts.levels[l].cells.push(c as u32);
        }
        for f in 0..g.f_own.len() {
            let (o, n) = (g.f_own[f] as usize, g.f_nb[f] as usize);
            let (lo, ln) = (self.lts.cell_lvl[o], self.lts.cell_lvl[n]);
            let lf = lo.min(ln) as usize;
            self.lts.levels[lf].faces.push(f as u32);
            if lo != ln {
                let (coarse, is_nb) = if ln > lo { (n as u32, true) } else { (o as u32, false) };
                self.lts.levels[lf].iface_up.push((f as u32, coarse, is_nb));
            }
        }
        for b in 0..g.b_own.len() {
            let lo = self.lts.cell_lvl[g.b_own[b] as usize] as usize;
            self.lts.levels[lo].bfaces.push(b as u32);
        }
        if g.ni_ext > 0 {
            for &f in &g.station[g.ni] {
                let (o, n) = (g.f_own[f as usize] as usize, g.f_nb[f as usize] as usize);
                let lf = self.lts.cell_lvl[o].min(self.lts.cell_lvl[n]) as usize;
                self.lts.levels[lf].exit_faces.push(f);
            }
        }
        // Build deduplicated `grad_cells[l]` (= cells[l] U coarse side of iface_up[l])
        // and `mid_cells[l]` (= level-l cells within distance 2 of level l - 1).
        for l in 0..=l_eff {
            let st = self.lts.next_stamp();
            let lv = &mut self.lts.levels[l];
            lv.grad_cells.extend_from_slice(&lv.cells);
            for &c in &lv.cells {
                self.lts.mark[c as usize] = st;
            }
            for &(_, coarse, _) in &lv.iface_up {
                let cu = coarse as usize;
                if self.lts.mark[cu] != st {
                    self.lts.mark[cu] = st;
                    lv.grad_cells.push(coarse);
                }
            }
        }
        for l in 1..=l_eff {
            let st = self.lts.next_stamp();
            // Distance 1: coarse cells of levels[l - 1].iface_up (all have cell_lvl == l by 2:1 grading).
            let (left, right) = self.lts.levels.split_at_mut(l);
            let fine_iface = &left[l - 1].iface_up;
            let mid = &mut right[0].mid_cells;
            for &(_, coarse, _) in fine_iface {
                let cu = coarse as usize;
                if self.lts.mark[cu] != st {
                    self.lts.mark[cu] = st;
                    mid.push(coarse);
                }
            }
            // Distance 2: interior neighbours of distance-1 cells that also belong to level l.
            let n_d1 = mid.len();
            for idx in 0..n_d1 {
                let c = mid[idx] as usize;
                for &ou in &g.lsq_nb[g.lsq_ptr[c] as usize..g.lsq_ptr[c + 1] as usize] {
                    let o = ou as usize;
                    if self.lts.cell_lvl[o] as usize == l && self.lts.mark[o] != st {
                        self.lts.mark[o] = st;
                        mid.push(ou);
                    }
                }
            }
        }
        (l_eff, dt_min)
    }

    /// Accumulates upper-interface fluxes from level `l` into the coarse cells' exact flux registers `f_reg`.
    #[inline]
    fn accum_iface_up(&mut self, iface_up: &[(u32, u32, bool)], w: f64) {
        let nv = self.nv;
        let ff = &self.ff;
        let f_reg = &mut self.lts.f_reg;
        for &(f, coarse, is_nb) in iface_up {
            let fl = &ff[f as usize * (nv + 1)..(f as usize + 1) * (nv + 1)];
            let reg = &mut f_reg[coarse as usize * nv..(coarse as usize + 1) * nv];
            let s = if is_nb { w } else { -w };
            for v in 0..nv - 1 {
                reg[v] += s * fl[v];
            }
            reg[nv - 1] += s * if is_nb { fl[nv] } else { fl[nv - 1] };
        }
    }

    /// Sums flux rate [kg/s, N, W] from all same-level, coarser, and boundary faces of each level-`l` cell
    /// into `self.lts.m_st1`. Finer interface faces enter via `self.lts.f_reg` so every face is counted once.
    fn store_coarse_rate(&mut self, cells: &[u32], lvl_u8: u8) {
        let nv = self.nv;
        let (g, ff, fb, cell_lvl) = (&self.g, &self.ff, &self.fb, &self.lts.cell_lvl);
        let m_p = SyncMutPtr(self.lts.m_st1.as_mut_ptr());
        let do_one = |ci: usize| {
            // SAFETY: `cells` contains strictly unique indices in `0..nc`.
            let m = unsafe { std::slice::from_raw_parts_mut(m_p.ptr().add(ci * nv), nv) };
            m.fill(0.0);
            for &e in &g.cf[g.cf_ptr[ci] as usize..g.cf_ptr[ci + 1] as usize] {
                let i = (e & IDX) as usize;
                if e & BND != 0 {
                    let f = &fb[i * nv..(i + 1) * nv];
                    for v in 0..nv {
                        m[v] -= f[v];
                    }
                } else {
                    let o = if e & NBR != 0 { g.f_own[i] } else { g.f_nb[i] } as usize;
                    if cell_lvl[o] < lvl_u8 {
                        continue;
                    }
                    let f = &ff[i * (nv + 1)..(i + 1) * (nv + 1)];
                    let s = if e & NBR != 0 { 1.0 } else { -1.0 };
                    for v in 0..nv - 1 {
                        m[v] += s * f[v];
                    }
                    m[nv - 1] += s * if e & NBR != 0 { f[nv] } else { f[nv - 1] };
                }
            }
        };
        if cells.len() < PAR_THRESH {
            for &cu in cells {
                do_one(cu as usize);
            }
        } else {
            cells.par_iter().with_min_len(MIN_LEN).for_each(|&cu| do_one(cu as usize));
        }
    }

    /// SSP-RK2 update for level-0 cells (`stage2` false: `U = U0 + h_0 * R`, true: `U = 0.5*(U0 + U + h_0 * R)`).
    fn update_level0(
        &mut self,
        cells: &[u32],
        h0: f64,
        stage2: bool,
        eq_tab: Option<&super::eqtab::EqTable>,
        eq_bad: &std::sync::atomic::AtomicUsize,
    ) -> usize {
        if cells.is_empty() {
            return 0;
        }
        let (ns, nv, ny_rec, nq) = (self.ns, self.nv, self.ny_rec, self.nq);
        let bad = std::sync::atomic::AtomicUsize::new(0);
        let floored = std::sync::atomic::AtomicUsize::new(0);
        let capped = std::sync::atomic::AtomicUsize::new(0);
        let ctx = PrimCtx {
            mech: &self.mech,
            g: &self.g,
            ns,
            ny_rec,
            wedge: self.g.wedge,
            frozen: false,
            any_df: false,
            v_cap: self.v_cap,
            t_cap: self.t_cap,
            gs: &self.gs,
            e0s: &self.e0s,
            df: &self.df,
            eps: &self.eps,
            two_stream: self.two_stream.as_ref(),
            bad: &bad,
            floored: &floored,
            capped: &capped,
            prec: self.prec,
        };
        let (g, ff, fb, u0_all) = (&self.g, &self.ff, &self.fb, &self.lts.u0_lvl);
        let (qw, qs) = (self.prec.work, self.prec.state);
        let has_mix = self.two_stream.is_none();
        let u_p = SyncMutPtr(self.u.as_mut_ptr());
        let rho_p = SyncMutPtr(self.rho.as_mut_ptr());
        let vel_p = SyncMutPtr(self.vel.as_mut_ptr());
        let p_p = SyncMutPtr(self.p.as_mut_ptr());
        let t_p = SyncMutPtr(self.t.as_mut_ptr());
        let c_p = SyncMutPtr(self.c.as_mut_ptr());
        let y_p = SyncMutPtr(self.y.as_mut_ptr());
        let mx_p = SyncMutPtr(self.mix.as_mut_ptr());
        let pq_p = SyncMutPtr(self.pq.as_mut_ptr());
        let dtc_p = SyncMutPtr(self.dtc.as_mut_ptr());
        let eq_p = SyncMutPtr(self.eq_st.as_mut_ptr());

        let do_cell = |r: &mut [f64], yc: &mut [f64], ci: usize| {
            r.fill(0.0);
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
                    r[nv - 1] += s * if e & NBR != 0 { f[nv] } else { f[nv - 1] };
                }
            }
            let iv = g.inv_vol[ci];
            if qw {
                for x in r.iter_mut() {
                    *x = q32(true, *x * iv);
                }
            } else {
                for x in r.iter_mut() {
                    *x *= iv;
                }
            }
            // SAFETY: `cells` contains strictly unique indices in `0..nc`.
            unsafe {
                let u = std::slice::from_raw_parts_mut(u_p.ptr().add(ci * nv), nv);
                let u0 = &u0_all[ci * nv..(ci + 1) * nv];
                if stage2 {
                    for k in 0..nv {
                        u[k] = q32(qs, 0.5 * (u0[k] + u[k] + q32(qw, h0 * r[k])));
                    }
                } else {
                    for k in 0..nv {
                        u[k] = q32(qs, u0[k] + q32(qw, h0 * r[k]));
                    }
                }
                let mut w = CellRef {
                    u,
                    rho: &mut *rho_p.ptr().add(ci),
                    vel: &mut *vel_p.ptr().add(ci),
                    p: &mut *p_p.ptr().add(ci),
                    t: &mut *t_p.ptr().add(ci),
                    c: &mut *c_p.ptr().add(ci),
                    y: std::slice::from_raw_parts_mut(y_p.ptr().add(ci * ns), ns),
                    mx: if has_mix { Some(&mut *mx_p.ptr().add(ci)) } else { None },
                    pq: std::slice::from_raw_parts_mut(pq_p.ptr().add(ci * nq), nq),
                    dtc: &mut *dtc_p.ptr().add(ci),
                };
                if !ctx.cell(ci, &mut w, stage2) {
                    return;
                }
                if stage2 {
                    if let Some(tab) = eq_tab {
                        let (b, _) = equilibrate_one(&ctx, tab, ci, &mut w, &mut *eq_p.ptr().add(ci), yc);
                        if b {
                            eq_bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            }
        };

        if cells.len() < PAR_THRESH {
            let mut r = vec![0.0; nv];
            let mut yc = vec![0.0; ns];
            for &cu in cells {
                do_cell(&mut r, &mut yc, cu as usize);
            }
        } else {
            cells
                .par_iter()
                .with_min_len(MIN_LEN)
                .for_each_init(|| (vec![0.0; nv], vec![0.0; ns]), |(r, yc), &cu| do_cell(r, yc, cu as usize));
        }
        self.floored += floored.into_inner();
        self.capped += capped.into_inner();
        bad.into_inner()
    }

    /// Coarse-level (`l >= 1`) conservative update using `m_st1`, Stage-2 coarse faces, and exact flux register `f_reg`.
    /// `phase`: `0` = midpoint halo (`0.5*h_l*m1 + f_reg`), `1` = Stage-1 predictor (`h_l*m1 + f_reg`),
    /// `2` = final Heun conservative update (`0.5*h_l*(m1 + m2) + f_reg`).
    fn update_coarse_cells(
        &mut self,
        cells: &[u32],
        lvl_u8: u8,
        h_l: f64,
        phase: u8,
        eq_tab: Option<&super::eqtab::EqTable>,
        eq_bad: &std::sync::atomic::AtomicUsize,
    ) -> usize {
        if cells.is_empty() {
            return 0;
        }
        let (ns, nv, ny_rec, nq) = (self.ns, self.nv, self.ny_rec, self.nq);
        let want_dt = phase == 2;
        let bad = std::sync::atomic::AtomicUsize::new(0);
        let floored = std::sync::atomic::AtomicUsize::new(0);
        let capped = std::sync::atomic::AtomicUsize::new(0);
        let ctx = PrimCtx {
            mech: &self.mech,
            g: &self.g,
            ns,
            ny_rec,
            wedge: self.g.wedge,
            frozen: false,
            any_df: false,
            v_cap: self.v_cap,
            t_cap: self.t_cap,
            gs: &self.gs,
            e0s: &self.e0s,
            df: &self.df,
            eps: &self.eps,
            two_stream: self.two_stream.as_ref(),
            bad: &bad,
            floored: &floored,
            capped: &capped,
            prec: self.prec,
        };
        let (g, ff, fb) = (&self.g, &self.ff, &self.fb);
        let (u0_all, m1_all, freg_all, cell_lvl) =
            (&self.lts.u0_lvl, &self.lts.m_st1, &self.lts.f_reg, &self.lts.cell_lvl);
        let (qw, qs) = (self.prec.work, self.prec.state);
        let has_mix = self.two_stream.is_none();
        let u_p = SyncMutPtr(self.u.as_mut_ptr());
        let rho_p = SyncMutPtr(self.rho.as_mut_ptr());
        let vel_p = SyncMutPtr(self.vel.as_mut_ptr());
        let p_p = SyncMutPtr(self.p.as_mut_ptr());
        let t_p = SyncMutPtr(self.t.as_mut_ptr());
        let c_p = SyncMutPtr(self.c.as_mut_ptr());
        let y_p = SyncMutPtr(self.y.as_mut_ptr());
        let mx_p = SyncMutPtr(self.mix.as_mut_ptr());
        let pq_p = SyncMutPtr(self.pq.as_mut_ptr());
        let dtc_p = SyncMutPtr(self.dtc.as_mut_ptr());
        let eq_p = SyncMutPtr(self.eq_st.as_mut_ptr());

        let do_cell = |m2: &mut [f64], yc: &mut [f64], ci: usize| {
            let iv = g.inv_vol[ci];
            let u0 = &u0_all[ci * nv..(ci + 1) * nv];
            let m1 = &m1_all[ci * nv..(ci + 1) * nv];
            let reg = &freg_all[ci * nv..(ci + 1) * nv];
            if phase == 2 {
                m2.fill(0.0);
                for &e in &g.cf[g.cf_ptr[ci] as usize..g.cf_ptr[ci + 1] as usize] {
                    let i = (e & IDX) as usize;
                    if e & BND != 0 {
                        let f = &fb[i * nv..(i + 1) * nv];
                        for v in 0..nv {
                            m2[v] -= f[v];
                        }
                    } else {
                        let o = if e & NBR != 0 { g.f_own[i] } else { g.f_nb[i] } as usize;
                        if cell_lvl[o] < lvl_u8 {
                            continue;
                        }
                        let f = &ff[i * (nv + 1)..(i + 1) * (nv + 1)];
                        let s = if e & NBR != 0 { 1.0 } else { -1.0 };
                        for v in 0..nv - 1 {
                            m2[v] += s * f[v];
                        }
                        m2[nv - 1] += s * if e & NBR != 0 { f[nv] } else { f[nv - 1] };
                    }
                }
            }
            // SAFETY: `cells` contains strictly unique indices in `0..nc`.
            unsafe {
                let u = std::slice::from_raw_parts_mut(u_p.ptr().add(ci * nv), nv);
                match phase {
                    0 => {
                        for k in 0..nv {
                            u[k] = q32(qs, u0[k] + q32(qw, (0.5 * h_l * m1[k] + reg[k]) * iv));
                        }
                    }
                    1 => {
                        for k in 0..nv {
                            u[k] = q32(qs, u0[k] + q32(qw, (h_l * m1[k] + reg[k]) * iv));
                        }
                    }
                    _ => {
                        for k in 0..nv {
                            u[k] = q32(qs, u0[k] + q32(qw, (0.5 * h_l * (m1[k] + m2[k]) + reg[k]) * iv));
                        }
                    }
                }
                let mut w = CellRef {
                    u,
                    rho: &mut *rho_p.ptr().add(ci),
                    vel: &mut *vel_p.ptr().add(ci),
                    p: &mut *p_p.ptr().add(ci),
                    t: &mut *t_p.ptr().add(ci),
                    c: &mut *c_p.ptr().add(ci),
                    y: std::slice::from_raw_parts_mut(y_p.ptr().add(ci * ns), ns),
                    mx: if has_mix { Some(&mut *mx_p.ptr().add(ci)) } else { None },
                    pq: std::slice::from_raw_parts_mut(pq_p.ptr().add(ci * nq), nq),
                    dtc: &mut *dtc_p.ptr().add(ci),
                };
                if !ctx.cell(ci, &mut w, want_dt) {
                    return;
                }
                if phase == 2 {
                    if let Some(tab) = eq_tab {
                        let (b, _) = equilibrate_one(&ctx, tab, ci, &mut w, &mut *eq_p.ptr().add(ci), yc);
                        if b {
                            eq_bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            }
        };

        if cells.len() < PAR_THRESH {
            let mut m2 = vec![0.0; nv];
            let mut yc = vec![0.0; ns];
            for &cu in cells {
                do_cell(&mut m2, &mut yc, cu as usize);
            }
        } else {
            cells
                .par_iter()
                .with_min_len(MIN_LEN)
                .for_each_init(|| (vec![0.0; nv], vec![0.0; ns]), |(m2, yc), &cu| do_cell(m2, yc, cu as usize));
        }
        self.floored += floored.into_inner();
        self.capped += capped.into_inner();
        bad.into_inner()
    }

    /// Recursive conservative multi-rate SSP-RK2 step on all cells with `level <= l` over `h_l = 2^l * h_0`.
    fn step_level(
        &mut self,
        l: usize,
        h_l: f64,
        inflow: &Inflow,
        amb: &Ambient,
        acc: &mut Acc,
        eq_tab: Option<&super::eqtab::EqTable>,
        eq_bad: &std::sync::atomic::AtomicUsize,
    ) -> bool {
        let lvl = std::mem::take(&mut self.lts.levels[l]);
        let ok = self.step_level_with(l, &lvl, h_l, inflow, amb, acc, eq_tab, eq_bad);
        self.lts.levels[l] = lvl;
        ok
    }

    fn step_level_with(
        &mut self,
        l: usize,
        lvl: &LtsLevel,
        h_l: f64,
        inflow: &Inflow,
        amb: &Ambient,
        acc: &mut Acc,
        eq_tab: Option<&super::eqtab::EqTable>,
        eq_bad: &std::sync::atomic::AtomicUsize,
    ) -> bool {
        let nv = self.nv;
        // Save u0 and clear flux registers for cells belonging to level l.
        for &cu in &lvl.cells {
            let c = cu as usize;
            self.lts.u0_lvl[c * nv..(c + 1) * nv].copy_from_slice(&self.u[c * nv..(c + 1) * nv]);
            if l > 0 {
                self.lts.f_reg[c * nv..(c + 1) * nv].fill(0.0);
            }
        }
        if l == 0 {
            // Stage 1 (at t)
            self.gradients_subset(&lvl.grad_cells);
            self.fluxes_subset(&lvl.faces, &lvl.bfaces, inflow, amb);
            self.accumulate_subset(&lvl.bfaces, &lvl.exit_faces, acc, 0.5 * h_l);
            self.accum_iface_up(&lvl.iface_up, 0.5 * h_l);
            if self.update_level0(&lvl.cells, h_l, false, None, eq_bad) > 0 {
                return false;
            }
            // Stage 2 (at t + h_0)
            self.gradients_subset(&lvl.grad_cells);
            self.fluxes_subset(&lvl.faces, &lvl.bfaces, inflow, amb);
            self.accumulate_subset(&lvl.bfaces, &lvl.exit_faces, acc, 0.5 * h_l);
            self.accum_iface_up(&lvl.iface_up, 0.5 * h_l);
            if self.update_level0(&lvl.cells, h_l, true, eq_tab, eq_bad) > 0 {
                return false;
            }
            return true;
        }
        // l > 0: Stage 1 fluxes of level l at time t (keeping U_l at t for the first fine sub-step)
        self.gradients_subset(&lvl.grad_cells);
        self.fluxes_subset(&lvl.faces, &lvl.bfaces, inflow, amb);
        self.accumulate_subset(&lvl.bfaces, &lvl.exit_faces, acc, 0.5 * h_l);
        self.accum_iface_up(&lvl.iface_up, 0.5 * h_l);
        self.store_coarse_rate(&lvl.cells, l as u8);
        // First fine sub-step [t, t + h_l / 2] (accumulates exact fine interface fluxes into f_reg)
        if !self.step_level(l - 1, 0.5 * h_l, inflow, amb, acc, eq_tab, eq_bad) {
            return false;
        }
        // Synchronize interface-halo cells of level l to midpoint time t + h_l / 2
        if self.update_coarse_cells(&lvl.mid_cells, l as u8, h_l, 0, None, eq_bad) > 0 {
            return false;
        }
        // Second fine sub-step [t + h_l / 2, t + h_l] (completes exact f_reg over [t, t + h_l])
        if !self.step_level(l - 1, 0.5 * h_l, inflow, amb, acc, eq_tab, eq_bad) {
            return false;
        }
        // Stage-1 predictor U_l* at t + h_l using exact total f_reg
        if self.update_coarse_cells(&lvl.cells, l as u8, h_l, 1, None, eq_bad) > 0 {
            return false;
        }
        // Stage 2 of level l at t + h_l
        self.gradients_subset(&lvl.grad_cells);
        self.fluxes_subset(&lvl.faces, &lvl.bfaces, inflow, amb);
        self.accumulate_subset(&lvl.bfaces, &lvl.exit_faces, acc, 0.5 * h_l);
        self.accum_iface_up(&lvl.iface_up, 0.5 * h_l);
        if self.update_coarse_cells(&lvl.cells, l as u8, h_l, 2, eq_tab, eq_bad) > 0 {
            return false;
        }
        true
    }

    /// Advances by up to `dt_rem` using conservative power-of-2 local time stepping with exact flux registers
    /// (falling back seamlessly to single-level SSP-RK2 when uniform, fixed-point, or double-flux is active).
    /// When `eq_tab` is `Some(tab)`, shifting equilibrium runs per level right after Stage 2.
    /// Returns `(h_advanced, eq_bad, eq_frozen)`.
    pub fn step_lts(
        &mut self,
        dt_rem: f64,
        l_cap: usize,
        inflow: &Inflow,
        amb: &Ambient,
        acc: &mut Acc,
        eq_tab: Option<&super::eqtab::EqTable>,
    ) -> Result<(f64, usize, usize), String> {
        let pool = self.pool.clone();
        with_pool(pool.as_ref(), || self.step_lts_inner(dt_rem, l_cap, inflow, amb, acc, eq_tab))
    }

    fn step_lts_inner(
        &mut self,
        dt_rem: f64,
        l_cap: usize,
        inflow: &Inflow,
        amb: &Ambient,
        acc: &mut Acc,
        eq_tab: Option<&super::eqtab::EqTable>,
    ) -> Result<(f64, usize, usize), String> {
        // When double flux is enabled and a contact is currently present, run exact single-level Abgrall-Karni
        // double-flux RK2; once the contact leaves (any_df == false), full LTS runs at maximum speed.
        let mut pre_frozen = false;
        let mut any_df = false;
        if self.double_flux {
            any_df = self.freeze();
            pre_frozen = true;
        } else {
            self.any_df = false;
        }
        let (l_eff, h_0) = if any_df { (0, self.dt_cfl().min(dt_rem)) } else { self.build_lts_plan(dt_rem, l_cap) };
        if !(h_0 > 0.0) {
            return Err("zero time step".into());
        }
        if l_eff == 0 {
            if self.lts.cooldown > 0 {
                self.lts.cooldown -= 1;
            }
            self.step_inner_ex(h_0, inflow, amb, acc, pre_frozen)?;
            if let Some(tab) = eq_tab {
                let (bad, frozen) = self.equilibrate_inner(tab);
                return Ok((h_0, bad, frozen));
            }
            return Ok((h_0, 0, 0));
        }
        let h_macro = h_0 * (1usize << l_eff) as f64;
        self.lts.u_macro.clone_from(&self.u);
        self.t_save.clone_from(&self.t);
        self.acc_save.assign_from(acc);
        let eq_bad = std::sync::atomic::AtomicUsize::new(0);
        if self.step_level(l_eff, h_macro, inflow, amb, acc, eq_tab, &eq_bad) {
            acc.steps += 1usize << l_eff;
            acc.t += h_macro;
            let frozen = if eq_tab.is_some() { self.eq_st.iter().filter(|s| s.kind == 2).count() } else { 0 };
            return Ok((h_macro, eq_bad.into_inner(), frozen));
        }
        // Rollback macro step cleanly and advance one finest step via standard global RK2 (with cooldown).
        self.u.clone_from(&self.lts.u_macro);
        self.t.clone_from(&self.t_save);
        acc.assign_from(&self.acc_save);
        self.reset_eq_cache();
        let _ = self.prim_inner();
        self.lts.cooldown = 4;
        self.step_inner_ex(h_0, inflow, amb, acc, false)?;
        if let Some(tab) = eq_tab {
            let (bad, frozen) = self.equilibrate_inner(tab);
            return Ok((h_0, bad, frozen));
        }
        Ok((h_0, 0, 0))
    }

    /// Exact audit of the scaled-integer state (`Prec::fixed`): the residuals of mass and energy, Σ M − M_start
    /// − (boundary inflow) − (changes in the cells), in units of the scales (0 when exact), the scales [kg], [J],
    /// and the energy changed in the cells by caps, floors and double flux [J].
    pub fn fixed_audit(&self) -> Option<(i128, i128, f64, f64, f64)> {
        let f = self.fix.as_ref()?;
        let (ns, nv) = (self.ns, self.nv);
        let m: i128 = (0..self.g.nc).map(|c| f.m[c * nv..c * nv + ns].iter().map(|x| *x as i128).sum::<i128>()).sum();
        let e: i128 = (0..self.g.nc).map(|c| f.m[c * nv + ns + 3] as i128).sum();
        Some((
            m - f.m_start - f.bnd_m - f.mod_m,
            e - f.e_start - f.bnd_e - f.mod_e,
            f.s[0],
            f.s[ns + 3],
            f.mod_e as f64 * f.s[ns + 3],
        ))
    }

    /// Brings the integer amounts in line with `u` after a change outside the flux update (no-op unless fixed).
    fn fix_pull_all(&mut self) {
        let Some(f) = self.fix.as_mut() else { return };
        let (ns, nv) = (self.ns, self.nv);
        let sc = f.s.clone();
        let vol = &self.g.vol;
        let u = &self.u;
        let r =
            f.m.par_chunks_mut(nv)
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
            let (amb_r, _, _) = self.amb_thermo(amb);
            let f = Fixed::new(self, inflow.rho0, amb.p / (amb_r * amb.t));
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
        let (ns, nv, ny_rec, nq) = (self.ns, self.nv, self.ny_rec, self.nq);
        let bad = std::sync::atomic::AtomicUsize::new(0);
        let floored = std::sync::atomic::AtomicUsize::new(0);
        let capped = std::sync::atomic::AtomicUsize::new(0);
        let ctx = PrimCtx {
            mech: &self.mech,
            g: &self.g,
            ns,
            ny_rec,
            wedge: self.g.wedge,
            frozen: self.in_step,
            any_df: self.any_df,
            v_cap: self.v_cap,
            t_cap: self.t_cap,
            gs: &self.gs,
            e0s: &self.e0s,
            df: &self.df,
            eps: &self.eps,
            two_stream: self.two_stream.as_ref(),
            bad: &bad,
            floored: &floored,
            capped: &capped,
            prec: self.prec,
        };
        let f = self.fix.as_mut().expect("fixed state");
        let (g, df) = (&self.g, &self.df);
        let any_df = self.any_df;
        let has_mix = self.two_stream.is_none();
        let mx_p = SyncMutPtr(self.mix.as_mut_ptr());
        let (sc, fi, bi, m0) = (&f.s, &f.fi, &f.bi, &f.m0);
        let (de, dm_mod, de_mod, over) =
            f.m.par_chunks_mut(nv)
                .zip(self.u.par_chunks_mut(nv))
                .zip(self.rho.par_iter_mut())
                .zip(self.vel.par_iter_mut())
                .zip(self.p.par_iter_mut())
                .zip(self.t.par_iter_mut())
                .zip(self.c.par_iter_mut())
                .zip(self.y.par_chunks_mut(ns))
                .zip(self.pq.par_chunks_mut(nq))
                .zip(self.dtc.par_iter_mut())
                .enumerate()
                .with_min_len(MIN_LEN)
                .map_init(
                    || vec![0.0; nv],
                    |before, (ci, (((((((((m, u), rho), vel), p), t), c), y), pq), dtc))| -> (f64, i128, i128, bool) {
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
                        // SAFETY: `ci` ranges over unique indices `0..nc`.
                        let mx = if has_mix { Some(unsafe { &mut *mx_p.ptr().add(ci) }) } else { None };
                        let mut w = CellRef { u, rho, vel, p, t, c, y, mx, pq, dtc };
                        if !ctx.cell(ci, &mut w, stage2) {
                            return (0.0, 0, 0, false);
                        }
                        let mut d = 0.0;
                        if stage2 && any_df && df[ci] {
                            let e_int = if let Some(ts) = ctx.two_stream {
                                ts.e(if ts.one_stream { 1.0 } else { w.y[0] }, *w.t)
                            } else {
                                w.mx.as_deref().expect("df mix").e(*w.t)
                            };
                            let e_new = *w.rho * (e_int + 0.5 * dot(*w.vel, *w.vel));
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
            let m: i128 =
                (0..self.g.nc).map(|c| f.m[c * nv..c * nv + ns].iter().map(|x| *x as i128).sum::<i128>()).sum();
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
    /// conservative scheme produces pressure and velocity oscillations of about 1 % at the contact (independent
    /// numpy replica: 1.3e-2 / 2.5e-2 on 200 cells); double flux keeps them near 1e-3 or below (replica: 4e-4).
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
            let amb = Ambient {
                p: p0,
                t: 300.0,
                y: y_n2.clone(),
                asym: 0.0,
                dir: [0.0, 1.0, 0.0],
                push: true,
                vel: [0.0; 3],
            };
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

    /// 2-stream frozen mixture-fraction reduction matches the full 10-species Euler solution to machine precision:
    /// bit-equivalent on pure H2O/N2 at 2nd order (identical Venkatakrishnan scales) and on 6-species H2/O2 vs air at 1st order.
    #[test]
    fn two_stream_exact_equivalence() {
        let mech = crate::gas::thermo::load("h2o2.yaml", "").unwrap();
        let ns = mech.n();
        let wall = Contour::new(&[[0.0, 0.05], [0.5, 0.05], [1.0, 0.05]]).unwrap();
        let (p0, u0) = (1e5, 100.0);
        // Case 1: H2O vs N2 at 2nd order (|Y_A - Y_B| = 1 on both active species => identical limiter psi).
        let y_h2o = mech.y_of_x("H2O:1").unwrap();
        let y_n2 = mech.y_of_x("N2:1").unwrap();
        let check_pair = |y_a: &[f64], y_b: &[f64], first_ord: bool, tol: f64| {
            let mut s_full =
                Solver::new(Grid::new(&wall, 60, 3, 8, true, None), mech.clone(), p0, 300.0, y_b, 0.4, 0.05);
            let mut s_two = Solver::new_two_stream(
                Grid::new(&wall, 60, 3, 8, true, None),
                mech.clone(),
                y_a,
                y_b,
                false,
                p0,
                300.0,
                0.0,
                0.4,
                0.05,
            );
            s_full.first_order = first_ord;
            s_two.first_order = first_ord;
            for c in 0..s_full.g.nc {
                let x = s_full.g.cen[c][0];
                if x < 0.4 {
                    s_full.set_cell(c, p0, 2000.0, [u0, 0.0, 0.0], y_a);
                    s_two.set_cell(c, p0, 2000.0, [u0, 0.0, 0.0], &[1.0, 0.0]);
                } else {
                    s_full.set_cell(c, p0, 300.0, [u0, 0.0, 0.0], y_b);
                    s_two.set_cell(c, p0, 300.0, [u0, 0.0, 0.0], &[0.0, 1.0]);
                }
            }
            assert_eq!(s_full.prim(), 0);
            assert_eq!(s_two.prim(), 0);
            let mix_a = mech.mix(y_a);
            let t0 = mix_a.t_from_h(mix_a.h(2000.0) + 0.5 * u0 * u0, 2000.0);
            let pt = p0 * ((mix_a.s0(t0) - mix_a.s0(2000.0)) / mix_a.r).exp();
            let inf_full = Inflow::new(&mech, pt, t0, y_a);
            let inf_two =
                Inflow { p0: pt, t0, y: vec![1.0, 0.0], mix: mix_a, h0: mix_a.h(t0), rho0: pt / (mix_a.r * t0) };
            let amb_full = Ambient {
                p: p0,
                t: 300.0,
                y: y_b.to_vec(),
                asym: 0.0,
                dir: [0.0, 1.0, 0.0],
                push: true,
                vel: [0.0; 3],
            };
            let amb_two = Ambient {
                p: p0,
                t: 300.0,
                y: vec![0.0, 1.0],
                asym: 0.0,
                dir: [0.0, 1.0, 0.0],
                push: true,
                vel: [0.0; 3],
            };
            let (mut acc_f, mut acc_t) = (Acc::default(), Acc::default());
            for _ in 0..40 {
                let dt = s_full.dt_cfl().min(s_two.dt_cfl());
                s_full.step(dt, &inf_full, &amb_full, &mut acc_f).unwrap();
                s_two.step(dt, &inf_two, &amb_two, &mut acc_t).unwrap();
            }
            let (mut max_p, mut max_y) = (0.0f64, 0.0f64);
            for c in 0..s_full.g.nc {
                max_p = max_p.max((s_two.p[c] - s_full.p[c]).abs() / s_full.p[c]);
                let z = s_two.y[c * 2];
                for k in 0..ns {
                    let y_rec = z * y_a[k] + (1.0 - z) * y_b[k];
                    max_y = max_y.max((y_rec - s_full.y[c * ns + k]).abs());
                }
            }
            assert!(max_p < tol, "2-stream pressure mismatch {max_p} (tol {tol})");
            assert!(max_y < tol, "2-stream species mismatch {max_y} (tol {tol})");
        };
        check_pair(&y_h2o, &y_n2, false, 1e-11);
        // Case 2: 6-species H2/O2 rocket exhaust vs air at 1st order (exact affine-span transport).
        let y_exh = mech.y_of_x("H2O:0.6401, H2:0.2508, OH:0.0542, H:0.044, O:0.0055, O2:0.0054").unwrap();
        let y_air = mech.y_of_x("O2:0.21, N2:0.79").unwrap();
        check_pair(&y_exh, &y_air, true, 1e-11);
    }

    /// Power-of-2 LTS with flux registers conserves mass to machine precision across multiple level interfaces.
    #[test]
    fn lts_conserves_mass_to_machine_precision() {
        let mech = crate::gas::thermo::load("h2o2.yaml", "").unwrap();
        let y_n2 = mech.y_of_x("N2:1").unwrap();
        // Converging-diverging contour so cell sizes vary by >6x (forcing multiple LTS levels).
        let wall = Contour::new(&[[0.0, 0.08], [0.1, 0.025], [0.25, 0.08], [0.45, 0.16]]).unwrap();
        let g = Grid::new(&wall, 48, 8, 8, true, None);
        let mut s = Solver::new_two_stream(g, mech.clone(), &y_n2, &y_n2, true, 1e5, 300.0, 1.0, 0.4, 0.025);
        s.lts.enabled = true;
        let mix = mech.mix(&y_n2);
        let inflow = Inflow { p0: 5e5, t0: 600.0, y: vec![1.0], mix, h0: mix.h(600.0), rho0: 5e5 / (mix.r * 600.0) };
        let amb =
            Ambient { p: 1e5, t: 300.0, y: vec![1.0], asym: 0.0, dir: [0.0, 1.0, 0.0], push: true, vel: [0.0; 3] };
        let m0 = s.mass();
        let mut acc = Acc::default();
        let mut t = 0.0;
        let t_end = 4e-4;
        while t < t_end * (1.0 - 1e-9) {
            let (h, _, _) = s.step_lts(t_end - t, LTS_MAX_LEVEL, &inflow, &amb, &mut acc, None).unwrap();
            t += h;
        }
        let m1 = s.mass();
        let bal = (m1 - m0 - (acc.m_in - acc.m_far)).abs() / acc.m_in.abs().max(1e-30);
        assert!(bal < 1e-12, "LTS mass balance error {bal}");
    }
}
