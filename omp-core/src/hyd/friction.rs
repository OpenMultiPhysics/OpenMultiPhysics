//! Pipe friction and internal-flow heat transfer correlations.
//!
//! * Darcy–Weisbach: Δp = f·(L/D)·ρ·v²/2 with the Darcy friction factor f. Laminar flow (Re < 2300): f = 64/Re
//!   (Hagen–Poiseuille). Turbulent flow (Re > 4000): Colebrook–White
//!   1/√f = −2·log₁₀(ε/(3.7·D) + 2.51/(Re·√f)), Haaland's explicit approximation, or Churchill's single formula
//!   that covers all regimes. Colebrook and Haaland blend linearly in f between f_lam(2300) and f_turb(4000).
//! * Nusselt number of a pipe with fully developed flow: 3.66 (laminar, constant wall temperature), Gnielinski
//!   (3000 < Re < 5·10⁶, Petukhov friction factor) or Dittus–Boelter, blended over 2300 < Re < 4000.
//! * User code: [`UserFriction`] and [`UserHtc`] replace the friction factor and the film coefficient of a pipe by a
//!   sandboxed module (`omp_friction`, `omp_htc`, see [`crate::usercode`]). The module replaces the whole correlation,
//!   all regimes included. A module that fails in a solver call (trap, fuel, non-finite or non-positive value) leaves
//!   the built-in value for that call and records its error, which the network reports after the step.

use crate::usercode::{FrictionHook, HtcHook, parse_params};
use std::sync::{Arc, Mutex};

/// Correlation of the turbulent friction factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corr {
    Colebrook,
    Churchill,
    Haaland,
}

/// The choice of `CORRELATIONS` that takes the friction factor from a user-code module.
pub const USER_FRICTION: &str = "User code (omp_friction)";

pub const CORRELATIONS: &[&str] = &["Colebrook–White", "Churchill (all regimes)", "Haaland", USER_FRICTION];

impl Corr {
    pub fn from_name(s: &str) -> Corr {
        if s.starts_with("Churchill") {
            Corr::Churchill
        } else if s.starts_with("Haaland") {
            Corr::Haaland
        } else {
            // "User code" names no built-in correlation: the Colebrook value is the fallback of a failed module
            Corr::Colebrook
        }
    }
}

/// Reynolds numbers bounding the laminar and the turbulent regime.
pub const RE_LAM: f64 = 2300.0;
pub const RE_TURB: f64 = 4000.0;

/// Colebrook–White friction factor for turbulent flow, solved by Newton iteration on x = 1/√f.
/// `rr` is the relative roughness ε/D.
pub fn colebrook(re: f64, rr: f64) -> f64 {
    let re = re.max(1.0);
    // Haaland start value
    let mut x = -1.8 * ((rr / 3.7).powf(1.11) + 6.9 / re).log10();
    x = x.max(1.0);
    for _ in 0..40 {
        let arg = rr / 3.7 + 2.51 * x / re;
        let g = x + 2.0 * arg.log10();
        let dg = 1.0 + 2.0 / std::f64::consts::LN_10 * (2.51 / re) / arg;
        let dx = g / dg;
        x -= dx;
        if dx.abs() < 1e-13 * x.abs() {
            break;
        }
    }
    1.0 / (x * x)
}

/// Haaland (1983) explicit friction factor.
pub fn haaland(re: f64, rr: f64) -> f64 {
    let re = re.max(1.0);
    let x = -1.8 * ((rr / 3.7).powf(1.11) + 6.9 / re).log10();
    1.0 / (x * x)
}

/// Churchill (1977) friction factor, valid for laminar, transition and turbulent flow.
pub fn churchill(re: f64, rr: f64) -> f64 {
    let re = re.max(1e-6);
    let a = (2.457 * (1.0 / ((7.0 / re).powf(0.9) + 0.27 * rr)).ln()).powi(16);
    let b = (37530.0 / re).powi(16);
    8.0 * ((8.0 / re).powi(12) + 1.0 / (a + b).powf(1.5)).powf(1.0 / 12.0)
}

/// Darcy friction factor f of a pipe at Reynolds number `re` and relative roughness `rr`.
pub fn darcy(corr: Corr, re: f64, rr: f64) -> f64 {
    let re = re.max(1e-9);
    if corr == Corr::Churchill {
        return churchill(re, rr);
    }
    let turb = |r: f64| if corr == Corr::Haaland { haaland(r, rr) } else { colebrook(r, rr) };
    if re <= RE_LAM {
        64.0 / re
    } else if re >= RE_TURB {
        turb(re)
    } else {
        let w = (re - RE_LAM) / (RE_TURB - RE_LAM);
        (1.0 - w) * (64.0 / RE_LAM) + w * turb(RE_TURB)
    }
}

/// Darcy friction factor `f` and elasticity product `Re * df/dRe` at Reynolds number `re` and
/// relative roughness `rr` (exact analytic derivative for all built-in correlations).
pub fn darcy_with_deriv(corr: Corr, re: f64, rr: f64) -> (f64, f64) {
    let re = re.max(1e-9);
    if corr == Corr::Churchill {
        let r = re.max(1e-6);
        let u = (7.0 / r).powf(0.9);
        let v = u + 0.27 * rr;
        let ln_inv_v = (1.0 / v).ln();
        let a = (2.457 * ln_inv_v).powi(16);
        let b = (37530.0 / r).powi(16);
        let c = (8.0 / r).powi(12);
        let ab = a + b;
        let d = ab.powf(-1.5);
        let cd = c + d;
        let f = 8.0 * cd.powf(1.0 / 12.0);
        let re_da = if ln_inv_v.abs() > 1e-30 { 16.0 * a * (0.9 * u) / (v * ln_inv_v) } else { 0.0 };
        let re_db = -16.0 * b;
        let re_dc = -12.0 * c;
        let re_dd = -1.5 * d * (re_da + re_db) / ab;
        let re_df = f * (re_dc + re_dd) / (12.0 * cd);
        return (f, re_df);
    }
    if re <= RE_LAM {
        let f = 64.0 / re;
        return (f, -f);
    }
    if re >= RE_TURB {
        let r = re.max(1.0);
        if corr == Corr::Haaland {
            let aa = (rr / 3.7).powf(1.11);
            let arg = aa + 6.9 / r;
            let x = -1.8 * arg.log10();
            let f = 1.0 / (x * x);
            let re_dx = (1.8 * 6.9) / (std::f64::consts::LN_10 * (aa * r + 6.9));
            return (f, -2.0 * f * re_dx / x);
        }
        // Colebrook-White: x + 2 log10(rr/3.7 + 2.51 x / r) = 0, f = 1/x^2
        let mut x = (-1.8 * ((rr / 3.7).powf(1.11) + 6.9 / r).log10()).max(1.0);
        for _ in 0..40 {
            let arg = rr / 3.7 + 2.51 * x / r;
            let g = x + 2.0 * arg.log10();
            let dg = 1.0 + 2.0 / std::f64::consts::LN_10 * (2.51 / r) / arg;
            let dx = g / dg;
            x -= dx;
            if dx.abs() < 1e-13 * x.abs() {
                break;
            }
        }
        let f = 1.0 / (x * x);
        let arg = rr / 3.7 + 2.51 * x / r;
        let c2 = (2.0 * 2.51) / (std::f64::consts::LN_10 * r * arg);
        return (f, -2.0 * f * c2 / (1.0 + c2));
    }
    let f_lam = 64.0 / RE_LAM;
    let f_turb = if corr == Corr::Haaland { haaland(RE_TURB, rr) } else { colebrook(RE_TURB, rr) };
    let w = (re - RE_LAM) / (RE_TURB - RE_LAM);
    let f = (1.0 - w) * f_lam + w * f_turb;
    let df_dre = (f_turb - f_lam) / (RE_TURB - RE_LAM);
    (f, re * df_dre)
}

/// Gnielinski (1976) Nusselt number for turbulent pipe flow with Petukhov's friction factor.
pub fn gnielinski(re: f64, pr: f64) -> f64 {
    let f = (0.79 * re.max(2300.0).ln() - 1.64).powi(-2);
    let num = f / 8.0 * (re - 1000.0).max(0.0) * pr;
    let den = 1.0 + 12.7 * (f / 8.0).sqrt() * (pr.powf(2.0 / 3.0) - 1.0);
    num / den
}

/// Dittus–Boelter Nusselt number (`heating`: n = 0.4, cooling of the fluid: n = 0.3).
pub fn dittus_boelter(re: f64, pr: f64, heating: bool) -> f64 {
    0.023 * re.powf(0.8) * pr.powf(if heating { 0.4 } else { 0.3 })
}

/// Nusselt number of fully developed internal flow: 3.66 below Re = 2300 (laminar, constant wall temperature),
/// Gnielinski above 4000, linear blend in between.
pub fn nusselt(re: f64, pr: f64) -> f64 {
    const NU_LAM: f64 = 3.66;
    if re <= RE_LAM {
        NU_LAM
    } else if re >= RE_TURB {
        gnielinski(re, pr).max(NU_LAM)
    } else {
        let w = (re - RE_LAM) / (RE_TURB - RE_LAM);
        (1.0 - w) * NU_LAM + w * gnielinski(RE_TURB, pr).max(NU_LAM)
    }
}

/// Loss coefficient `K` (in dynamic heads of the mean velocity, including the friction of the bend arc) of a smooth
/// 90° circular bend of the radius ratio `r_over_a` = R/a (R the bend centreline radius, a the pipe radius) at the
/// Reynolds number `re`, from the turbulent-flow correlations of Ito, H. (1959), "Friction factors for turbulent flow
/// in curved pipes", J. Basic Eng. 81(2), 123, and Ito, H. (1960), "Pressure losses in smooth pipe bends", J. Basic
/// Eng. 82(1), 131-140 (also given in Blevins, Applied Fluid Dynamics Handbook).
///
/// With the curvature-corrected friction factor of a curved pipe, λ_c·(R/a)^½ = 0.029 + 0.304·[Re·(a/R)²]^(−¼)
/// (0.034 < Re·(a/R)² < 300; the straight-pipe Blasius value 0.316·Re^(−¼) below), the bend loss for the bend angle θ
/// [deg] is K = 0.00873·α·θ·λ_c·(R/a) when Re·(a/R)² < 91 and K = 0.00241·α·θ·Re^(−0.17)·(R/a)^0.84 above (both are
/// turbulent-flow forms and agree at Re·(a/R)² = 91). The factor α = 0.95 + 17.2·(R/a)^(−1.96) for R/a < 19.7
/// (α = 1 above) is Ito's fit for θ = 90°; Ito fitted separate factors for 45° and 180° bends, so this function is
/// the 90° bend. R/a is held at 2 and above; the correlation is not meant for laminar flow.
pub fn ito_bend_k90(r_over_a: f64, re: f64) -> f64 {
    let ra = r_over_a.max(2.0);
    let re = re.max(1.0);
    let theta = if ra < 19.7 { 0.95 + 17.2 * ra.powf(-1.96) } else { 1.0 };
    let x = re / (ra * ra);
    let k_unit = if x < 0.034 {
        0.00873 * 90.0 * 0.316 * re.powf(-0.25) * ra
    } else if x < 91.0 {
        let lam_c = (0.029 + 0.304 * x.powf(-0.25)) / ra.sqrt();
        0.00873 * 90.0 * lam_c * ra
    } else {
        0.00241 * 90.0 * re.powf(-0.17) * ra.powf(0.84)
    };
    k_unit * theta
}

/// Loss coefficient of bends with the total angle `angle_deg` [deg] and the bend radius ratio `r_over_d` = R/D in a
/// pipe of relative roughness `rr`.
///
/// * `ld_user` > 0: K = (angle/90°)·f_T·(L/D)_eq with the equivalent length ratio `ld_user` of a 90° bend given by the
///   user (from a fitting handbook or measurement) and the fully rough friction factor f_T = 1/(2·log₁₀(3.7/rr))².
/// * `ld_user` = 0: smooth-bend correlation of Ito ([`ito_bend_k90`], R/a = 2·R/D) at the design Reynolds number
///   `re_design`, scaled with the bend angle: K = (angle/90°)·K₉₀. This treats the total angle as a sequence of 90°
///   bends; a single 45° bend is under-predicted (about −25 %) and a single 180° bend over-predicted by this scaling.
pub fn bend_k(angle_deg: f64, r_over_d: f64, rr: f64, ld_user: f64, re_design: f64) -> f64 {
    if angle_deg <= 0.0 {
        return 0.0;
    }
    if ld_user > 0.0 {
        let x_t = 2.0 * (3.7 / rr.max(1e-6)).log10();
        let f_t = 1.0 / (x_t * x_t);
        return angle_deg / 90.0 * f_t * ld_user;
    }
    angle_deg / 90.0 * ito_bend_k90(2.0 * r_over_d, re_design)
}

#[cfg(test)]
mod bend_tests {
    use super::*;

    #[test]
    fn ito_smooth_bend_reference_values() {
        // R/a = 6, Re = 1e5: Re (a/R)^2 = 2778 > 91 -> 0.00241 * 90 * 1e5^-0.17 * 6^0.84 * theta,
        // theta = 0.95 + 17.2 * 6^-1.96 = 1.4631 -> 0.2019
        assert!((ito_bend_k90(6.0, 1.0e5) - 0.20195).abs() < 2e-4);
        // R/a = 20 (> 19.7, theta = 1), Re = 1e5 -> 0.3794 (friction of the 15.7 D arc dominates)
        assert!((ito_bend_k90(20.0, 1.0e5) - 0.3794).abs() < 2e-4);
        // continuity of the two forms at Re (a/R)^2 = 91 (R/a = 3, Re = 819)
        let (lo, hi) = (ito_bend_k90(3.0, 818.9), ito_bend_k90(3.0, 819.1));
        assert!((lo / hi - 1.0).abs() < 0.01);
        // user (L/D)_eq: 45 degrees, L/D = 12, rr = 1e-3 -> f_T = 1/(2 log10(3700))^2 = 0.01964 -> K = 0.5 * 12 * f_T = 0.1178
        let kt = bend_k(45.0, 3.0, 1e-3, 12.0, 1e5);
        assert!((kt - 0.5 * 12.0 / (2.0 * 3700f64.log10()).powi(2)).abs() < 1e-12);
        assert_eq!(bend_k(0.0, 3.0, 1e-3, 0.0, 1e5), 0.0);
    }
}

// ------------------------------------------------------------------------------------------------ user code

/// Error of a user-code correlation that failed during a solver call (the first one is kept).
pub type ErrSlot = Arc<Mutex<Option<String>>>;

fn record(slot: &ErrSlot, msg: String) {
    let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_none() {
        *g = Some(msg);
    }
}

fn has_failed(slot: &ErrSlot) -> bool {
    slot.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

/// Takes the recorded error of `slot`.
pub fn take_error(slot: &ErrSlot) -> Option<String> {
    slot.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// Reynolds numbers at which a module is probed when a pipe is built: laminar, transition, turbulent.
const PROBE_RE: [f64; 6] = [1.0, 100.0, 2300.0, 1.0e4, 1.0e5, 1.0e6];

/// Darcy friction factor of a pipe from a user-code module (`omp_friction`): `[Re, ε/D]` → `f`. The module replaces
/// the built-in correlation at all Reynolds numbers (it has to return 64/Re in the laminar regime itself) and gets
/// `Re` of at least 10⁻⁹. Cloning shares the module and the error slot.
#[derive(Clone, Debug)]
pub struct UserFriction {
    hook: FrictionHook,
    err: ErrSlot,
}

impl UserFriction {
    /// Loads (cached, see [`crate::usercode::get_cached`]) the module `spec` with `params` (numbers separated by commas,
    /// semicolons or white space, passed to `omp_init`) and probes it at relative roughness `rr` over
    /// Re = 1 … 10⁶: it has to return a finite, positive f there. `err` collects the errors of later calls.
    pub fn new(spec: &str, params: &str, rr: f64, err: ErrSlot) -> Result<UserFriction, String> {
        if spec.trim().is_empty() {
            return Err("no user-code module for the friction factor: set 'Friction module' to a .wasm / .wat file or 'builtin:physics'".into());
        }
        let p = parse_params(params).map_err(|e| format!("friction parameters: {e}"))?;
        let hook = FrictionHook::new(spec, &p).map_err(|e| e.to_string())?;
        for re in PROBE_RE {
            let f = hook.f(re, rr).map_err(|e| e.to_string())?;
            if f <= 0.0 {
                return Err(format!(
                    "user code '{}' returned the friction factor {f} at Re = {re:.0e}: omp_friction must return f > 0",
                    spec.trim()
                ));
            }
        }
        Ok(UserFriction { hook, err })
    }

    /// Friction factor at `re` and `rr`; the Colebrook–White value (with its error recorded) when the module fails.
    pub fn f(&self, re: f64, rr: f64) -> f64 {
        if has_failed(&self.err) {
            return darcy(Corr::Colebrook, re, rr);
        }
        match self.hook.f(re.max(1e-9), rr) {
            Ok(f) if f > 0.0 => f,
            Ok(f) => {
                record(
                    &self.err,
                    format!("user code friction factor {f} at Re = {re:.4e}: omp_friction must return f > 0"),
                );
                darcy(Corr::Colebrook, re, rr)
            }
            Err(e) => {
                record(&self.err, e.to_string());
                darcy(Corr::Colebrook, re, rr)
            }
        }
    }
}

/// Darcy friction factor of a pipe: the user-code module when there is one, else the built-in correlation `corr`.
pub fn factor(corr: Corr, user: Option<&UserFriction>, re: f64, rr: f64) -> f64 {
    match user {
        Some(u) => u.f(re, rr),
        None => darcy(corr, re, rr),
    }
}

/// Film coefficient of a pipe from a user-code module (`omp_htc`): `[Re, Pr, k, D, L/D, μ_bulk/μ_wall]` → `h`
/// [W/(m²·K)]. Replaces h = Nu·k/D with the built-in Nusselt number (see [`nusselt`]). Cloning shares the module and
/// the error slot.
#[derive(Clone, Debug)]
pub struct UserHtc {
    hook: HtcHook,
    err: ErrSlot,
}

impl UserHtc {
    /// Loads the module `spec` with `params` (see [`UserFriction::new`]) and probes it for a 20 mm tube of 50 diameters
    /// with water-like properties (Pr = 1 and 7, k = 0.6 W/(m·K)) over Re = 1 … 10⁶: h has to be finite and not
    /// negative there.
    pub fn new(spec: &str, params: &str, d: f64, l_over_d: f64, err: ErrSlot) -> Result<UserHtc, String> {
        if spec.trim().is_empty() {
            return Err("no user-code module for the heat transfer coefficient: set 'Heat transfer module' to a .wasm / .wat file or 'builtin:physics'".into());
        }
        let p = parse_params(params).map_err(|e| format!("heat transfer parameters: {e}"))?;
        let hook = HtcHook::new(spec, &p).map_err(|e| e.to_string())?;
        for re in PROBE_RE {
            for pr in [1.0, 7.0] {
                let h = hook.h(re, pr, 0.6, d, l_over_d, 1.0).map_err(|e| e.to_string())?;
                if h < 0.0 {
                    return Err(format!(
                        "user code '{}' returned the heat transfer coefficient {h} at Re = {re:.0e}, Pr = {pr}: omp_htc must return h >= 0",
                        spec.trim()
                    ));
                }
            }
        }
        Ok(UserHtc { hook, err })
    }

    /// Film coefficient h [W/(m²·K)] at Reynolds number `re`, Prandtl number `pr`, conductivity `k` [W/(m·K)],
    /// diameter `d` [m], `l_over_d` and viscosity ratio `mu_ratio` = μ_bulk/μ_wall. The built-in h = Nu·k/D (with its
    /// error recorded) when the module fails.
    pub fn h(&self, re: f64, pr: f64, k: f64, d: f64, l_over_d: f64, mu_ratio: f64) -> f64 {
        let builtin = nusselt(re, pr) * k / d;
        if has_failed(&self.err) {
            return builtin;
        }
        match self.hook.h(re.max(1e-9), pr, k, d, l_over_d, mu_ratio) {
            Ok(h) if h >= 0.0 => h,
            Ok(h) => {
                record(
                    &self.err,
                    format!("user code heat transfer coefficient {h} at Re = {re:.4e}: omp_htc must return h >= 0"),
                );
                builtin
            }
            Err(e) => {
                record(&self.err, e.to_string());
                builtin
            }
        }
    }
}
