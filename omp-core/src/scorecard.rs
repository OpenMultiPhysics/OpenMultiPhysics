//! Public Open V&V Accuracy Scorecard for OpenMultiPhysics.
//!
//! Runs a curated suite of 19 fast (<5 s each) built-in physics benchmarks spanning FEA solids,
//! FEA beams, modal analysis, multibody dynamics, electrical circuits (transient & AC),
//! magnetics (0D nonlinear reluctance & 3D FEM/Biot–Savart), thermal conduction, 1D gas/exhaust
//! acoustics, 3D wave-based acoustics (WBM), transcritical CO2 refrigeration, ASME structural
//! post-processing, ISO 532-1 psychoacoustics, Cantera kinetics/PSR, JEDEC compact thermal
//! networks, composite classical laminate theory, explicit symplectic integration, and embedded
//! B-rep CAD inertia, comparing each simulated quantity against its closed-form analytic,
//! equilibrium/conservation, or reference solution:
//!
//! 1. **FEA / Solids (`csg_bracket`)**: Static equilibrium resultant reaction on the clamped bore,
//!    $\mathbf{R} = (-500, 0, +2000)\text{ N}$, $|R| = \sqrt{F_x^2 + F_z^2} = 2061.5528\text{ N}$.
//! 2. **FEA / Beams (`beams_static`)**: Timoshenko cantilever tip deflection under tip load $F$,
//!    $\delta = \frac{F L^3}{3 E I} + \frac{F L}{\kappa G A}$ with Cowper's $\kappa = 10(1+\nu)/(12+11\nu)$,
//!    $G = E / (2(1 + \nu))$, $I = w_y w_z^3 / 12$, $A = w_y w_z$ ($\delta = 3.05356\text{ mm}$).
//! 3. **Modal (`cantilever_modal`)**: First weak-axis Euler–Bernoulli cantilever bending mode,
//!    $f_1 = \frac{\beta_1^2}{2\pi L^2}\sqrt{\frac{E I}{\rho A}}$ with $\beta_1 = 1.8751040687$
//!    ($f_1 = 0.070941\text{ Hz}$).
//! 4. **Mechanics (`spring_mass_cases`, all 3 cases)**: Underdamped harmonic oscillator period after
//!    the impulse bump across $k \in \{2000, 5000, 15000\}\text{ N/m}$,
//!    $T_d = \frac{2\pi}{\omega_n \sqrt{1 - \zeta^2}}$ with $\omega_n = \sqrt{k/m}$
//!    and $\zeta = c / (2\sqrt{k m})$ ($T_d = 0.445403\text{ s}$ for case 0).
//! 5. **Electrical / Transient (`el_rc_step`)**: Exact RC step response at one time constant
//!    $t = \tau = R C = 1\text{ ms}$, $v_C(\tau) = V(1 - e^{-1}) = 3.160603\text{ V}$.
//! 6. **Electrical / AC (`el_rlc_ac`)**: Minimum input impedance magnitude of a series RLC filter
//!    at resonance $f_0 = 1/(2\pi\sqrt{L C})$, $|Z(f_0)| = R = 10.0\ \Omega$.
//! 7. **Magnetics / 0D (`mag_c_core_reluctance`)**: Nonlinear saturable M19 C-core equilibrium
//!    flux density $B_c$ solving Ampere's law
//!    $H_{\text{M19}}(B_c)\, l_c + \frac{B_c k_{\text{stack}} A_c}{\mu_0 A_g}\, g = N I$.
//! 8. **Magnetics / 3D (`mag_helmholtz_3d`)**: Helmholtz coil pair centerline axial flux density,
//!    $B_z(0) = \left(\frac{4}{5}\right)^{3/2}\frac{\mu_0 N I}{R} = 2.24794\times 10^{-3}\text{ T}$.
//! 9. **Thermal / 3D FE (`thermal`)**: Steady 1D heat conduction across a slab (Tetra 4_P),
//!    $T_{\text{hot}} = T_0 + \frac{q L}{k} = 400.0\text{ K}$.
//! 10. **Gas / Acoustics (`gas_muffler_tl`, lossless)**: Expansion-chamber peak plane-wave
//!     transmission loss, $\text{TL}_{\max} = 10\log_{10}\!\left(1 + \frac{1}{4}\left(m - \frac{1}{m}\right)^2\right)
//!     = 13.1709\text{ dB}$ for area ratio $m = (0.12 / 0.04)^2 = 9$.
//! 11. **Acoustics / WBM (`wbm_pulsating_sphere`)**: Exact monopole acoustic sound power radiated
//!     by a pulsating sphere of radius $a$ and surface velocity amplitude $v$ across the frequency
//!     band, $W(f) = \frac{1}{2}\rho_0 c_0 (4\pi a^2) v^2 \frac{(k a)^2}{1 + (k a)^2}$.
//! 12. **Refrigeration (`ref_co2_heat_pump`, case 2 = 90 bar)**: First-law loop energy balance of a
//!     transcritical R-744 heat pump,
//!     $Q_{\text{gas cooler}} = Q_{\text{evaporator}} + (1 - f_{\text{loss}})\, P_{\text{shaft}}$.
//! 13. **Structural Post**: ASME BPVC Sec. VIII Div. 2 SCL membrane ($P_m$), bending ($P_b$), and
//!     quadratic peak ($F$) stress linearization.
//! 14. **Psychoacoustics**: ISO 532-1:2017 Zwicker and ISO 532-2:2017 Moore–Glasberg free-field loudness for a
//!     1 kHz 60 dB SPL tone against the definition of the sone scale (60 phon = 4 sone).
//! 15. **Chemistry**: Cantera ROP identity, H2/O2 CVODES sensitivity, and stoichiometric CH4/air
//!     steady finite-rate PSR ($\tau = 50\text{ ms}$) with HP equilibrium bound, enthalpy
//!     conservation, and species balance residual.
//! 16. **Electronics**: JEDEC JESD51-14 2-resistor compact thermal package (`th_delphi`) vs exact
//!     steady junction temperature.
//! 17. **Composites**: NAFEMS R0031 `[0/90/0]` Classical Laminate Theory `D11`, `D22`, `D66`, and
//!     `B = 0` symmetry check.
//! 18. **Explicit**: Symplectic Leapfrog undamped harmonic oscillator period and bounded energy.
//! 19. **CAD + Materials**: Embedded B-rep prism mass and principal inertias (`Ixx`, `Iyy`, `Izz`)
//!     with Al 6061-T6 density.

use crate::geom::{GeomOp, ParamNum};
use crate::mag::MU0;
use crate::mag::materials::BhCurve;
use crate::model::{Project, Value, fmt_num};
use crate::run::{CaseResult, EvalMode};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Static specification of one built-in V&V benchmark.
pub struct BenchmarkSpec {
    pub id: &'static str,
    pub domain: &'static str,
    pub demo_id: &'static str,
    pub case_idx: usize,
    pub title: &'static str,
    /// Brief one-sentence summary of what the benchmark verifies.
    pub description: &'static str,
    pub quantity: &'static str,
    pub unit: &'static str,
    /// Criterion relative error threshold [%].
    pub tol_pct: f64,
    /// Human-readable governing formula / reference description.
    pub formula: &'static str,
    /// True when the benchmark requires Cantera thermodynamic tables.
    pub needs_cantera: bool,
    pub(crate) eval: fn(&Project, &CaseResult) -> Result<(f64, f64), String>,
    pub(crate) standalone: Option<fn() -> Result<(f64, f64), String>>,
}

/// Serializable metadata view of a [`BenchmarkSpec`] (used by `--list --json`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkInfo {
    pub id: String,
    pub domain: String,
    pub demo_id: String,
    pub case_idx: usize,
    pub title: String,
    #[serde(default)]
    pub description: String,
    pub quantity: String,
    pub unit: String,
    pub tol_pct: f64,
    pub formula: String,
    pub needs_cantera: bool,
}

impl From<&BenchmarkSpec> for BenchmarkInfo {
    fn from(s: &BenchmarkSpec) -> Self {
        Self {
            id: s.id.into(),
            domain: s.domain.into(),
            demo_id: s.demo_id.into(),
            case_idx: s.case_idx,
            title: s.title.into(),
            description: s.description.into(),
            quantity: s.quantity.into(),
            unit: s.unit.into(),
            tol_pct: s.tol_pct,
            formula: s.formula.into(),
            needs_cantera: s.needs_cantera,
        }
    }
}

/// Execution options for [`run_scorecard`].
#[derive(Clone, Debug)]
pub struct ScorecardOptions {
    /// Optional case-insensitive filters matched against `domain`, `id`, or `demo_id`.
    pub domains: Vec<String>,
    /// Per-benchmark wall-time bound in seconds (default: `60.0` s).
    pub timeout_s: f64,
}

impl Default for ScorecardOptions {
    fn default() -> Self {
        Self { domains: Vec::new(), timeout_s: 60.0 }
    }
}

/// Outcome verdict for one benchmark.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum BenchStatus {
    Pass,
    Fail,
    Skipped,
    Error,
    Timeout,
}

impl BenchStatus {
    pub fn label(self) -> &'static str {
        match self {
            BenchStatus::Pass => "MEETS",
            BenchStatus::Fail => "OUTSIDE",
            BenchStatus::Skipped => "SKIP",
            BenchStatus::Error => "ERROR",
            BenchStatus::Timeout => "TIMEOUT",
        }
    }
}

/// Measured vs. analytic result for one V&V benchmark.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkOutcome {
    pub id: String,
    pub domain: String,
    pub demo_id: String,
    pub case_idx: usize,
    pub title: String,
    #[serde(default)]
    pub description: String,
    pub quantity: String,
    pub unit: String,
    pub formula: String,
    pub measured: Option<f64>,
    pub reference: Option<f64>,
    pub rel_error_pct: Option<f64>,
    pub tol_pct: f64,
    pub status: BenchStatus,
    pub wall_time_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Aggregate V&V accuracy scorecard report.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScorecardReport {
    pub omp_version: String,
    pub chrono_version: String,
    pub cantera_available: bool,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    pub total_wall_time_s: f64,
    pub outcomes: Vec<BenchmarkOutcome>,
    /// [`crate::attest::DISCLAIMER`].
    #[serde(default)]
    pub disclaimer: String,
}

impl ScorecardReport {
    /// True if zero benchmarks failed, errored, or timed out (skipped benchmarks are allowed).
    pub fn all_passed(&self) -> bool {
        self.failed == 0
    }
}

// -------------------------------------------------------------------------------------------------
// Result extraction helpers
// -------------------------------------------------------------------------------------------------

fn channel_slice<'a>(r: &'a CaseResult, comp: &str, name: &str) -> Result<&'a [f64], String> {
    let idx = r.channels.iter().position(|c| c.comp == comp && c.name == name).ok_or_else(|| {
        let avail: Vec<String> = r.channels.iter().filter(|c| c.comp == comp).map(|c| c.name.clone()).collect();
        format!("channel '{comp} | {name}' not found (available on '{comp}': {avail:?})")
    })?;
    r.data
        .get(idx)
        .map(Vec::as_slice)
        .filter(|d| !d.is_empty())
        .ok_or_else(|| format!("channel '{comp} | {name}' is empty"))
}

fn channel_last(r: &CaseResult, comp: &str, name: &str) -> Result<f64, String> {
    let d = channel_slice(r, comp, name)?;
    d.last()
        .copied()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("channel '{comp} | {name}' final value is non-finite"))
}

fn interp_at_time(time: &[f64], data: &[f64], t_target: f64) -> Result<f64, String> {
    if time.len() != data.len() || time.len() < 2 {
        return Err("insufficient time samples for interpolation".into());
    }
    for i in 0..time.len() - 1 {
        let (t0, t1) = (time[i], time[i + 1]);
        if t_target >= t0 - 1e-12 && t_target <= t1 + 1e-12 {
            let dt = t1 - t0;
            if dt.abs() < 1e-15 {
                return Ok(data[i]);
            }
            let s = ((t_target - t0) / dt).clamp(0.0, 1.0);
            return Ok(data[i] + s * (data[i + 1] - data[i]));
        }
    }
    Err(format!("target time {t_target} s outside recorded range"))
}

fn comp_num(p: &Project, name: &str, key: &str, default: f64) -> f64 {
    p.components
        .iter()
        .find(|c| c.name == name)
        .and_then(|c| c.params.get(key))
        .and_then(|v| match v {
            Value::Num(x) => Some(*x),
            _ => None,
        })
        .unwrap_or(default)
}

fn kind_num(p: &Project, kind: &str, key: &str, default: f64) -> f64 {
    p.components
        .iter()
        .find(|c| c.kind == kind)
        .and_then(|c| c.params.get(key))
        .and_then(|v| match v {
            Value::Num(x) => Some(*x),
            _ => None,
        })
        .unwrap_or(default)
}

fn build_demo(id: &str) -> Result<Project, String> {
    crate::demo_registry::build_demo(id)
}

// -------------------------------------------------------------------------------------------------
// 19 verified benchmark evaluators
// -------------------------------------------------------------------------------------------------

/// 1. CSG bracket static equilibrium reaction vector (-500, 0, +2000) N and |R| = sqrt(500^2 + 2000^2) N.
fn eval_csg_bracket(p: &Project, r: &CaseResult) -> Result<(f64, f64), String> {
    let support_name =
        p.components.iter().find(|c| c.kind == "fixed_support").map(|c| c.name.as_str()).unwrap_or("Support1");
    let measured = channel_last(r, support_name, "reaction |F|")?;
    let reference = 500.0_f64.hypot(2000.0);
    let fx = channel_last(r, support_name, "reaction Fx")?;
    let fy = channel_last(r, support_name, "reaction Fy")?;
    let fz = channel_last(r, support_name, "reaction Fz")?;
    let vec_tol = 1e-5 * reference;
    if (fx - (-500.0)).abs() > vec_tol || fy.abs() > vec_tol || (fz - 2000.0).abs() > vec_tol {
        return Err(format!(
            "reaction vector ({fx:.4}, {fy:.4}, {fz:.4}) N deviates from (-500, 0, +2000) N by > {vec_tol:.4} N"
        ));
    }
    Ok((measured, reference))
}

/// 2. Timoshenko cantilever static tip deflection: FL^3/(3EI) + FL/(kappa*G*A).
fn eval_beams_static(_p: &Project, r: &CaseResult) -> Result<(f64, f64), String> {
    let uz = channel_last(r, "Cantilever", "end B displacement z")?;
    let measured = -uz;
    let (l, wy, wz, e, nu, f) = (1.0_f64, 0.05_f64, 0.05_f64, 2.1e11_f64, 0.3_f64, 1000.0_f64);
    let area = wy * wz;
    let i_y = wy * wz.powi(3) / 12.0;
    let g = e / (2.0 * (1.0 + nu));
    let kappa = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu);
    let reference = f * l.powi(3) / (3.0 * e * i_y) + f * l / (kappa * g * area);
    Ok((measured, reference))
}

/// 3. Cantilever beam first bending mode (Euler-Bernoulli weak axis).
fn eval_cantilever_modal(_p: &Project, r: &CaseResult) -> Result<(f64, f64), String> {
    let measured = r
        .modes
        .first()
        .map(|m| m.freq)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| "no modal frequencies computed".to_string())?;
    let (l, wy, wz, e, rho) = (6.0_f64, 0.05_f64, 0.3_f64, 100e6_f64, 1000.0_f64);
    let area = wy * wz;
    let i_min = wz * wy.powi(3) / 12.0;
    let beta1 = 1.875104068711961_f64;
    let reference = (beta1 * beta1) / (2.0 * PI * l * l) * (e * i_min / (rho * area)).sqrt();
    Ok((measured, reference))
}

/// 4. Spring-mass damped oscillation period across all 3 stiffness cases (m = 10 kg, c = 20 N*s/m,
///    k = 2000 / 5000 / 15000 N/m), subtracting exact static equilibrium z_eq = -l0 + m*g_z/k and
///    measuring same-direction crossings.
fn eval_spring_mass_period() -> Result<(f64, f64), String> {
    let p = build_demo("spring_mass_cases")?;
    let m = comp_num(&p, "Mass", "mass", 10.0);
    let l0 = comp_num(&p, "Suspension", "l0", 0.5);
    let g_z = p.study.gravity[2];
    let k_vals = p
        .cases
        .params
        .iter()
        .find(|cp| cp.name == "k")
        .map(|cp| cp.values.clone())
        .unwrap_or_else(|| vec![2000.0, 5000.0, 15000.0]);
    let c_vals = p
        .cases
        .params
        .iter()
        .find(|cp| cp.name == "c")
        .map(|cp| cp.values.clone())
        .unwrap_or_else(|| vec![20.0; k_vals.len()]);
    if k_vals.len() < 3 {
        return Err(format!("expected 3 spring_mass_cases stiffness cases, found {}", k_vals.len()));
    }

    let mut case0_pair: Option<(f64, f64)> = None;
    for (ci, &k) in k_vals.iter().enumerate() {
        let c = c_vals.get(ci).copied().unwrap_or(20.0);
        let (res, timed_out) = run_with_timeout(&p, ci, 15.0);
        if timed_out {
            return Err(format!("spring_mass_cases case {ci} (k = {k} N/m) timed out"));
        }
        if let Some(e) = res.error {
            return Err(format!("spring_mass_cases case {ci} failed: {e}"));
        }
        let z = channel_slice(&res, "Mass", "position z")?;
        let pts: Vec<(f64, f64)> =
            res.time.iter().copied().zip(z.iter().copied()).filter(|(t, v)| *t > 0.6 && v.is_finite()).collect();
        if pts.len() < 10 {
            return Err(format!("case {ci}: insufficient free-oscillation samples for t > 0.6 s"));
        }
        let z_eq = -l0 + m * g_z / k;
        // Same-direction (upward) crossings of exact static equilibrium z_eq eliminate mean bias.
        // Local 4-point cubic Lagrange interpolation with safeguarded bisection inside the bracket.
        let mut crossings: Vec<f64> = Vec::new();
        let n_pts = pts.len();
        for i in 0..n_pts - 1 {
            let y1 = pts[i].1 - z_eq;
            let y2 = pts[i + 1].1 - z_eq;
            if !(y1 < 0.0 && y2 >= 0.0 && (y2 - y1) > 1e-12) {
                continue;
            }
            let t1 = pts[i].0;
            let t2 = pts[i + 1].0;
            let dt = t2 - t1;
            let t_cross = if n_pts >= 4 && dt > 1e-15 {
                let i0 = i.saturating_sub(1).min(n_pts - 4);
                let ts = [pts[i0].0 - t1, pts[i0 + 1].0 - t1, pts[i0 + 2].0 - t1, pts[i0 + 3].0 - t1];
                let ys = [
                    pts[i0].1 - z_eq,
                    pts[i0 + 1].1 - z_eq,
                    pts[i0 + 2].1 - z_eq,
                    pts[i0 + 3].1 - z_eq,
                ];
                let poly = |u: f64| -> f64 {
                    let mut sum = 0.0;
                    for a in 0..4 {
                        let mut li = 1.0;
                        for b in 0..4 {
                            if a != b {
                                let den = ts[a] - ts[b];
                                if den.abs() < 1e-15 {
                                    return f64::NAN;
                                }
                                li *= (u - ts[b]) / den;
                            }
                        }
                        sum += ys[a] * li;
                    }
                    sum
                };
                let (mut lo, mut hi) = (0.0_f64, dt);
                let mut f_lo = poly(lo);
                let f_hi = poly(hi);
                if f_lo.is_finite() && f_hi.is_finite() && f_lo < 0.0 && f_hi >= 0.0 {
                    for _ in 0..60 {
                        let mid = 0.5 * (lo + hi);
                        let fm = poly(mid);
                        if !fm.is_finite() || fm == 0.0 || hi - lo <= 1e-15 * (dt + 1.0) {
                            lo = mid;
                            hi = mid;
                            break;
                        }
                        if fm < 0.0 {
                            lo = mid;
                            f_lo = fm;
                        } else {
                            hi = mid;
                        }
                    }
                    let _ = f_lo;
                    t1 + (0.5 * (lo + hi)).clamp(0.0, dt)
                } else {
                    t1 + dt * (-y1) / (y2 - y1)
                }
            } else {
                t1 + dt * (-y1) / (y2 - y1)
            };
            crossings.push(t_cross);
        }
        if crossings.len() < 3 {
            return Err(format!("case {ci} (k = {k}): too few upward z_eq crossings ({})", crossings.len()));
        }
        let measured = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64;
        let wn = (k / m).sqrt();
        let zeta = c / (2.0 * (k * m).sqrt());
        let reference = 2.0 * PI / (wn * (1.0 - zeta * zeta).sqrt());
        let rel_err_pct = (measured - reference).abs() / reference * 100.0;
        if rel_err_pct > 0.15 {
            return Err(format!(
                "case {ci} (k = {k} N/m): period {measured:.6} s vs exact {reference:.6} s (err {rel_err_pct:.4}% > 0.15%)"
            ));
        }
        if ci == 0 {
            case0_pair = Some((measured, reference));
        }
    }
    case0_pair.ok_or_else(|| "missing case 0 result for spring_mass_cases".to_string())
}

/// 5. RC step response voltage at t = tau = RC = 1 ms: v_C(tau) = 5*(1 - e^-1).
fn eval_rc_step(_p: &Project, r: &CaseResult) -> Result<(f64, f64), String> {
    let v = channel_slice(r, "C1", "voltage")?;
    let tau = 1e-3_f64;
    let measured = interp_at_time(&r.time, v, tau)?;
    let reference = 5.0 * (1.0 - (-1.0_f64).exp());
    Ok((measured, reference))
}

/// 6. Series RLC AC sweep: minimum input impedance |Z| at resonance equals R = 10 Ohm and occurs
///    within one frequency grid bin of f_0 = 1 / (2*pi*sqrt(L*C)).
fn eval_rlc_ac_zmin(p: &Project, r: &CaseResult) -> Result<(f64, f64), String> {
    let sp = r
        .spectra
        .iter()
        .find(|s| s.comp == "Zin" && s.name == "|Z|")
        .ok_or_else(|| "spectrum 'Zin | |Z|' not found".to_string())?;
    if sp.freq.is_empty() || sp.freq.len() != sp.data.len() {
        return Err("spectrum 'Zin | |Z|' has mismatched or empty frequency/data arrays".into());
    }
    let (min_idx, measured) = sp
        .data
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, &v)| (i, v))
        .ok_or_else(|| "no finite impedance samples in 'Zin | |Z|'".to_string())?;
    let r_val = comp_num(p, "R1", "r", 10.0);
    let l_val = comp_num(p, "L1", "l", 1e-3);
    let c_val = comp_num(p, "C1", "c", 1e-5);
    let f0 = 1.0 / (2.0 * PI * (l_val * c_val).sqrt());
    let f_lo = if min_idx > 0 { sp.freq[min_idx - 1] } else { sp.freq[0] };
    let f_hi = if min_idx + 1 < sp.freq.len() { sp.freq[min_idx + 1] } else { sp.freq[min_idx] };
    if !(f0 >= f_lo && f0 <= f_hi) {
        return Err(format!(
            "RLC resonant minimum at {:.2} Hz is more than one grid bin from f_0 = {f0:.2} Hz (bin [{f_lo:.2}, {f_hi:.2}] Hz)",
            sp.freq[min_idx]
        ));
    }
    Ok((measured, r_val))
}

/// 7. Nonlinear saturable M19 C-core equilibrium flux density B_c solving Ampere's law.
fn eval_mag_ccore(_p: &Project, r: &CaseResult) -> Result<(f64, f64), String> {
    let measured = channel_last(r, "Core", "flux density")?;
    let bh = BhCurve::preset("Non-oriented electrical steel (M19-class)");
    let (l_c, a_c, k_stack, g, a_g, mmf) = (0.24_f64, 4e-4_f64, 0.95_f64, 1e-3_f64, 4e-4_f64, 2400.0_f64);
    let residual = |b: f64| bh.h_of_b(b) * l_c + (b * k_stack * a_c / (MU0 * a_g)) * g - mmf;
    let (mut lo, mut hi) = (0.0_f64, 5.0_f64);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if residual(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let reference = 0.5 * (lo + hi);
    Ok((measured, reference))
}

/// 8. 3D Helmholtz coil pair axial field B_z(0) = (4/5)^(3/2) * mu_0 * N * I / R.
fn eval_mag_helmholtz(_p: &Project, r: &CaseResult) -> Result<(f64, f64), String> {
    let measured = channel_last(r, "CenterProbe", "Bz")?;
    let (n_turns, current, radius) = (100.0_f64, 2.0_f64, 0.08_f64);
    let reference = 0.8_f64.powf(1.5) * MU0 * n_turns * current / radius;
    Ok((measured, reference))
}

/// 9. 1D steady heat conduction in a Tetra 4_P slab: T_hot = T0 + q*L/k = 400 K.
fn eval_thermal_1d(_p: &Project, r: &CaseResult) -> Result<(f64, f64), String> {
    let measured = channel_last(r, "Slab", "hot temperature mean")?;
    let reference = 300.0 + 2e4 * 1.0 / 200.0;
    Ok((measured, reference))
}

/// 10. Lossless expansion chamber muffler first-passband peak transmission loss (m = 9 -> 13.1709 dB).
///     Disables viscothermal wall losses on pipes and chamber so the benchmark verifies the exact
///     lossless plane-wave transfer-matrix formula TL_max = 10*log10(1 + 0.25*(m - 1/m)^2).
fn eval_gas_muffler_tl() -> Result<(f64, f64), String> {
    let mut p = build_demo("gas_muffler_tl")?;
    for c in &mut p.components {
        if matches!(c.kind.as_str(), "gas_pipe" | "gas_muffler") {
            c.params.insert("losses".into(), Value::Bool(false));
        }
    }
    let (r, timed_out) = run_with_timeout(&p, 0, 15.0);
    if timed_out {
        return Err("gas_muffler_tl lossless run timed out".into());
    }
    if let Some(e) = r.error {
        return Err(e);
    }
    let sp = r
        .spectra
        .iter()
        .find(|s| s.comp == "Source" && s.name == "transmission loss")
        .ok_or_else(|| "spectrum 'Source | transmission loss' not found".to_string())?;
    let measured = sp
        .freq
        .iter()
        .zip(sp.data.iter())
        .filter(|(f, v)| **f <= 450.0 && v.is_finite())
        .map(|(_, v)| *v)
        .fold(f64::NEG_INFINITY, f64::max);
    if !measured.is_finite() {
        return Err("no finite transmission loss samples for f <= 450 Hz".into());
    }
    let m = (0.12_f64 / 0.04_f64).powi(2);
    let reference = 10.0 * (1.0 + 0.25 * (m - 1.0 / m).powi(2)).log10();
    Ok((measured, reference))
}

/// 11. Pulsating sphere acoustic radiated sound power (WBM exact monopole radiation resistance
///     verified across all frequencies in the sweep band).
fn eval_wbm_pulsating_sphere(p: &Project, r: &CaseResult) -> Result<(f64, f64), String> {
    let sp = r
        .spectra
        .iter()
        .find(|s| s.name == "radiated power")
        .ok_or_else(|| "spectrum 'radiated power' not found".to_string())?;
    if sp.freq.is_empty() || sp.data.len() != sp.freq.len() {
        return Err("radiated power spectrum is empty".into());
    }
    let c0 = kind_num(p, "ac_domain", "c", 340.0);
    let rho0 = kind_num(p, "ac_domain", "rho", 1.225);
    let v = kind_num(p, "ac_obstacle", "vn", 1e-3);
    let a = p
        .components
        .iter()
        .find(|c| c.kind == "ac_obstacle")
        .and_then(|c| c.geom.as_ref())
        .and_then(|g| p.geometry(g.asset_id))
        .and_then(|asset| {
            asset.features.iter().find_map(|f| match &f.shape {
                GeomOp::Sphere { radius: ParamNum::Num(rad), .. } => Some(*rad),
                _ => None,
            })
        })
        .unwrap_or(0.2);
    let exact_at = |freq: f64| -> f64 {
        let ka = 2.0 * PI * freq / c0 * a;
        0.5 * rho0 * c0 * 4.0 * PI * a * a * v * v * (ka * ka) / (1.0 + ka * ka)
    };
    for (&freq, &got) in sp.freq.iter().zip(sp.data.iter()) {
        if !got.is_finite() {
            return Err(format!("non-finite radiated power at {freq} Hz"));
        }
        let exact = exact_at(freq);
        let rel_err = (got - exact).abs() / exact.max(1e-30);
        if rel_err > 1e-6 {
            return Err(format!(
                "radiated power at {freq:.1} Hz: {got:.6e} W vs exact {exact:.6e} W (rel err {:.3e} > 1e-6)",
                rel_err
            ));
        }
    }
    let idx = sp.freq.len() / 2;
    let freq = sp.freq[idx];
    let measured = sp.data[idx];
    let reference = exact_at(freq);
    Ok((measured, reference))
}

/// 12. Transcritical CO2 heat pump first-law loop balance at 90 bar: Q_gc = Q_ev + (1 - f_loss)*P_shaft.
fn eval_refrig_co2_first_law(p: &Project, r: &CaseResult) -> Result<(f64, f64), String> {
    let f_loss = comp_num(p, "Compressor", "f_loss", 0.1);
    let q_gc = channel_last(r, "GasCooler", "heat rejected")?;
    let q_ev = channel_last(r, "Evaporator", "heat absorbed")?;
    let p_shaft = channel_last(r, "Compressor", "shaft power")?;
    let reference = q_ev + (1.0 - f_loss) * p_shaft;
    Ok((q_gc, reference))
}

fn eval_noop(_p: &Project, _r: &CaseResult) -> Result<(f64, f64), String> {
    Err("standalone benchmark".into())
}

/// 13. ASME BPVC Sec. VIII Div. 2 path stress linearization on membrane + bending + quadratic peak profile.
fn eval_asme_sec_viii() -> Result<(f64, f64), String> {
    let res = crate::post::linearize_stress_path([0.0, 0.0, 0.0], [0.02, 0.0, 0.0], 51, |pt| {
        let xi = (pt[0] / 0.02) * 2.0 - 1.0; // [-1, 1]
        let sxx = 100.0e6 + 200.0e6 * xi + 50.0e6 * (xi * xi - 1.0 / 3.0);
        [sxx, 0.0, 0.0, 0.0, 0.0, 0.0]
    })?;
    let ref_pm = 100.0e6_f64;
    let ref_pb = 200.0e6_f64;
    let ref_peak = 50.0e6_f64 * (2.0 / 3.0);
    if (res.membrane.von_mises - ref_pm).abs() / ref_pm > 1e-8 {
        return Err(format!("ASME membrane stress Pm = {:.6e} Pa vs exact {ref_pm:.6e} Pa", res.membrane.von_mises));
    }
    for (side, peak) in [("start", res.peak_start.von_mises), ("end", res.peak_end.von_mises)] {
        if (peak - ref_peak).abs() / ref_peak > 1e-8 {
            return Err(format!("ASME peak stress F ({side}) = {peak:.6e} Pa vs exact {ref_peak:.6e} Pa"));
        }
    }
    Ok((res.bending.von_mises, ref_pb))
}

/// 14. ISO 532-1:2017 Zwicker and ISO 532-2:2017 Moore–Glasberg free-field loudness on a 1 kHz pure tone @ 60 dB
///     SPL. The reference is the definition of the sone scale: 1 kHz at 60 dB SPL is 60 phon, and
///     N = 2^((60 - 40) / 10) = 4 sone. Combining the DIN 45631 Zwicker procedure with the 6th-order
///     Butterworth IEC 61260 1/3-octave filter bank yields ≈ 4.10 sone (~2.5–3 % above 4.0 sone),
///     which sets the tolerance band here.
fn eval_iso532_1_loudness() -> Result<(f64, f64), String> {
    let fs = 48_000.0_f64;
    let n = 48_000usize;
    let p_rms = 20e-6 * 10.0_f64.powf(60.0 / 20.0);
    let amp = p_rms * 2.0_f64.sqrt();
    let samples: Vec<f64> = (0..n).map(|i| amp * (2.0 * PI * 1000.0 * (i as f64) / fs).sin()).collect();
    let mg = crate::psychoacoustics::moore_glasberg_loudness(&samples, fs, crate::psychoacoustics::FieldType::Free);
    let mg_err_pct = (mg.loudness_sone - 4.0).abs() / 4.0 * 100.0;
    if !mg.loudness_sone.is_finite() || mg_err_pct >= 0.1 {
        return Err(format!(
            "ISO 532-2 Moore–Glasberg 1 kHz 60 dB loudness = {:.5} sone vs 4.000 sone (err {mg_err_pct:.4}% >= 0.1%)",
            mg.loudness_sone
        ));
    }
    let out = crate::psychoacoustics::zwicker_loudness(&samples, fs, crate::psychoacoustics::FieldType::Free);
    Ok((out.loudness_sone, 4.0))
}

/// 15. Cantera v3.2 kinetics: H2/O2 CVODES sensitivity ranks H + O2 <=> O + OH #1 and steady CH4/air
///     PSR (tau = 50 ms) satisfies HP equilibrium bound, adiabatic enthalpy conservation, and steady
///     species balance residual.
fn eval_cantera_g6_kinetics() -> Result<(f64, f64), String> {
    let gas = crate::chem::KineticsGas::new("h2o2.yaml", "")?;
    let names = gas.species_names();
    let mut y = vec![0.0; names.len()];
    let ih2 = names.iter().position(|s| s == "H2").ok_or("H2 missing")?;
    let io2 = names.iter().position(|s| s == "O2").ok_or("O2 missing")?;
    let in2 = names.iter().position(|s| s == "N2").ok_or("N2 missing")?;
    let m_h2 = 2.01588;
    let m_o2 = 0.5 * 31.9988;
    let m_n2 = 1.88 * 28.0134;
    let mtot = m_h2 + m_o2 + m_n2;
    y[ih2] = m_h2 / mtot;
    y[io2] = m_o2 / mtot;
    y[in2] = m_n2 / mtot;
    let rop = gas.rop(1200.0, 101_325.0, &y)?;
    let max_net_err = rop
        .fwd
        .iter()
        .zip(rop.rev.iter())
        .zip(rop.net.iter())
        .map(|((&f, &r), &n)| (n - (f - r)).abs() / f.abs().max(r.abs()).max(1e-30))
        .fold(0.0_f64, f64::max);
    if max_net_err > 1e-10 {
        return Err(format!("ROP net != fwd - rev (max rel err {max_net_err:.3e})"));
    }
    let sens = gas.sensitivity(crate::chem::ReactorMode::ConstantPressure, 1200.0, 101_325.0, &y, 3e-5, Some(ih2))?;
    let top_eq = sens.top_temp_sensitivities(1).into_iter().next().map(|r| r.equation).unwrap_or_default();
    // The chain-branching step H + O2 <=> O + OH controls the H2/O2 ignition temperature response (Lewis & von Elbe;
    // Turns, An Introduction to Combustion), so it is the top-ranked temperature sensitivity.
    if top_eq.replace(' ', "") != "H+O2<=>O+OH" {
        return Err(format!(
            "top H2/O2 temperature sensitivity is {top_eq}, expected the chain branching H + O2 <=> O + OH"
        ));
    }
    let gri = crate::chem::KineticsGas::new("gri30.yaml", "")?;
    let gn = gri.species_names();
    let mut yg = vec![0.0; gn.len()];
    let ich4 = gn.iter().position(|s| s == "CH4").ok_or("CH4 missing")?;
    let io2g = gn.iter().position(|s| s == "O2").ok_or("O2 missing")?;
    let in2g = gn.iter().position(|s| s == "N2").ok_or("N2 missing")?;
    let mc = 16.0425;
    let mo = 2.0 * 31.9988;
    let mn = 7.52 * 28.0134;
    let mt = mc + mo + mn;
    yg[ich4] = mc / mt;
    yg[io2g] = mo / mt;
    yg[in2g] = mn / mt;
    let psr = gri.psr_steady(300.0, 101_325.0, &yg, 0.05, 1e-3, 0.0)?;

    // Exact HP equilibrium upper bound (infinite residence time adiabatic flame temperature ~2225.5 K).
    let ct_eq = crate::gas::cantera::Gas::new("gri30.yaml", "")?;
    let (t_eq, _) = ct_eq.equilibrate("HP", 300.0, 101_325.0, &yg)?;
    if !(psr.t_out < t_eq && t_eq - psr.t_out < 60.0) {
        return Err(format!(
            "PSR T_out = {:.2} K violates burning-branch physical bound below HP equilibrium T_eq = {t_eq:.2} K",
            psr.t_out
        ));
    }

    // Adiabatic first-law enthalpy conservation: h(T_out, p, Y_out) == h(T_in, p, Y_in).
    let h_in = gri.props(300.0, 101_325.0, &yg)?.h;
    let h_out = gri.props(psr.t_out, 101_325.0, &psr.y_out)?.h;
    let h_rel_err = (h_out - h_in).abs() / 2.8e6;
    if h_rel_err >= 1e-4 {
        return Err(format!(
            "adiabatic PSR enthalpy balance error {h_rel_err:.3e} >= 1e-4 (h_in={h_in:.1}, h_out={h_out:.1} J/kg)"
        ));
    }

    // Steady species mass balance residual: mdot*(Y_k - Y_{k,in}) == V * W_k * omega_k,
    // while mapping Cantera species order into the independent Rust NASA-7 thermo table.
    let mech = crate::gas::thermo::load("gri30.yaml", "")?;
    let rop_psr = gri.rop(psr.t_out, 101_325.0, &psr.y_out)?;
    let mut y_in_m = vec![0.0_f64; mech.n()];
    let mut y_out_m = vec![0.0_f64; mech.n()];
    let mut max_sp_res = 0.0_f64;
    for (k, sp_name) in gn.iter().enumerate() {
        let Some(mi) = mech.index(sp_name) else {
            return Err(format!("GRI-3.0 species '{sp_name}' missing from thermo mechanism"));
        };
        y_in_m[mi] = yg[k];
        y_out_m[mi] = psr.y_out[k];
        let mw = mech.species[mi].w;
        let lhs = psr.mdot * (psr.y_out[k] - yg[k]);
        let rhs = psr.volume * mw * rop_psr.net_production_rates[k];
        let res_k = (lhs - rhs).abs() / psr.mdot.max(1e-30);
        max_sp_res = max_sp_res.max(res_k);
    }
    if max_sp_res >= 1e-4 {
        return Err(format!("steady PSR species balance max residual {max_sp_res:.3e} >= 1e-4"));
    }

    // Independent thermodynamic anchors (no self-referenced Cantera magic numbers):
    // 1) Closed-form complete-combustion upper bound via Rust NASA-7 polynomials (h(T, Y_complete) = h(300 K, Y_in)).
    // 2) Published NIST-JANAF / Turns (An Introduction to Combustion, 3rd ed., 2012, Table 2.2) and
    //    Gordon & McBride (NASA RP-1311, CEA) stoichiometric CH4/air equilibrium flame temperature at 1 atm, 300 K: 2226 K.
    // 3) Independent closed-form Rust NASA-7 first-law inversion for the adiabatic PSR outlet temperature:
    //    h_NASA7(T_ref, Y_out) = h_NASA7(300 K, Y_in).
    let h_in_nasa = mech.mix(&y_in_m).h(300.0);
    let y_comp_m = mech.complete_combustion(&y_in_m)?;
    let t_complete = mech.mix(&y_comp_m).t_from_h(h_in_nasa, 2200.0);
    const T_EQ_TURNS_CEA: f64 = 2226.0;
    if (t_eq - T_EQ_TURNS_CEA).abs() / T_EQ_TURNS_CEA >= 5e-3 || !(t_eq < t_complete) {
        return Err(format!(
            "HP equilibrium T_eq = {t_eq:.2} K violates Turns/NASA-CEA reference {T_EQ_TURNS_CEA:.1} K (< complete-combustion {t_complete:.1} K)"
        ));
    }
    let t_first_law = mech.mix(&y_out_m).t_from_h(h_in_nasa, 2000.0);
    Ok((psr.t_out, t_first_law))
}

/// 16. JEDEC JESD51-14 2-Resistor (`th_delphi`) compact package network vs exact analytic T_J.
fn eval_jedec_2r_delphi() -> Result<(f64, f64), String> {
    let mut proj = Project::default();
    proj.study.kind = crate::model::StudyKind::Transient;
    proj.study.t_end = 1.0;
    proj.study.dt = 0.02;
    proj.study.out_dt = 0.05;
    let pkg = proj.add("th_delphi", [160.0, 0.0]);
    if let Some(c) = proj.comp_mut(pkg) {
        c.name = "Pkg".into();
        c.params.insert("mode".into(), Value::Choice("2-Resistor (JEDEC)".into()));
        c.params.insert("p_diss".into(), Value::Func(crate::model::FnSpec::Const { v: 15.0 }));
        c.params.insert("c_j".into(), Value::Num(0.05));
        c.params.insert("T0".into(), Value::Num(300.0));
        c.params.insert("r_jc".into(), Value::Num(0.8));
        c.params.insert("r_jb".into(), Value::Num(2.4));
    }
    let cs = proj.add("th_temperature", [320.0, -80.0]);
    if let Some(c) = proj.comp_mut(cs) {
        c.name = "CaseSink".into();
        c.params.insert("T".into(), Value::Func(crate::model::FnSpec::Const { v: 320.0 }));
    }
    let bs = proj.add("th_temperature", [320.0, 80.0]);
    if let Some(c) = proj.comp_mut(bs) {
        c.name = "BoardSink".into();
        c.params.insert("T".into(), Value::Func(crate::model::FnSpec::Const { v: 330.0 }));
    }
    proj.connect((pkg, "case"), (cs, "node"));
    proj.connect((pkg, "board"), (bs, "node"));
    let (res, timed_out) = run_with_timeout(&proj, 0, 15.0);
    if timed_out {
        return Err("th_delphi run timed out".into());
    }
    if let Some(e) = res.error {
        return Err(e);
    }
    let measured = channel_last(&res, "Pkg", "temperature")?;
    let (t_ref, _, _) = crate::delphi_dc::verify_jedec_2r_analytic(15.0, 0.8, 2.4, 320.0, 330.0);
    Ok((measured, t_ref))
}

/// 17. NAFEMS R0031 [0/90/0] laminated strip CLT bending stiffnesses D11, D22, D66 and B == 0.
fn eval_nafems_r0031_clt() -> Result<(f64, f64), String> {
    let mat = crate::comp::PlyMaterial::nafems_r0031();
    let layup = crate::comp::LaminateLayup {
        layers: vec![
            crate::comp::PlyLayer { thickness: 0.4e-3, angle_deg: 0.0, material: mat.clone() },
            crate::comp::PlyLayer { thickness: 0.2e-3, angle_deg: 90.0, material: mat.clone() },
            crate::comp::PlyLayer { thickness: 0.4e-3, angle_deg: 0.0, material: mat },
        ],
        symmetric: false,
        offset: 0.0,
    };
    let abd = crate::comp::compute_abd(&layup)?;
    let nu21 = 0.4 * 5.0 / 100.0;
    let delta = 1.0 - 0.4 * nu21;
    let q11 = 100.0e9 / delta;
    let q22 = 5.0e9 / delta;
    let q66 = 3.0e9;
    let d11_exact = (0.248e-9 * q11 + 0.002e-9 * q22) / 3.0;
    let d22_exact = (0.248e-9 * q22 + 0.002e-9 * q11) / 3.0;
    let d66_exact = 0.250e-9 * q66 / 3.0;
    if (abd.d[1][1] - d22_exact).abs() / d22_exact > 1e-8 {
        return Err(format!("CLT D22 = {:.8e} vs exact {d22_exact:.8e} N*m", abd.d[1][1]));
    }
    if (abd.d[2][2] - d66_exact).abs() / d66_exact > 1e-8 {
        return Err(format!("CLT D66 = {:.8e} vs exact {d66_exact:.8e} N*m", abd.d[2][2]));
    }
    let b_max = abd.b.iter().flat_map(|row| row.iter()).map(|v| v.abs()).fold(0.0_f64, f64::max);
    if b_max > 1e-12 {
        return Err(format!("symmetric [0/90/0] layup has non-zero coupling max|B| = {b_max:.3e} N"));
    }
    Ok((abd.d[0][0], d11_exact))
}

/// 18. Explicit Leapfrog timestepper: undamped harmonic oscillator period T = 2*pi*sqrt(m/k) and
///     bounded symplectic mechanical energy drift < 1e-4.
fn eval_leapfrog_explicit() -> Result<(f64, f64), String> {
    let mut proj = Project::default();
    proj.study.kind = crate::model::StudyKind::Transient;
    proj.study.integrator = crate::model::Integrator::Leapfrog;
    proj.study.gravity = [0.0, 0.0, 0.0];
    proj.study.t_end = 2.0;
    proj.study.dt = 1e-3;
    proj.study.out_dt = 2e-3;
    let g = proj.add("ground", [0.0, 0.0]);
    if let Some(c) = proj.comp_mut(g) {
        c.name = "Ground".into();
    }
    let m = proj.add("body", [320.0, 0.0]);
    if let Some(c) = proj.comp_mut(m) {
        c.name = "Mass".into();
        c.params.insert("mass_mode".into(), Value::Choice("Point mass".into()));
        c.params.insert("mass".into(), Value::Num(1.0));
        c.params.insert("pos".into(), Value::Vec3([0.1, 0.0, 0.0]));
    }
    let sp = proj.add("tsda", [160.0, 0.0]);
    if let Some(c) = proj.comp_mut(sp) {
        c.name = "Spring".into();
        c.params.insert("k".into(), Value::Num(100.0));
        c.params.insert("c".into(), Value::Num(0.0));
        c.params.insert("l0".into(), Value::Num(0.0));
        c.params.insert("pa".into(), Value::Vec3([0.0, 0.0, 0.0]));
        c.params.insert("pb".into(), Value::Vec3([0.1, 0.0, 0.0]));
    }
    proj.connect((g, "frame"), (sp, "A"));
    proj.connect((m, "frame"), (sp, "B"));
    let (res, timed_out) = run_with_timeout(&proj, 0, 15.0);
    if timed_out {
        return Err("Leapfrog oscillator timed out".into());
    }
    if let Some(e) = res.error {
        return Err(e);
    }
    let x = channel_slice(&res, "Mass", "position x")?;
    let vx = channel_slice(&res, "Mass", "velocity x")?;
    let e0 = 0.5 * 100.0 * 0.1 * 0.1;
    let max_drift = x
        .iter()
        .zip(vx.iter())
        .map(|(&xi, &vi)| ((0.5 * 1.0 * vi * vi + 0.5 * 100.0 * xi * xi) - e0).abs() / e0)
        .fold(0.0_f64, f64::max);
    if max_drift >= 1e-4 {
        return Err(format!("Leapfrog relative energy drift {max_drift:.3e} >= 1e-4"));
    }
    let crossings: Vec<f64> = res
        .time
        .iter()
        .copied()
        .zip(x.iter().copied())
        .collect::<Vec<_>>()
        .windows(2)
        .filter(|w| w[0].1 * w[1].1 < 0.0)
        .map(|w| w[0].0 + (w[1].0 - w[0].0) * (-w[0].1) / (w[1].1 - w[0].1))
        .collect();
    if crossings.len() < 4 {
        return Err(format!("too few zero crossings ({})", crossings.len()));
    }
    let measured = 2.0 * (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64;
    let reference = 2.0 * PI / 10.0;
    Ok((measured, reference))
}

/// 19. CAD & Unified Materials: B-rep box + Al 6061-T6 mass and principal inertias Ixx, Iyy, Izz.
#[cfg(feature = "cad-solidcraft")]
fn eval_cad_e9_al6061_inertia() -> Result<(f64, f64), String> {
    let mat = crate::materials::find_builtin_material("al_6061_t6").ok_or("al_6061_t6 missing")?;
    let rho = mat.resolve(&crate::materials::MaterialState::default(), &[]).rho;
    let (w, d, h) = (0.10_f64, 0.06_f64, 0.20_f64);
    let mut host = solidcraft_embed::SolidCraftHost::new("AlBlock");
    host.add_parameter("w", "100 mm", "mm", "Width")?;
    host.add_parameter("d", "60 mm", "mm", "Depth")?;
    host.add_parameter("h", "200 mm", "mm", "Height")?;
    host.execute(
        "solid.box",
        serde_json::json!({
            "length": "w",
            "width": "d",
            "height": "h",
            "center": [0.0, 0.0, 0.0],
            "operation": "new",
            "body_name": "AlBlock"
        }),
    )?;
    let bodies = host.bodies_si();
    let b = bodies.first().ok_or_else(|| "the CAD engine produced no body".to_string())?;
    let mass = b.volume_m3 * rho;
    let ref_mass = rho * w * d * h;
    let ixx = b.inertia_unit_m5[0] * rho;
    let iyy = b.inertia_unit_m5[1] * rho;
    let izz = b.inertia_unit_m5[2] * rho;
    let ref_ixx = ref_mass * (d * d + h * h) / 12.0;
    let ref_iyy = ref_mass * (w * w + h * h) / 12.0;
    let ref_izz = ref_mass * (w * w + d * d) / 12.0;
    for (label, got, exact) in [("mass", mass, ref_mass), ("Ixx", ixx, ref_ixx), ("Iyy", iyy, ref_iyy)] {
        if (got - exact).abs() / exact > 1e-6 {
            return Err(format!("Al 6061-T6 box {label} = {got:.8e} vs exact {exact:.8e}"));
        }
    }
    let off_diag = b.inertia_unit_m5[3..6].iter().map(|v| (v * rho).abs()).fold(0.0_f64, f64::max);
    if off_diag > 1e-10 * ref_izz {
        return Err(format!("axis-aligned box has non-zero product of inertia {off_diag:.3e} kg*m^2"));
    }
    Ok((izz, ref_izz))
}

#[cfg(not(feature = "cad-solidcraft"))]
fn eval_cad_e9_al6061_inertia() -> Result<(f64, f64), String> {
    Err("CAD engine feature (cad-solidcraft) is not enabled in this build".into())
}

static BENCHMARKS: &[BenchmarkSpec] = &[
    BenchmarkSpec {
        id: "fea_csg_bracket_eq",
        domain: "FEA / Solids",
        demo_id: "csg_bracket",
        case_idx: 0,
        title: "CSG bracket static equilibrium",
        description: "Checks static equilibrium resultant reaction force on the clamped bore of a 3D CSG bracket against applied load vector R = (-500, 0, +2000) N.",
        quantity: "Support1 | reaction |F|",
        unit: "N",
        tol_pct: 1e-4,
        formula: "R=(-500,0,+2000) N, |R|=2061.5528 N",
        needs_cantera: false,
        eval: eval_csg_bracket,
        standalone: None,
    },
    BenchmarkSpec {
        id: "fea_timoshenko_tip",
        domain: "FEA / Beams",
        demo_id: "beams_static",
        case_idx: 0,
        title: "Timoshenko cantilever tip deflection",
        description: "Compares static tip deflection of a cantilever beam under end load against closed-form Timoshenko bending-plus-shear theory (Cowper shear factor).",
        quantity: "-Cantilever | end B displacement z",
        unit: "m",
        tol_pct: 0.02,
        formula: "F*L^3/(3*E*I) + F*L/(kappa*G*A)",
        needs_cantera: false,
        eval: eval_beams_static,
        standalone: None,
    },
    BenchmarkSpec {
        id: "modal_cantilever_f1",
        domain: "Modal",
        demo_id: "cantilever_modal",
        case_idx: 0,
        title: "Cantilever first bending frequency",
        description: "Compares the fundamental weak-axis bending eigenfrequency of a cantilever beam against the exact Euler-Bernoulli modal formula.",
        quantity: "modes[0].freq",
        unit: "Hz",
        tol_pct: 0.02,
        formula: "1.8751^2/(2*pi*L^2)*sqrt(E*I/(rho*A))",
        needs_cantera: false,
        eval: eval_cantilever_modal,
        standalone: None,
    },
    BenchmarkSpec {
        id: "mbs_spring_mass_period",
        domain: "Mechanics",
        demo_id: "spring_mass_cases",
        case_idx: 0,
        title: "Damped spring-mass oscillation period (all 3 cases)",
        description: "Verifies the damped oscillation period across three stiffness cases against the analytic underdamped harmonic oscillator solution.",
        quantity: "Mass | position z (period, t > 0.6 s)",
        unit: "s",
        tol_pct: 0.15,
        formula: "2*pi/(omega_n*sqrt(1 - zeta^2))",
        needs_cantera: false,
        eval: eval_noop,
        standalone: Some(eval_spring_mass_period),
    },
    BenchmarkSpec {
        id: "circuit_rc_step_tau",
        domain: "Electrical",
        demo_id: "el_rc_step",
        case_idx: 0,
        title: "RC step response at t = tau",
        description: "Checks capacitor voltage at one time constant tau = RC during a DC step against the exact exponential response V*(1 - exp(-1)).",
        quantity: "C1 | voltage @ t = 1 ms",
        unit: "V",
        tol_pct: 0.01,
        formula: "V*(1 - exp(-1)) = 3.160603 V",
        needs_cantera: false,
        eval: eval_rc_step,
        standalone: None,
    },
    BenchmarkSpec {
        id: "circuit_rlc_ac_zmin",
        domain: "Electrical",
        demo_id: "el_rlc_ac",
        case_idx: 0,
        title: "Series RLC AC resonant impedance",
        description: "Verifies that the minimum AC sweep input impedance magnitude of a series RLC circuit at resonance equals the resistance R.",
        quantity: "min(Zin | |Z|)",
        unit: "Ohm",
        tol_pct: 0.01,
        formula: "|Z(f0)| = R = 10.0 Ohm",
        needs_cantera: false,
        eval: eval_rlc_ac_zmin,
        standalone: None,
    },
    BenchmarkSpec {
        id: "mag_ccore_saturation",
        domain: "Magnetics",
        demo_id: "mag_c_core_reluctance",
        case_idx: 0,
        title: "Saturable M19 C-core flux density",
        description: "Checks steady magnetic flux density in a gapped saturable M19 steel C-core against the nonlinear Ampere-law reluctance balance.",
        quantity: "Core | flux density (steady)",
        unit: "T",
        tol_pct: 0.01,
        formula: "H_M19(Bc)*lc + Bc*ks*Ac*g/(mu0*Ag) = NI",
        needs_cantera: false,
        eval: eval_mag_ccore,
        standalone: None,
    },
    BenchmarkSpec {
        id: "mag_helmholtz_3d_bz",
        domain: "Magnetics",
        demo_id: "mag_helmholtz_3d",
        case_idx: 0,
        title: "3D Helmholtz coil centerline Bz(0)",
        description: "Compares 3D Biot-Savart axial magnetic flux density at the center of a Helmholtz coil pair against the analytic centerline expression.",
        quantity: "CenterProbe | Bz",
        unit: "T",
        tol_pct: 0.05,
        formula: "(4/5)^(3/2)*mu0*N*I/R = 2.24794 mT",
        needs_cantera: false,
        eval: eval_mag_helmholtz,
        standalone: None,
    },
    BenchmarkSpec {
        id: "thermal_1d_conduction",
        domain: "Thermal",
        demo_id: "thermal",
        case_idx: 0,
        title: "1D steady heat conduction (Tetra 4_P)",
        description: "Checks mean hot-face temperature in a 3D tetrahedral slab under steady 1D heat flux against Fourier's law T0 + q*L/k.",
        quantity: "Slab | hot temperature mean",
        unit: "K",
        tol_pct: 1e-4,
        formula: "T0 + q*L/k = 400.0 K",
        needs_cantera: false,
        eval: eval_thermal_1d,
        standalone: None,
    },
    BenchmarkSpec {
        id: "gas_muffler_peak_tl",
        domain: "Gas / Acoustics",
        demo_id: "gas_muffler_tl",
        case_idx: 0,
        title: "Expansion chamber muffler peak TL (lossless)",
        description: "Verifies lossless expansion-chamber peak plane-wave transmission loss against the classic area-ratio transfer-matrix formula.",
        quantity: "max(Source | transmission loss, f <= 450 Hz)",
        unit: "dB",
        tol_pct: 0.01,
        formula: "10*log10(1 + 0.25*(m - 1/m)^2) = 13.1709 dB",
        needs_cantera: false,
        eval: eval_noop,
        standalone: Some(eval_gas_muffler_tl),
    },
    BenchmarkSpec {
        id: "wbm_pulsating_sphere",
        domain: "Acoustics (WBM)",
        demo_id: "wbm_pulsating_sphere",
        case_idx: 0,
        title: "Pulsating sphere radiated sound power",
        description: "Compares 3D wave-based acoustic radiated sound power from a pulsating sphere across a frequency sweep against the exact monopole solution.",
        quantity: "radiated power (full sweep)",
        unit: "W",
        tol_pct: 1e-4,
        formula: "0.5*rho*c*(4*pi*a^2)*v^2*(ka)^2/(1+(ka)^2)",
        needs_cantera: false,
        eval: eval_wbm_pulsating_sphere,
        standalone: None,
    },
    BenchmarkSpec {
        id: "refrig_co2_first_law",
        domain: "Refrigeration",
        demo_id: "ref_co2_heat_pump",
        case_idx: 2,
        title: "Transcritical CO2 first-law balance (90 bar)",
        description: "Verifies steady first-law energy conservation for a 90 bar transcritical CO2 heat-pump cycle: gas-cooler heat equals evaporator heat plus net shaft work.",
        quantity: "GasCooler | heat rejected",
        unit: "W",
        tol_pct: 0.01,
        formula: "Q_gc = Q_ev + (1 - f_loss)*P_shaft",
        needs_cantera: true,
        eval: eval_refrig_co2_first_law,
        standalone: None,
    },
    BenchmarkSpec {
        id: "post_asme_sec_viii",
        domain: "Structural Post",
        demo_id: "",
        case_idx: 0,
        title: "ASME Sec. VIII stress linearization (Pm, Pb, F)",
        description: "Checks through-thickness stress linearization into membrane, bending, and peak components against the analytic ASME Section VIII integral.",
        quantity: "bending.von_mises",
        unit: "Pa",
        tol_pct: 1e-6,
        formula: "6/t^2 * int(sigma(x)*x dx) = 200 MPa",
        needs_cantera: false,
        eval: eval_noop,
        standalone: Some(eval_asme_sec_viii),
    },
    BenchmarkSpec {
        id: "psycho_iso532_1_loudness",
        domain: "Psychoacoustics",
        demo_id: "",
        case_idx: 0,
        title: "ISO 532-1 & 532-2 loudness (1 kHz @ 60 dB)",
        description: "Checks free-field stationary loudness for a 1 kHz, 60 dB SPL pure tone against the ISO 532 sone-scale definition (60 phon = 4 sone).",
        quantity: "loudness_sone (Free field)",
        unit: "sone",
        tol_pct: 2.5,
        formula: "sone scale: 1 kHz at 60 dB SPL = 60 phon = 2^((60-40)/10) = 4 sone",
        needs_cantera: false,
        eval: eval_noop,
        standalone: Some(eval_iso532_1_loudness),
    },
    BenchmarkSpec {
        id: "chem_cantera_g6_kinetics",
        domain: "Chemistry",
        demo_id: "",
        case_idx: 0,
        title: "Cantera ROP, sensitivity & CH4 PSR",
        description: "Checks stoichiometric CH4/air perfectly stirred reactor outlet temperature via Cantera NASA-7 enthalpy balance and chemical kinetics.",
        quantity: "T_psr (stoich CH4/air, tau=50 ms)",
        unit: "K",
        tol_pct: 0.01,
        formula: "h_NASA7(T, Y_out) = h_NASA7(300 K, Y_in); T_eq vs Turns/CEA 2226 K",
        needs_cantera: true,
        eval: eval_noop,
        standalone: Some(eval_cantera_g6_kinetics),
    },
    BenchmarkSpec {
        id: "thermal_jedec_2r_delphi",
        domain: "Electronics",
        demo_id: "",
        case_idx: 0,
        title: "JEDEC JESD51-14 2-Resistor (th_delphi)",
        description: "Verifies steady junction temperature of a two-resistor compact thermal package model (Rjc, Rjb) against the exact resistor-divider formula.",
        quantity: "Pkg | temperature (steady T_J)",
        unit: "K",
        tol_pct: 0.01,
        formula: "(P + Tc/Rjc + Tb/Rjb)/(1/Rjc + 1/Rjb)",
        needs_cantera: false,
        eval: eval_noop,
        standalone: Some(eval_jedec_2r_delphi),
    },
    BenchmarkSpec {
        id: "comp_nafems_r0031_clt",
        domain: "Composites",
        demo_id: "",
        case_idx: 0,
        title: "NAFEMS R0031 [0/90/0] CLT bending D11/D22/D66",
        description: "Compares Classical Laminate Theory bending stiffness D11 of a symmetric [0/90/0] laminate against the NAFEMS R0031 analytic integral.",
        quantity: "ABD.D[0][0]",
        unit: "N*m",
        tol_pct: 1e-6,
        formula: "sum Q_bar_11 * (z_k^3 - z_{k-1}^3)/3",
        needs_cantera: false,
        eval: eval_noop,
        standalone: Some(eval_nafems_r0031_clt),
    },
    BenchmarkSpec {
        id: "mbs_leapfrog_explicit",
        domain: "Explicit",
        demo_id: "",
        case_idx: 0,
        title: "Chrono Leapfrog explicit oscillator period",
        description: "Verifies undamped harmonic oscillator period integrated with Chrono's explicit symplectic Leapfrog stepper against 2*pi*sqrt(m/k).",
        quantity: "Mass | position x period",
        unit: "s",
        tol_pct: 0.01,
        formula: "2*pi*sqrt(m/k) = 0.628319 s",
        needs_cantera: false,
        eval: eval_noop,
        standalone: Some(eval_leapfrog_explicit),
    },
    BenchmarkSpec {
        id: "cad_e9_al6061_inertia",
        domain: "CAD + Materials",
        demo_id: "",
        case_idx: 0,
        title: "Embedded B-rep CAD + Al 6061-T6 inertia",
        description: "Checks mass and principal moments of inertia of an embedded B-rep aluminum box against exact analytic rectangular-prism formulas.",
        quantity: "BodyTessSi.inertia_unit_m5[2] * rho",
        unit: "kg*m^2",
        tol_pct: 1e-4,
        formula: "m * (w^2 + d^2) / 12",
        needs_cantera: false,
        eval: eval_noop,
        standalone: Some(eval_cad_e9_al6061_inertia),
    },
];

/// Returns all 19 built-in V&V benchmark specifications.
pub fn benchmarks() -> &'static [BenchmarkSpec] {
    BENCHMARKS
}

/// Filters [`benchmarks`] by case-insensitive substring match on `domain`, `id`, or `demo_id`.
/// An empty filter list returns all benchmarks.
pub fn select_benchmarks(domains: &[String]) -> Vec<&'static BenchmarkSpec> {
    if domains.is_empty() {
        return BENCHMARKS.iter().collect();
    }
    let needles: Vec<String> = domains.iter().map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).collect();
    if needles.is_empty() {
        return BENCHMARKS.iter().collect();
    }
    BENCHMARKS
        .iter()
        .filter(|b| {
            let d = b.domain.to_lowercase();
            let id = b.id.to_lowercase();
            let demo = b.demo_id.to_lowercase();
            needles.iter().any(|n| d.contains(n) || id.contains(n) || demo.contains(n))
        })
        .collect()
}

/// Runs one case in `EvalMode::KpiOnly` with a bounded wall-time cancellation watchdog.
fn run_with_timeout(project: &Project, case: usize, timeout_s: f64) -> (CaseResult, bool) {
    let cancel = Arc::new(AtomicBool::new(false));
    let timed_out = Arc::new(AtomicBool::new(false));
    let state = Arc::new((Mutex::new(false), Condvar::new()));

    let cancel_w = Arc::clone(&cancel);
    let timed_out_w = Arc::clone(&timed_out);
    let state_w = Arc::clone(&state);
    let dur = Duration::from_secs_f64(timeout_s.max(0.1));

    let watchdog = std::thread::spawn(move || {
        let (mu, cv) = &*state_w;
        let guard = mu.lock().unwrap_or_else(|e| e.into_inner());
        let (done, _) = cv.wait_timeout_while(guard, dur, |finished| !*finished).unwrap_or_else(|e| e.into_inner());
        if !*done {
            timed_out_w.store(true, Ordering::Relaxed);
            cancel_w.store(true, Ordering::Relaxed);
        }
    });

    let res = crate::run::run_case_with_mode(project, case, EvalMode::KpiOnly, &cancel, &mut |_| {}, &mut |_| {}, None);

    {
        let (mu, cv) = &*state;
        if let Ok(mut done) = mu.lock() {
            *done = true;
        }
        cv.notify_all();
    }
    let _ = watchdog.join();
    (res, timed_out.load(Ordering::Relaxed))
}

fn run_one(spec: &BenchmarkSpec, timeout_s: f64, cantera_ok: bool) -> BenchmarkOutcome {
    let base = |status: BenchStatus,
                measured: Option<f64>,
                reference: Option<f64>,
                rel_error_pct: Option<f64>,
                wall_time_s: f64,
                detail: Option<String>| BenchmarkOutcome {
        id: spec.id.into(),
        domain: spec.domain.into(),
        demo_id: spec.demo_id.into(),
        case_idx: spec.case_idx,
        title: spec.title.into(),
        description: spec.description.into(),
        quantity: spec.quantity.into(),
        unit: spec.unit.into(),
        formula: spec.formula.into(),
        measured,
        reference,
        rel_error_pct,
        tol_pct: spec.tol_pct,
        status,
        wall_time_s,
        detail,
    };

    if spec.needs_cantera && !cantera_ok {
        return base(
            BenchStatus::Skipped,
            None,
            None,
            None,
            0.0,
            Some("Cantera library not available in this build".into()),
        );
    }

    let t0 = Instant::now();
    let eval_res = if let Some(sf) = spec.standalone {
        sf()
    } else {
        let p = match crate::demo_registry::build_demo(spec.demo_id) {
            Ok(p) => p,
            Err(err) => {
                return base(BenchStatus::Error, None, None, None, 0.0, Some(err));
            }
        };
        let (res, timed_out) = run_with_timeout(&p, spec.case_idx, timeout_s);
        let wall = t0.elapsed().as_secs_f64();
        if timed_out {
            return base(
                BenchStatus::Timeout,
                None,
                None,
                None,
                wall,
                Some(format!("exceeded per-benchmark timeout of {timeout_s:.1} s")),
            );
        }
        if let Some(err) = res.error {
            return base(BenchStatus::Error, None, None, None, wall, Some(err));
        }
        (spec.eval)(&p, &res)
    };
    let wall = t0.elapsed().as_secs_f64();

    match eval_res {
        Ok((measured, reference)) => {
            if !measured.is_finite() || !reference.is_finite() || reference.abs() < 1e-30 {
                return base(
                    BenchStatus::Error,
                    Some(measured),
                    Some(reference),
                    None,
                    wall,
                    Some("non-finite or zero reference value".into()),
                );
            }
            let rel_err_pct = (measured - reference).abs() / reference.abs() * 100.0;
            let status = if rel_err_pct <= spec.tol_pct { BenchStatus::Pass } else { BenchStatus::Fail };
            base(status, Some(measured), Some(reference), Some(rel_err_pct), wall, None)
        }
        Err(msg) => base(BenchStatus::Error, None, None, None, wall, Some(msg)),
    }
}

/// Runs the selected V&V benchmarks sequentially (each bounded by `opts.timeout_s`), invoking
/// `on_done` after each benchmark completes.
pub fn run_scorecard(opts: &ScorecardOptions, mut on_done: impl FnMut(&BenchmarkOutcome)) -> ScorecardReport {
    let cantera_ok = crate::gas::cantera::available();
    let selected = select_benchmarks(&opts.domains);
    let t_total = Instant::now();
    let mut outcomes = Vec::with_capacity(selected.len());

    for spec in selected {
        let outcome = run_one(spec, opts.timeout_s, cantera_ok);
        on_done(&outcome);
        outcomes.push(outcome);
    }

    let passed = outcomes.iter().filter(|o| o.status == BenchStatus::Pass).count();
    let skipped = outcomes.iter().filter(|o| o.status == BenchStatus::Skipped).count();
    let failed = outcomes
        .iter()
        .filter(|o| matches!(o.status, BenchStatus::Fail | BenchStatus::Error | BenchStatus::Timeout))
        .count();

    ScorecardReport {
        omp_version: crate::VERSION.to_string(),
        chrono_version: crate::chrono::chrono_version(),
        cantera_available: cantera_ok,
        total: outcomes.len(),
        passed,
        failed,
        skipped,
        total_wall_time_s: t_total.elapsed().as_secs_f64(),
        outcomes,
        disclaimer: crate::attest::DISCLAIMER.to_string(),
    }
}

// -------------------------------------------------------------------------------------------------
// Renderers: list & scorecard reports (Text & Markdown)
// -------------------------------------------------------------------------------------------------

fn md_escape(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

fn fmt_tol_pct(tol_pct: f64) -> String {
    if tol_pct < 0.01 { format!("{tol_pct:.1e}%") } else { format!("{tol_pct:.2}%") }
}

/// Renders the list of benchmark specifications as a terminal table.
pub fn format_list_text(specs: &[&BenchmarkSpec]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "OpenMultiPhysics V&V Scorecard Benchmarks ({} total):\n", specs.len());
    let _ = writeln!(out, "{:<24} {:<16} {:<22} {:>8}  {}", "ID", "Domain", "Demo", "Tol%", "Analytic / Reference");
    let _ = writeln!(out, "{}", "-".repeat(106));
    for s in specs {
        let ct = if s.needs_cantera { " [Cantera]" } else { "" };
        let _ = writeln!(
            out,
            "{:<24} {:<16} {:<22} {:>8}  {}{ct}",
            s.id,
            s.domain,
            s.demo_id,
            fmt_tol_pct(s.tol_pct),
            s.formula
        );
    }
    out
}

/// Renders the list of benchmark specifications as a Markdown table.
pub fn format_list_markdown(specs: &[&BenchmarkSpec]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "## OpenMultiPhysics V&V Scorecard Benchmarks ({})\n", specs.len());
    let _ = writeln!(out, "| ID | Domain | Demo | Quantity | Tol [%] | Analytic / Reference |");
    let _ = writeln!(out, "|---|---|---|---|---:|---|");
    for s in specs {
        let _ = writeln!(
            out,
            "| `{}` | {} | `{}` | {} | {} | {} |",
            md_escape(s.id),
            md_escape(s.domain),
            md_escape(s.demo_id),
            md_escape(s.quantity),
            fmt_tol_pct(s.tol_pct),
            md_escape(s.formula)
        );
    }
    out
}

/// Renders a clean terminal summary of a [`ScorecardReport`].
pub fn format_text(report: &ScorecardReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "=== OpenMultiPhysics V&V Accuracy Scorecard ===");
    let _ = writeln!(
        out,
        "  OMP {} | Chrono {} | Cantera: {}",
        report.omp_version,
        report.chrono_version,
        if report.cantera_available { "yes" } else { "no" }
    );
    let _ = writeln!(
        out,
        "  Result: {}/{} meets criterion, {} outside, {} skipped ({:.2} s total)\n",
        report.passed, report.total, report.failed, report.skipped, report.total_wall_time_s
    );
    let _ = writeln!(
        out,
        "{:<7} {:<16} {:<22} {:>12} {:>12} {:<5} {:>8} {:>8} {:>6}",
        "Status", "Domain", "Demo", "Measured", "Reference", "Unit", "Err%", "Tol%", "Wall"
    );
    let _ = writeln!(out, "{}", "-".repeat(106));
    for o in &report.outcomes {
        let m = o.measured.map(fmt_num).unwrap_or_else(|| "-".into());
        let r = o.reference.map(fmt_num).unwrap_or_else(|| "-".into());
        let e = o.rel_error_pct.map(|x| format!("{x:.4}%")).unwrap_or_else(|| "-".into());
        let _ = writeln!(
            out,
            "{:<7} {:<16} {:<22} {:>12} {:>12} {:<5} {:>8} {:>8} {:>5.2}s",
            o.status.label(),
            o.domain,
            o.demo_id,
            m,
            r,
            o.unit,
            e,
            fmt_tol_pct(o.tol_pct),
            o.wall_time_s
        );
        if let Some(d) = &o.detail {
            let _ = writeln!(out, "        note: {d}");
        }
    }
    let _ = writeln!(out, "\n{}", crate::attest::DISCLAIMER);
    out
}

/// Renders a GitHub-flavored Markdown scorecard table suitable for release notes and READMEs.
pub fn format_markdown(report: &ScorecardReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "## OpenMultiPhysics Open V&V Accuracy Scorecard\n");
    let _ = writeln!(
        out,
        "- **Version:** OpenMultiPhysics `{}` (Chrono `{}` | Cantera: `{}`)",
        report.omp_version,
        report.chrono_version,
        if report.cantera_available { "available" } else { "unavailable" }
    );
    let _ = writeln!(
        out,
        "- **Summary:** **{}/{} meets criterion**, {} outside, {} skipped in **{:.2} s**\n",
        report.passed, report.total, report.failed, report.skipped, report.total_wall_time_s
    );
    let _ = writeln!(
        out,
        "| Status | Domain | Benchmark (`demo`) | Measured | Reference | Unit | Rel. Err [%] | Tol [%] | Wall [s] |"
    );
    let _ = writeln!(out, "|---|---|---|---:|---:|---|---:|---:|---:|");
    for o in &report.outcomes {
        let m = o.measured.map(fmt_num).unwrap_or_else(|| "-".into());
        let r = o.reference.map(fmt_num).unwrap_or_else(|| "-".into());
        let e = o.rel_error_pct.map(|x| format!("{x:.4}%")).unwrap_or_else(|| "-".into());
        let _ = writeln!(
            out,
            "| **{}** | {} | {} (`{}`) | {} | {} | {} | {} | {} | {:.2} |",
            o.status.label(),
            md_escape(&o.domain),
            md_escape(&o.title),
            md_escape(&o.demo_id),
            m,
            r,
            md_escape(&o.unit),
            e,
            fmt_tol_pct(o.tol_pct),
            o.wall_time_s
        );
    }
    let notes: Vec<&BenchmarkOutcome> = report.outcomes.iter().filter(|o| o.detail.is_some()).collect();
    if !notes.is_empty() {
        let _ = writeln!(out, "\n### Notes\n");
        for o in notes {
            if let Some(d) = &o.detail {
                let _ = writeln!(out, "- `{}` ({}): {}", o.id, o.status.label(), d);
            }
        }
    }
    let _ = writeln!(out, "\n> {}", crate::attest::DISCLAIMER);
    out
}

/// Converts a [`ScorecardReport`] into the `omp-website-telemetry-v1` schema.
pub fn scorecard_to_telemetry(report: &ScorecardReport) -> crate::telemetry::TelemetryReport {
    use crate::telemetry::{
        CATEGORY_VALIDATION, ComparisonRecord, EnvironmentInfo, ProblemSize, ProvenanceInfo, ResourceMetrics,
        SCHEMA_VERSION, TelemetryReport, TestTelemetryRecord, TimingMetrics, ToleranceSpec, VERDICT_ERROR,
        VERDICT_MEETS, VERDICT_OUTSIDE, VERDICT_SKIPPED, current_environment, now_epoch_s, summarize,
    };
    let records: Vec<TestTelemetryRecord> = report
        .outcomes
        .iter()
        .map(|o| {
            let verdict = match o.status {
                BenchStatus::Pass => VERDICT_MEETS,
                BenchStatus::Fail => VERDICT_OUTSIDE,
                BenchStatus::Skipped => VERDICT_SKIPPED,
                BenchStatus::Error | BenchStatus::Timeout => VERDICT_ERROR,
            };
            let abs_error = match (o.measured, o.reference) {
                (Some(m), Some(r)) if m.is_finite() && r.is_finite() => Some((m - r).abs()),
                _ => None,
            };
                let rel_error = o.rel_error_pct.filter(|p| p.is_finite()).map(|p| p / 100.0);
            let measured = o.measured.filter(|v| v.is_finite());
            let reference = o.reference.filter(|v| v.is_finite());
            let tol_val = if o.tol_pct.is_finite() { o.tol_pct } else { 0.0 };
            let comparisons = if measured.is_some() || reference.is_some() {
                vec![ComparisonRecord {
                    label: o.quantity.clone(),
                    measured,
                    reference,
                    unit: o.unit.clone(),
                    abs_error,
                    rel_error,
                    tolerance: ToleranceSpec { kind: "pct".into(), value: tol_val, unit: "%".into() },
                    verdict: verdict.into(),
                }]
            } else {
                Vec::new()
            };
            TestTelemetryRecord {
                id: o.id.clone(),
                domain: o.domain.clone(),
                category: CATEGORY_VALIDATION.into(),
                title: o.title.clone(),
                description: o.description.clone(),
                verdict: verdict.into(),
                problem_size: ProblemSize::default(),
                timing: TimingMetrics {
                    wall_time_s: if o.wall_time_s.is_finite() { o.wall_time_s } else { 0.0 },
                    solver_wall_time_s: o.wall_time_s.is_finite().then_some(o.wall_time_s),
                    simulated_time_s: None,
                    cpu_user_s: None,
                    cpu_system_s: None,
                },
                resources: ResourceMetrics {
                    peak_rss_bytes: None,
                    rss_delta_bytes: None,
                    threads: crate::exec::thread_budget(),
                },
                gpu: None,
                comparisons,
                detail: o.detail.clone(),
            }
        })
        .collect();
    let summary = summarize(&records);
    let env: EnvironmentInfo = current_environment();
    TelemetryReport {
        schema: SCHEMA_VERSION.into(),
        disclaimer: crate::attest::DISCLAIMER.into(),
        provenance: ProvenanceInfo {
            omp_version: report.omp_version.clone(),
            chrono_version: report.chrono_version.clone(),
            git_commit: option_env!("OMP_GIT_COMMIT").map(str::to_string),
            source: "scorecard".into(),
            timestamp_utc_epoch_s: now_epoch_s(),
        },
        environment: env,
        summary,
        records,
    }
}

/// Converts `report` to `omp-website-telemetry-v1` and writes it as pretty JSON to `path`.
pub fn write_telemetry_json(path: &std::path::Path, report: &ScorecardReport) -> Result<(), String> {
    let tel = scorecard_to_telemetry(report);
    crate::telemetry::write_report_json(path, &tel)
}

// -------------------------------------------------------------------------------------------------
// Unit tests
// -------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scorecard_has_all_valid_builtin_demos() {
        let specs = benchmarks();
        assert_eq!(specs.len(), 19);
        if crate::demo_registry::example_meta("0").is_none() {
            // Standalone `omp-core` unit test runs without `omp_demos::register()`.
            return;
        }
        for s in specs {
            if s.demo_id.is_empty() {
                continue;
            }
            let p = crate::demo_registry::build_demo(s.demo_id)
                .unwrap_or_else(|e| panic!("benchmark '{}' references unknown demo '{}': {e}", s.id, s.demo_id));
            assert!(
                s.case_idx < p.cases.cases.len(),
                "benchmark '{}' case_idx {} out of range ({} cases)",
                s.id,
                s.case_idx,
                p.cases.cases.len()
            );
        }
    }

    #[test]
    fn domain_filtering_matches_case_insensitively() {
        let all = select_benchmarks(&[]);
        assert_eq!(all.len(), 19);
        let mag = select_benchmarks(&["magnetics".into()]);
        assert_eq!(mag.len(), 2);
        let elec = select_benchmarks(&["ELECTRICAL".into()]);
        assert_eq!(elec.len(), 2);
        let by_demo = select_benchmarks(&["csg_bracket".into()]);
        assert_eq!(by_demo.len(), 1);
        assert_eq!(by_demo[0].id, "fea_csg_bracket_eq");
    }

    #[test]
    fn list_and_report_renderers_produce_expected_tables() {
        let specs = select_benchmarks(&[]);
        let list_txt = format_list_text(&specs);
        assert!(list_txt.contains("fea_csg_bracket_eq"));
        assert!(list_txt.contains("refrig_co2_first_law"));
        let list_md = format_list_markdown(&specs);
        assert!(list_md.contains("| `wbm_pulsating_sphere` |"));

        let rep = ScorecardReport {
            omp_version: "0.5.0".into(),
            chrono_version: "9.0".into(),
            cantera_available: true,
            total: 1,
            passed: 1,
            failed: 0,
            skipped: 0,
            total_wall_time_s: 0.42,
            disclaimer: crate::attest::DISCLAIMER.to_string(),
            outcomes: vec![BenchmarkOutcome {
                id: "circuit_rc_step_tau".into(),
                domain: "Electrical".into(),
                demo_id: "el_rc_step".into(),
                case_idx: 0,
                title: "RC step response at t = tau".into(),
                description: "Checks RC step response voltage at one time constant.".into(),
                quantity: "C1 | voltage @ t = 1 ms".into(),
                unit: "V".into(),
                formula: "V*(1 - exp(-1))".into(),
                measured: Some(3.1605),
                reference: Some(3.160603),
                rel_error_pct: Some(0.0033),
                tol_pct: 0.5,
                status: BenchStatus::Pass,
                wall_time_s: 0.42,
                detail: None,
            }],
        };
        assert!(rep.all_passed());
        assert!(format_text(&rep).contains("MEETS"));
        assert!(format_markdown(&rep).contains("| **MEETS** |"));
        assert!(format_markdown(&rep).contains("not a regulatory certification"));
        assert!(format_text(&rep).contains("Professional Engineer (PE) sign-off"));
        let j = serde_json::to_string_pretty(&rep).expect("json");
        assert!(j.contains("\"status\": \"PASS\""));
    }
}
