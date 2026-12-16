//! Efficiency maps of permanent-magnet synchronous machines (`el_pmsm`): MTPA, field weakening (FW) and
//! maximum-torque-per-voltage (MTPV) operation from the motor parameters, or from a Tier-1 FEA [`MachineLut`].
//!
//! # Machine model (amplitude-invariant dq, steady state)
//!
//! ```text
//! ψ_d = ψ_f + L_d·i_d ,  ψ_q = L_q·i_q                       (constant-parameter machine)
//! T_e = 3/2 · p · (ψ_d·i_q − ψ_q·i_d) = 3/2 · p · (ψ_f·i_q + (L_d − L_q)·i_d·i_q)
//! v_d = R_s·i_d − ω_e·ψ_q ,  v_q = R_s·i_q + ω_e·ψ_d ,  ω_e = p·ω_m
//! P_cu = 3/2 · R_s·(i_d² + i_q²) ,  P_fe = (k_h·f_e + k_e·f_e²)·|ψ|² ,  f_e = ω_e / 2π
//! ```
//!
//! Limits: `|i| ≤ I_max` and `|v| ≤ V_max = k_u·V_dc/√3` (SVPWM; `/2` for sinusoidal PWM). A mapped machine (the
//! `machine_lut` / `lut_file` attribute of `el_pmsm`) uses the rotor-angle averages of `ψ_d(i_d,i_q)`, `ψ_q` and
//! `T_e` (bilinear on the current grid, clamped outside) and the interpolated component losses of the table.
//!
//! # Operation regimes
//!
//! * **MTPA** (below base speed): minimum current for the torque. With `ΔL = L_q − L_d` and the current angle `γ`
//!   measured from the q axis towards `−d` (`i_d = −I sin γ`, `i_q = I cos γ`):
//!   `sin γ = (−ψ_f + sqrt(ψ_f² + 8·ΔL²·I²)) / (4·ΔL·I)` ([`mtpa_current_angle`]).
//! * **Base speed** (voltage limit reached at `I_max` on the MTPA curve): with `|ψ|` of that point,
//!   `A·ω_e² + B·ω_e + C = 0`, `A = |ψ|²`, `B = 2·R_s·T_e/(3/2·p)`, `C = R_s²·I² − V_max²` ([`base_speed_mtpa`]).
//! * **Field weakening**: above base speed `i_d` is lowered along the constant-torque curve until `|v| = V_max`.
//! * **MTPV**: when `ψ_f/L_d < I_max` is not reachable the current is reduced along the voltage ellipse.
//!   (`|ψ| = V_max/ω_e` on the maximum-torque-per-voltage curve; flagged in [`EffMap::regime`].)
//!
//! The solver scans `i_d`, solves the torque equation for `i_q`, and picks the feasible point with the least loss
//! `P_cu + P_fe`, so MTPA, FW and MTPV follow from the constraints (with `P_fe = 0` the minimum-loss point on the
//! MTPA branch is exactly MTPA).
//!
//! # Efficiency and losses
//!
//! The grid axis is the **shaft** torque `T_sh = T_e − T_loss(ω)` with `T_loss = T_coulomb·sign(ω) + b·ω`. The
//! input power is `P_in = 3/2·(v_d·i_d + v_q·i_q) + P_fe = P_cu + T_e·ω + P_fe` and the loss
//! `P_loss = P_in − T_sh·ω = P_cu + P_fe + T_loss·ω`; `η = T_sh·ω / P_in` (motoring), `η = P_in / (T_sh·ω)`
//! (generating, `T_sh·ω < 0`).

use crate::mag::link::MachineLut;
use crate::materials::{TableAsset, TableAxis, TableExtrap, TableInterp};
use crate::model::{Component, Project, Value};
use rayon::prelude::*;
use std::sync::Arc;

const SQ3: f64 = 1.732_050_807_568_877_2;
const RPM: f64 = std::f64::consts::TAU / 60.0;

// ------------------------------------------------------------------------------------- closed forms

/// Electromagnetic torque of the constant-parameter machine [N·m].
pub fn torque_dq(pole_pairs: f64, psif: f64, ld: f64, lq: f64, id: f64, iq: f64) -> f64 {
    1.5 * pole_pairs * (psif * iq + (ld - lq) * id * iq)
}

/// Characteristic current `ψ_f / L_d` [A]: the d-current that cancels the magnet flux.
pub fn characteristic_current(psif: f64, ld: f64) -> f64 {
    psif / ld
}

/// MTPA current angle `γ` [rad] from the q axis towards `−d` at the current amplitude `i_amp` (closed form).
pub fn mtpa_current_angle(psif: f64, ld: f64, lq: f64, i_amp: f64) -> f64 {
    let dl = lq - ld;
    if dl.abs() < 1e-15 || i_amp <= 0.0 {
        return 0.0;
    }
    let s = (-psif + (psif * psif + 8.0 * dl * dl * i_amp * i_amp).sqrt()) / (4.0 * dl * i_amp);
    s.clamp(-1.0, 1.0).asin()
}

/// `(i_d, i_q)` on the MTPA curve at the current amplitude `i_amp`.
pub fn mtpa_dq(psif: f64, ld: f64, lq: f64, i_amp: f64) -> (f64, f64) {
    let g = mtpa_current_angle(psif, ld, lq, i_amp);
    (-i_amp * g.sin(), i_amp * g.cos())
}

/// `(i_d, i_q)` on the MTPA curve for `torque` (negative torque mirrors `i_q`); `None` above the torque of `i_limit`.
pub fn mtpa_for_torque(pole_pairs: f64, psif: f64, ld: f64, lq: f64, torque: f64, i_limit: f64) -> Option<(f64, f64)> {
    let t_abs = torque.abs();
    let t_at = |i: f64| {
        let (id, iq) = mtpa_dq(psif, ld, lq, i);
        torque_dq(pole_pairs, psif, ld, lq, id, iq)
    };
    if t_abs > t_at(i_limit) * (1.0 + 1e-12) {
        return None;
    }
    let (mut lo, mut hi) = (0.0, i_limit);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if t_at(mid) < t_abs {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (id, iq) = mtpa_dq(psif, ld, lq, 0.5 * (lo + hi));
    Some((id, if torque < 0.0 { -iq } else { iq }))
}

/// Base speed [rad/s mechanical] at the current amplitude `i_amp` on the MTPA curve (`|v| = v_max`, stator
/// resistance included).
pub fn base_speed_mtpa(pole_pairs: f64, rs: f64, psif: f64, ld: f64, lq: f64, i_amp: f64, v_max: f64) -> f64 {
    let (id, iq) = mtpa_dq(psif, ld, lq, i_amp);
    let (psid, psiq) = (psif + ld * id, lq * iq);
    let a = psid * psid + psiq * psiq;
    let te = torque_dq(pole_pairs, psif, ld, lq, id, iq);
    let b = 2.0 * rs * te / (1.5 * pole_pairs);
    let c = rs * rs * i_amp * i_amp - v_max * v_max;
    let disc = (b * b - 4.0 * a * c).max(0.0);
    let we = (-b + disc.sqrt()) / (2.0 * a);
    we / pole_pairs
}

// ------------------------------------------------------------------------------------- machine data

/// Rotor-angle averaged flux and torque tables of a mapped machine.
#[derive(Clone, Debug)]
pub struct MappedMachine {
    pub id_grid: Vec<f64>,
    pub iq_grid: Vec<f64>,
    psi_d: Vec<f64>,
    psi_q: Vec<f64>,
    torque: Vec<f64>,
    pub lut: Arc<MachineLut>,
}

fn grid_pos(xs: &[f64], x: f64) -> (usize, f64) {
    let n = xs.len();
    if n < 2 || x <= xs[0] {
        return (0, 0.0);
    }
    if x >= xs[n - 1] {
        return (n - 2, 1.0);
    }
    let k = xs.partition_point(|&v| v <= x).saturating_sub(1).min(n - 2);
    (k, (x - xs[k]) / (xs[k + 1] - xs[k]))
}

impl MappedMachine {
    pub fn from_lut(lut: MachineLut) -> Result<MappedMachine, String> {
        lut.validate()?;
        let (nd, nq) = (lut.id_grid.len(), lut.iq_grid.len());
        let mut psi_d = vec![0.0; nd * nq];
        let mut psi_q = vec![0.0; nd * nq];
        let mut torque = vec![0.0; nd * nq];
        for i in 0..nd {
            for j in 0..nq {
                let avg = |a: &Vec<Vec<Vec<f64>>>| -> f64 {
                    let v = &a[i][j];
                    if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
                };
                psi_d[i * nq + j] = avg(&lut.psi_d);
                psi_q[i * nq + j] = avg(&lut.psi_q);
                torque[i * nq + j] = avg(&lut.torque);
            }
        }
        Ok(MappedMachine {
            id_grid: lut.id_grid.clone(),
            iq_grid: lut.iq_grid.clone(),
            psi_d,
            psi_q,
            torque,
            lut: Arc::new(lut),
        })
    }

    fn bilinear(&self, v: &[f64], id: f64, iq: f64) -> f64 {
        let nq = self.iq_grid.len();
        let (i, fi) = grid_pos(&self.id_grid, id);
        let (j, fj) = grid_pos(&self.iq_grid, iq);
        let at = |a: usize, b: usize| v[a * nq + b];
        let (i1, j1) = ((i + 1).min(self.id_grid.len() - 1), (j + 1).min(nq - 1));
        (1.0 - fi) * ((1.0 - fj) * at(i, j) + fj * at(i, j1)) + fi * ((1.0 - fj) * at(i1, j) + fj * at(i1, j1))
    }
}

/// Flux / torque model of the machine.
#[derive(Clone, Debug)]
pub enum MachineKind {
    /// constant `L_d`, `L_q`, `ψ_f`
    Linear { ld: f64, lq: f64, psif: f64 },
    /// averaged FEA map
    Mapped(MappedMachine),
}

/// Machine data of an efficiency-map study.
#[derive(Clone, Debug)]
pub struct PmsmSpec {
    pub pole_pairs: f64,
    /// stator resistance (phase) at the operating temperature [Ω]
    pub rs: f64,
    pub machine: MachineKind,
    /// hysteresis loss coefficient [W/(Hz·Wb²)] (`P = k_h·f_e·|ψ|²`)
    pub k_hyst: f64,
    /// eddy-current loss coefficient [W/(Hz²·Wb²)] (`P = k_e·f_e²·|ψ|²`)
    pub k_eddy: f64,
    /// Coulomb friction torque [N·m]
    pub t_coulomb: f64,
    /// viscous friction [N·m·s/rad]
    pub b_visc: f64,
}

/// Generic 2.2 kW / 400 V interior-magnet preset of `el_pmsm`, and the 0.75 kW / 48 V surface-magnet preset.
fn pmsm_preset(name: &str) -> Option<(f64, f64, f64, f64, f64)> {
    Some(match name {
        "2.2 kW / 400 V interior-magnet (generic)" => (3.0, 3.6, 0.036, 0.051, 0.545),
        "0.75 kW / 48 V surface-magnet (generic)" => (4.0, 0.08, 3e-4, 3e-4, 0.02),
        _ => return None,
    })
}

impl PmsmSpec {
    pub fn linear(pole_pairs: f64, rs: f64, ld: f64, lq: f64, psif: f64) -> PmsmSpec {
        PmsmSpec {
            pole_pairs,
            rs,
            machine: MachineKind::Linear { ld, lq, psif },
            k_hyst: 0.0,
            k_eddy: 0.0,
            t_coulomb: 0.0,
            b_visc: 0.0,
        }
    }

    /// Reads the machine data of an `el_pmsm` component (preset, `pp`, `rs`, `ld`, `lq`, `psif`, `machine_lut` /
    /// `lut_file`, friction `b`); case parameters are resolved from `project`.
    pub fn from_component(project: &Project, c: &Component) -> Result<PmsmSpec, String> {
        if c.kind != "el_pmsm" {
            return Err(format!("'{}' is a {}, not an el_pmsm", c.name, c.kind));
        }
        let choice = match attr(project, c, "preset") {
            Some(Value::Choice(s)) => s,
            _ => "Custom".to_string(),
        };
        let (pp, rs, ld, lq, psif) = match pmsm_preset(&choice) {
            Some(v) => v,
            None => {
                let g = |k: &str| {
                    attr_num(project, c, k).ok_or_else(|| format!("'{}': attribute '{k}' is missing", c.name))
                };
                (g("pp")?, g("rs")?, g("ld")?, g("lq")?, g("psif")?)
            }
        };
        let inline = match attr(project, c, "machine_lut") {
            Some(Value::Text(s)) => s,
            _ => String::new(),
        };
        let file = match attr(project, c, "lut_file") {
            Some(Value::Text(s)) => s,
            _ => String::new(),
        };
        let mut spec = PmsmSpec::linear(pp, rs, ld, lq, psif);
        if !inline.trim().is_empty() || !file.trim().is_empty() {
            let lut = MachineLut::load_spec(&inline, &file).map_err(|e| format!("{}: {e}", c.name))?;
            spec.pole_pairs = lut.pole_pairs.max(1) as f64;
            spec.machine = MachineKind::Mapped(MappedMachine::from_lut(lut)?);
        }
        spec.b_visc = attr_num(project, c, "b").unwrap_or(0.0).max(0.0);
        Ok(spec)
    }
}

fn attr(project: &Project, c: &Component, key: &str) -> Option<Value> {
    let v = c
        .params
        .get(key)
        .cloned()
        .or_else(|| crate::library::def(&c.kind).and_then(|d| d.param(key)).map(|d| d.default.clone()))?;
    if let Value::Param(name) = &v {
        let p = project.cases.params.iter().find(|p| &p.name == name)?;
        return p.values.first().map(|x| Value::Num(*x));
    }
    Some(v)
}

fn attr_num(project: &Project, c: &Component, key: &str) -> Option<f64> {
    match attr(project, c, key)? {
        Value::Num(x) => Some(x),
        Value::Int(i) => Some(i as f64),
        _ => None,
    }
}

/// Inverter / controller limits.
#[derive(Clone, Debug)]
pub struct DriveLimits {
    pub vdc: f64,
    /// share of the linear modulation range that may be used (`k_u`)
    pub k_u: f64,
    /// space-vector PWM (`V_dc/√3`) instead of sinusoidal PWM (`V_dc/2`)
    pub svpwm: bool,
    /// current amplitude limit [A]
    pub i_max: f64,
}

impl DriveLimits {
    /// Phase voltage amplitude limit [V].
    pub fn v_max(&self) -> f64 {
        self.k_u * self.vdc * if self.svpwm { 1.0 / SQ3 } else { 0.5 }
    }
}

/// Reads machine data and limits of the first `el_pmsm` of `project` (limits from an `el_foc` `i_max` / `k_u` and an
/// `el_inverter3` `vdc_nom`; defaults 540 V, 0.95, 1.5 × rated current of nothing → 12 A when missing).
pub fn drive_from_project(project: &Project) -> Result<(String, PmsmSpec, DriveLimits), String> {
    let m = project
        .components
        .iter()
        .find(|c| c.kind == "el_pmsm")
        .ok_or_else(|| "the model has no el_pmsm".to_string())?;
    let spec = PmsmSpec::from_component(project, m)?;
    let mut lim = DriveLimits { vdc: 540.0, k_u: 0.95, svpwm: true, i_max: 12.0 };
    if let Some(inv) = project.components.iter().find(|c| c.kind == "el_inverter3")
        && let Some(v) = attr_num(project, inv, "vdc_nom")
        && v > 0.0
    {
        lim.vdc = v;
    }
    if let Some(foc) = project.components.iter().find(|c| c.kind == "el_foc") {
        if let Some(v) = attr_num(project, foc, "i_max")
            && v > 0.0
        {
            lim.i_max = v;
        }
        if let Some(v) = attr_num(project, foc, "k_u")
            && v > 0.0
        {
            lim.k_u = v;
        }
    }
    Ok((m.name.clone(), spec, lim))
}

// ------------------------------------------------------------------------------------- solver

/// Operating point of the machine at a shaft torque and speed.
#[derive(Clone, Copy, Debug, Default)]
pub struct OperatingPoint {
    pub omega_m: f64,
    pub t_shaft: f64,
    pub t_em: f64,
    pub id: f64,
    pub iq: f64,
    pub i_amp: f64,
    pub vd: f64,
    pub vq: f64,
    pub v_amp: f64,
    pub p_cu: f64,
    pub p_fe: f64,
    pub p_mech: f64,
    pub p_out: f64,
    pub p_in: f64,
    pub loss_w: f64,
    pub eta: f64,
    /// 0 = MTPA (voltage not limiting), 1 = field weakening (voltage limited), 2 = MTPV (current reduced on the voltage limit)
    pub regime: u8,
}

/// Machine, friction and drive limits: evaluates operating points, envelopes and maps.
#[derive(Clone, Debug)]
pub struct MotorDrive {
    pub spec: PmsmSpec,
    pub limits: DriveLimits,
    /// samples of the `i_d` scan (default 361)
    pub id_samples: usize,
}

struct Eval {
    vd: f64,
    vq: f64,
    v_amp: f64,
    p_cu: f64,
    p_fe: f64,
}

impl MotorDrive {
    pub fn new(spec: PmsmSpec, limits: DriveLimits) -> MotorDrive {
        MotorDrive { spec, limits, id_samples: 361 }
    }

    fn flux(&self, id: f64, iq: f64) -> (f64, f64) {
        match &self.spec.machine {
            MachineKind::Linear { ld, lq, psif } => (psif + ld * id, lq * iq),
            MachineKind::Mapped(m) => (m.bilinear(&m.psi_d, id, iq), m.bilinear(&m.psi_q, id, iq)),
        }
    }

    /// Electromagnetic torque [N·m] at `(i_d, i_q)`.
    pub fn torque_em(&self, id: f64, iq: f64) -> f64 {
        match &self.spec.machine {
            MachineKind::Linear { ld, lq, psif } => torque_dq(self.spec.pole_pairs, *psif, *ld, *lq, id, iq),
            MachineKind::Mapped(m) => m.bilinear(&m.torque, id, iq),
        }
    }

    /// `i_q` giving `torque` at `i_d`, or `None` when the torque cannot be produced there.
    fn solve_iq(&self, id: f64, torque: f64) -> Option<f64> {
        match &self.spec.machine {
            MachineKind::Linear { ld, lq, psif } => {
                let den = 1.5 * self.spec.pole_pairs * (psif + (ld - lq) * id);
                if torque == 0.0 {
                    return Some(0.0);
                }
                if den.abs() < 1e-9 || (den < 0.0) {
                    return None;
                }
                Some(torque / den)
            }
            MachineKind::Mapped(m) => {
                let (lo0, hi0) = (m.iq_grid[0], m.iq_grid[m.iq_grid.len() - 1]);
                let (t_lo, t_hi) = (self.torque_em(id, lo0) - torque, self.torque_em(id, hi0) - torque);
                if t_lo == 0.0 {
                    return Some(lo0);
                }
                if t_lo * t_hi > 0.0 {
                    return None;
                }
                let (mut a, mut b, mut fa) = (lo0, hi0, t_lo);
                for _ in 0..60 {
                    let mid = 0.5 * (a + b);
                    let fm = self.torque_em(id, mid) - torque;
                    if fm * fa <= 0.0 {
                        b = mid;
                    } else {
                        a = mid;
                        fa = fm;
                    }
                }
                Some(0.5 * (a + b))
            }
        }
    }

    fn eval_point(&self, id: f64, iq: f64, omega_m: f64) -> Eval {
        let we = self.spec.pole_pairs * omega_m;
        let (psid, psiq) = self.flux(id, iq);
        let vd = self.spec.rs * id - we * psiq;
        let vq = self.spec.rs * iq + we * psid;
        let p_cu = 1.5 * self.spec.rs * (id * id + iq * iq);
        let fe = we.abs() / std::f64::consts::TAU;
        let mut p_fe = (self.spec.k_hyst * fe + self.spec.k_eddy * fe * fe) * (psid * psid + psiq * psiq);
        if let MachineKind::Mapped(m) = &self.spec.machine {
            let l = m.lut.eval_losses(id, iq, omega_m);
            p_fe += l.stator_core_w + l.rotor_w + l.winding_ac_w;
        }
        Eval { vd, vq, v_amp: vd.hypot(vq), p_cu, p_fe }
    }

    /// Friction torque [N·m] (sign of `omega_m`).
    pub fn friction_torque(&self, omega_m: f64) -> f64 {
        let sgn = if omega_m == 0.0 { 0.0 } else { omega_m.signum() };
        self.spec.t_coulomb * sgn + self.spec.b_visc * omega_m
    }

    fn id_range(&self) -> (f64, f64) {
        (-self.limits.i_max, self.limits.i_max)
    }

    /// Largest electromagnetic torque of the given sign (`+1` motoring, `-1` generating) at `omega_m` within the
    /// current and voltage limits; `None` when not even zero current is feasible.
    fn extreme_torque(&self, omega_m: f64, sign: f64) -> Option<f64> {
        let imax = self.limits.i_max;
        let vmax = self.limits.v_max() * (1.0 + 1e-9);
        let (lo, hi) = self.id_range();
        let n = (self.id_samples / 2).max(81);
        let m = 64usize;
        let mut best: Option<f64> = None;
        for k in 0..=n {
            let id = lo + (hi - lo) * k as f64 / n as f64;
            let iq_cur = (imax * imax - id * id).max(0.0).sqrt();
            // largest feasible |i_q| from the top of the scan
            let mut found: Option<usize> = None;
            for q in (0..=m).rev() {
                let iq = sign * iq_cur * q as f64 / m as f64;
                if self.eval_point(id, iq, omega_m).v_amp <= vmax {
                    found = Some(q);
                    break;
                }
            }
            let Some(q) = found else { continue };
            let mut iq = sign * iq_cur * q as f64 / m as f64;
            if q < m {
                let (mut a, mut b) = (iq, sign * iq_cur * (q + 1) as f64 / m as f64);
                for _ in 0..30 {
                    let mid = 0.5 * (a + b);
                    if self.eval_point(id, mid, omega_m).v_amp <= vmax {
                        a = mid;
                    } else {
                        b = mid;
                    }
                }
                iq = a;
            }
            let t = self.torque_em(id, iq);
            best = Some(match best {
                None => t,
                Some(b) => {
                    if sign > 0.0 {
                        b.max(t)
                    } else {
                        b.min(t)
                    }
                }
            });
        }
        best
    }

    /// Air-gap torque limits `(T_min, T_max)` [N·m] at `omega_m` (`(0, 0)` when only zero torque is feasible).
    pub fn torque_envelope(&self, omega_m: f64) -> (f64, f64) {
        let tmax = self.extreme_torque(omega_m, 1.0).unwrap_or(0.0).max(0.0);
        let tmin = self.extreme_torque(omega_m, -1.0).unwrap_or(0.0).min(0.0);
        (tmin, tmax)
    }

    /// Minimum-loss operating point for the air-gap torque `t_em` at `omega_m`; `None` outside the envelope.
    pub fn solve_point(&self, t_em: f64, omega_m: f64) -> Option<OperatingPoint> {
        let imax = self.limits.i_max;
        let vmax = self.limits.v_max() * (1.0 + 1e-9);
        let (lo, hi) = self.id_range();
        let n = self.id_samples.max(41);
        let feasible = |id: f64| -> Option<(f64, f64, f64)> {
            let iq = self.solve_iq(id, t_em)?;
            if id.hypot(iq) > imax * (1.0 + 1e-9) {
                return None;
            }
            let e = self.eval_point(id, iq, omega_m);
            if e.v_amp > vmax {
                return None;
            }
            Some((e.p_cu + e.p_fe, id, iq))
        };
        let mut best: Option<(f64, f64, f64)> = None;
        let mut best_k = 0usize;
        for k in 0..=n {
            let id = lo + (hi - lo) * k as f64 / n as f64;
            if let Some(c) = feasible(id)
                && best.is_none_or(|b| c.0 < b.0)
            {
                best = Some(c);
                best_k = k;
            }
        }
        let mut cur = best?;
        let step0 = (hi - lo) / n as f64;
        let mut center = lo + step0 * best_k as f64;
        let mut half = step0;
        for _ in 0..3 {
            let (a, b) = (center - half, center + half);
            for k in 0..=20 {
                let id = a + (b - a) * k as f64 / 20.0;
                if let Some(c) = feasible(id)
                    && c.0 < cur.0
                {
                    cur = c;
                }
            }
            center = cur.1;
            half /= 10.0;
        }
        let (id, iq) = (cur.1, cur.2);
        let e = self.eval_point(id, iq, omega_m);
        let t_loss = self.friction_torque(omega_m);
        let t_shaft = t_em - t_loss;
        let p_mech = t_loss * omega_m;
        let p_out = t_shaft * omega_m;
        let p_in = e.p_cu + t_em * omega_m + e.p_fe;
        let i_amp = id.hypot(iq);
        let regime = if e.v_amp < 0.999 * vmax / (1.0 + 1e-9) { 0 } else { 1 };
        let eta = if omega_m.abs() < 1e-9 || t_shaft == 0.0 {
            0.0
        } else if p_out > 0.0 {
            if p_in > 0.0 { (p_out / p_in).clamp(0.0, 1.0) } else { 0.0 }
        } else if p_out < 0.0 && p_in < 0.0 {
            (p_in / p_out).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Some(OperatingPoint {
            omega_m,
            t_shaft,
            t_em,
            id,
            iq,
            i_amp,
            vd: e.vd,
            vq: e.vq,
            v_amp: e.v_amp,
            p_cu: e.p_cu,
            p_fe: e.p_fe,
            p_mech,
            p_out,
            p_in,
            loss_w: p_in - p_out,
            eta,
            regime,
        })
    }

    /// Operating point for the **shaft** torque `t_shaft` at `omega_m`.
    pub fn operating_point(&self, t_shaft: f64, omega_m: f64) -> Option<OperatingPoint> {
        self.solve_point(t_shaft + self.friction_torque(omega_m), omega_m)
    }

    /// Base speed [rad/s] of the maximum-torque envelope: the speed above which the torque at the current limit
    /// drops (bisection on `T_max(ω)` against `T_max(0)`, relative tolerance `1e-4`).
    pub fn base_speed(&self, omega_max: f64) -> f64 {
        let t0 = self.extreme_torque(0.0, 1.0).unwrap_or(0.0);
        if t0 <= 0.0 {
            return 0.0;
        }
        let drops = |w: f64| self.extreme_torque(w, 1.0).unwrap_or(0.0) < t0 * (1.0 - 1e-4);
        if !drops(omega_max) {
            return omega_max;
        }
        let (mut a, mut b) = (0.0, omega_max);
        for _ in 0..40 {
            let mid = 0.5 * (a + b);
            if drops(mid) {
                b = mid;
            } else {
                a = mid;
            }
        }
        0.5 * (a + b)
    }
}

// ------------------------------------------------------------------------------------- map

/// Settings of [`compute_map`].
#[derive(Clone, Debug)]
pub struct EffMapSettings {
    pub speed_max_rpm: f64,
    pub n_speed: usize,
    /// torque grid points over `[-T_peak, T_peak]` (made odd so that zero torque is a grid point)
    pub n_torque: usize,
}

impl Default for EffMapSettings {
    fn default() -> Self {
        EffMapSettings { speed_max_rpm: 12000.0, n_speed: 49, n_torque: 41 }
    }
}

/// Torque-speed-efficiency map. Arrays are row-major `[speed][torque]`; points outside the torque envelope are NaN.
#[derive(Clone, Debug)]
pub struct EffMap {
    pub speeds_rad: Vec<f64>,
    /// shaft torque grid [N·m]
    pub torques: Vec<f64>,
    pub eta: Vec<f64>,
    pub loss_w: Vec<f64>,
    pub id: Vec<f64>,
    pub iq: Vec<f64>,
    pub v_amp: Vec<f64>,
    /// 0 MTPA, 1 field weakening, 2 MTPV (as `f64` to share the table export); NaN outside the envelope
    pub regime: Vec<f64>,
    /// shaft torque envelope per speed [N·m]
    pub t_max: Vec<f64>,
    pub t_min: Vec<f64>,
    pub base_speed_rad: f64,
    pub peak_torque: f64,
    pub peak_power_w: f64,
    pub peak_efficiency: f64,
    pub drive: Arc<MotorDrive>,
}

impl EffMap {
    fn idx(&self, i: usize, j: usize) -> usize {
        i * self.torques.len() + j
    }

    /// Shaft torque limits `(T_min, T_max)` at `omega` (linear interpolation of the envelope).
    pub fn envelope_at(&self, omega: f64) -> (f64, f64) {
        let (i, f) = grid_pos(&self.speeds_rad, omega.abs());
        let i1 = (i + 1).min(self.speeds_rad.len() - 1);
        (self.t_min[i] * (1.0 - f) + self.t_min[i1] * f, self.t_max[i] * (1.0 - f) + self.t_max[i1] * f)
    }

    /// Bilinear value of `field` at `(ω, T_sh)`; `None` when a corner of the cell lies outside the envelope.
    fn bilinear(&self, field: &[f64], omega: f64, torque: f64) -> Option<f64> {
        let (i, fi) = grid_pos(&self.speeds_rad, omega.abs());
        let (j, fj) = grid_pos(&self.torques, torque);
        let i1 = (i + 1).min(self.speeds_rad.len() - 1);
        let j1 = (j + 1).min(self.torques.len() - 1);
        let c = [field[self.idx(i, j)], field[self.idx(i, j1)], field[self.idx(i1, j)], field[self.idx(i1, j1)]];
        if c.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some((1.0 - fi) * ((1.0 - fj) * c[0] + fj * c[1]) + fi * ((1.0 - fj) * c[2] + fj * c[3]))
    }

    /// Loss power [W] at `(ω, T_sh)`: bilinear table lookup, or the direct solution when the cell touches the envelope.
    pub fn loss_at(&self, omega: f64, torque: f64) -> Option<f64> {
        let (tmin, tmax) = self.envelope_at(omega);
        if torque > tmax * (1.0 + 1e-6) + 1e-9 || torque < tmin * (1.0 + 1e-6) - 1e-9 {
            return None;
        }
        if let Some(v) = self.bilinear(&self.loss_w, omega, torque) {
            return Some(v);
        }
        self.drive.operating_point(torque, omega.abs()).map(|p| p.loss_w)
    }

    /// Efficiency at `(ω, T_sh)` (lookup, NaN outside the envelope).
    pub fn eta_at(&self, omega: f64, torque: f64) -> f64 {
        self.bilinear(&self.eta, omega, torque)
            .unwrap_or_else(|| self.drive.operating_point(torque, omega.abs()).map(|p| p.eta).unwrap_or(f64::NAN))
    }

    /// E1 lookup tables of the map (names `{prefix}_eta`, `_loss_w`, `_id`, `_iq`, `_v_amp` over speed [rpm] × shaft
    /// torque, and 1-D `_t_max`, `_t_min` over speed). Points outside the torque envelope are 0 in the 2-D tables.
    pub fn to_tables(&self, prefix: &str) -> Result<Vec<TableAsset>, String> {
        let rpm: Vec<f64> = self.speeds_rad.iter().map(|w| w / RPM).collect();
        let fin = |v: &Vec<f64>| -> Vec<f64> { v.iter().map(|x| if x.is_finite() { *x } else { 0.0 }).collect() };
        let ax_speed = TableAxis { name: "speed".into(), unit: "rpm".into(), coords: rpm.clone() };
        let ax_torque = TableAxis { name: "shaft torque".into(), unit: "N·m".into(), coords: self.torques.clone() };
        let mut out = Vec::new();
        for (suffix, vals, unit) in [
            ("eta", &self.eta, "-"),
            ("loss_w", &self.loss_w, "W"),
            ("id", &self.id, "A"),
            ("iq", &self.iq, "A"),
            ("v_amp", &self.v_amp, "V"),
        ] {
            let mut t = TableAsset::new_2d(
                format!("{prefix}_{suffix}"),
                ax_speed.clone(),
                ax_torque.clone(),
                fin(vals),
                unit,
                TableInterp::Linear,
                TableExtrap::Clamp,
            )?;
            t.description = "PMSM efficiency-map study (0 outside the torque envelope)".into();
            out.push(t);
        }
        out.push(TableAsset::new_1d(
            format!("{prefix}_t_max"),
            "speed",
            "rpm",
            rpm.clone(),
            self.t_max.clone(),
            "N·m",
            TableInterp::Linear,
            TableExtrap::Clamp,
        )?);
        out.push(TableAsset::new_1d(
            format!("{prefix}_t_min"),
            "speed",
            "rpm",
            rpm,
            self.t_min.clone(),
            "N·m",
            TableInterp::Linear,
            TableExtrap::Clamp,
        )?);
        Ok(out)
    }

    /// Plain-text summary.
    pub fn summary(&self) -> String {
        format!(
            "efficiency map: {} speeds x {} torques, base speed {:.1} rpm, peak torque {:.2} N·m, peak power {:.2} kW, peak efficiency {:.2} %",
            self.speeds_rad.len(),
            self.torques.len(),
            self.base_speed_rad / RPM,
            self.peak_torque,
            self.peak_power_w / 1e3,
            100.0 * self.peak_efficiency
        )
    }
}

/// Computes the efficiency map of `drive`.
pub fn compute_map(drive: &MotorDrive, settings: &EffMapSettings) -> Result<EffMap, String> {
    if !(settings.speed_max_rpm > 0.0) || settings.n_speed < 3 || settings.n_torque < 3 {
        return Err("efficiency map needs speed_max_rpm > 0, n_speed >= 3 and n_torque >= 3".into());
    }
    if !(drive.limits.i_max > 0.0 && drive.limits.v_max() > 0.0) {
        return Err("the current and voltage limits must be positive".into());
    }
    let ns = settings.n_speed;
    let nt = settings.n_torque | 1;
    let w_max = settings.speed_max_rpm * RPM;
    let speeds: Vec<f64> = (0..ns).map(|i| w_max * i as f64 / (ns - 1) as f64).collect();
    let env: Vec<(f64, f64)> = crate::run::run_with_budget(|| {
        speeds
            .par_iter()
            .map(|&w| {
                let (tmin, tmax) = drive.torque_envelope(w);
                let tl = drive.friction_torque(w);
                (tmin - tl, tmax - tl)
            })
            .collect()
    });
    let t_max: Vec<f64> = env.iter().map(|e| e.1).collect();
    let t_min: Vec<f64> = env.iter().map(|e| e.0).collect();
    let peak = t_max.iter().cloned().fold(0.0f64, f64::max).max(t_min.iter().map(|v| -v).fold(0.0f64, f64::max));
    if !(peak > 0.0) {
        return Err("the machine produces no torque within the limits".into());
    }
    let torques: Vec<f64> = (0..nt).map(|j| -peak + 2.0 * peak * j as f64 / (nt - 1) as f64).collect();
    let rows: Vec<Vec<Option<OperatingPoint>>> = crate::run::run_with_budget(|| {
        (0..ns)
            .into_par_iter()
            .map(|i| {
                torques
                    .iter()
                    .map(|&t| {
                        let (lo, hi) = env[i];
                        if t > hi * (1.0 + 1e-9) + 1e-9 || t < lo * (1.0 + 1e-9) - 1e-9 {
                            None
                        } else {
                            drive.operating_point(t, speeds[i])
                        }
                    })
                    .collect::<Vec<Option<OperatingPoint>>>()
            })
            .collect()
    });
    let mut map = EffMap {
        speeds_rad: speeds.clone(),
        torques: torques.clone(),
        eta: vec![f64::NAN; ns * nt],
        loss_w: vec![f64::NAN; ns * nt],
        id: vec![f64::NAN; ns * nt],
        iq: vec![f64::NAN; ns * nt],
        v_amp: vec![f64::NAN; ns * nt],
        regime: vec![f64::NAN; ns * nt],
        t_max,
        t_min,
        base_speed_rad: 0.0,
        peak_torque: 0.0,
        peak_power_w: 0.0,
        peak_efficiency: 0.0,
        drive: Arc::new(drive.clone()),
    };
    let vmax = drive.limits.v_max();
    for (i, row) in rows.iter().enumerate() {
        for (j, p) in row.iter().enumerate() {
            let k = i * nt + j;
            if let Some(p) = p {
                map.eta[k] = p.eta;
                map.loss_w[k] = p.loss_w;
                map.id[k] = p.id;
                map.iq[k] = p.iq;
                map.v_amp[k] = p.v_amp;
                let mut regime = p.regime;
                // MTPV: voltage limited at the torque envelope with the current below its limit
                if regime == 1 && p.i_amp < 0.98 * drive.limits.i_max && p.v_amp >= 0.999 * vmax {
                    let tmax_em = map.t_max[i] + drive.friction_torque(speeds[i]);
                    if p.t_em >= 0.995 * tmax_em && tmax_em > 0.0 {
                        regime = 2;
                    }
                }
                map.regime[k] = regime as f64;
                if p.eta.is_finite() && p.eta > map.peak_efficiency {
                    map.peak_efficiency = p.eta;
                }
            }
        }
        let pw = map.t_max[i].max(0.0) * speeds[i];
        if pw > map.peak_power_w {
            map.peak_power_w = pw;
        }
    }
    map.peak_torque = map.t_max.iter().cloned().fold(0.0, f64::max);
    map.base_speed_rad = drive.base_speed(w_max);
    Ok(map)
}
