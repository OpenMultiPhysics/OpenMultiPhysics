//! End-of-run interface energy-error ledger across non-iterated co-simulation couplings.
//!
//! Explicit (non-iterated / loosely coupled) multi-physics exchanges hold interface efforts or
//! flows constant (zero-order hold, ZOH) or extrapolate them across a macro step `Δt`. Even when
//! each individual domain conserves energy internally, the one-step staggering produces a
//! power-bond energy discrepancy (Sadjina et al. 2017, *Engineering with Computers* 33:607–621):
//!
//! - **Mechanical / electro-mechanical / gas-mechanical power bonds** (`circuit <-> shaft`,
//!   `gas <-> mechanics`, `cfd <-> mechanics`):
//!   $$\Delta E_A = \int_{t_n}^{t_{n+1}} P_A\,dt, \qquad \Delta E_B = \int_{t_n}^{t_{n+1}} P_B\,dt,
//!     \qquad \Delta E_{\text{lag}} = |\Delta E_A - \Delta E_B|$$
//!   where side $A$ uses the predicted/extrapolated kinematic rate ($\bar{\omega}$, $\bar{v}$) and
//!   side $B$ uses the realized midpoint kinematic rate ($\omega_{\text{mid}} = \tfrac{1}{2}(\omega_0 + \omega_1)$,
//!   $v_{\text{mid}} = \tfrac{1}{2}(v_0 + v_1)$).
//! - **Thermal / wall-heat / dissipation power bonds** (`circuit <-> thermal`,
//!   `mech_heat <-> thermal`, `thermal <-> gas`, `mpm <-> thermal`, `vbd <-> thermal`,
//!   `thermal <-> fe`):
//!   Tracks cumulative heat energy leaving side $A$ (`energy_a` [J]) vs entering side $B$
//!   (`energy_b` [J]), plus the step-to-step ZOH hold / Robin wall-temperature lag discrepancy
//!   $$\Delta E_{\text{lag}} = \max\!\left(|\Delta E_A - \Delta E_B|,\; \tfrac{1}{2}|P_A^{(n)} - P_A^{(n-1)}|\,\Delta t\right)$$
//!   (and for `thermal <-> gas`, the Robin wall-temperature update energy
//!   $|\overline{hA}\,(T_{w,n+1} - T_{w,n})|\,\Delta t$). Both scale as $\mathcal{O}(\Delta t)$ under
//!   step-halving and vanish identically at steady state.
//!
//! Single-domain models never record any coupling entry (`ledger.is_empty() == true`), incurring
//! zero reporting noise and negligible runtime overhead.

use std::collections::VecDeque;

use crate::assemble::Built;
use crate::cfd::link::CfdRt;
use crate::circuit::engine::{Kind as CircuitKind, heat_of as circuit_heat_of};
use crate::circuit::link::{MotorLink, Runtime as CircuitRt};
use crate::circuit::waveform::Waveform;
use crate::domain_runtime::DomainId;
use crate::gas::link::GasRt;
use crate::gas::net::Kin as GasKin;
use crate::mpm::link::MpmRt;
use crate::thermal_net::Runtime as ThermalRt;
use crate::vbd::link::VbdRt;

/// Warning threshold on relative interface energy discrepancy (`2 %`).
pub const ENERGY_ERR_WARN_THRESHOLD: f64 = 0.02;

/// Non-iterated co-simulation coupling interfaces tracked by [`InterfaceEnergyLedger`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CouplingInterface {
    /// Electrical circuit machine torque/speed bond to Chrono shafts.
    CircuitShaft,
    /// Electrical circuit dissipation heat bond to the lumped thermal network.
    CircuitThermal,
    /// Mechanical friction/mesh/bearing/damper dissipation heat bond to the lumped thermal network.
    MechHeatThermal,
    /// 1D/0D gas dynamics crank-shaft and 3D piston work bond to Chrono mechanics.
    GasMech,
    /// Non-iterated (`fsi_iter == 1`) LBM fluid force/torque bond to Chrono rigid/FE bodies.
    CfdMech,
    /// Gas dynamics wall heat transfer Robin bond to the lumped thermal network.
    ThermalGas,
    /// MLS-MPM plastic/viscous/contact dissipation bond to the lumped thermal network.
    MpmThermal,
    /// VBD Rayleigh-damping/contact-friction dissipation bond to the lumped thermal network.
    VbdThermal,
    /// Lumped thermal network Robin surface-flux bond to Chrono thermal FE parts.
    ThermalFe,
}

impl CouplingInterface {
    /// Total number of tracked coupling interface slots.
    pub const COUNT: usize = 9;

    /// Deterministic reporting order for end-of-run logs and metrics.
    pub const ALL: [Self; Self::COUNT] = [
        Self::CircuitShaft,
        Self::CircuitThermal,
        Self::MechHeatThermal,
        Self::GasMech,
        Self::CfdMech,
        Self::ThermalGas,
        Self::MpmThermal,
        Self::VbdThermal,
        Self::ThermalFe,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::CircuitShaft => 0,
            Self::CircuitThermal => 1,
            Self::MechHeatThermal => 2,
            Self::GasMech => 3,
            Self::CfdMech => 4,
            Self::ThermalGas => 5,
            Self::MpmThermal => 6,
            Self::VbdThermal => 7,
            Self::ThermalFe => 8,
        }
    }

    /// Human-readable interface label used in end-of-run logs and `"Coupling | <label> energy error"` metrics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::CircuitShaft => "circuit <-> shaft",
            Self::CircuitThermal => "circuit <-> thermal",
            Self::MechHeatThermal => "mech_heat <-> thermal",
            Self::GasMech => "gas <-> mechanics",
            Self::CfdMech => "cfd <-> mechanics",
            Self::ThermalGas => "thermal <-> gas",
            Self::MpmThermal => "mpm <-> thermal",
            Self::VbdThermal => "vbd <-> thermal",
            Self::ThermalFe => "thermal <-> fe",
        }
    }
}

/// Cumulative energy balance and ZOH step-lag discrepancy for one coupling interface.
#[derive(Clone, Copy, Debug, Default)]
pub struct InterfaceEnergyAcc {
    /// Cumulative signed energy leaving side A [J].
    pub energy_a: f64,
    /// Cumulative signed energy entering side B [J].
    pub energy_b: f64,
    /// Cumulative absolute energy throughput `∫ 0.5*(|P_A| + |P_B|) dt` [J].
    pub energy_scale: f64,
    /// Cumulative step-size lag / power-bond discrepancy `∑ |ΔE_lag|` [J].
    pub step_lag_err: f64,
    /// Number of coupling steps recorded on this interface.
    pub steps: u64,
    /// Previous step's mean side-A power [W] (for ZOH piecewise-constant lag tracking).
    prev_power_a: Option<f64>,
}

impl InterfaceEnergyAcc {
    /// Records one coupling step's side-A energy, side-B energy, absolute throughput scale,
    /// and power-bond lag discrepancy (all in [J]).
    #[inline]
    pub fn record(&mut self, de_a: f64, de_b: f64, de_scale: f64, de_lag: f64) {
        if !(de_a.is_finite() && de_b.is_finite() && de_scale.is_finite() && de_lag.is_finite()) {
            return;
        }
        self.energy_a += de_a;
        self.energy_b += de_b;
        self.energy_scale += de_scale.abs();
        self.step_lag_err += de_lag.abs();
        self.steps += 1;
    }

    /// Records a power-transfer step where side A supplies `de_a = p_a * dt` and side B absorbs
    /// `de_b`, combining any direct energy mismatch `|de_a - de_b|` with the piecewise-constant
    /// ZOH staircase hold lag `0.5 * |p_a(n) - p_a(n-1)| * dt` [J].
    #[inline]
    pub fn record_with_zoh(&mut self, de_a: f64, de_b: f64, dt: f64, extra_lag: f64) {
        if !(de_a.is_finite() && de_b.is_finite() && dt.is_finite() && dt > 0.0 && extra_lag.is_finite()) {
            return;
        }
        let p_a = de_a / dt;
        let zoh_lag = match self.prev_power_a {
            Some(p_prev) => 0.5 * (p_a - p_prev).abs() * dt,
            None => 0.0,
        };
        self.prev_power_a = Some(p_a);
        let de_scale = 0.5 * (de_a.abs() + de_b.abs());
        let de_lag = (de_a - de_b).abs().max(zoh_lag).max(extra_lag.abs());
        self.record(de_a, de_b, de_scale, de_lag);
    }

    /// Returns `true` when at least one step has been recorded on this interface.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.steps > 0
    }

    /// Net cumulative relative energy imbalance
    /// `|energy_a - energy_b| / max(energy_scale, |energy_a|, |energy_b|, 1e-12)`.
    ///
    /// Normalizing against total absolute energy throughput (`energy_scale`) avoids artificial
    /// blow-up on reversible or cyclic power bonds (such as a motor alternating between motoring
    /// and braking) where signed `energy_a` and `energy_b` largely cancel.
    #[inline]
    pub fn net_rel_err(&self) -> f64 {
        let denom = self.energy_scale.max(self.energy_a.abs()).max(self.energy_b.abs());
        if denom <= 1e-12 && (self.energy_a - self.energy_b).abs() <= 1e-12 {
            return 0.0;
        }
        (self.energy_a - self.energy_b).abs() / denom.max(1e-12)
    }

    /// Cumulative step-lag relative discrepancy `step_lag_err / max(energy_scale, |energy_a|, |energy_b|, 1e-12)`.
    #[inline]
    pub fn lag_rel_err(&self) -> f64 {
        let denom = self.energy_scale.max(self.energy_a.abs()).max(self.energy_b.abs());
        if denom <= 1e-12 && self.step_lag_err <= 1e-12 {
            return 0.0;
        }
        self.step_lag_err / denom.max(1e-12)
    }

    /// Reported relative energy discrepancy fraction `max(net_rel_err, lag_rel_err)` (`0.01` = `1 %`).
    #[inline]
    pub fn rel_err(&self) -> f64 {
        self.net_rel_err().max(self.lag_rel_err())
    }
}

#[derive(Clone, Copy, Debug)]
struct GasWallSnap {
    ha_mean: f64,
    tw: f64,
    dt: f64,
}

/// Per-run ledger accumulating interface energy balances across all active non-iterated couplings.
#[derive(Clone, Debug, Default)]
pub struct InterfaceEnergyLedger {
    entries: [InterfaceEnergyAcc; CouplingInterface::COUNT],
    gas_wall_prev: Vec<GasWallSnap>,
    /// Running peak motor mechanical power [W] used to compute a `dt`-scaled floor `p_peak * dt`
    /// for motor-only Sadjina `eps_E` checks near zero speed.
    peak_motor_power: f64,
    /// Previous cumulative switching impulse energy (`e_on + e_off + e_rr`) [J] on externally cooled switches.
    prev_circ_e_sw: Option<f64>,
    /// Sliding window of `(e_cont [J], dt_th [s])` over one switching period for PWM conduction ZOH lag.
    circ_cont_win: VecDeque<(f64, f64)>,
    circ_cont_win_e: f64,
    circ_cont_win_dt: f64,
    /// Previous step's signed open unrepaid FE surface energy debt `Σ (debt[0] + debt[1])` [J]
    /// so incremental updates telescope to the current unrepaid balance.
    prev_thermal_fe_open_debt: f64,
}

impl InterfaceEnergyLedger {
    /// Creates an empty ledger (zero active interfaces).
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all accumulated interface statistics (used on in-place simulation reset).
    pub fn reset(&mut self) {
        self.entries = [InterfaceEnergyAcc::default(); CouplingInterface::COUNT];
        self.gas_wall_prev.clear();
        self.peak_motor_power = 0.0;
        self.prev_circ_e_sw = None;
        self.circ_cont_win.clear();
        self.circ_cont_win_e = 0.0;
        self.circ_cont_win_dt = 0.0;
        self.prev_thermal_fe_open_debt = 0.0;
    }

    /// Updates the running peak motor mechanical power [W] from `e_motor_transfer / dt` and
    /// returns the `dt`-scaled energy floor `peak_motor_power * dt` [J] for motor-only power-bond
    /// checks so `eps_E` neither blows up near zero speed nor desensitizes under step-size changes.
    #[inline]
    pub(crate) fn update_motor_power_floor(&mut self, e_motor_transfer: f64, dt: f64) -> f64 {
        if dt > 0.0 && dt.is_finite() && e_motor_transfer.is_finite() && e_motor_transfer > 0.0 {
            self.peak_motor_power = self.peak_motor_power.max(e_motor_transfer / dt);
        }
        if dt > 0.0 && dt.is_finite() { self.peak_motor_power * dt } else { 0.0 }
    }

    /// Records one `circuit <-> thermal` step for circuits containing externally cooled switches.
    ///
    /// Exact conservation totals (`energy_a`, `energy_b`, `energy_scale`) accumulate the full
    /// transferred energy `e_circ` [J]. For the ZOH hold-lag estimate, discrete switching impulse
    /// energy (`Δ(e_on + e_off + e_rr)`) is separated from continuous conduction loss so Dirac
    /// switching events do not inject `O(1)` step-size-independent spikes, and when a switching
    /// period `t_sw > 1.5 * dt_th` is known the continuous power is averaged over one switching
    /// period so PWM device alternation does not mask the true `O(dt)` thermal envelope lag.
    pub fn record_circuit_thermal(&mut self, e_circ: f64, e_sw_cum: f64, t_sw: Option<f64>, dt_th: f64) {
        if !(e_circ.is_finite() && e_sw_cum.is_finite() && dt_th.is_finite() && dt_th > 0.0) {
            return;
        }
        const MAX_WIN_STEPS: usize = 256;
        let de_sw = match self.prev_circ_e_sw {
            Some(prev) => (e_sw_cum - prev).max(0.0).min(e_circ.max(0.0)),
            None => e_sw_cum.max(0.0).min(e_circ.max(0.0)),
        };
        self.prev_circ_e_sw = Some(e_sw_cum);
        let e_cont = e_circ - de_sw;
        let p_cont = match t_sw {
            Some(tsw) if tsw.is_finite() && tsw > 1.5 * dt_th => {
                self.circ_cont_win.push_back((e_cont, dt_th));
                self.circ_cont_win_e += e_cont;
                self.circ_cont_win_dt += dt_th;
                while self.circ_cont_win.len() > 1 {
                    let front_dt = self.circ_cont_win.front().map_or(0.0, |x| x.1);
                    if self.circ_cont_win.len() > MAX_WIN_STEPS
                        || self.circ_cont_win_dt - front_dt >= tsw - 1e-12 * tsw
                    {
                        if let Some((fe, fdt)) = self.circ_cont_win.pop_front() {
                            self.circ_cont_win_e -= fe;
                            self.circ_cont_win_dt -= fdt;
                        }
                    } else {
                        break;
                    }
                }
                self.circ_cont_win_e / self.circ_cont_win_dt.max(1e-30)
            }
            _ => e_cont / dt_th,
        };
        let acc = &mut self.entries[CouplingInterface::CircuitThermal.index()];
        let zoh_lag = match acc.prev_power_a {
            Some(p_prev) => 0.5 * (p_cont - p_prev).abs() * dt_th,
            None => 0.0,
        };
        acc.prev_power_a = Some(p_cont);
        acc.record(e_circ, e_circ, e_circ.abs(), zoh_lag);
    }

    /// Returns `true` when no cross-domain coupling interface has recorded any exchange
    /// (e.g., single-domain models).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.iter().all(|e| !e.is_active())
    }

    /// Returns the accumulated record for `iface` if active.
    #[inline]
    pub fn get(&self, iface: CouplingInterface) -> Option<&InterfaceEnergyAcc> {
        let acc = &self.entries[iface.index()];
        acc.is_active().then_some(acc)
    }

    /// Iterates over all active interfaces in deterministic order.
    pub fn active_interfaces(&self) -> impl Iterator<Item = (CouplingInterface, &InterfaceEnergyAcc)> {
        CouplingInterface::ALL.into_iter().filter_map(|iface| {
            let acc = &self.entries[iface.index()];
            acc.is_active().then_some((iface, acc))
        })
    }

    /// Direct recording entry point for one interface step.
    #[inline]
    pub fn record_interface(&mut self, iface: CouplingInterface, de_a: f64, de_b: f64, de_scale: f64, de_lag: f64) {
        self.entries[iface.index()].record(de_a, de_b, de_scale, de_lag);
    }

    /// Records a power-transfer step with ZOH step-to-step lag tracking.
    #[inline]
    pub fn record_interface_zoh(&mut self, iface: CouplingInterface, de_a: f64, de_b: f64, dt: f64, extra_lag: f64) {
        self.entries[iface.index()].record_with_zoh(de_a, de_b, dt, extra_lag);
    }

    /// Maximum relative energy error fraction across all active interfaces (`0.0` when empty).
    pub fn max_rel_err(&self) -> f64 {
        self.active_interfaces().map(|(_, acc)| acc.rel_err()).fold(0.0_f64, f64::max)
    }

    /// Builds end-of-run log lines summarizing every active non-iterated coupling interface.
    ///
    /// Returns an empty vector when `self.is_empty()` (single-domain models). Emits a warning
    /// line whenever any interface exceeds [`ENERGY_ERR_WARN_THRESHOLD`] (`2 %`).
    pub fn summary_lines(&self) -> Vec<String> {
        if self.is_empty() {
            return Vec::new();
        }
        let mut parts = Vec::new();
        let mut worst: Option<(CouplingInterface, f64)> = None;
        for (iface, acc) in self.active_interfaces() {
            let rel = acc.rel_err();
            let pct = 100.0 * rel;
            let net_pct = 100.0 * acc.net_rel_err();
            let lag_pct = 100.0 * acc.lag_rel_err();
            let scale = acc.energy_scale.max(acc.energy_a.abs()).max(acc.energy_b.abs());
            parts.push(format!(
                "{} {:.3}% (net {:.3}%, lag {:.3}%, ΔE_lag = {:.3e} J / {:.3e} J)",
                iface.label(),
                pct,
                net_pct,
                lag_pct,
                acc.step_lag_err,
                scale
            ));
            if worst.is_none_or(|(_, w)| rel > w) {
                worst = Some((iface, rel));
            }
        }
        let mut lines = vec![format!("coupling energy summary: {}", parts.join("; "))];
        if let Some((iface, rel)) = worst
            && rel > ENERGY_ERR_WARN_THRESHOLD
        {
            lines.push(format!(
                "warning: coupling interface energy error exceeds {:.0}% ({:.2}% on {}); reduce Study dt or enable coupling sub-iterations",
                100.0 * ENERGY_ERR_WARN_THRESHOLD,
                100.0 * rel,
                iface.label()
            ));
        }
        lines
    }

    /// Appends structured result metrics `("Coupling", "<iface> energy error", pct, "%")` for
    /// every active coupling interface.
    pub fn push_metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        for (iface, acc) in self.active_interfaces() {
            let pct = 100.0 * acc.rel_err();
            if pct.is_finite() {
                out.push(("Coupling".into(), format!("{} energy error", iface.label()), pct, "%".into()));
            }
        }
    }
}

/// Pre-thermal snapshot of circuit electrical dissipation energy waiting to be drained into
/// the lumped thermal network on this macro step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CircuitThermalPre {
    pub e_circ: f64,
    /// Cumulative switching impulse energy (`e_on + e_off + e_rr`) [J] on externally cooled switches.
    pub e_sw_cum: f64,
    /// Whether any externally cooled switch (`Kind::Sw { ext_case: true }`) is present.
    pub has_ext_sw: bool,
    /// Fundamental switching period [s] when a PWM/leg/pulse switching frequency is present.
    pub t_sw: Option<f64>,
    pub dt_th: f64,
}

/// Pre-Chrono snapshot of gas dynamics crank-shaft and 3D piston mechanical work predictions.
#[derive(Clone, Debug, Default)]
pub(crate) struct GasMechPre {
    /// `(chrono_shaft_id, housing_shaft_id, w0, w_bar, t_avg)`
    pub shafts: Vec<(i32, Option<i32>, f64, f64, f64)>,
    /// `(body_id, block_id, axis, v0, v_bar, f_avg)`
    pub pistons: Vec<(i32, Option<i32>, [f64; 3], f64, f64, f64)>,
}

impl Built {
    /// Captures electrical dissipation accumulated in externally-coupled circuit elements right
    /// before `ThermalRt::prepare_wave_b` drains `e_step` into the thermal network.
    ///
    /// Returns `None` with near-zero cost unless both circuit and thermal domains are active and
    /// at least one circuit component is attached to a thermal node.
    pub(crate) fn snapshot_circuit_thermal_pre(&self, thermal_dt_run: Option<f64>) -> Option<CircuitThermalPre> {
        let dt_th = thermal_dt_run?;
        if !(dt_th > 0.0 && dt_th.is_finite()) {
            return None;
        }
        if !self.domains.has(DomainId::Circuit) || !self.domains.has(DomainId::Thermal) {
            return None;
        }
        let th = self.domains.get_typed::<ThermalRt>()?;
        if th.attach.is_empty() {
            return None;
        }
        let circ = self.domains.get_typed::<CircuitRt>()?;
        let mut e_circ = 0.0_f64;
        let mut e_sw_cum = 0.0_f64;
        let mut has_ext_sw = false;
        for elem in &circ.circuit.elems {
            match &elem.kind {
                CircuitKind::Sw(s) if s.ext_case => {
                    has_ext_sw = true;
                    e_circ += s.e_step;
                    e_sw_cum += s.e_on + s.e_off + s.e_rr;
                }
                CircuitKind::Tec(m) => {
                    e_circ += m.e_h - m.e_c;
                }
                other => {
                    if let Some(h) = circuit_heat_of(other)
                        && h.ext
                    {
                        e_circ += h.e_step;
                    }
                }
            }
        }
        let t_sw = if has_ext_sw {
            let mut f_pwm = 0.0_f64;
            let mut f_pulse = 0.0_f64;
            for leg in &circ.circuit.legs {
                if leg.fsw > 0.0 && leg.fsw.is_finite() {
                    f_pwm = if f_pwm == 0.0 { leg.fsw } else { f_pwm.min(leg.fsw) };
                }
            }
            for elem in &circ.circuit.elems {
                match &elem.kind {
                    CircuitKind::V(s) | CircuitKind::I(s) => match s.wave {
                        Waveform::Pwm { fsw, .. } if fsw > 0.0 && fsw.is_finite() => {
                            f_pwm = if f_pwm == 0.0 { fsw } else { f_pwm.min(fsw) };
                        }
                        Waveform::Pulse { period, .. } if period > 0.0 && period.is_finite() => {
                            let f = 1.0 / period;
                            f_pulse = if f_pulse == 0.0 { f } else { f_pulse.min(f) };
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
            let f_sw = if f_pwm > 0.0 { f_pwm } else { f_pulse };
            (f_sw > 0.0 && f_sw.is_finite()).then_some(1.0 / f_sw)
        } else {
            None
        };
        Some(CircuitThermalPre { e_circ, e_sw_cum, has_ext_sw, t_sw, dt_th })
    }

    /// Captures gas dynamics crank-shaft and 3D piston work predictions right before Chrono
    /// advances the mechanical state.
    pub(crate) fn snapshot_gas_mech_pre(&self, dt: f64) -> Option<GasMechPre> {
        if !(dt > 0.0 && dt.is_finite()) || !self.domains.has(DomainId::Gas) {
            return None;
        }
        let gas = self.domains.get_typed::<GasRt>()?;
        let has_shaft = gas.net.shafts.iter().any(|s| s.chrono.is_some());
        let has_piston = gas.net.cyls.iter().any(|c| matches!(c.kin, GasKin::Piston { .. }));
        if !has_shaft && !has_piston {
            return None;
        }
        let mut pre = GasMechPre::default();
        for s in &gas.net.shafts {
            if let Some((sid, _)) = s.chrono {
                let w_bar = s.w0 + 0.5 * s.a0 * dt;
                let t_avg = s.t_int / dt;
                pre.shafts.push((sid, s.housing, s.w0, w_bar, t_avg));
            }
        }
        for c in &gas.net.cyls {
            if let GasKin::Piston { body, block, axis, v0, a0, f_int, .. } = &c.kin {
                let v_bar = *v0 + 0.5 * (*a0) * dt;
                let f_avg = *f_int / dt;
                pre.pistons.push((*body, *block, *axis, *v0, v_bar, f_avg));
            }
        }
        if pre.shafts.is_empty() && pre.pistons.is_empty() { None } else { Some(pre) }
    }

    /// Records one macro step's energy exchange and staggered lag discrepancy across all active
    /// non-iterated coupling interfaces into `self.cosim_energy`.
    pub(crate) fn record_cosim_energy(
        &mut self,
        dt: f64,
        thermal_dt_run: Option<f64>,
        motor_bonds: &[(MotorLink, f64, f64, f64)],
        circ_th_pre: Option<CircuitThermalPre>,
        gas_mech_pre: Option<GasMechPre>,
    ) {
        if !(dt > 0.0 && dt.is_finite()) {
            return;
        }

        // 1. circuit <-> shaft (electrical machine torque vs Chrono shaft midpoint work).
        if !motor_bonds.is_empty() {
            let mut de_a = 0.0_f64;
            let mut de_b = 0.0_f64;
            let mut de_scale = 0.0_f64;
            let mut de_lag = 0.0_f64;
            for (l, w0, wb, t_avg) in motor_bonds {
                let mut w1 = self.sim.shaft_get(l.shaft)[1];
                if let Some(h) = l.housing {
                    w1 -= self.sim.shaft_get(h)[1];
                }
                let w_mid = 0.5 * (*w0 + w1);
                let ea = (*t_avg) * (*wb) * dt;
                let t_net = *t_avg + l.damp * (*wb - w_mid);
                let eb = t_net * w_mid * dt;
                de_a += ea;
                de_b += eb;
                de_scale += 0.5 * (ea.abs() + eb.abs());
                de_lag += (ea - eb).abs();
            }
            self.cosim_energy.record_interface(CouplingInterface::CircuitShaft, de_a, de_b, de_scale, de_lag);
        }

        // 2. circuit <-> thermal (electrical dissipation vs lumped thermal heat absorption).
        if let Some(pre) = circ_th_pre {
            if pre.has_ext_sw {
                self.cosim_energy.record_circuit_thermal(pre.e_circ, pre.e_sw_cum, pre.t_sw, pre.dt_th);
            } else {
                self.cosim_energy.record_interface_zoh(
                    CouplingInterface::CircuitThermal,
                    pre.e_circ,
                    pre.e_circ,
                    pre.dt_th,
                    0.0,
                );
            }
        }

        // 3. mech_heat <-> thermal (Chrono mechanical friction/mesh loss vs thermal node heat).
        if !self.mech_heat.is_empty()
            && self.domains.has(DomainId::Thermal)
            && self.mech_heat.iter().any(|e| e.ext_idx.is_some())
            && let Some(th) = self.domains.get_typed::<ThermalRt>()
        {
            let mut de_a = 0.0_f64;
            let mut de_b = 0.0_f64;
            let dt_th = thermal_dt_run.unwrap_or(0.0);
            for e in &self.mech_heat {
                let Some(ei) = e.ext_idx else { continue };
                let p_a = if e.last_power_w.is_finite() { e.last_power_w } else { 0.0 };
                de_a += p_a * dt;
                if dt_th > 0.0 {
                    // `ext_heat` reports heat leaving the node; negate for heat entering the node.
                    de_b += (-th.ext_heat(ei)) * dt_th;
                }
            }
            self.cosim_energy.record_interface_zoh(CouplingInterface::MechHeatThermal, de_a, de_b, dt, 0.0);
        }

        // 4. gas <-> mechanics (cylinder piston pressure work & crank/turbomachinery shaft work).
        if let Some(pre) = gas_mech_pre {
            let mut de_a = 0.0_f64;
            let mut de_b = 0.0_f64;
            let mut de_scale = 0.0_f64;
            let mut de_lag = 0.0_f64;
            for (sid, housing, w0, w_bar, t_avg) in pre.shafts {
                let mut w1 = self.sim.shaft_get(sid)[1];
                if let Some(h) = housing {
                    w1 -= self.sim.shaft_get(h)[1];
                }
                let w_mid = 0.5 * (w0 + w1);
                let ea = t_avg * w_bar * dt;
                let eb = t_avg * w_mid * dt;
                de_a += ea;
                de_b += eb;
                de_scale += 0.5 * (ea.abs() + eb.abs());
                de_lag += (ea - eb).abs();
            }
            for (bid, block, axis, v0, v_bar, f_avg) in pre.pistons {
                let sb = self.sim.body_get(bid);
                let mut vel = [sb[7], sb[8], sb[9]];
                if let Some(blk) = block {
                    let sblk = self.sim.body_get(blk);
                    vel[0] -= sblk[7];
                    vel[1] -= sblk[8];
                    vel[2] -= sblk[9];
                }
                let v1 = vel[0] * axis[0] + vel[1] * axis[1] + vel[2] * axis[2];
                let v_mid = 0.5 * (v0 + v1);
                let ea = f_avg * v_bar * dt;
                let eb = f_avg * v_mid * dt;
                de_a += ea;
                de_b += eb;
                de_scale += 0.5 * (ea.abs() + eb.abs());
                de_lag += (ea - eb).abs();
            }
            self.cosim_energy.record_interface(CouplingInterface::GasMech, de_a, de_b, de_scale, de_lag);
        }

        // 5. cfd <-> mechanics (non-iterated `fsi_iter == 1` fluid force work vs Chrono body work).
        if self.domains.has(DomainId::Cfd)
            && !self.cfd_strong()
            && let Some(cfd) = self.domains.get_typed::<CfdRt>()
        {
            let (e_struct, e_fluid, e_scale, e_lag) = cfd.power_bond_energies(dt);
            if e_struct.is_finite()
                && e_fluid.is_finite()
                && e_scale.is_finite()
                && e_lag.is_finite()
                && (e_scale > 0.0 || e_lag > 0.0)
            {
                self.cosim_energy.record_interface(
                    CouplingInterface::CfdMech,
                    e_struct,
                    e_fluid,
                    e_scale,
                    e_lag,
                );
            }
        }

        // 6. thermal <-> gas (Robin wall-heat exchange lag across gas elements and thermal nodes).
        if self.domains.has(DomainId::Gas)
            && self.domains.has(DomainId::Thermal)
            && let Some(gas) = self.domains.get_typed::<GasRt>()
            && gas.has_thermal_coupling()
        {
            let mut q_gas_tot = 0.0_f64;
            let mut cur_snaps: Vec<GasWallSnap> = Vec::new();
            for v in &gas.net.vols {
                if let Some((_, tw)) = v.wall {
                    q_gas_tot += v.q_mean;
                    cur_snaps.push(GasWallSnap { ha_mean: v.ha_mean, tw, dt });
                }
            }
            for c in &gas.net.cyls {
                if c.ht.0 != 0 {
                    let v = &gas.net.vols[c.vol];
                    if v.wall.is_none() {
                        q_gas_tot += v.q_mean;
                        cur_snaps.push(GasWallSnap { ha_mean: v.ha_mean, tw: c.ht.1, dt });
                    }
                }
            }
            for r in &gas.net.rotors {
                if r.ht.0 != 0 {
                    let q_r: f64 = r.vols.iter().map(|&vi| gas.net.vols[vi].q_mean).sum();
                    let ha_r: f64 = r.vols.iter().map(|&vi| gas.net.vols[vi].ha_mean).sum();
                    q_gas_tot += q_r;
                    cur_snaps.push(GasWallSnap { ha_mean: ha_r, tw: r.ht.1, dt });
                }
            }
            for p in &gas.net.pipes {
                if let Some(tw) = p.t_wall {
                    q_gas_tot += p.q_mean;
                    cur_snaps.push(GasWallSnap { ha_mean: p.ha_mean, tw, dt });
                }
            }
            let mut robin_signed = 0.0_f64;
            let mut robin_abs = 0.0_f64;
            if self.cosim_energy.gas_wall_prev.len() == cur_snaps.len() {
                for (prev, cur) in self.cosim_energy.gas_wall_prev.iter().zip(&cur_snaps) {
                    let d_e = prev.ha_mean * (cur.tw - prev.tw) * prev.dt;
                    if d_e.is_finite() {
                        robin_signed += d_e;
                        robin_abs += d_e.abs();
                    }
                }
            }
            self.cosim_energy.gas_wall_prev = cur_snaps;
            let de_a = q_gas_tot * dt;
            let de_b = de_a + robin_signed;
            self.cosim_energy.record_interface_zoh(CouplingInterface::ThermalGas, de_a, de_b, dt, robin_abs);
        }

        // 7. mpm <-> thermal (MLS-MPM plastic/viscous/contact dissipation to thermal node).
        if self.domains.has(DomainId::Mpm)
            && self.domains.has(DomainId::Thermal)
            && let (Some(mpm), Some(th)) = (self.domains.get_typed::<MpmRt>(), self.domains.get_typed::<ThermalRt>())
            && mpm.has_thermal_coupling()
        {
            let (p_tot, pairs) = mpm.thermal_heat_summary();
            let de_a = p_tot * dt;
            let dt_th = thermal_dt_run.unwrap_or(0.0);
            let de_b = if dt_th > 0.0 {
                pairs.iter().map(|&(ei, _)| (-th.ext_heat(ei)) * dt_th).sum()
            } else {
                0.0
            };
            self.cosim_energy.record_interface_zoh(CouplingInterface::MpmThermal, de_a, de_b, dt, 0.0);
        }

        // 8. vbd <-> thermal (VBD Rayleigh damping + contact friction dissipation to thermal node).
        if self.domains.has(DomainId::Vbd)
            && self.domains.has(DomainId::Thermal)
            && let (Some(vbd), Some(th)) = (self.domains.get_typed::<VbdRt>(), self.domains.get_typed::<ThermalRt>())
            && vbd.has_thermal_coupling()
        {
            let (p_tot, pairs) = vbd.thermal_heat_summary();
            let de_a = p_tot * dt;
            let dt_th = thermal_dt_run.unwrap_or(0.0);
            let de_b = if dt_th > 0.0 {
                pairs.iter().map(|&(ei, _)| (-th.ext_heat(ei)) * dt_th).sum()
            } else {
                0.0
            };
            self.cosim_energy.record_interface_zoh(CouplingInterface::VbdThermal, de_a, de_b, dt, 0.0);
        }

        // 9. thermal <-> fe (lumped thermal network Robin surface-flux bond to painted FE surfaces).
        // `bond_open` is the signed open unrepaid debt Σ (debt[0] + debt[1]) [J]; recording its
        // step-to-step change telescopes `energy_b - energy_a` to the exact open unrepaid debt
        // while `step_lag_err` accumulates Σ |debt|.
        if thermal_dt_run.is_some()
            && self.domains.has(DomainId::Thermal)
            && let Some(th) = self.domains.get_typed::<ThermalRt>()
            && !th.surfs.is_empty()
        {
            let (bond_err, bond_scale) = th.coupling_power_bond();
            let bond_open = th.open_fe_debt();
            if bond_err.is_finite() && bond_scale.is_finite() && bond_open.is_finite() {
                let d_net = bond_open - self.cosim_energy.prev_thermal_fe_open_debt;
                self.cosim_energy.prev_thermal_fe_open_debt = bond_open;
                if bond_scale > 0.0 || bond_err > 0.0 || d_net != 0.0 {
                    self.cosim_energy.record_interface(
                        CouplingInterface::ThermalFe,
                        bond_scale,
                        bond_scale + d_net,
                        bond_scale,
                        bond_err.abs(),
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_ledger_emits_no_lines_or_metrics() {
        let ledger = InterfaceEnergyLedger::new();
        assert!(ledger.is_empty());
        assert!(ledger.summary_lines().is_empty());
        let mut metrics = Vec::new();
        ledger.push_metrics(&mut metrics);
        assert!(metrics.is_empty());
    }

    #[test]
    fn ledger_reports_summary_warning_and_step_halving_convergence() {
        let run_synthetic = |n: usize| -> f64 {
            let mut ledger = InterfaceEnergyLedger::new();
            let dt = 1.0 / (n as f64);
            for k in 0..n {
                let t = (k as f64 + 0.5) * dt;
                let p = 100.0 * (-2.0 * t).exp();
                ledger.record_interface_zoh(CouplingInterface::CircuitThermal, p * dt, p * dt, dt, 0.0);
            }
            ledger.get(CouplingInterface::CircuitThermal).unwrap().rel_err()
        };
        let err_coarse = run_synthetic(20);
        let err_fine = run_synthetic(40);
        assert!(err_coarse > 0.0);
        assert!(err_fine < 0.6 * err_coarse, "expected O(dt) convergence: coarse={err_coarse}, fine={err_fine}");

        let mut warn_ledger = InterfaceEnergyLedger::new();
        warn_ledger.record_interface(CouplingInterface::CircuitShaft, 10.0, 9.5, 9.75, 0.5);
        let lines = warn_ledger.summary_lines();
        assert!(lines.iter().any(|l| l.starts_with("coupling energy summary:")));
        assert!(lines.iter().any(|l| l.contains("warning:") && l.contains("circuit <-> shaft")));
        let mut metrics = Vec::new();
        warn_ledger.push_metrics(&mut metrics);
        assert_eq!(metrics.len(), 1);
        assert_eq!(metrics[0].0, "Coupling");
        assert_eq!(metrics[0].1, "circuit <-> shaft energy error");
        assert_eq!(metrics[0].3, "%");
        // denom = max(energy_scale=9.75, |energy_a|=10.0, |energy_b|=9.5) = 10.0 => 0.5/10.0 = 5.0%
        assert!((metrics[0].2 - 5.0).abs() < 0.05, "got metric {:.4}%", metrics[0].2);
    }

    #[test]
    fn reversible_bond_normalizes_net_error_against_throughput() {
        let mut ledger = InterfaceEnergyLedger::new();
        // Signed energy cancels (0.05 vs 0.002 J) while total throughput is 77.18 J.
        ledger.record_interface(CouplingInterface::CircuitShaft, 0.05, 0.002, 77.18, 0.048);
        let acc = ledger.get(CouplingInterface::CircuitShaft).unwrap();
        assert!((acc.net_rel_err() - 0.048 / 77.18).abs() < 1e-9);
        assert!(acc.rel_err() < 0.001, "expected < 0.1%, got {}", acc.rel_err());
        let line = ledger.summary_lines().into_iter().next().unwrap();
        assert!(line.contains("net ") && line.contains("lag "), "unexpected summary: {line}");
    }

    #[test]
    fn circuit_thermal_separates_switching_impulses_and_pwm_ripple() {
        let mut ledger = InterfaceEnergyLedger::new();
        let dt = 1.0e-6;
        let t_sw = 5.0e-6;
        let mut e_sw_cum = 0.0;
        for step in 0..200 {
            let phase = step % 5;
            let (e_cont, de_sw) = if phase == 0 {
                (0.42e-6, 2.4e-6)
            } else if phase == 1 {
                (2.05e-6, 1.8e-6)
            } else {
                (2.05e-6, 0.0)
            };
            e_sw_cum += de_sw;
            ledger.record_circuit_thermal(e_cont + de_sw, e_sw_cum, Some(t_sw), dt);
        }
        let acc = ledger.get(CouplingInterface::CircuitThermal).unwrap();
        assert_eq!(acc.net_rel_err(), 0.0);
        assert!(acc.lag_rel_err() < 0.02, "expected < 2% lag error, got {:.3}%", 100.0 * acc.lag_rel_err());
    }
}
