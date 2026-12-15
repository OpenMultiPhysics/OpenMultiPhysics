//! EV and stationary Li-ion battery pack thermal safety: multi-stage runaway kinetics,
//! burst-disc cell venting and enclosure overpressure, mechanical crush-to-internal-short
//! trigger, module thermal propagation, and UL 9540A evidence-pack summary helpers.
//!
//! # Governing equations (SI units)
//!
//! ## 1. Four-Stage Li-ion Thermal Runaway Kinetics (Hatchard et al. 2001; Kim et al. 2007; Feng et al. 2015)
//! Four coupled exothermic decomposition stages evolve dimensionless reactant fractions
//! $c_{\text{sei}}, c_{\text{ne}}, \alpha, c_e \in [0, 1]$ and dimensionless SEI thickness $t_{\text{sei}}$:
//! * **Stage 1 — SEI decomposition**:
//!   $$\frac{dc_{\text{sei}}}{dt} = -A_{\text{sei}} \exp\!\left(-\frac{E_{a,\text{sei}}}{R_u T}\right) c_{\text{sei}}^{m_{\text{sei}}},
//!     \qquad Q_{\text{sei}} = H_{\text{sei}} W_c \left(-\frac{dc_{\text{sei}}}{dt}\right).$$
//! * **Stage 2 — Anode–electrolyte reaction (with SEI film regeneration)**:
//!   $$\frac{dc_{\text{ne}}}{dt} = -A_{\text{ne}} \exp\!\left(-\frac{t_{\text{sei}}}{t_{\text{sei,ref}}}\right)
//!     \exp\!\left(-\frac{E_{a,\text{ne}}}{R_u T}\right) c_{\text{ne}}, \qquad
//!     \frac{dt_{\text{sei}}}{dt} = -\frac{dc_{\text{ne}}}{dt}, \qquad
//!     Q_{\text{ne}} = H_{\text{ne}} W_c \left(-\frac{dc_{\text{ne}}}{dt}\right).$$
//! * **Stage 3 — Cathode–electrolyte decomposition (autocatalytic)**:
//!   $$\frac{d\alpha}{dt} = A_{\text{pe}} \exp\!\left(-\frac{E_{a,\text{pe}}}{R_u T}\right)
//!     \alpha^{m_{p1}} (1 - \alpha)^{m_{p2}}, \qquad
//!     Q_{\text{pe}} = H_{\text{pe}} W_p \frac{d\alpha}{dt}.$$
//! * **Stage 4 — Electrolyte decomposition**:
//!   $$\frac{dc_e}{dt} = -A_e \exp\!\left(-\frac{E_{a,e}}{R_u T}\right) c_e^{m_e}, \qquad
//!     Q_e = H_e W_e \left(-\frac{dc_e}{dt}\right).$$
//!
//! The cell lumped energy balance is:
//! $$m c_p \frac{dT}{dt} = Q_{\text{sei}} + Q_{\text{ne}} + Q_{\text{pe}} + Q_e + Q_{\text{isc}} + Q_{\text{ext}} - h A (T - T_{\text{amb}}).$$
//! In an adiabatic accelerating-rate calorimetry (ARC) run ($h = 0, Q_{\text{isc}} = Q_{\text{ext}} = 0$),
//! total chemical energy released equals the sensible enthalpy rise:
//! $$m c_p (T(t) - T_0) = H_{\text{sei}} W_c (c_{\text{sei},0} - c_{\text{sei}}) + H_{\text{ne}} W_c (c_{\text{ne},0} - c_{\text{ne}})
//!   + H_{\text{pe}} W_p (\alpha - \alpha_0) + H_e W_e (c_{e,0} - c_e).$$
//!
//! ## 2. Burst-Disc Cell Venting, Ejecta Heat & Enclosure Overpressure
//! When cell temperature reaches $T_{\text{vent}}$ or internal pressure reaches burst-disc rating
//! $p_{\text{burst}}$, gas vents through orifice area $C_d A_{\text{vent}}$ following isentropic
//! compressible orifice flow (choked when $p_{\text{cell}}/p_{\text{pack}} \ge [(\gamma+1)/2]^{\gamma/(\gamma-1)}$):
//! $$\dot{m}_{\text{vent}} = C_d A_{\text{vent}} \frac{p_{\text{cell}}}{\sqrt{R_g T_{\text{vent}}}} \Psi\!\left(\frac{p_{\text{pack}}}{p_{\text{cell}}}, \gamma\right), \qquad
//!   \dot{H}_{\text{vent}} = \dot{m}_{\text{vent}} c_{p,g} T_{\text{vent}}.$$
//! Ejecta plume impingement and radiation deposit heat onto adjacent cells:
//! $$Q_{\text{ejecta}} = f_{\text{imp}} \dot{m}_{\text{vent}} c_{p,g} (T_{\text{vent}} - T_{\text{nbr}})^+
//!   + \varepsilon \sigma A_{\text{plume}} F_{\text{plume}} \left(T_{\text{vent}}^4 - T_{\text{nbr}}^4\right)^+.$$
//! The pack enclosure free volume $V_{\text{pack}}$ accumulates mass and internal energy with a
//! pressure relief vent (PRV) orifice of area $C_{d,\text{prv}} A_{\text{prv}}$ to ambient $p_{\text{atm}}$.
//! Peak overpressure $\Delta p_{\max} = p_{\max} - p_{\text{atm}}$ is screened against thin-wall
//! clamped-plate bending stress $\sigma_{\max} = \beta \Delta p_{\max} (b / t_{\text{wall}})^2$
//! (Timoshenko & Woinowsky-Krieger, *Theory of Plates and Shells*, $\beta \approx 0.308$ for a
//! square panel, up to $0.5$ for a long strip).
//!
//! ## 3. Mechanical Crush-to-Internal-Short Trigger (Sahraei et al. 2012; Greve & Fehrenbach 2012)
//! Cell crush force follows $F(\delta) = C_{\text{crush}} \delta^{n_c}$ with nominal strain
//! $\varepsilon_c = \delta / t_{\text{cell}}$. When $\varepsilon_c \ge \varepsilon_{\text{crit}}$,
//! separator tearing creates an internal short-circuit resistance $R_{\text{isc}}(\varepsilon_c)$
//! discharging open-circuit voltage $V_{\text{oc}}$ through internal resistance $R_0$:
//! $$I_{\text{isc}} = \frac{V_{\text{oc}}}{R_0 + R_{\text{isc}}}, \qquad
//!   Q_{\text{isc}} = I_{\text{isc}}^2 (R_0 + R_{\text{isc}}) = \frac{V_{\text{oc}}^2}{R_0 + R_{\text{isc}}},$$
//! continuing until separator breakdown / current collapse at $T_{\text{breakdown}}$ or electrical
//! energy depletion.

use crate::attest::{
    checks::{item, CheckReport, Status},
    DISCLAIMER,
};
use serde::{Deserialize, Serialize};

/// Universal gas constant $R_u$ [J/(mol·K)].
pub const R_UNIV: f64 = 8.314_462_618;
/// Stefan–Boltzmann constant $\sigma$ [W/(m²·K⁴)].
pub const SIGMA_SB: f64 = 5.670_374_419e-8;
/// Standard atmospheric pressure [Pa].
pub const P_ATM: f64 = 101_325.0;

// -----------------------------------------------------------------------------------------------
// 1. Multi-stage Hatchard / Kim / Feng Li-ion thermal runaway kinetics
// -----------------------------------------------------------------------------------------------

/// Parameters of the 4-stage Hatchard/Kim/Feng Li-ion thermal runaway kinetics model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KineticsParams {
    /// Cell mass $m$ [kg].
    pub mass_kg: f64,
    /// Cell lumped specific heat $c_p$ [J/(kg·K)].
    pub cp_j_per_kgk: f64,
    /// Active carbon anode mass per cell $W_c$ [kg].
    pub w_anode_kg: f64,
    /// Active cathode mass per cell $W_p$ [kg].
    pub w_cathode_kg: f64,
    /// Active electrolyte mass per cell $W_e$ [kg].
    pub w_electrolyte_kg: f64,

    // Stage 1: SEI decomposition
    pub h_sei: f64,
    pub a_sei: f64,
    pub ea_sei: f64,
    pub m_sei: f64,
    pub c_sei0: f64,

    // Stage 2: Anode-electrolyte reaction
    pub h_ne: f64,
    pub a_ne: f64,
    pub ea_ne: f64,
    pub c_ne0: f64,
    pub t_sei0: f64,
    pub t_sei_ref: f64,

    // Stage 3: Cathode-electrolyte decomposition (autocatalytic)
    pub h_pe: f64,
    pub a_pe: f64,
    pub ea_pe: f64,
    pub m_pe1: f64,
    pub m_pe2: f64,
    pub alpha0: f64,

    // Stage 4: Electrolyte decomposition
    pub h_e: f64,
    pub a_e: f64,
    pub ea_e: f64,
    pub m_e: f64,
    pub c_e0: f64,
}

impl KineticsParams {
    /// Standard 18650 NMC/LCO-class Li-ion cell kinetics (Kim et al. 2007, *J. Power Sources*
    /// 170(2):476, Table 1; Hatchard et al. 2001, *J. Electrochem. Soc.* 148(7):A755).
    /// Total chemical enthalpy $\approx 20.3\text{ kJ}$ per 45 g cell ($\Delta T_{\text{ad}} \approx 410\text{ K}$).
    pub fn nmc_18650() -> Self {
        Self {
            mass_kg: 0.045,
            cp_j_per_kgk: 1100.0,
            w_anode_kg: 0.010,
            w_cathode_kg: 0.020,
            w_electrolyte_kg: 0.0067,
            // Stage 1: SEI
            h_sei: 2.57e5,
            a_sei: 1.667e15,
            ea_sei: 1.3508e5,
            m_sei: 1.0,
            c_sei0: 0.15,
            // Stage 2: Anode-electrolyte
            h_ne: 1.714e6,
            a_ne: 2.5e13,
            ea_ne: 1.3508e5,
            c_ne0: 0.75,
            t_sei0: 0.033,
            t_sei_ref: 0.033,
            // Stage 3: Cathode-electrolyte
            h_pe: 3.14e5,
            a_pe: 6.667e13,
            ea_pe: 1.396e5,
            m_pe1: 1.0,
            m_pe2: 1.0,
            alpha0: 0.04,
            // Stage 4: Electrolyte
            h_e: 1.55e5,
            a_e: 5.14e25,
            ea_e: 2.74e5,
            m_e: 1.0,
            c_e0: 1.0,
        }
    }

    /// Higher-stability LFP prismatic cell kinetics (higher cathode activation energy and lower
    /// cathode reaction enthalpy relative to layered-oxide NMC; open-literature Feng et al. 2015 trends).
    pub fn lfp_prismatic_50ah() -> Self {
        Self {
            mass_kg: 1.15,
            cp_j_per_kgk: 1050.0,
            w_anode_kg: 0.20,
            w_cathode_kg: 0.42,
            w_electrolyte_kg: 0.16,
            h_sei: 2.57e5,
            a_sei: 1.667e15,
            ea_sei: 1.3508e5,
            m_sei: 1.0,
            c_sei0: 0.15,
            h_ne: 1.50e6,
            a_ne: 2.0e13,
            ea_ne: 1.38e5,
            c_ne0: 0.65,
            t_sei0: 0.033,
            t_sei_ref: 0.033,
            h_pe: 1.10e5,
            a_pe: 2.0e12,
            ea_pe: 1.65e5,
            m_pe1: 1.0,
            m_pe2: 1.0,
            alpha0: 0.04,
            h_e: 1.55e5,
            a_e: 5.14e25,
            ea_e: 2.74e5,
            m_e: 1.0,
            c_e0: 1.0,
        }
    }

    /// Cell heat capacity $C = m c_p$ [J/K].
    pub fn heat_capacity(&self) -> f64 {
        (self.mass_kg * self.cp_j_per_kgk).max(1e-9)
    }

    /// Maximum available chemical reaction enthalpy [J] if all four stages react completely.
    pub fn total_chemical_energy_j(&self) -> f64 {
        self.h_sei * self.w_anode_kg * self.c_sei0
            + self.h_ne * self.w_anode_kg * self.c_ne0
            + self.h_pe * self.w_cathode_kg * (1.0 - self.alpha0)
            + self.h_e * self.w_electrolyte_kg * self.c_e0
    }

    /// Theoretical adiabatic temperature rise $\Delta T_{\text{ad}} = E_{\text{chem,tot}} / (m c_p)$ [K].
    pub fn adiabatic_temp_rise_k(&self) -> f64 {
        self.total_chemical_energy_j() / self.heat_capacity()
    }
}

/// Instantaneous state of a single 4-stage Li-ion cell.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct KineticsState {
    /// Cell temperature $T$ [K].
    pub temp_k: f64,
    /// Remaining SEI reactant fraction $c_{\text{sei}} \in [0, 1]$.
    pub c_sei: f64,
    /// Remaining intercalated anode reactant fraction $c_{\text{ne}} \in [0, 1]$.
    pub c_ne: f64,
    /// Dimensionless SEI film thickness $t_{\text{sei}}$.
    pub t_sei: f64,
    /// Cathode degree of conversion $\alpha \in [0, 1]$.
    pub alpha: f64,
    /// Remaining electrolyte fraction $c_e \in [0, 1]$.
    pub c_e: f64,
}

impl KineticsState {
    /// Initial state at `t0_k` [K] from `params`.
    pub fn initial(params: &KineticsParams, t0_k: f64) -> Self {
        Self {
            temp_k: t0_k,
            c_sei: params.c_sei0,
            c_ne: params.c_ne0,
            t_sei: params.t_sei0,
            alpha: params.alpha0,
            c_e: params.c_e0,
        }
    }

    /// Chemical enthalpy released so far [J] relative to `params` initial state.
    pub fn energy_released_j(&self, p: &KineticsParams) -> f64 {
        p.h_sei * p.w_anode_kg * (p.c_sei0 - self.c_sei).max(0.0)
            + p.h_ne * p.w_anode_kg * (p.c_ne0 - self.c_ne).max(0.0)
            + p.h_pe * p.w_cathode_kg * (self.alpha - p.alpha0).max(0.0)
            + p.h_e * p.w_electrolyte_kg * (p.c_e0 - self.c_e).max(0.0)
    }

    /// Remaining unreacted chemical enthalpy [J].
    pub fn energy_remaining_j(&self, p: &KineticsParams) -> f64 {
        (p.total_chemical_energy_j() - self.energy_released_j(p)).max(0.0)
    }
}

/// Per-stage instantaneous reaction heat release rates [W].
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct StageHeatRates {
    pub q_sei_w: f64,
    pub q_ne_w: f64,
    pub q_pe_w: f64,
    pub q_e_w: f64,
}

impl StageHeatRates {
    pub fn total_w(&self) -> f64 {
        self.q_sei_w + self.q_ne_w + self.q_pe_w + self.q_e_w
    }
}

/// Evaluates reaction rates `(r_sei, r_ne, r_pe, r_e)` [1/s] (all non-negative consumption/conversion
/// magnitudes) and per-stage heat release rates [W].
pub fn kinetics_rates(p: &KineticsParams, s: &KineticsState) -> ([f64; 4], StageHeatRates) {
    let t = s.temp_k.max(1.0);
    let arr = |a: f64, ea: f64| -> f64 {
        let arg = -ea / (R_UNIV * t);
        if arg < -700.0 {
            0.0
        } else {
            a * arg.exp()
        }
    };

    let r_sei = if s.c_sei > 1e-12 {
        arr(p.a_sei, p.ea_sei) * s.c_sei.powf(p.m_sei)
    } else {
        0.0
    };
    let r_ne = if s.c_ne > 1e-12 {
        let film = (-s.t_sei / p.t_sei_ref.max(1e-9)).clamp(-700.0, 0.0).exp();
        arr(p.a_ne, p.ea_ne) * film * s.c_ne
    } else {
        0.0
    };
    let r_pe = if s.alpha > 1e-12 && s.alpha < 1.0 - 1e-12 {
        arr(p.a_pe, p.ea_pe) * s.alpha.powf(p.m_pe1) * (1.0 - s.alpha).powf(p.m_pe2)
    } else {
        0.0
    };
    let r_e = if s.c_e > 1e-12 {
        arr(p.a_e, p.ea_e) * s.c_e.powf(p.m_e)
    } else {
        0.0
    };

    let q = StageHeatRates {
        q_sei_w: p.h_sei * p.w_anode_kg * r_sei,
        q_ne_w: p.h_ne * p.w_anode_kg * r_ne,
        q_pe_w: p.h_pe * p.w_cathode_kg * r_pe,
        q_e_w: p.h_e * p.w_electrolyte_kg * r_e,
    };
    ([r_sei, r_ne, r_pe, r_e], q)
}

/// Per-step diagnostics returned by [`step_kinetics_detailed`].
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct KineticsStepSummary {
    /// Time-averaged chemical reaction heat release rate over the step [W].
    pub q_chem_mean_w: f64,
    /// Time-averaged convective cooling rate over the step [W].
    pub q_cool_mean_w: f64,
    /// Maximum instantaneous chemical self-heating rate $(Q_{\text{chem}} / C)_{\max}$ across all
    /// adaptive internal substeps [K/s], ensuring coarse outer steps never miss sharp runaway spikes.
    pub peak_chem_rate_k_per_s: f64,
    /// Maximum cell temperature reached across all adaptive internal substeps [K].
    pub peak_temp_k: f64,
}

/// Advances `state` by `dt` [s] with external heating `q_ext_w` [W] and convective cooling
/// `h_a_w_per_k * (T - t_amb_k)` using conservative adaptive sub-stepping.
///
/// Exact energy conservation is preserved on every substep by computing the chemical heat
/// increment directly from the bounded species consumption $\Delta c_k$.
/// Returns `(q_chem_mean_w, q_cool_mean_w)` over the step. Use [`step_kinetics_detailed`] when
/// substep peak self-heating rates and peak temperatures are also needed.
pub fn step_kinetics(
    p: &KineticsParams,
    state: &mut KineticsState,
    dt: f64,
    q_ext_w: f64,
    h_a_w_per_k: f64,
    t_amb_k: f64,
) -> (f64, f64) {
    let s = step_kinetics_detailed(p, state, dt, q_ext_w, h_a_w_per_k, t_amb_k);
    (s.q_chem_mean_w, s.q_cool_mean_w)
}

/// Conservative adaptive substep integrator for the 4-stage Hatchard/Kim/Feng kinetics returning
/// both step-averaged powers and exact substep peak self-heating rate / peak temperature.
pub fn step_kinetics_detailed(
    p: &KineticsParams,
    state: &mut KineticsState,
    dt: f64,
    q_ext_w: f64,
    h_a_w_per_k: f64,
    t_amb_k: f64,
) -> KineticsStepSummary {
    if dt <= 0.0 {
        let (_, q0) = kinetics_rates(p, state);
        return KineticsStepSummary {
            q_chem_mean_w: 0.0,
            q_cool_mean_w: 0.0,
            peak_chem_rate_k_per_s: q0.total_w() / p.heat_capacity(),
            peak_temp_k: state.temp_k,
        };
    }
    let cap = p.heat_capacity();
    let mut rem = dt;
    let mut e_chem_step = 0.0;
    let mut e_cool_step = 0.0;
    let mut peak_chem_rate_k_per_s = 0.0_f64;
    let mut peak_temp_k = state.temp_k;

    let max_substeps = 200_000usize;
    let mut n_sub = 0usize;
    while rem > 1e-15 && n_sub < max_substeps {
        n_sub += 1;
        let ([r_sei, r_ne, r_pe, r_e], q0) = kinetics_rates(p, state);
        let q_cool0 = h_a_w_per_k * (state.temp_k - t_amb_k);
        let q_net0 = q0.total_w() + q_ext_w - q_cool0;
        let dtdt = (q_net0 / cap).abs();

        // Limit step so ΔT <= 0.5 K and each reactant changes by <= 2% of its remaining amount
        let mut h = rem;
        if dtdt > 1e-12 {
            h = h.min(0.5 / dtdt);
        }
        if r_sei > 1e-12 && state.c_sei > 1e-12 {
            h = h.min(0.02 * state.c_sei / r_sei);
        }
        if r_ne > 1e-12 && state.c_ne > 1e-12 {
            h = h.min(0.02 * state.c_ne / r_ne);
        }
        if r_pe > 1e-12 && (1.0 - state.alpha) > 1e-12 {
            h = h.min(0.02 * (1.0 - state.alpha) / r_pe);
        }
        if r_e > 1e-12 && state.c_e > 1e-12 {
            h = h.min(0.02 * state.c_e / r_e);
        }
        if h_a_w_per_k > 0.0 {
            h = h.min(0.25 * cap / h_a_w_per_k);
        }
        h = h.clamp(1e-9_f64.min(rem), rem);

        // Midpoint predictor for second-order accuracy
        let mut mid = *state;
        mid.c_sei = (state.c_sei - 0.5 * h * r_sei).clamp(0.0, 1.0);
        let d_ne_half = (0.5 * h * r_ne).min(state.c_ne);
        mid.c_ne = (state.c_ne - d_ne_half).clamp(0.0, 1.0);
        mid.t_sei = state.t_sei + d_ne_half;
        mid.alpha = (state.alpha + 0.5 * h * r_pe).clamp(0.0, 1.0);
        mid.c_e = (state.c_e - 0.5 * h * r_e).clamp(0.0, 1.0);
        mid.temp_k = (state.temp_k + 0.5 * h * q_net0 / cap).max(1.0);

        let ([rm_sei, rm_ne, rm_pe, rm_e], qm) = kinetics_rates(p, &mid);

        // Conservative bounded species deltas
        let dc_sei = (h * rm_sei).clamp(0.0, state.c_sei);
        let dc_ne = (h * rm_ne).clamp(0.0, state.c_ne);
        let d_alpha = (h * rm_pe).clamp(0.0, (1.0 - state.alpha).max(0.0));
        let dc_e = (h * rm_e).clamp(0.0, state.c_e);

        state.c_sei = (state.c_sei - dc_sei).max(0.0);
        state.c_ne = (state.c_ne - dc_ne).max(0.0);
        state.t_sei += dc_ne;
        state.alpha = (state.alpha + d_alpha).min(1.0);
        state.c_e = (state.c_e - dc_e).max(0.0);

        let de_chem = p.h_sei * p.w_anode_kg * dc_sei
            + p.h_ne * p.w_anode_kg * dc_ne
            + p.h_pe * p.w_cathode_kg * d_alpha
            + p.h_e * p.w_electrolyte_kg * dc_e;

        // Implicit trapezoidal linear cooling update (unconditionally stable & exact energy balance)
        let t_old = state.temp_k;
        let denom = cap + 0.5 * h * h_a_w_per_k;
        let t_new = (cap * t_old + de_chem + q_ext_w * h + h_a_w_per_k * h * (t_amb_k - 0.5 * t_old)) / denom;
        let t_new = t_new.max(1.0);
        let de_cool = h_a_w_per_k * (0.5 * (t_old + t_new) - t_amb_k) * h;

        peak_chem_rate_k_per_s = peak_chem_rate_k_per_s
            .max(q0.total_w() / cap)
            .max(qm.total_w() / cap)
            .max((de_chem / h) / cap);
        state.temp_k = t_new;
        peak_temp_k = peak_temp_k.max(t_new);
        e_chem_step += de_chem;
        e_cool_step += de_cool;
        rem -= h;
    }

    KineticsStepSummary {
        q_chem_mean_w: e_chem_step / dt,
        q_cool_mean_w: e_cool_step / dt,
        peak_chem_rate_k_per_s,
        peak_temp_k,
    }
}

/// Result of an adiabatic accelerating-rate calorimetry (ARC) verification run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArcResult {
    pub time_s: Vec<f64>,
    pub temp_k: Vec<f64>,
    pub dtdt_k_per_s: Vec<f64>,
    /// Onset temperature where $dT/dt \ge$ threshold (standard ARC: 0.02 K/min) [K].
    pub t_onset_k: Option<f64>,
    /// Time to thermal runaway ($dT/dt \ge 10\text{ K/s}$) [s].
    pub t_runaway_s: Option<f64>,
    /// Peak cell temperature [K].
    pub t_peak_k: f64,
    /// Peak self-heating rate $(dT/dt)_{\max}$ [K/s].
    pub peak_rate_k_per_s: f64,
    /// Total chemical enthalpy released [J].
    pub energy_released_j: f64,
    /// Sensible enthalpy gain $m c_p (T_{\text{final}} - T_0)$ [J].
    pub sensible_gain_j: f64,
    /// Relative adiabatic energy-balance residual $|E_{\text{sens}} - E_{\text{chem}}| / \max(E_{\text{chem}}, 1)$.
    pub energy_balance_rel_err: f64,
    pub final_state: KineticsState,
}

/// Simulates an adiabatic ARC test starting at `t0_k` [K] for `t_end_s` [s] with output step `dt_s` [s].
/// Standard ARC onset detection criterion is `onset_rate_k_per_min = 0.02` K/min.
pub fn simulate_arc(
    p: &KineticsParams,
    t0_k: f64,
    dt_s: f64,
    t_end_s: f64,
    onset_rate_k_per_min: f64,
) -> ArcResult {
    let mut state = KineticsState::initial(p, t0_k);
    let n_steps = ((t_end_s / dt_s).ceil().max(1.0)) as usize;
    let onset_k_per_s = onset_rate_k_per_min / 60.0;
    let cap = p.heat_capacity();

    let mut time_s = Vec::with_capacity(n_steps + 1);
    let mut temp_k = Vec::with_capacity(n_steps + 1);
    let mut dtdt_k_per_s = Vec::with_capacity(n_steps + 1);

    let (_, q0) = kinetics_rates(p, &state);
    let r0 = q0.total_w() / cap;
    time_s.push(0.0);
    temp_k.push(state.temp_k);
    dtdt_k_per_s.push(r0);

    let mut t_onset_k = if r0 >= onset_k_per_s { Some(state.temp_k) } else { None };
    let mut t_runaway_s = if r0 >= 10.0 { Some(0.0) } else { None };
    let mut t_peak_k = state.temp_k;
    let mut peak_rate_k_per_s = r0;

    for i in 1..=n_steps {
        let t_now = (i as f64 * dt_s).min(t_end_s);
        let h = t_now - time_s[i - 1];
        let step = step_kinetics_detailed(p, &mut state, h, 0.0, 0.0, t0_k);
        let (_, q_inst) = kinetics_rates(p, &state);
        let rate_inst = (q_inst.total_w() / cap)
            .max(step.q_chem_mean_w / cap)
            .max(step.peak_chem_rate_k_per_s);
        time_s.push(t_now);
        temp_k.push(state.temp_k);
        dtdt_k_per_s.push(rate_inst);
        if step.peak_temp_k > t_peak_k {
            t_peak_k = step.peak_temp_k;
        }
        if rate_inst > peak_rate_k_per_s {
            peak_rate_k_per_s = rate_inst;
        }
        if t_onset_k.is_none() && rate_inst >= onset_k_per_s {
            t_onset_k = Some(state.temp_k);
        }
        if t_runaway_s.is_none() && rate_inst >= 10.0 {
            t_runaway_s = Some(t_now);
        }
    }

    let energy_released_j = state.energy_released_j(p);
    let sensible_gain_j = cap * (state.temp_k - t0_k);
    let energy_balance_rel_err = (sensible_gain_j - energy_released_j).abs() / energy_released_j.max(1.0);

    ArcResult {
        time_s,
        temp_k,
        dtdt_k_per_s,
        t_onset_k,
        t_runaway_s,
        t_peak_k,
        peak_rate_k_per_s,
        energy_released_j,
        sensible_gain_j,
        energy_balance_rel_err,
        final_state: state,
    }
}

// -----------------------------------------------------------------------------------------------
// 2. Burst-disc cell vent model, vent gas species, ejecta heat & pack enclosure overpressure
// -----------------------------------------------------------------------------------------------

/// Representative Li-ion thermal runaway vent gas composition (mole fractions; sum normalized to 1).
/// Open literature reference: Golubkov et al. (2014), *RSC Advances* 4:3633–3642.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct VentGasComposition {
    pub x_co2: f64,
    pub x_co: f64,
    pub x_h2: f64,
    pub x_ch4: f64,
    pub x_c2h4: f64,
}

impl VentGasComposition {
    /// Typical NMC/graphite Li-ion cell vent gas composition (Golubkov et al. 2014).
    pub fn nmc_default() -> Self {
        Self { x_co2: 0.36, x_co: 0.28, x_h2: 0.22, x_ch4: 0.08, x_c2h4: 0.06 }
    }

    /// Typical LFP/graphite Li-ion cell vent gas composition (higher H2/CO2 ratio).
    pub fn lfp_default() -> Self {
        Self { x_co2: 0.45, x_co: 0.10, x_h2: 0.32, x_ch4: 0.07, x_c2h4: 0.06 }
    }

    fn normalized(&self) -> [f64; 5] {
        let s = (self.x_co2 + self.x_co + self.x_h2 + self.x_ch4 + self.x_c2h4).max(1e-12);
        [self.x_co2 / s, self.x_co / s, self.x_h2 / s, self.x_ch4 / s, self.x_c2h4 / s]
    }

    /// Mixture molar mass $M_{\text{mix}}$ [kg/mol].
    pub fn molar_mass_kg_per_mol(&self) -> f64 {
        let x = self.normalized();
        // CO2 44.01, CO 28.01, H2 2.016, CH4 16.04, C2H4 28.05 g/mol
        (x[0] * 44.01 + x[1] * 28.01 + x[2] * 2.016 + x[3] * 16.04 + x[4] * 28.05) * 1e-3
    }

    /// Mixture specific gas constant $R_{\text{mix}} = R_u / M_{\text{mix}}$ [J/(kg·K)].
    pub fn r_specific_j_per_kgk(&self) -> f64 {
        R_UNIV / self.molar_mass_kg_per_mol()
    }

    /// Approximate mixture specific heat $c_{p,g}$ [J/(kg·K)] at elevated vent temperatures (~600 K).
    pub fn cp_j_per_kgk(&self) -> f64 {
        let x = self.normalized();
        // Molar cp [J/(mol·K)] at ~600 K: CO2 47.3, CO 30.4, H2 29.3, CH4 52.2, C2H4 70.7
        let cp_mol = x[0] * 47.3 + x[1] * 30.4 + x[2] * 29.3 + x[3] * 52.2 + x[4] * 70.7;
        cp_mol / self.molar_mass_kg_per_mol()
    }

    /// Mixture heat-capacity ratio $\gamma = c_p / (c_p - R)$.
    pub fn gamma(&self) -> f64 {
        let cp = self.cp_j_per_kgk();
        let r = self.r_specific_j_per_kgk();
        (cp / (cp - r).max(1.0)).clamp(1.1, 1.67)
    }

    /// Combustible-gas Lower Flammability Limit in air [vol%] by Le Chatelier's mixing rule
    /// (treating CO2 as inert diluent; returns total vent gas vol% in air).
    /// Pure LFLs in air: CO 12.5%, H2 4.0%, CH4 5.0%, C2H4 2.7%.
    pub fn lfl_vol_pct(&self) -> f64 {
        let x = self.normalized();
        let denom = x[1] / 12.5 + x[2] / 4.0 + x[3] / 5.0 + x[4] / 2.7;
        if denom <= 1e-12 {
            100.0
        } else {
            (1.0 / denom).min(100.0)
        }
    }

    /// Cantera-compatible mole-fraction specification string for `gas_combustor` / `gas_volume`.
    pub fn cantera_mole_string(&self) -> String {
        let x = self.normalized();
        format!(
            "CO2:{:.4}, CO:{:.4}, H2:{:.4}, CH4:{:.4}, C2H4:{:.4}",
            x[0], x[1], x[2], x[3], x[4]
        )
    }
}

/// Compressible ideal-gas orifice mass flow rate [kg/s] from `(p_up, t_up)` to `p_dn`.
pub fn orifice_mass_flow(cd_area_m2: f64, p_up: f64, t_up: f64, p_dn: f64, r_gas: f64, gamma: f64) -> f64 {
    if cd_area_m2 <= 0.0 || p_up <= p_dn || p_up <= 0.0 || t_up <= 0.0 {
        return 0.0;
    }
    let pr = (p_dn / p_up).clamp(0.0, 1.0);
    let pr_crit = (2.0 / (gamma + 1.0)).powf(gamma / (gamma - 1.0));
    let psi = if pr <= pr_crit {
        (gamma * (2.0 / (gamma + 1.0)).powf((gamma + 1.0) / (gamma - 1.0))).sqrt()
    } else {
        let term = (pr.powf(2.0 / gamma) - pr.powf((gamma + 1.0) / gamma)).max(0.0);
        (2.0 * gamma / (gamma - 1.0) * term).sqrt()
    };
    cd_area_m2 * p_up * psi / (r_gas * t_up).sqrt()
}

/// Burst-disc cell vent and pack enclosure overpressure model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VentEnclosureSpec {
    /// Burst-disc opening temperature threshold $T_{\text{vent}}$ [K] (typically 400–430 K).
    pub t_vent_k: f64,
    /// Burst-disc opening pressure threshold $p_{\text{burst}}$ [Pa, abs] (typically 1.0–2.0 MPa).
    pub p_burst_pa: f64,
    /// Total vent gas mass released per runaway cell $m_{\text{vent,tot}}$ [kg] (typically 8–12 g / 18650).
    pub vent_mass_per_cell_kg: f64,
    /// Cell burst-disc effective discharge area $C_d A_{\text{vent}}$ [m²].
    pub cell_vent_cda_m2: f64,
    /// Characteristic internal gas temperature during venting [K].
    pub t_gas_vent_k: f64,
    /// Fraction of vent enthalpy impinging convectively onto an adjacent cell $f_{\text{imp}} \in [0, 1]$.
    pub ejecta_impingement_frac: f64,
    /// Plume radiation area $\varepsilon A_{\text{plume}} F_{\text{plume}}$ [m²].
    pub ejecta_rad_area_m2: f64,
    /// Vent gas species composition.
    pub gas: VentGasComposition,
    /// Pack enclosure free gas volume $V_{\text{pack}}$ [m³].
    pub pack_volume_m3: f64,
    /// Pack enclosure pressure-relief vent (PRV) effective area $C_d A_{\text{prv}}$ [m²].
    pub prv_cda_m2: f64,
    /// PRV cracking gauge overpressure $\Delta p_{\text{crack}}$ [Pa].
    pub prv_crack_dp_pa: f64,
    /// Enclosure wall heat-transfer conductance $h A_{\text{encl}}$ [W/K].
    pub encl_wall_ha_w_per_k: f64,
    /// Enclosure lid unsupported short span $b$ [m] (for clamped-plate rupture check).
    pub lid_span_m: f64,
    /// Enclosure lid wall thickness $t_{\text{wall}}$ [m].
    pub lid_thickness_m: f64,
    /// Enclosure material ultimate tensile strength $\sigma_{\text{ult}}$ [Pa] (Al 6061-T6 $\approx 310\text{ MPa}$).
    pub lid_ult_strength_pa: f64,
    /// Clamped-plate bending factor $\beta$ (0.308 square, 0.50 long strip; Timoshenko).
    pub lid_plate_beta: f64,
}

impl VentEnclosureSpec {
    /// Representative EV battery module enclosure (40 L free volume, 2 mm Al 6061-T6 lid, PRV).
    pub fn ev_module_default() -> Self {
        Self {
            t_vent_k: 413.15, // 140 °C
            p_burst_pa: 1.5e6,
            vent_mass_per_cell_kg: 0.009,
            cell_vent_cda_m2: 1.2e-5, // ~4.5 mm burst disc, Cd ~ 0.75
            t_gas_vent_k: 650.0,
            ejecta_impingement_frac: 0.04,
            ejecta_rad_area_m2: 1.5e-4,
            gas: VentGasComposition::nmc_default(),
            pack_volume_m3: 0.040,
            prv_cda_m2: 3.5e-4, // ~25 mm PRV, Cd ~ 0.7
            prv_crack_dp_pa: 15_000.0,
            encl_wall_ha_w_per_k: 25.0,
            lid_span_m: 0.35,
            lid_thickness_m: 0.0025,
            lid_ult_strength_pa: 310.0e6,
            lid_plate_beta: 0.308,
        }
    }

    /// Cell internal pressure estimate [Pa] from vapor pressure + thermal gas buildup prior to venting.
    pub fn cell_internal_pressure_pa(&self, temp_k: f64, reaction_progress: f64) -> f64 {
        let p_vap = P_ATM * (10.0 * (1.0 - 373.15 / temp_k.max(250.0))).exp().min(30.0);
        let p_gas = self.p_burst_pa * 1.4 * reaction_progress.clamp(0.0, 1.0);
        (P_ATM + p_vap + p_gas).max(P_ATM)
    }

    /// Ejecta convective + radiative heat transfer [W] from a venting cell at `t_vent_k` with
    /// mass flow `mdot_vent` [kg/s] onto a neighbor cell at `t_nbr_k` [K].
    pub fn ejecta_heat_to_neighbor_w(&self, mdot_vent: f64, t_vent_k: f64, t_nbr_k: f64) -> f64 {
        let cp = self.gas.cp_j_per_kgk();
        let q_conv = self.ejecta_impingement_frac * mdot_vent * cp * (t_vent_k - t_nbr_k).max(0.0);
        let q_rad = if mdot_vent > 1e-8 {
            self.ejecta_rad_area_m2 * SIGMA_SB * (t_vent_k.powi(4) - t_nbr_k.powi(4)).max(0.0)
        } else {
            0.0
        };
        q_conv + q_rad
    }

    /// Clamped-plate maximum bending stress [Pa] and shell rupture margin $\sigma_{\text{ult}} / \sigma_{\max}$
    /// at gauge overpressure `dp_pa` [Pa].
    pub fn shell_stress_and_margin(&self, dp_pa: f64) -> (f64, f64) {
        let dp = dp_pa.max(0.0);
        let ratio = self.lid_span_m / self.lid_thickness_m.max(1e-6);
        let sigma_max = self.lid_plate_beta * dp * ratio * ratio;
        let margin = if sigma_max > 1.0 {
            self.lid_ult_strength_pa / sigma_max
        } else {
            f64::INFINITY
        };
        (sigma_max, margin)
    }
}

/// Instantaneous 0D state of the battery pack enclosure gas volume.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PackVolumeState {
    pub pressure_pa: f64,
    /// Peak absolute pressure reached across all internal substeps [Pa].
    pub peak_pressure_pa: f64,
    pub temp_k: f64,
    pub total_mass_kg: f64,
    pub vent_gas_mass_kg: f64,
    /// Whether the pressure-relief valve (PRV) is currently open.
    pub prv_open: bool,
    /// Whether the PRV has opened at any point during the transient.
    pub prv_ever_opened: bool,
}

impl PackVolumeState {
    /// Initializes enclosure volume filled with ambient air at `t_amb_k` [K] and `P_ATM`.
    pub fn ambient(spec: &VentEnclosureSpec, t_amb_k: f64) -> Self {
        let r_air = 287.05;
        let m0 = P_ATM * spec.pack_volume_m3 / (r_air * t_amb_k.max(200.0));
        Self {
            pressure_pa: P_ATM,
            peak_pressure_pa: P_ATM,
            temp_k: t_amb_k,
            total_mass_kg: m0,
            vent_gas_mass_kg: 0.0,
            prv_open: false,
            prv_ever_opened: false,
        }
    }

    /// Mass fraction of combustible vent gas in the pack free volume.
    pub fn vent_gas_mass_frac(&self) -> f64 {
        (self.vent_gas_mass_kg / self.total_mass_kg.max(1e-12)).clamp(0.0, 1.0)
    }
}

/// Advances the 0D pack enclosure volume over `dt` [s] receiving vent mass flow `mdot_in` [kg/s]
/// at temperature `t_in_k` [K] with wall ambient `t_amb_k` [K].
///
/// The pressure-relief valve (PRV) opens at `spec.prv_crack_dp_pa` and reseats with physical
/// blowdown hysteresis below `0.75 * spec.prv_crack_dp_pa`. Substep peak pressure is recorded in
/// `vol.peak_pressure_pa` so mid-step spikes above the cracking threshold are never masked by
/// subsequent blowdown. Returns time-averaged PRV outflow [kg/s] over `dt`.
pub fn step_pack_volume(
    spec: &VentEnclosureSpec,
    vol: &mut PackVolumeState,
    dt: f64,
    mdot_in: f64,
    t_in_k: f64,
    t_amb_k: f64,
) -> f64 {
    if dt <= 0.0 {
        return 0.0;
    }
    let n_sub = ((dt / 0.005).ceil() as usize).clamp(1, 200);
    let h = dt / n_sub as f64;
    let r_air = 287.05;
    let cp_air = 1006.0;
    let r_vent = spec.gas.r_specific_j_per_kgk();
    let cp_vent = spec.gas.cp_j_per_kgk();
    let prv_reseat_dp = 0.75 * spec.prv_crack_dp_pa;

    let mut m_out_sum = 0.0;
    for _ in 0..n_sub {
        let y_v = vol.vent_gas_mass_frac();
        let r_mix = (1.0 - y_v) * r_air + y_v * r_vent;
        let cp_mix = (1.0 - y_v) * cp_air + y_v * cp_vent;
        let cv_mix = (cp_mix - r_mix).max(100.0);
        let gamma = (cp_mix / cv_mix).clamp(1.1, 1.5);

        vol.pressure_pa = vol.total_mass_kg * r_mix * vol.temp_k / spec.pack_volume_m3.max(1e-6);
        vol.peak_pressure_pa = vol.peak_pressure_pa.max(vol.pressure_pa);
        let dp = vol.pressure_pa - P_ATM;
        if dp >= spec.prv_crack_dp_pa {
            vol.prv_open = true;
            vol.prv_ever_opened = true;
        } else if dp <= prv_reseat_dp {
            vol.prv_open = false;
        }
        let mdot_out = if vol.prv_open && vol.pressure_pa > P_ATM {
            orifice_mass_flow(spec.prv_cda_m2, vol.pressure_pa, vol.temp_k, P_ATM, r_mix, gamma)
        } else {
            0.0
        };

        // First-law open-system balance: d(m cv T)/dt = mdot_in * cp_vent * T_in - mdot_out * cp_mix * T - hA * (T - T_amb)
        let u_old = vol.total_mass_kg * cv_mix * vol.temp_k;
        let q_wall = spec.encl_wall_ha_w_per_k * (vol.temp_k - t_amb_k);
        let du = (mdot_in * cp_vent * t_in_k - mdot_out * cp_mix * vol.temp_k - q_wall) * h;

        let dm_in = mdot_in * h;
        let dm_out = (mdot_out * h).min(0.5 * vol.total_mass_kg);
        let m_new = (vol.total_mass_kg + dm_in - dm_out).max(1e-6);
        let mv_new = (vol.vent_gas_mass_kg + dm_in - y_v * dm_out).clamp(0.0, m_new);

        let y_new = mv_new / m_new;
        let r_new = (1.0 - y_new) * r_air + y_new * r_vent;
        let cp_new = (1.0 - y_new) * cp_air + y_new * cp_vent;
        let cv_new = (cp_new - r_new).max(100.0);

        vol.total_mass_kg = m_new;
        vol.vent_gas_mass_kg = mv_new;
        vol.temp_k = ((u_old + du) / (m_new * cv_new)).clamp(200.0, 4000.0);
        vol.pressure_pa = m_new * r_new * vol.temp_k / spec.pack_volume_m3.max(1e-6);
        vol.peak_pressure_pa = vol.peak_pressure_pa.max(vol.pressure_pa);
        m_out_sum += dm_out;
    }
    m_out_sum / dt
}

// -----------------------------------------------------------------------------------------------
// 3. Mechanical crush-to-internal-short trigger
// -----------------------------------------------------------------------------------------------

/// Mechanical indentation / pole-impact crush-to-internal-short model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrushTriggerSpec {
    /// Cell thickness along crush direction $t_{\text{cell}}$ [m].
    pub cell_thickness_m: f64,
    /// Critical crush strain $\varepsilon_{\text{crit}} = \delta_{\text{crit}} / t_{\text{cell}}$ [-].
    pub critical_strain: f64,
    /// Power-law crush stiffness coefficient $C_{\text{crush}}$ in $F = C_{\text{crush}} \delta^{n_c}$ [N/m$^{n_c}$].
    pub crush_stiffness: f64,
    /// Power-law crush exponent $n_c$ (typically 1.5–2.5 for jelly-roll densification).
    pub crush_exponent: f64,
    /// Internal short-circuit resistance $R_{\text{isc}}$ at threshold [$\Omega$].
    pub r_isc_ohm: f64,
    /// Cell internal ohmic resistance $R_0$ [$\Omega$].
    pub r0_ohm: f64,
    /// Cell open-circuit voltage $V_{\text{oc}}$ [V].
    pub v_oc_v: f64,
    /// Available electrical energy stored in cell [J] (e.g. 3 Ah * 3.7 V * 3600 = 39.96 kJ).
    pub electrical_energy_j: f64,
    /// Breakdown temperature $T_{\text{breakdown}}$ [K] at which separator/tabs collapse and short opens.
    pub t_breakdown_k: f64,
}

impl CrushTriggerSpec {
    /// Representative 18650 / cylindrical Li-ion cell lateral indentation parameters
    /// (Sahraei et al. 2012, *J. Power Sources* 201:307; Greve & Fehrenbach 2012, *J. Power Sources* 214:377).
    pub fn cell_18650_default() -> Self {
        Self {
            cell_thickness_m: 0.018,
            critical_strain: 0.28, // ~5.04 mm indentation triggers separator failure
            crush_stiffness: 1.8e7,
            crush_exponent: 1.8,
            r_isc_ohm: 0.045,
            r0_ohm: 0.020,
            v_oc_v: 4.10,
            electrical_energy_j: 40_000.0,
            t_breakdown_k: 573.15, // 300 °C
        }
    }

    /// Critical indentation depth $\delta_{\text{crit}} = \varepsilon_{\text{crit}} t_{\text{cell}}$ [m].
    pub fn critical_indentation_m(&self) -> f64 {
        self.critical_strain * self.cell_thickness_m
    }

    /// Crush contact force $F(\delta) = C_{\text{crush}} \delta^{n_c}$ [N].
    pub fn crush_force_n(&self, indentation_m: f64) -> f64 {
        if indentation_m <= 0.0 {
            0.0
        } else {
            self.crush_stiffness * indentation_m.powf(self.crush_exponent)
        }
    }

    /// Critical crush force at onset of internal short [N].
    pub fn critical_force_n(&self) -> f64 {
        self.crush_force_n(self.critical_indentation_m())
    }

    /// Nominal crush strain $\varepsilon_c = \delta / t_{\text{cell}}$ [-].
    pub fn strain(&self, indentation_m: f64) -> f64 {
        (indentation_m / self.cell_thickness_m.max(1e-9)).max(0.0)
    }

    /// Returns `Some(r_isc_ohm)` when indentation meets or exceeds the failure threshold
    /// (resistance lowers slightly with deeper penetration beyond $\varepsilon_{\text{crit}}$).
    pub fn triggered_short_resistance(&self, indentation_m: f64) -> Option<f64> {
        let eps = self.strain(indentation_m);
        if eps < self.critical_strain {
            None
        } else {
            let excess = (eps - self.critical_strain) / self.critical_strain.max(1e-6);
            let r_eff = (self.r_isc_ohm / (1.0 + 0.5 * excess)).max(0.25 * self.r_isc_ohm);
            Some(r_eff)
        }
    }

    /// Internal short-circuit Joule heating power [W] deposited in the cell (both $R_0$ and $R_{\text{isc}}$
    /// lie inside the cell).
    pub fn short_power_w(&self, r_isc_ohm: f64) -> f64 {
        let r_tot = (self.r0_ohm + r_isc_ohm).max(1e-6);
        self.v_oc_v * self.v_oc_v / r_tot
    }
}

/// Outcome of a coupled crush-to-internal-short-to-runaway simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrushRunawayResult {
    pub peak_indentation_m: f64,
    pub peak_strain: f64,
    pub short_triggered: bool,
    pub r_isc_ohm: Option<f64>,
    pub peak_short_power_w: f64,
    pub runaway_triggered: bool,
    pub t_runaway_s: Option<f64>,
    pub t_peak_k: f64,
    pub time_s: Vec<f64>,
    pub temp_k: Vec<f64>,
}

/// Simulates mechanical indentation reaching `peak_indentation_m` [m] at $t = 0$, followed by
/// internal short-circuit Joule heating and 4-stage Hatchard/Kim/Feng thermal runaway kinetics.
pub fn simulate_crush_to_runaway(
    kinetics: &KineticsParams,
    crush: &CrushTriggerSpec,
    peak_indentation_m: f64,
    t0_k: f64,
    h_a_w_per_k: f64,
    dt_s: f64,
    t_end_s: f64,
) -> CrushRunawayResult {
    let r_isc = crush.triggered_short_resistance(peak_indentation_m);
    let mut state = KineticsState::initial(kinetics, t0_k);
    let mut rem_elec_j = crush.electrical_energy_j;
    let mut short_active = r_isc.is_some();
    let p_isc_nom = r_isc.map(|r| crush.short_power_w(r)).unwrap_or(0.0);

    let n_steps = ((t_end_s / dt_s).ceil().max(1.0)) as usize;
    let mut time_s = Vec::with_capacity(n_steps + 1);
    let mut temp_k = Vec::with_capacity(n_steps + 1);
    time_s.push(0.0);
    temp_k.push(state.temp_k);

    let mut t_peak_k = state.temp_k;
    let mut t_runaway_s = None;
    let cap = kinetics.heat_capacity();

    for i in 1..=n_steps {
        let t_now = (i as f64 * dt_s).min(t_end_s);
        let h = t_now - time_s[i - 1];
        if state.temp_k >= crush.t_breakdown_k || rem_elec_j <= 0.0 {
            short_active = false;
        }
        let q_isc = if short_active {
            let e_step = (p_isc_nom * h).min(rem_elec_j);
            rem_elec_j -= e_step;
            e_step / h.max(1e-12)
        } else {
            0.0
        };
        let step = step_kinetics_detailed(kinetics, &mut state, h, q_isc, h_a_w_per_k, t0_k);
        time_s.push(t_now);
        temp_k.push(state.temp_k);
        if step.peak_temp_k > t_peak_k {
            t_peak_k = step.peak_temp_k;
        }
        let chem_rate = (step.q_chem_mean_w / cap).max(step.peak_chem_rate_k_per_s);
        if t_runaway_s.is_none() && step.peak_temp_k >= 473.15 && chem_rate >= 5.0 {
            t_runaway_s = Some(t_now);
        }
    }

    CrushRunawayResult {
        peak_indentation_m,
        peak_strain: crush.strain(peak_indentation_m),
        short_triggered: r_isc.is_some(),
        r_isc_ohm: r_isc,
        peak_short_power_w: p_isc_nom,
        runaway_triggered: t_runaway_s.is_some(),
        t_runaway_s,
        t_peak_k,
        time_s,
        temp_k,
    }
}

// -----------------------------------------------------------------------------------------------
// 4. Multi-cell module propagation solver & UL 9540A evidence-pack helper
// -----------------------------------------------------------------------------------------------

/// Specification for a 1D row of `n_cells` Li-ion cells on a liquid cold plate inside a pack enclosure.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModulePropagationSpec {
    pub n_cells: usize,
    pub kinetics: KineticsParams,
    pub vent: VentEnclosureSpec,
    /// Cell-to-cell thermal contact resistance $R_{cc}$ [K/W] (touching ~1 K/W; spacer ~30–50 K/W).
    pub r_cell_to_cell_k_per_w: f64,
    /// Per-cell cold-plate heat-transfer conductance $h A_{\text{cp}}$ [W/K].
    pub cold_plate_ha_w_per_k: f64,
    /// Coolant / initial ambient temperature [K].
    pub t_coolant_k: f64,
    /// Initiating abuse power on cell 0 [W] until `t_trigger_end_s` (or breakdown temp).
    pub trigger_power_w: f64,
    pub trigger_duration_s: f64,
    /// Runaway detection criterion temperature [K] (default 473.15 K = 200 °C).
    pub tr_temp_k: f64,
    /// Runaway detection criterion self-heating rate [K/s] (default 1.0 K/s).
    pub tr_rate_k_per_s: f64,
}

impl ModulePropagationSpec {
    /// 6-cell 18650 EV module baseline (`h*A = 0.25 W/K` cold-plate cooling per cell, 250 W / 90 s
    /// initiating heater on cell 0 so cell 0 ignites robustly in both touching and spacer layouts).
    pub fn six_cell_module(r_cell_to_cell_k_per_w: f64) -> Self {
        Self {
            n_cells: 6,
            kinetics: KineticsParams::nmc_18650(),
            vent: VentEnclosureSpec::ev_module_default(),
            r_cell_to_cell_k_per_w,
            cold_plate_ha_w_per_k: 0.25,
            t_coolant_k: 298.15,
            trigger_power_w: 250.0,
            trigger_duration_s: 90.0,
            tr_temp_k: 473.15,
            tr_rate_k_per_s: 1.0,
        }
    }
}

/// Per-cell summary from a module propagation simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellPropagationSummary {
    pub cell_index: usize,
    pub peak_temp_k: f64,
    pub peak_rate_k_per_s: f64,
    pub runaway_time_s: Option<f64>,
    pub vent_time_s: Option<f64>,
    pub vented_mass_kg: f64,
}

/// Result of a multi-cell module propagation simulation with venting and pack enclosure pressure.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModulePropagationResult {
    pub cells: Vec<CellPropagationSummary>,
    /// Number of non-initiating cells that entered thermal runaway.
    pub propagating_cells: usize,
    /// Propagation delay from cell 0 to cell 1 [s], if cell 1 ran away.
    pub delay_1_to_2_s: Option<f64>,
    /// Peak enclosure gauge overpressure $\Delta p_{\max} = p_{\max} - p_{\text{atm}}$ [Pa].
    pub peak_overpressure_pa: f64,
    /// Peak enclosure lid bending stress [Pa].
    pub peak_lid_stress_pa: f64,
    /// Shell rupture safety margin $\sigma_{\text{ult}} / \sigma_{\max}$ [-].
    pub shell_rupture_margin: f64,
    /// Peak combustible vent-gas mass fraction inside the pack volume [-].
    pub peak_vent_gas_mass_frac: f64,
}

/// Simulates thermal runaway propagation along an N-cell row with Hatchard/Kim/Feng kinetics,
/// cell-to-cell conduction, cold-plate cooling, burst-disc venting, ejecta heating, and pack
/// enclosure overpressure.
pub fn simulate_module_propagation(
    spec: &ModulePropagationSpec,
    dt_s: f64,
    t_end_s: f64,
) -> ModulePropagationResult {
    let n = spec.n_cells.max(1);
    let mut states: Vec<KineticsState> = (0..n).map(|_| KineticsState::initial(&spec.kinetics, spec.t_coolant_k)).collect();
    let mut vented = vec![false; n];
    let mut vent_rem_mass = vec![spec.vent.vent_mass_per_cell_kg; n];
    let mut vent_time: Vec<Option<f64>> = vec![None; n];
    let mut peak_t = vec![spec.t_coolant_k; n];
    let mut peak_rate = vec![0.0_f64; n];
    let mut tr_time: Vec<Option<f64>> = vec![None; n];

    let mut vol = PackVolumeState::ambient(&spec.vent, spec.t_coolant_k);
    let mut peak_dp_pa = 0.0_f64;
    let mut peak_yv = 0.0_f64;

    let g_cc = if spec.r_cell_to_cell_k_per_w > 0.0 && spec.r_cell_to_cell_k_per_w.is_finite() {
        1.0 / spec.r_cell_to_cell_k_per_w
    } else {
        0.0
    };
    let cap = spec.kinetics.heat_capacity();
    let r_vent = spec.vent.gas.r_specific_j_per_kgk();
    let gamma_vent = spec.vent.gas.gamma();

    let n_steps = ((t_end_s / dt_s).ceil().max(1.0)) as usize;
    let mut t = 0.0;
    for _ in 0..n_steps {
        let h = dt_s.min((t_end_s - t).max(0.0));
        if h <= 0.0 {
            break;
        }
        let temps_prev: Vec<f64> = states.iter().map(|s| s.temp_k).collect();

        // Vent mass flows for each cell
        let mut mdot_cell = vec![0.0_f64; n];
        for i in 0..n {
            let prog = 1.0 - states[i].energy_remaining_j(&spec.kinetics) / spec.kinetics.total_chemical_energy_j().max(1.0);
            let p_cell = spec.vent.cell_internal_pressure_pa(temps_prev[i], prog);
            if !vented[i] && (temps_prev[i] >= spec.vent.t_vent_k || p_cell >= spec.vent.p_burst_pa) {
                vented[i] = true;
                vent_time[i] = Some(t);
            }
            if vented[i] && vent_rem_mass[i] > 1e-9 {
                let p_drive = (vol.pressure_pa + 3.0e5 * (vent_rem_mass[i] / spec.vent.vent_mass_per_cell_kg.max(1e-9))).max(p_cell);
                let t_gas = temps_prev[i].max(spec.vent.t_gas_vent_k);
                let mdot = orifice_mass_flow(spec.vent.cell_vent_cda_m2, p_drive, t_gas, vol.pressure_pa, r_vent, gamma_vent);
                let dm = (mdot * h).min(vent_rem_mass[i]);
                vent_rem_mass[i] -= dm;
                mdot_cell[i] = dm / h;
            }
        }

        // Advance each cell with conduction + ejecta + trigger power + cold plate
        for i in 0..n {
            let mut q_ext = 0.0;
            if i == 0 && t < spec.trigger_duration_s && temps_prev[0] < 573.15 {
                q_ext += spec.trigger_power_w;
            }
            if i > 0 {
                q_ext += g_cc * (temps_prev[i - 1] - temps_prev[i]);
                q_ext += spec.vent.ejecta_heat_to_neighbor_w(
                    mdot_cell[i - 1],
                    temps_prev[i - 1].max(spec.vent.t_gas_vent_k),
                    temps_prev[i],
                );
            }
            if i + 1 < n {
                q_ext += g_cc * (temps_prev[i + 1] - temps_prev[i]);
                q_ext += spec.vent.ejecta_heat_to_neighbor_w(
                    mdot_cell[i + 1],
                    temps_prev[i + 1].max(spec.vent.t_gas_vent_k),
                    temps_prev[i],
                );
            }
            let t_before = states[i].temp_k;
            let step = step_kinetics_detailed(&spec.kinetics, &mut states[i], h, q_ext, spec.cold_plate_ha_w_per_k, spec.t_coolant_k);
            let rate = ((states[i].temp_k - t_before) / h)
                .max(step.q_chem_mean_w / cap)
                .max(step.peak_chem_rate_k_per_s);
            if step.peak_temp_k > peak_t[i] {
                peak_t[i] = step.peak_temp_k;
            }
            if rate > peak_rate[i] {
                peak_rate[i] = rate;
            }
            if tr_time[i].is_none() && step.peak_temp_k >= spec.tr_temp_k && rate >= spec.tr_rate_k_per_s {
                tr_time[i] = Some(t + h);
            }
        }

        // Advance 0D pack enclosure volume
        let mdot_tot: f64 = mdot_cell.iter().sum();
        let t_in_weighted = if mdot_tot > 1e-12 {
            mdot_cell
                .iter()
                .enumerate()
                .map(|(i, &m)| m * temps_prev[i].max(spec.vent.t_gas_vent_k))
                .sum::<f64>()
                / mdot_tot
        } else {
            spec.vent.t_gas_vent_k
        };
        let _ = step_pack_volume(&spec.vent, &mut vol, h, mdot_tot, t_in_weighted, spec.t_coolant_k);
        peak_dp_pa = peak_dp_pa.max((vol.peak_pressure_pa - P_ATM).max(0.0));
        peak_yv = peak_yv.max(vol.vent_gas_mass_frac());

        t += h;
    }

    let cells: Vec<CellPropagationSummary> = (0..n)
        .map(|i| CellPropagationSummary {
            cell_index: i,
            peak_temp_k: peak_t[i],
            peak_rate_k_per_s: peak_rate[i],
            runaway_time_s: tr_time[i],
            vent_time_s: vent_time[i],
            vented_mass_kg: spec.vent.vent_mass_per_cell_kg - vent_rem_mass[i],
        })
        .collect();
    let propagating_cells = cells.iter().skip(1).filter(|c| c.runaway_time_s.is_some()).count();
    let delay_1_to_2_s = tr_time.first().copied().flatten().zip(tr_time.get(1).copied().flatten()).map(|(t1, t2)| (t2 - t1).max(0.0));
    let (peak_lid_stress_pa, shell_rupture_margin) = spec.vent.shell_stress_and_margin(peak_dp_pa);

    ModulePropagationResult {
        cells,
        propagating_cells,
        delay_1_to_2_s,
        peak_overpressure_pa: peak_dp_pa,
        peak_lid_stress_pa,
        shell_rupture_margin,
        peak_vent_gas_mass_frac: peak_yv,
    }
}

/// Builds a UL 9540A thermal-runaway propagation evidence-pack [`CheckReport`] from a
/// [`ModulePropagationResult`]. Uses "meets criterion" / "outside criterion" wording and carries
/// the standard V&V disclaimer (never regulatory certification).
pub fn ul9540a_evidence_report(
    res: &ModulePropagationResult,
    max_neighbor_temp_c: f64,
    min_shell_margin: f64,
) -> CheckReport {
    let mut rep = CheckReport::new(
        "ul9540a_module_safety",
        "EV Battery Module Thermal Runaway Propagation & Enclosure Safety Evidence Pack",
        "UL 9540A (design evaluation criteria)",
    );
    let prop_status = if res.propagating_cells == 0 { Status::Meets } else { Status::Outside };
    rep.items.push(item(
        "Non-initiating cells entering thermal runaway",
        prop_status,
        Some(res.propagating_cells as f64),
        "cells",
        "0 cells",
        if let Some(d) = res.delay_1_to_2_s {
            format!("cell 1 -> cell 2 propagation delay {:.1} s", d)
        } else {
            "runaway contained to initiating cell".to_string()
        },
    ));

    if let Some(worst_nbr_k) = res.cells.iter().skip(1).map(|c| c.peak_temp_k).reduce(f64::max) {
        let worst_nbr_c = worst_nbr_k - 273.15;
        let nbr_status = if worst_nbr_c <= max_neighbor_temp_c { Status::Meets } else { Status::Outside };
        rep.items.push(item(
            "Peak temperature of hottest adjacent cell",
            nbr_status,
            Some(worst_nbr_c),
            "°C",
            format!("<= {:.1} °C", max_neighbor_temp_c),
            "adjacent cell thermal margin",
        ));
    }

    let margin_status = if res.shell_rupture_margin >= min_shell_margin { Status::Meets } else { Status::Outside };
    rep.items.push(item(
        "Enclosure shell rupture safety margin",
        margin_status,
        Some(res.shell_rupture_margin),
        "-",
        format!(">= {:.2}", min_shell_margin),
        format!(
            "peak overpressure {:.1} kPa, lid bending stress {:.1} MPa",
            res.peak_overpressure_pa * 1e-3,
            res.peak_lid_stress_pa * 1e-6
        ),
    ));

    rep.items.push(item(
        "Peak vent gas mass fraction in enclosure",
        Status::Info,
        Some(res.peak_vent_gas_mass_frac),
        "-",
        "informational",
        "vent gas dilution inside pack free volume",
    ));

    rep.assumptions = vec![
        "Four-stage Arrhenius runaway kinetics (Hatchard et al. 2001; Kim et al. 2007; Feng et al. 2015).".into(),
        "0D pack enclosure overpressure with compressible PRV discharge and Timoshenko clamped-plate bending stress.".into(),
        DISCLAIMER.to_string(),
    ];

    let summary = if res.propagating_cells == 0 {
        format!(
            "No cell-to-cell propagation beyond initiating cell; enclosure rupture margin {:.2}.",
            res.shell_rupture_margin
        )
    } else {
        format!(
            "Propagation observed to {} adjacent cell(s); enclosure rupture margin {:.2}.",
            res.propagating_cells, res.shell_rupture_margin
        )
    };
    rep.finish(summary)
}
