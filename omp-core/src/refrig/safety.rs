//! 0D refrigerant leak-to-LFL (Lower Flammability Limit) room dispersion and IEC-style
//! charge-limit screening for flammable A3 / A2L / B2L refrigerants (R-290, R-600a, R-32,
//! R-454B, R-1234yf, R-1234ze(E), R-717).
//!
//! # Governing equations (SI units)
//!
//! ## 1. 0D Well-Mixed Room Mass Balance with Ventilation Decay
//! For a room of free volume $V$ [m³] ventilated at air-change rate $\text{ACH}$ [h⁻¹]
//! ($\lambda = \text{ACH} / 3600$ [s⁻¹]) receiving a refrigerant leak of mass $m_{\text{rel}}$ [kg]
//! at constant rate $\dot{m} = m_{\text{rel}} / t_{\text{leak}}$ over $0 \le t \le t_{\text{leak}}$:
//! $$V \frac{dC}{dt} = \dot{m}(t) - \lambda V C(t), \qquad C(0) = 0.$$
//! Exact analytic solution:
//! * During release ($0 \le t \le t_{\text{leak}}$):
//!   $$C(t) = \begin{cases}
//!     \dfrac{\dot{m}}{\lambda V}\bigl(1 - e^{-\lambda t}\bigr), & \lambda > 0, \\[6pt]
//!     \dfrac{\dot{m}\, t}{V}, & \lambda = 0.
//!   \end{cases}$$
//! * After release ($t > t_{\text{leak}}$), starting from peak $C_{\text{peak}} = C(t_{\text{leak}})$:
//!   $$C(t) = C_{\text{peak}}\, e^{-\lambda (t - t_{\text{leak}})}.$$
//! * Time after leak end to decay below threshold $C_{\text{safe}}$ (for $C_{\text{peak}} > C_{\text{safe}}$ and $\lambda > 0$):
//!   $$t_{\text{decay}} = \frac{1}{\lambda} \ln\!\left(\frac{C_{\text{peak}}}{C_{\text{safe}}}\right).$$
//!
//! ## 2. Stratified Floor-Layer Concentration Factor
//! Refrigerants heavier than air ($\rho_v > \rho_{\text{air}} \approx 1.18\text{ kg/m}^3$, such as
//! R-290, R-600a, R-32, R-454B, R-1234yf) tend to accumulate near the floor when mechanical
//! mixing is low. A stratified local concentration multiplier $k_{\text{strat}} \ge 1$ scales the
//! room-average concentration:
//! $$C_{\text{local}}(t) = k_{\text{strat}}\, C(t).$$
//! Lighter-than-air R-717 ($\rho_v \approx 0.70\text{ kg/m}^3$) rises toward the ceiling; its
//! default floor-layer factor is $1.0$ (or ceiling-layer stratification if specified).
//!
//! ## 3. Physics-Based Charge-Limit Screening
//! Two open engineering screening limits are reported (for design screening only, not a
//! regulatory certification or verbatim reproduction of copyrighted standards):
//! * **Dilution limit** at safety fraction $f_{\text{safe}}$ of LFL (typically $f_{\text{safe}} = 0.25$
//!   or $0.20$): $m_{\max,\text{dil}} = f_{\text{safe}} \cdot \text{LFL} \cdot V / k_{\text{strat}}$.
//! * **Buoyant plume release-height screening** (standard dimensional correlation used in
//!   flammable-refrigerant room-area screening for installation height $h_0$ [m] over floor area
//!   $A_{\text{floor}}$ [m²]):
//!   $$m_{\max,\text{plume}} = 2.5\, \text{LFL}^{1.25}\, h_0\, \sqrt{A_{\text{floor}}}.$$

use crate::attest::{checks::Status, DISCLAIMER};
use serde::{Deserialize, Serialize};

/// ASHRAE 34 / ISO 817 safety classification group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SafetyGroup {
    /// Lower toxicity, no flame propagation.
    A1,
    /// Lower toxicity, mildly flammable (low burning velocity).
    A2L,
    /// Lower toxicity, higher flammability (hydrocarbons).
    A3,
    /// Higher toxicity, mildly flammable (ammonia).
    B2L,
}

/// Open-literature flammability and vapor physical properties of a refrigerant (at 25 °C, 101.325 kPa).
#[derive(Clone, Copy, Debug, Serialize)]
pub struct RefrigerantSafetySpec {
    pub id: &'static str,
    pub name: &'static str,
    pub group: SafetyGroup,
    /// Molar mass $M$ [g/mol].
    pub molar_mass_g_per_mol: f64,
    /// Lower Flammability Limit in air [kg/m³].
    pub lfl_kg_per_m3: f64,
    /// Lower Flammability Limit in air [vol%].
    pub lfl_vol_pct: f64,
    /// Upper Flammability Limit in air [vol%].
    pub ufl_vol_pct: f64,
    /// Ideal-gas vapor density at 25 °C, 1 atm [kg/m³].
    pub vapor_density_25c_kg_m3: f64,
    /// 100-year Global Warming Potential (IPCC AR5/AR6 approximate value).
    pub gwp100: f64,
}

impl RefrigerantSafetySpec {
    /// Whether the refrigerant vapor is heavier than ambient air at 25 °C ($\rho_{\text{air}} \approx 1.184\text{ kg/m}^3$).
    pub fn heavier_than_air(&self) -> bool {
        self.vapor_density_25c_kg_m3 > 1.184
    }
}

/// Built-in open-literature flammability table for low-GWP and natural refrigerants.
pub const SAFETY_SPECS: &[RefrigerantSafetySpec] = &[
    RefrigerantSafetySpec {
        id: "R290",
        name: "R-290 (propane)",
        group: SafetyGroup::A3,
        molar_mass_g_per_mol: 44.10,
        lfl_kg_per_m3: 0.038,
        lfl_vol_pct: 2.1,
        ufl_vol_pct: 9.5,
        vapor_density_25c_kg_m3: 1.80,
        gwp100: 3.0,
    },
    RefrigerantSafetySpec {
        id: "R600a",
        name: "R-600a (isobutane)",
        group: SafetyGroup::A3,
        molar_mass_g_per_mol: 58.12,
        lfl_kg_per_m3: 0.043,
        lfl_vol_pct: 1.8,
        ufl_vol_pct: 8.4,
        vapor_density_25c_kg_m3: 2.38,
        gwp100: 3.0,
    },
    RefrigerantSafetySpec {
        id: "R32",
        name: "R-32 (difluoromethane)",
        group: SafetyGroup::A2L,
        molar_mass_g_per_mol: 52.02,
        lfl_kg_per_m3: 0.307,
        lfl_vol_pct: 14.4,
        ufl_vol_pct: 29.3,
        vapor_density_25c_kg_m3: 2.13,
        gwp100: 675.0,
    },
    RefrigerantSafetySpec {
        id: "R454B",
        name: "R-454B (R-32/R-1234yf)",
        group: SafetyGroup::A2L,
        molar_mass_g_per_mol: 62.60,
        lfl_kg_per_m3: 0.296,
        lfl_vol_pct: 11.5,
        ufl_vol_pct: 22.0,
        vapor_density_25c_kg_m3: 2.56,
        gwp100: 466.0,
    },
    RefrigerantSafetySpec {
        id: "R1234yf",
        name: "R-1234yf",
        group: SafetyGroup::A2L,
        molar_mass_g_per_mol: 114.04,
        lfl_kg_per_m3: 0.289,
        lfl_vol_pct: 6.2,
        ufl_vol_pct: 12.3,
        vapor_density_25c_kg_m3: 4.66,
        gwp100: 1.0,
    },
    RefrigerantSafetySpec {
        id: "R1234ze(E)",
        name: "R-1234ze(E)",
        group: SafetyGroup::A2L,
        molar_mass_g_per_mol: 114.04,
        lfl_kg_per_m3: 0.303,
        lfl_vol_pct: 6.5,
        ufl_vol_pct: 12.5,
        vapor_density_25c_kg_m3: 4.66,
        gwp100: 1.0,
    },
    RefrigerantSafetySpec {
        id: "R717",
        name: "R-717 (ammonia)",
        group: SafetyGroup::B2L,
        molar_mass_g_per_mol: 17.03,
        lfl_kg_per_m3: 0.116,
        lfl_vol_pct: 15.0,
        ufl_vol_pct: 28.0,
        vapor_density_25c_kg_m3: 0.70,
        gwp100: 0.0,
    },
];

/// Looks up a built-in [`RefrigerantSafetySpec`] by id (e.g. `"R290"`, `"R-290"`, `"R32"`, `"R-454B"`, `"R717"`).
pub fn lookup_refrigerant(name_or_id: &str) -> Option<RefrigerantSafetySpec> {
    let norm: String = name_or_id
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .collect::<String>()
        .to_ascii_lowercase();
    SAFETY_SPECS.iter().copied().find(|s| {
        let sid: String = s.id.chars().filter(|c| *c != '-').collect::<String>().to_ascii_lowercase();
        let sname = s.name.to_ascii_lowercase();
        norm == sid || sname.contains(&norm) || norm.starts_with(&sid)
    })
}

/// Specification of a 0D indoor refrigerant leak dispersion & charge screening scenario.
#[derive(Clone, Debug, Serialize)]
pub struct LeakScenario {
    pub refrigerant: RefrigerantSafetySpec,
    /// Total refrigerant mass released $m_{\text{rel}}$ [kg].
    pub charge_released_kg: f64,
    /// Release duration $t_{\text{leak}}$ [s] (e.g. 240 s for 4-minute rapid leak screening).
    pub leak_duration_s: f64,
    /// Room floor area $A_{\text{floor}}$ [m²].
    pub floor_area_m2: f64,
    /// Room ceiling height $H_{\text{room}}$ [m].
    pub room_height_m: f64,
    /// Equipment / release height above floor $h_0$ [m] (e.g. 0.6 m floor-mounted, 1.8 m wall-mounted).
    pub release_height_m: f64,
    /// Room mechanical / natural ventilation rate [air changes per hour, h⁻¹].
    pub ach: f64,
    /// Optional explicit floor-layer stratification concentration multiplier $k_{\text{strat}} \ge 1$.
    /// When `None`, estimated from vapor density ratio and release height.
    pub stratification_override: Option<f64>,
    /// Design safety threshold as a fraction of LFL (typically 0.25 for 25% LFL).
    pub lfl_safety_fraction: f64,
}

impl LeakScenario {
    /// Typical residential utility-room R-290 indoor leak scenario (150 g charge, 12 m² × 2.5 m room, 0.5 ACH).
    pub fn r290_utility_room(charge_kg: f64, floor_area_m2: f64, ach: f64) -> Self {
        Self {
            refrigerant: lookup_refrigerant("R290").expect("R290 built in"),
            charge_released_kg: charge_kg,
            leak_duration_s: 240.0,
            floor_area_m2,
            room_height_m: 2.5,
            release_height_m: 0.6,
            ach,
            stratification_override: None,
            lfl_safety_fraction: 0.25,
        }
    }

    /// Room volume $V = A_{\text{floor}} H_{\text{room}}$ [m³].
    pub fn room_volume_m3(&self) -> f64 {
        (self.floor_area_m2 * self.room_height_m).max(1e-6)
    }

    /// Ventilation decay constant $\lambda = \text{ACH} / 3600$ [s⁻¹].
    pub fn lambda_per_s(&self) -> f64 {
        self.ach.max(0.0) / 3600.0
    }

    /// Effective stratified floor-layer concentration multiplier $k_{\text{strat}} \ge 1$.
    /// Heavier-than-air refrigerants released low in a poorly ventilated room stratify near the floor;
    /// higher release heights and stronger ventilation reduce stratification toward 1.0.
    pub fn stratification_factor(&self) -> f64 {
        if let Some(k) = self.stratification_override {
            return k.max(1.0);
        }
        if !self.refrigerant.heavier_than_air() {
            return 1.0;
        }
        let h_room = self.room_height_m.max(0.5);
        let h_rel = self.release_height_m.clamp(0.1, h_room);
        let rho_ratio = (self.refrigerant.vapor_density_25c_kg_m3 / 1.184).max(1.0);
        // Mixing attenuation with ventilation ACH and release height fraction
        let height_factor = 1.0 - 0.5 * (h_rel / h_room);
        let vent_atten = 1.0 / (1.0 + 0.35 * self.ach.max(0.0));
        let k = 1.0 + (rho_ratio - 1.0).min(2.5) * height_factor * vent_atten;
        k.clamp(1.0, 4.0)
    }

    /// Exact analytic well-mixed room concentration $C(t)$ [kg/m³] at time `t_s` [s].
    pub fn well_mixed_conc_at(&self, t_s: f64) -> f64 {
        if t_s <= 0.0 || self.charge_released_kg <= 0.0 {
            return 0.0;
        }
        let v = self.room_volume_m3();
        let lam = self.lambda_per_s();
        let t_leak = self.leak_duration_s.max(1e-6);
        let mdot = self.charge_released_kg / t_leak;

        let c_peak = if lam > 1e-12 {
            (mdot / (lam * v)) * (1.0 - (-lam * t_leak).exp())
        } else {
            self.charge_released_kg / v
        };

        if t_s <= t_leak {
            if lam > 1e-12 {
                (mdot / (lam * v)) * (1.0 - (-lam * t_s).exp())
            } else {
                mdot * t_s / v
            }
        } else {
            c_peak * (-lam * (t_s - t_leak)).exp()
        }
    }

    /// Exact analytic stratified local (floor-layer) concentration $C_{\text{local}}(t) = k_{\text{strat}} C(t)$ [kg/m³].
    pub fn local_conc_at(&self, t_s: f64) -> f64 {
        self.stratification_factor() * self.well_mixed_conc_at(t_s)
    }
}

/// Complete 0D leak dispersion and IEC-style charge-limit screening result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LeakScreeningResult {
    pub refrigerant_id: String,
    pub safety_group: SafetyGroup,
    pub room_volume_m3: f64,
    pub stratification_factor: f64,
    /// Peak well-mixed room concentration [kg/m³].
    pub peak_well_mixed_kg_m3: f64,
    /// Peak stratified local concentration [kg/m³].
    pub peak_local_kg_m3: f64,
    /// Peak stratified concentration as a fraction of LFL (`peak_local / LFL`).
    pub peak_lfl_fraction: f64,
    /// Time [s] after release end for local concentration to decay below `lfl_safety_fraction * LFL`
    /// (`Some(0.0)` if never exceeded; `None` if ACH = 0 and threshold exceeded).
    pub decay_time_to_safe_s: Option<f64>,
    /// Unventilated dilution charge limit $m_{\max,\text{dil}}$ [kg] at `lfl_safety_fraction * LFL`.
    pub dilution_charge_limit_kg: f64,
    /// Buoyant plume release-height screening charge limit $2.5\,\text{LFL}^{1.25}\,h_0\sqrt{A}$ [kg].
    pub plume_charge_limit_kg: f64,
    /// Criterion status (`Status::Meets` when `peak_lfl_fraction <= lfl_safety_fraction`, else `Status::Outside`).
    pub status: Status,
    /// Standard V&V disclaimer (screening tool only, not regulatory certification).
    pub disclaimer: String,
}

/// Evaluates the 0D leak-to-LFL peak concentration, ventilation decay time, and charge-limit
/// screening criteria for `scenario`.
pub fn screen_leak_scenario(scenario: &LeakScenario) -> LeakScreeningResult {
    let v = scenario.room_volume_m3();
    let k_strat = scenario.stratification_factor();
    let t_leak = scenario.leak_duration_s.max(1e-6);
    let lam = scenario.lambda_per_s();
    let lfl = scenario.refrigerant.lfl_kg_per_m3.max(1e-6);
    let f_safe = scenario.lfl_safety_fraction.clamp(0.05, 1.0);

    let peak_wm = scenario.well_mixed_conc_at(t_leak);
    let peak_local = k_strat * peak_wm;
    let peak_lfl_fraction = peak_local / lfl;

    let c_safe = f_safe * lfl;
    let decay_time_to_safe_s = if peak_local <= c_safe {
        Some(0.0)
    } else if lam > 1e-12 {
        Some((peak_local / c_safe).ln() / lam)
    } else {
        None
    };

    let dilution_charge_limit_kg = f_safe * lfl * v / k_strat;
    let plume_charge_limit_kg =
        2.5 * lfl.powf(1.25) * scenario.release_height_m.max(0.1) * scenario.floor_area_m2.max(0.1).sqrt();

    let status = if peak_lfl_fraction <= f_safe {
        Status::Meets
    } else {
        Status::Outside
    };

    LeakScreeningResult {
        refrigerant_id: scenario.refrigerant.id.to_string(),
        safety_group: scenario.refrigerant.group,
        room_volume_m3: v,
        stratification_factor: k_strat,
        peak_well_mixed_kg_m3: peak_wm,
        peak_local_kg_m3: peak_local,
        peak_lfl_fraction,
        decay_time_to_safe_s,
        dilution_charge_limit_kg,
        plume_charge_limit_kg,
        status,
        disclaimer: DISCLAIMER.to_string(),
    }
}

/// Samples the analytic leak dispersion trajectory `(time_s, well_mixed_kg_m3, local_kg_m3, lfl_fraction)`
/// from `0` to `t_end_s` with step `dt_s`.
pub fn sample_leak_trajectory(scenario: &LeakScenario, dt_s: f64, t_end_s: f64) -> Vec<(f64, f64, f64, f64)> {
    let dt = dt_s.max(0.1);
    let n = ((t_end_s / dt).ceil() as usize).max(1);
    let lfl = scenario.refrigerant.lfl_kg_per_m3.max(1e-6);
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let t = (i as f64 * dt).min(t_end_s);
        let c_wm = scenario.well_mixed_conc_at(t);
        let c_loc = scenario.local_conc_at(t);
        out.push((t, c_wm, c_loc, c_loc / lfl));
    }
    out
}
