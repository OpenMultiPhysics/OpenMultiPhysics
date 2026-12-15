//! Stirred baffled pharmaceutical bioreactor correlations and jacket conjugate heat transfer:
//! * Impeller power number $N_p(\mathrm{Re})$ bridging laminar, transitional, and turbulent regimes
//!   (Rushton 1950; Nagata 1975);
//! * Michel–Miller (1962) gassed power draw $P_g$, volumetric power $P/V$, Kolmogorov microscale
//!   $\eta_K$ and shear stress;
//! * Grenville–Nienow $\theta_{95}$ blend/mixing time;
//! * van 't Riet (1979) coalescing and non-coalescing $k_L a$ gas–liquid oxygen transfer;
//! * Transient dissolved-oxygen and cooling-jacket energy balance ODE.
//!
//! All quantities use SI units (m, s, kg, Pa·s, W, K).

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Standard pharma bioreactor impeller geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImpellerType {
    /// Standard 6-blade Rushton disc turbine ($N_{p,\infty} \approx 5.0$).
    Rushton6Blade,
    /// 4-blade 45° pitched-blade turbine ($N_{p,\infty} \approx 1.3$).
    PitchedBlade45,
    /// 3-blade low-shear marine hydrofoil ($N_{p,\infty} \approx 0.35$).
    MarineHydrofoil,
}

/// Broth coalescence behavior for van 't Riet (1979) mass transfer correlation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MediaCoalescence {
    /// Clean water / coalescing liquid: $k_L a = 0.026 (P_g/V)^{0.4} u_s^{0.5}$.
    Coalescing,
    /// Electrolyte / fermentation broth: $k_L a = 0.002 (P_g/V)^{0.7} u_s^{0.2}$.
    NonCoalescing,
}

/// Bioreactor geometry, fluid, aeration, and jacket parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BioreactorSpec {
    pub impeller: ImpellerType,
    pub coalescence: MediaCoalescence,
    /// Tank inner diameter $T$ [m].
    pub tank_diameter_m: f64,
    /// Impeller diameter $D$ [m].
    pub impeller_diameter_m: f64,
    /// Liquid working fill height $H$ [m].
    pub liquid_height_m: f64,
    /// Impeller rotational speed [rpm].
    pub speed_rpm: f64,
    /// Broth density $\rho$ [kg/m³].
    pub density_kg_m3: f64,
    /// Broth dynamic viscosity $\mu$ [Pa·s].
    pub viscosity_pa_s: f64,
    /// Broth specific heat $c_p$ [J/(kg·K)].
    pub cp_j_kgk: f64,
    /// Volumetric gas sparging flow rate $Q_g$ [m³/s] (0.0 for ungassed).
    pub gas_flow_m3_s: f64,
    /// Dissolved oxygen saturation concentration $C_{O2}^*$ [kg/m³] (≈ 7.5e-3 kg/m³ for air/water at 37 °C).
    pub c_o2_sat_kg_m3: f64,
    /// Metabolic volumetric heat release $Q_{\text{met}}$ [W].
    pub metabolic_heat_w: f64,
    /// Volumetric oxygen uptake rate $\text{OUR}$ [kg/(m³·s)].
    pub our_kg_m3_s: f64,
    /// Cooling jacket overall $U A$ [W/K].
    pub jacket_ua_w_k: f64,
    /// Jacket coolant mass [kg], specific heat [J/(kg·K)], mass flow [kg/s], and inlet temp [K].
    pub jacket_mass_kg: f64,
    pub jacket_cp_j_kgk: f64,
    pub jacket_mdot_kg_s: f64,
    pub jacket_t_in_k: f64,
}

impl Default for BioreactorSpec {
    fn default() -> Self {
        Self {
            impeller: ImpellerType::Rushton6Blade,
            coalescence: MediaCoalescence::NonCoalescing,
            tank_diameter_m: 1.0,
            impeller_diameter_m: 0.333,
            liquid_height_m: 1.0,
            speed_rpm: 180.0,
            density_kg_m3: 1010.0,
            viscosity_pa_s: 1.5e-3,
            cp_j_kgk: 4120.0,
            gas_flow_m3_s: 0.013, // ~1 vvm for ~0.785 m³
            c_o2_sat_kg_m3: 7.2e-3,
            metabolic_heat_w: 850.0,
            our_kg_m3_s: 2.0e-4,
            jacket_ua_w_k: 950.0,
            jacket_mass_kg: 45.0,
            jacket_cp_j_kgk: 4180.0,
            jacket_mdot_kg_s: 0.4,
            jacket_t_in_k: 293.15,
        }
    }
}

/// Baffled stirred-vessel power number $N_p(\mathrm{Re})$ bridging laminar ($K_L/\mathrm{Re}$)
/// and turbulent asymptote ($N_{p,\infty}$) regimes.
#[inline]
pub fn power_number_baffled(impeller: ImpellerType, reynolds: f64) -> f64 {
    let re = reynolds.max(1e-3);
    let (kl, np_inf, re_t) = match impeller {
        ImpellerType::Rushton6Blade => (70.0, 5.0, 220.0),
        ImpellerType::PitchedBlade45 => (45.0, 1.3, 180.0),
        ImpellerType::MarineHydrofoil => (35.0, 0.35, 160.0),
    };
    kl / re + np_inf * (re / (re + re_t))
}

/// Steady hydrodynamic, turbulence, mixing, and mass-transfer metrics of a stirred bioreactor.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BioreactorHydroMetrics {
    pub working_volume_m3: f64,
    pub reynolds: f64,
    pub power_number: f64,
    pub ungassed_power_w: f64,
    pub gassed_power_w: f64,
    pub shaft_torque_nm: f64,
    pub power_per_volume_w_m3: f64,
    /// Volume-averaged turbulent dissipation rate $\bar{\varepsilon} = P_g / (\rho V)$ [W/kg].
    pub epsilon_avg_w_kg: f64,
    /// Local impeller-zone peak dissipation rate $\varepsilon_{\max}$ [W/kg].
    pub epsilon_max_w_kg: f64,
    /// Volume-averaged Kolmogorov microscale $\eta_K = (\nu^3 / \bar{\varepsilon})^{1/4}$ [m].
    pub kolmogorov_eta_m: f64,
    /// Impeller-zone minimum Kolmogorov microscale [m].
    pub kolmogorov_min_eta_m: f64,
    /// Impeller-zone maximum Kolmogorov turbulent shear stress $\tau_{\max} = \mu \sqrt{\varepsilon_{\max}/\nu}$ [Pa].
    pub max_shear_stress_pa: f64,
    /// Turbulent 95% blend time $\theta_{95} = 5.20 / (N N_p^{1/3}) (T/D)^2$ [s] (Grenville 1992 / Nienow 1997).
    pub mixing_time_95_s: f64,
    /// Superficial gas velocity $u_s = Q_g / A_{\text{tank}}$ [m/s].
    pub superficial_gas_vel_m_s: f64,
    /// Gas–liquid volumetric mass transfer coefficient $k_L a$ [1/s] (van 't Riet 1979).
    pub k_l_a_1_s: f64,
    /// Maximum oxygen transfer rate $\text{OTR}_{\max} = k_L a \, C_{O2}^*$ [kg/(m³·s)].
    pub otr_max_kg_m3_s: f64,
}

/// Evaluates stirred bioreactor power, Kolmogorov scale, blend time, and van 't Riet $k_L a$.
pub fn evaluate_bioreactor_steady(spec: &BioreactorSpec) -> BioreactorHydroMetrics {
    let t_d = spec.tank_diameter_m.max(1e-3);
    let d_i = spec.impeller_diameter_m.clamp(0.05 * t_d, 0.95 * t_d);
    let h_l = spec.liquid_height_m.max(1e-3);
    let area = 0.25 * PI * t_d * t_d;
    let vol = area * h_l;
    let n_rps = spec.speed_rpm.abs() / 60.0;
    let omega = 2.0 * PI * n_rps;
    let rho = spec.density_kg_m3.max(1.0);
    let mu = spec.viscosity_pa_s.max(1e-7);
    let nu = mu / rho;

    let re = rho * n_rps * d_i * d_i / mu;
    let np = power_number_baffled(spec.impeller, re);
    let p0 = np * rho * n_rps.powi(3) * d_i.powi(5);

    // Michel & Miller (1962) gassed power reduction: P_g = 0.72 * (P0^2 * N * D^3 / Q^0.56)^0.45
    let pg = if spec.gas_flow_m3_s > 1e-12 && p0 > 0.0 && n_rps > 0.0 {
        let arg = (p0 * p0 * n_rps * d_i.powi(3)) / spec.gas_flow_m3_s.powf(0.56);
        (0.72 * arg.powf(0.45)).min(p0)
    } else {
        p0
    };

    let torque = if omega > 1e-9 { pg / omega } else { 0.0 };
    let pv = pg / vol;
    let eps_avg = pg / (rho * vol);
    let peak_factor = match spec.impeller {
        ImpellerType::Rushton6Blade => 15.0,
        ImpellerType::PitchedBlade45 => 7.0,
        ImpellerType::MarineHydrofoil => 4.0,
    };
    let eps_max = peak_factor * eps_avg;
    let eta_avg = if eps_avg > 1e-18 { (nu.powi(3) / eps_avg).powf(0.25) } else { f64::INFINITY };
    let eta_min = if eps_max > 1e-18 { (nu.powi(3) / eps_max).powf(0.25) } else { f64::INFINITY };
    let tau_max = mu * (eps_max / nu).sqrt();

    let theta_95 = if n_rps > 1e-9 {
        (5.20 / (n_rps * np.cbrt())) * (t_d / d_i).powi(2)
    } else {
        f64::INFINITY
    };

    let u_s = spec.gas_flow_m3_s.max(0.0) / area;
    let k_l_a = if u_s > 0.0 && pv > 0.0 {
        match spec.coalescence {
            MediaCoalescence::Coalescing => 0.026 * pv.powf(0.4) * u_s.powf(0.5),
            MediaCoalescence::NonCoalescing => 0.002 * pv.powf(0.7) * u_s.powf(0.2),
        }
    } else {
        0.0
    };

    BioreactorHydroMetrics {
        working_volume_m3: vol,
        reynolds: re,
        power_number: np,
        ungassed_power_w: p0,
        gassed_power_w: pg,
        shaft_torque_nm: torque,
        power_per_volume_w_m3: pv,
        epsilon_avg_w_kg: eps_avg,
        epsilon_max_w_kg: eps_max,
        kolmogorov_eta_m: eta_avg,
        kolmogorov_min_eta_m: eta_min,
        max_shear_stress_pa: tau_max,
        mixing_time_95_s: theta_95,
        superficial_gas_vel_m_s: u_s,
        k_l_a_1_s: k_l_a,
        otr_max_kg_m3_s: k_l_a * spec.c_o2_sat_kg_m3,
    }
}

/// Transient sample of bioreactor thermal and dissolved-oxygen state.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BioreactorChtSample {
    pub time_s: f64,
    pub t_broth_k: f64,
    pub t_jacket_k: f64,
    pub c_o2_kg_m3: f64,
    pub do_percent_sat: f64,
    pub q_jacket_w: f64,
}

/// Integrates broth energy balance, cooling-jacket thermal balance, and dissolved-oxygen ODE via RK4.
pub fn simulate_bioreactor_cht(
    spec: &BioreactorSpec,
    t_broth0_k: f64,
    t_jacket0_k: f64,
    c_o2_0_kg_m3: f64,
    duration_s: f64,
    dt_s: f64,
) -> Vec<BioreactorChtSample> {
    let m = evaluate_bioreactor_steady(spec);
    let c_b = (spec.density_kg_m3 * m.working_volume_m3 * spec.cp_j_kgk).max(1.0);
    let c_j = (spec.jacket_mass_kg * spec.jacket_cp_j_kgk).max(1.0);
    let q_gen = m.gassed_power_w + spec.metabolic_heat_w;
    let ua = spec.jacket_ua_w_k.max(0.0);
    let cap_flow = (spec.jacket_mdot_kg_s * spec.jacket_cp_j_kgk).max(0.0);

    let dt = dt_s.max(1e-3);
    let n_steps = (duration_s / dt).round().max(1.0) as usize;
    let mut tb = t_broth0_k;
    let mut tj = t_jacket0_k;
    let mut co2 = c_o2_0_kg_m3.clamp(0.0, spec.c_o2_sat_kg_m3);

    let mut out = Vec::with_capacity(n_steps + 1);
    out.push(BioreactorChtSample {
        time_s: 0.0,
        t_broth_k: tb,
        t_jacket_k: tj,
        c_o2_kg_m3: co2,
        do_percent_sat: 100.0 * co2 / spec.c_o2_sat_kg_m3.max(1e-9),
        q_jacket_w: ua * (tb - tj),
    });

    let rhs = |tb_s: f64, tj_s: f64, c_s: f64| -> (f64, f64, f64) {
        let q_ex = ua * (tb_s - tj_s);
        let dtb = (q_gen - q_ex) / c_b;
        let dtj = (cap_flow * (spec.jacket_t_in_k - tj_s) + q_ex) / c_j;
        let dco2 = m.k_l_a_1_s * (spec.c_o2_sat_kg_m3 - c_s) - spec.our_kg_m3_s;
        (dtb, dtj, dco2)
    };

    for step in 1..=n_steps {
        let k1 = rhs(tb, tj, co2);
        let k2 = rhs(tb + 0.5 * dt * k1.0, tj + 0.5 * dt * k1.1, co2 + 0.5 * dt * k1.2);
        let k3 = rhs(tb + 0.5 * dt * k2.0, tj + 0.5 * dt * k2.1, co2 + 0.5 * dt * k2.2);
        let k4 = rhs(tb + dt * k3.0, tj + dt * k3.1, co2 + dt * k3.2);
        tb += (dt / 6.0) * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0);
        tj += (dt / 6.0) * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1);
        co2 = (co2 + (dt / 6.0) * (k1.2 + 2.0 * k2.2 + 2.0 * k3.2 + k4.2)).max(0.0);
        out.push(BioreactorChtSample {
            time_s: step as f64 * dt,
            t_broth_k: tb,
            t_jacket_k: tj,
            c_o2_kg_m3: co2,
            do_percent_sat: 100.0 * co2 / spec.c_o2_sat_kg_m3.max(1e-9),
            q_jacket_w: ua * (tb - tj),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bioreactor_scales_and_mass_transfer() {
        let spec = BioreactorSpec::default();
        let m = evaluate_bioreactor_steady(&spec);
        assert!(m.reynolds > 1e5);
        assert!((m.power_number - 5.0).abs() < 0.05);
        assert!(m.kolmogorov_eta_m > 1e-6 && m.kolmogorov_eta_m < 1e-3);
        assert!(m.k_l_a_1_s > 1e-3);
        assert!(m.mixing_time_95_s > 1.0 && m.mixing_time_95_s < 100.0);
    }
}
