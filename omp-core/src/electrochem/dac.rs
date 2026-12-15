//! Direct Air Capture (DAC) packed-bed sorbent column and Thermal-Swing Adsorption (TSA) cycle solver.
//!
//! Governing physics:
//! * Temperature-dependent $\text{CO}_2$ adsorption equilibrium via Langmuir or Toth (1971) isotherms
//!   with van 't Hoff affinity scaling $b(T) = b_0 \exp\left(\frac{-\Delta H_{\text{ads}}}{R}(T^{-1} - T_0^{-1})\right)$.
//! * Linear Driving Force (LDF) solid uptake kinetics $\partial q / \partial t = k_{\text{LDF}}(q^*(p, T) - q)$
//!   (Glueckauf 1955).
//! * 1D axial finite-volume mass and energy balances solved implicitly per cell (`(c, q)` coupled)
//!   guaranteeing exact discrete $\text{CO}_2$ mass conservation, exothermic heat of adsorption,
//!   and full TSA cycle KPIs ($\text{CO}_2$ captured, recovery, and specific thermal energy $\text{GJ}/\text{tCO}_2$).

use super::R_GAS;

const M_CO2: f64 = 0.044_009_5; // kg/mol

/// Equilibrium $\text{CO}_2$ adsorption isotherm family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IsothermModel {
    /// Langmuir isotherm: $q^* = q_m b(T) p / (1 + b(T) p)$.
    Langmuir,
    /// Toth (1971) heterogeneous sorbent isotherm: $q^* = q_m b(T) p / (1 + (b(T) p)^{t(T)})^{1/t(T)}$.
    Toth,
}

/// Solid amine / MOF / carbonate sorbent properties for $\text{CO}_2$ capture.
#[derive(Clone, Debug)]
pub struct SorbentMaterial {
    pub name: String,
    pub isotherm: IsothermModel,
    /// Saturation capacity $q_m$ [mol/kg_sorbent].
    pub q_max_mol_kg: f64,
    /// Affinity constant $b_0$ at $T_0$ [1/Pa].
    pub b0_1_pa: f64,
    /// Reference temperature $T_0$ [K].
    pub t_ref_k: f64,
    /// Enthalpy of adsorption $\Delta H_{\text{ads}}$ [J/mol] (negative for exothermic adsorption).
    pub dh_ads_j_mol: f64,
    /// Toth heterogeneity exponent $t_0$ at $T_0$ [-] and temperature coefficient $\alpha_t$ [-].
    pub toth_t0: f64,
    pub toth_alpha: f64,
    /// Linear Driving Force (LDF) mass-transfer coefficient $k_{\text{LDF}}$ [1/s].
    pub k_ldf_1_s: f64,
    /// Solid particle density $\rho_p$ [kg/m³] and specific heat $c_{p,s}$ [J/(kg·K)].
    pub rho_particle_kg_m3: f64,
    pub cp_solid_j_kg_k: f64,
}

impl SorbentMaterial {
    /// Supported amine-functionalized solid sorbent representative of TSA DAC beds.
    pub fn amine_silica() -> Self {
        Self {
            name: "Amine-functionalized silica".into(),
            isotherm: IsothermModel::Toth,
            q_max_mol_kg: 3.2,
            b0_1_pa: 1.2e-3,
            t_ref_k: 298.15,
            dh_ads_j_mol: -62_000.0,
            toth_t0: 0.45,
            toth_alpha: 0.35,
            k_ldf_1_s: 0.015,
            rho_particle_kg_m3: 700.0,
            cp_solid_j_kg_k: 1100.0,
        }
    }

    /// Temperature-dependent affinity $b(T)$ [1/Pa].
    pub fn affinity(&self, t_k: f64) -> f64 {
        let t = t_k.max(150.0);
        self.b0_1_pa * ((-self.dh_ads_j_mol / R_GAS) * (1.0 / t - 1.0 / self.t_ref_k)).exp()
    }

    /// Equilibrium solid loading $q^*(p_{\text{CO}_2}, T)$ [mol/kg].
    pub fn equilibrium_loading(&self, p_co2_pa: f64, t_k: f64) -> f64 {
        let p = p_co2_pa.max(0.0);
        if p == 0.0 {
            return 0.0;
        }
        let b = self.affinity(t_k);
        let bp = b * p;
        match self.isotherm {
            IsothermModel::Langmuir => self.q_max_mol_kg * bp / (1.0 + bp),
            IsothermModel::Toth => {
                let t_exp = (self.toth_t0 + self.toth_alpha * (1.0 - self.t_ref_k / t_k.max(150.0)))
                    .clamp(0.1, 2.5);
                self.q_max_mol_kg * bp / (1.0 + bp.powf(t_exp)).powf(1.0 / t_exp)
            }
        }
    }
}

/// Geometry and operating bed configuration for a 1D DAC column.
#[derive(Clone, Debug)]
pub struct DacBedConfig {
    pub length_m: f64,
    pub area_m2: f64,
    pub bed_voidage: f64,
    pub n_cells: usize,
    pub pressure_pa: f64,
    pub h_jacket_w_m2_k: f64,
    pub jacket_area_per_vol_1_m: f64,
    pub rho_gas_cp_j_m3_k: f64,
}

impl Default for DacBedConfig {
    fn default() -> Self {
        Self {
            length_m: 0.25,
            area_m2: 1.0,
            bed_voidage: 0.42,
            n_cells: 20,
            pressure_pa: 101_325.0,
            h_jacket_w_m2_k: 20.0,
            jacket_area_per_vol_1_m: 40.0,
            rho_gas_cp_j_m3_k: 1.15 * 1005.0,
        }
    }
}

/// Output of one step of the packed-bed DAC column.
#[derive(Clone, Debug)]
pub struct DacStepResult {
    pub c_out_mol_m3: f64,
    pub y_out_ppm: f64,
    pub t_out_k: f64,
    pub mean_loading_mol_kg: f64,
    pub mean_temp_k: f64,
    pub total_co2_stored_mol: f64,
    pub jacket_heat_in_w: f64,
    pub ads_heat_released_w: f64,
}

/// Summary KPIs of a full Thermal-Swing Adsorption (TSA) DAC cycle.
#[derive(Clone, Debug)]
pub struct DacCycleResult {
    pub co2_fed_mol: f64,
    pub co2_desorbed_mol: f64,
    pub co2_desorbed_kg: f64,
    pub capture_fraction: f64,
    pub thermal_energy_in_j: f64,
    pub specific_thermal_energy_gj_per_tco2: f64,
    pub mass_balance_rel_err: f64,
    pub history: Vec<(f64, f64, f64, f64)>,
}

/// 1D finite-volume packed-bed DAC sorbent column solver.
#[derive(Clone, Debug)]
pub struct DacColumnSolver {
    pub sorbent: SorbentMaterial,
    pub cfg: DacBedConfig,
    pub c_co2: Vec<f64>,
    pub q_sorbent: Vec<f64>,
    pub temp_k: Vec<f64>,
}

impl DacColumnSolver {
    pub fn new(sorbent: SorbentMaterial, cfg: DacBedConfig, t_init_k: f64) -> Self {
        let n = cfg.n_cells.max(4);
        Self {
            sorbent,
            cfg,
            c_co2: vec![0.0; n],
            q_sorbent: vec![0.0; n],
            temp_k: vec![t_init_k; n],
        }
    }

    pub fn bulk_density(&self) -> f64 {
        (1.0 - self.cfg.bed_voidage) * self.sorbent.rho_particle_kg_m3
    }

    /// Total $\text{CO}_2$ moles held in gas + solid phases inside the column.
    pub fn total_co2_mol(&self) -> f64 {
        let n = self.c_co2.len();
        let dv = self.cfg.length_m * self.cfg.area_m2 / n as f64;
        let eps = self.cfg.bed_voidage;
        let rho_b = self.bulk_density();
        (0..n).map(|i| (eps * self.c_co2[i] + rho_b * self.q_sorbent[i]) * dv).sum()
    }

    /// Advances the packed-bed column by `dt` seconds via cell-wise implicit coupled Newton.
    pub fn step(
        &mut self,
        u_superficial_m_s: f64,
        y_co2_in: f64,
        t_gas_in_k: f64,
        t_jacket_k: f64,
        dt: f64,
    ) -> DacStepResult {
        let n = self.c_co2.len();
        let dz = self.cfg.length_m / n as f64;
        let dv = dz * self.cfg.area_m2;
        let eps = self.cfg.bed_voidage;
        let rho_b = self.bulk_density();
        let k_ldf = self.sorbent.k_ldf_1_s;
        let c_in = y_co2_in.max(0.0) * self.cfg.pressure_pa / (R_GAS * t_gas_in_k.max(150.0));
        let u = u_superficial_m_s.max(0.0);

        let mut c_up = c_in;
        let mut t_up = t_gas_in_k;
        let mut jacket_heat_in_w = 0.0;
        let mut ads_heat_released_w = 0.0;

        for i in 0..n {
            let c_old = self.c_co2[i];
            let q_old = self.q_sorbent[i];
            let t_loc = self.temp_k[i];

            // Implicit cell mass balance solved by 1D Newton on c_new >= 0
            let mut c_g = c_old.max(1e-12);
            let coef_c = eps / dt + u / dz;
            let rhs_c = (eps / dt) * c_old + (u / dz) * c_up;
            for _ in 0..16 {
                let p_g = (c_g * R_GAS * t_loc).max(0.0);
                let qs = self.sorbent.equilibrium_loading(p_g, t_loc);
                let qn = (q_old + dt * k_ldf * qs) / (1.0 + dt * k_ldf);
                let dq = (qn - q_old) / dt;
                let res = coef_c * c_g - rhs_c + rho_b * dq;
                if res.abs() < 1e-12 {
                    break;
                }
                let dc = (1e-6 * c_g).max(1e-9);
                let qs2 = self.sorbent.equilibrium_loading(((c_g + dc) * R_GAS * t_loc).max(0.0), t_loc);
                let qn2 = (q_old + dt * k_ldf * qs2) / (1.0 + dt * k_ldf);
                let dres = coef_c + rho_b * (qn2 - qn) / (dt * dc);
                c_g = (c_g - res / dres.max(1e-12)).max(0.0);
            }
            let p_f = (c_g * R_GAS * t_loc).max(0.0);
            let qs_f = self.sorbent.equilibrium_loading(p_f, t_loc);
            let q_new = (q_old + dt * k_ldf * qs_f) / (1.0 + dt * k_ldf);
            let dq_dt = (q_new - q_old) / dt;

            // Implicit thermal energy balance for bed + gas + jacket
            let c_bed = rho_b * self.sorbent.cp_solid_j_kg_k + eps * self.cfg.rho_gas_cp_j_m3_k;
            let u_cp = u * self.cfg.rho_gas_cp_j_m3_k / dz;
            let ha_v = self.cfg.h_jacket_w_m2_k * self.cfg.jacket_area_per_vol_1_m;
            let q_ads_v = rho_b * (-self.sorbent.dh_ads_j_mol) * dq_dt;
            let t_new = (c_bed / dt * t_loc + u_cp * t_up + q_ads_v + ha_v * t_jacket_k)
                / (c_bed / dt + u_cp + ha_v);

            self.c_co2[i] = c_g;
            self.q_sorbent[i] = q_new;
            self.temp_k[i] = t_new;

            jacket_heat_in_w += ha_v * (t_jacket_k - t_new) * dv;
            ads_heat_released_w += q_ads_v * dv;
            c_up = c_g;
            t_up = t_new;
        }

        let y_out_ppm = (c_up * R_GAS * t_up / self.cfg.pressure_pa.max(1e3)) * 1.0e6;
        let mean_q = self.q_sorbent.iter().sum::<f64>() / n as f64;
        let mean_t = self.temp_k.iter().sum::<f64>() / n as f64;
        let total_stored = self.total_co2_mol();

        DacStepResult {
            c_out_mol_m3: c_up,
            y_out_ppm,
            t_out_k: t_up,
            mean_loading_mol_kg: mean_q,
            mean_temp_k: mean_t,
            total_co2_stored_mol: total_stored,
            jacket_heat_in_w,
            ads_heat_released_w,
        }
    }

    /// Runs a full TSA adsorption + thermal desorption cycle and computes mass balance & thermal KPIs.
    pub fn run_tsa_cycle(
        &mut self,
        t_ads_s: f64,
        t_des_s: f64,
        dt: f64,
        u_ads_m_s: f64,
        u_purge_m_s: f64,
        y_co2_air: f64,
        t_ads_k: f64,
        t_des_k: f64,
    ) -> DacCycleResult {
        let m_init = self.total_co2_mol();
        let mut m_in = 0.0;
        let mut m_out = 0.0;
        let mut co2_fed_mol = 0.0;
        let mut co2_desorbed_mol = 0.0;
        let mut thermal_energy_in_j = 0.0;
        let mut history = Vec::new();

        let n_ads = (t_ads_s / dt).round().max(1.0) as usize;
        let n_des = (t_des_s / dt).round().max(1.0) as usize;
        let mut t = 0.0;

        for _ in 0..n_ads {
            let c_in = y_co2_air * self.cfg.pressure_pa / (R_GAS * t_ads_k);
            let res = self.step(u_ads_m_s, y_co2_air, t_ads_k, t_ads_k, dt);
            let in_step = u_ads_m_s * self.cfg.area_m2 * c_in * dt;
            let out_step = u_ads_m_s * self.cfg.area_m2 * res.c_out_mol_m3 * dt;
            m_in += in_step;
            m_out += out_step;
            co2_fed_mol += in_step;
            t += dt;
            history.push((t, res.y_out_ppm, res.mean_loading_mol_kg, res.mean_temp_k));
        }
        for _ in 0..n_des {
            let res = self.step(u_purge_m_s, 0.0, t_des_k, t_des_k, dt);
            let out_step = u_purge_m_s * self.cfg.area_m2 * res.c_out_mol_m3 * dt;
            m_out += out_step;
            co2_desorbed_mol += out_step;
            thermal_energy_in_j += res.jacket_heat_in_w.max(0.0) * dt;
            t += dt;
            history.push((t, res.y_out_ppm, res.mean_loading_mol_kg, res.mean_temp_k));
        }

        let m_end = self.total_co2_mol();
        let mass_balance_rel_err = ((m_init + m_in - m_out) - m_end).abs() / (m_init + m_in).max(1e-12);
        let co2_desorbed_kg = co2_desorbed_mol * M_CO2;
        let t_co2 = (co2_desorbed_kg / 1000.0).max(1e-12);
        let specific_thermal_energy_gj_per_tco2 = (thermal_energy_in_j / 1.0e9) / t_co2;

        DacCycleResult {
            co2_fed_mol,
            co2_desorbed_mol,
            co2_desorbed_kg,
            capture_fraction: (co2_desorbed_mol / co2_fed_mol.max(1e-12)).clamp(0.0, 1.0),
            thermal_energy_in_j,
            specific_thermal_energy_gj_per_tco2,
            mass_balance_rel_err,
            history,
        }
    }
}
