//! Electrochemical stack and 1D along-channel solvers for PEMFC, SOFC, and PEMWE.
//!
//! References:
//! * Springer, Zawodzinski & Gottesfeld (1991), *J. Electrochem. Soc.* 138(8), 2334–2342
//!   (Nafion water sorption isotherm $\lambda(a_w)$ and proton conductivity $\sigma_m(\lambda, T)$).
//! * Carmo, Fritz, Mergel & Stolten (2013), *Int. J. Hydrogen Energy* 38(12), 4901–4934
//!   (PEM water electrolysis polarization, thermoneutral potential, and Faraday efficiency).
//! * O'Hayre, Cha, Colella & Prinz (2016), *Fuel Cell Fundamentals*, Wiley (Nernst, Butler–Volmer,
//!   SOFC YSZ Arrhenius conductivity, limiting current, and balance-of-plant efficiency).

use super::{FARADAY, R_GAS};

const P_REF: f64 = 101_325.0;
pub const M_H2: f64 = 2.015_88e-3;
pub const M_O2: f64 = 31.9988e-3;
pub const M_H2O: f64 = 18.015_28e-3;
/// Higher heating value (HHV) and lower heating value (LHV) of H2 [J/kg].
pub const HHV_H2_J_KG: f64 = 141.86e6;
pub const LHV_H2_J_KG: f64 = 119.96e6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FuelCellTech {
    /// Polymer Electrolyte Membrane Fuel Cell (60–90 °C, Nafion membrane).
    Pemfc,
    /// Solid Oxide Fuel Cell (600–900 °C, YSZ/GDC ceramic electrolyte).
    Sofc,
    /// Polymer Electrolyte Membrane Water Electrolyzer (50–90 °C).
    Pemwe,
}

/// Springer et al. (1991) Nafion equilibrium water uptake $\lambda(a_w)$ [$\text{H}_2\text{O}/\text{SO}_3^-$].
pub fn springer_lambda(water_activity: f64) -> f64 {
    let a = water_activity.clamp(0.0, 1.0);
    0.043 + 17.81 * a - 39.85 * a * a + 36.0 * a * a * a
}

/// Springer et al. (1991) Nafion proton conductivity $\sigma_m(\lambda, T)$ [S/m].
pub fn springer_sigma_s_m(lambda: f64, temp_k: f64) -> f64 {
    let t = temp_k.max(250.0);
    let sigma_cm = (0.005_139 * lambda - 0.003_26).max(1e-4) * (1268.0 * (1.0 / 303.0 - 1.0 / t)).exp();
    sigma_cm * 100.0
}

/// Stack configuration and electrochemical parameters for PEMFC / SOFC / PEMWE.
#[derive(Clone, Debug)]
pub struct FuelCellConfig {
    pub tech: FuelCellTech,
    pub n_cells: usize,
    pub active_area_m2: f64,
    pub temp_k: f64,
    /// Anode and cathode partial/channel pressures [Pa].
    pub p_anode_pa: f64,
    pub p_cathode_pa: f64,
    /// Reactant dry mole fractions (H2 at anode for FC, O2 at cathode for FC).
    pub y_h2: f64,
    pub y_o2: f64,
    /// Water activity $a_w \in [0, 1]$ for PEMFC/PEMWE or $y_{\text{H}_2\text{O}}$ for SOFC.
    pub water_activity: f64,
    /// Electrolyte thickness [m].
    pub t_electrolyte_m: f64,
    /// Additional electronic/contact area-specific resistance [Ω·m²].
    pub r_contact_ohm_m2: f64,
    /// Effective exchange current densities per geometric area $j_{0,a}, j_{0,c}$ [A/m²].
    pub j0_anode_a_m2: f64,
    pub j0_cathode_a_m2: f64,
    /// Charge-transfer symmetry coefficients $\alpha_a, \alpha_c$ [-].
    pub alpha_a: f64,
    pub alpha_c: f64,
    /// Mass-transport limiting current density $j_{\text{lim}}$ [A/m²].
    pub j_lim_a_m2: f64,
    /// Parasitic internal crossover current density $j_{\text{leak}}$ [A/m²].
    pub j_leak_a_m2: f64,
    /// Faraday current efficiency $\eta_F \in (0, 1]$ (PEMWE gas crossover correction).
    pub faraday_eff: f64,
    /// Balance-of-plant parasitic load fraction (compressors, pumps, power electronics) [-].
    pub bop_parasitic_frac: f64,
    /// Stoichiometric excess ratios $\lambda_{\text{H}_2}, \lambda_{\text{O}_2}$ (for 1D channel & supply sizing).
    pub stoich_h2: f64,
    pub stoich_o2: f64,
}

impl FuelCellConfig {
    pub fn pemfc_default() -> Self {
        Self {
            tech: FuelCellTech::Pemfc,
            n_cells: 100,
            active_area_m2: 0.03, // 300 cm^2
            temp_k: 353.15,
            p_anode_pa: 2.0e5,
            p_cathode_pa: 2.0e5,
            y_h2: 0.90,
            y_o2: 0.21,
            water_activity: 1.0,
            t_electrolyte_m: 50.0e-6,
            r_contact_ohm_m2: 3.0e-6,
            j0_anode_a_m2: 500.0,
            j0_cathode_a_m2: 1.5,
            alpha_a: 0.5,
            alpha_c: 0.5,
            j_lim_a_m2: 22_000.0,
            j_leak_a_m2: 10.0,
            faraday_eff: 1.0,
            bop_parasitic_frac: 0.08,
            stoich_h2: 1.2,
            stoich_o2: 2.0,
        }
    }

    pub fn sofc_default() -> Self {
        Self {
            tech: FuelCellTech::Sofc,
            n_cells: 60,
            active_area_m2: 0.01,
            temp_k: 1023.15, // 750 C
            p_anode_pa: 1.2e5,
            p_cathode_pa: 1.2e5,
            y_h2: 0.85,
            y_o2: 0.21,
            water_activity: 0.15, // steam mole fraction at anode
            t_electrolyte_m: 15.0e-6,
            r_contact_ohm_m2: 8.0e-6,
            j0_anode_a_m2: 2500.0,
            j0_cathode_a_m2: 800.0,
            alpha_a: 0.5,
            alpha_c: 0.5,
            j_lim_a_m2: 25_000.0,
            j_leak_a_m2: 0.0,
            faraday_eff: 1.0,
            bop_parasitic_frac: 0.06,
            stoich_h2: 1.25,
            stoich_o2: 2.5,
        }
    }

    pub fn pemwe_default() -> Self {
        Self {
            tech: FuelCellTech::Pemwe,
            n_cells: 50,
            active_area_m2: 0.025, // 250 cm^2
            temp_k: 343.15,
            p_anode_pa: 1.5e5,
            p_cathode_pa: 30.0e5, // pressurized H2 cathode at 30 bar
            y_h2: 1.0,
            y_o2: 1.0,
            water_activity: 1.0, // liquid water feed -> lam = 14+
            t_electrolyte_m: 120.0e-6,
            r_contact_ohm_m2: 4.0e-6,
            j0_anode_a_m2: 0.5, // OER IrO2 sluggish exchange current
            j0_cathode_a_m2: 500.0,
            alpha_a: 0.5,
            alpha_c: 0.5,
            j_lim_a_m2: 35_000.0,
            j_leak_a_m2: 0.0,
            faraday_eff: 0.99,
            bop_parasitic_frac: 0.05,
            stoich_h2: 1.0,
            stoich_o2: 1.0,
        }
    }
}

/// Result of evaluating a stack operating point at current density `j`.
#[derive(Clone, Debug)]
pub struct FuelCellPointResult {
    pub current_density_a_m2: f64,
    pub stack_current_a: f64,
    pub cell_voltage_v: f64,
    pub stack_voltage_v: f64,
    pub stack_power_w: f64,
    pub net_bop_power_w: f64,
    pub e_nernst_v: f64,
    pub eta_act_v: f64,
    pub eta_ohm_v: f64,
    pub eta_conc_v: f64,
    pub sigma_electrolyte_s_m: f64,
    pub lambda_mem: f64,
    /// Stoichiometric Faraday reactant/product rates [kg/s].
    pub mdot_h2_kg_s: f64,
    pub mdot_o2_kg_s: f64,
    pub mdot_h2o_kg_s: f64,
    /// Stack heat generation (positive = exothermic heat rejection, negative = endothermic) [W].
    pub heat_gen_w: f64,
    /// Stack efficiency (LHV for FC, HHV for electrolyzer) and net BoP efficiency [-].
    pub efficiency_stack: f64,
    pub efficiency_bop: f64,
    /// Specific electrical energy for PEMWE [kWh / kg H2] (0 for FC).
    pub specific_energy_kwh_kg_h2: f64,
}

/// 0D electrochemical polarization and BoP energy solver for PEMFC, SOFC, and PEMWE.
#[derive(Clone, Debug)]
pub struct FuelCellSolver {
    pub cfg: FuelCellConfig,
}

impl FuelCellSolver {
    pub fn new(cfg: FuelCellConfig) -> Self {
        Self { cfg }
    }

    /// Reversible Nernst potential $E_{\text{rev}}(T, p)$ [V].
    pub fn nernst_voltage(&self) -> f64 {
        let t = self.cfg.temp_k;
        match self.cfg.tech {
            FuelCellTech::Pemfc | FuelCellTech::Pemwe => {
                // Liquid-water product/reactant Gibbs free energy basis (E0(298.15) = 1.229 V)
                let e0 = 1.229 - 0.85e-3 * (t - 298.15);
                let p_h2_atm = match self.cfg.tech {
                    FuelCellTech::Pemfc => (self.cfg.p_anode_pa * self.cfg.y_h2 / P_REF).max(1e-6),
                    FuelCellTech::Pemwe => (self.cfg.p_cathode_pa * self.cfg.y_h2 / P_REF).max(1e-6),
                    _ => 1.0,
                };
                let p_o2_atm = match self.cfg.tech {
                    FuelCellTech::Pemfc => (self.cfg.p_cathode_pa * self.cfg.y_o2 / P_REF).max(1e-6),
                    FuelCellTech::Pemwe => (self.cfg.p_anode_pa * self.cfg.y_o2 / P_REF).max(1e-6),
                    _ => 1.0,
                };
                e0 + (R_GAS * t / (2.0 * FARADAY))
                    * (p_h2_atm * p_o2_atm.sqrt() / self.cfg.water_activity.max(1e-3)).ln()
            }
            FuelCellTech::Sofc => {
                // Steam product basis: Delta G0(T) ≈ -246,000 + 54.8 * T [J/mol] => E0(T) = 1.275 - 2.84e-4 * T
                let e0 = 1.275 - 2.84e-4 * t;
                let p_h2 = (self.cfg.p_anode_pa * self.cfg.y_h2 / P_REF).max(1e-6);
                let p_o2 = (self.cfg.p_cathode_pa * self.cfg.y_o2 / P_REF).max(1e-6);
                let p_h2o = (self.cfg.p_anode_pa * self.cfg.water_activity / P_REF).max(1e-4);
                e0 + (R_GAS * t / (2.0 * FARADAY)) * (p_h2 * p_o2.sqrt() / p_h2o).ln()
            }
        }
    }

    /// Electrolyte ionic conductivity $\sigma$ [S/m] and membrane water uptake $\lambda$.
    pub fn electrolyte_conductivity(&self) -> (f64, f64) {
        let t = self.cfg.temp_k;
        match self.cfg.tech {
            FuelCellTech::Pemfc | FuelCellTech::Pemwe => {
                let lam = springer_lambda(self.cfg.water_activity);
                (springer_sigma_s_m(lam, t), lam)
            }
            FuelCellTech::Sofc => {
                // Bossel (1992) 8YSZ ionic conductivity correlation: sigma = 3.34e4 * exp(-10300 / T) [S/m]
                let sigma = 3.34e4 * (-10_300.0 / t).exp();
                (sigma, 0.0)
            }
        }
    }

    /// Evaluates cell & stack voltage, overpotentials, stoichiometry, heat, and efficiency at `j` [A/m²].
    pub fn evaluate(&self, j_a_m2: f64) -> FuelCellPointResult {
        let j = j_a_m2.max(0.0);
        let j_eff = j + self.cfg.j_leak_a_m2;
        let t = self.cfg.temp_k;
        let e_rev = self.nernst_voltage();
        let (sigma_m, lam) = self.electrolyte_conductivity();

        // Two-electron charge transfer step for SOFC H2/O2- oxidation/reduction;
        // single-electron rate-determining step for PEMFC/PEMWE.
        let n_bv = match self.cfg.tech {
            FuelCellTech::Sofc => 2.0,
            FuelCellTech::Pemfc | FuelCellTech::Pemwe => 1.0,
        };
        let eta_a = (R_GAS * t / (self.cfg.alpha_a * n_bv * FARADAY))
            * (j_eff / (2.0 * self.cfg.j0_anode_a_m2.max(1e-9))).asinh();
        let eta_c = (R_GAS * t / (self.cfg.alpha_c * n_bv * FARADAY))
            * (j_eff / (2.0 * self.cfg.j0_cathode_a_m2.max(1e-9))).asinh();
        let eta_act = eta_a + eta_c;

        let r_asr = self.cfg.t_electrolyte_m / sigma_m.max(1e-6) + self.cfg.r_contact_ohm_m2;
        let eta_ohm = j * r_asr;

        let frac = (j_eff / self.cfg.j_lim_a_m2.max(j_eff + 1.0)).min(0.9999);
        let eta_conc = -(R_GAS * t / (2.0 * FARADAY)) * (1.0 - frac).ln();

        let v_cell = match self.cfg.tech {
            FuelCellTech::Pemfc | FuelCellTech::Sofc => (e_rev - eta_act - eta_ohm - eta_conc).max(0.0),
            FuelCellTech::Pemwe => e_rev + eta_act + eta_ohm + eta_conc,
        };

        let i_stack = j * self.cfg.active_area_m2;
        let v_stack = v_cell * self.cfg.n_cells as f64;
        let p_stack = v_stack * i_stack;

        // Faraday stoichiometric rates across all cells in series:
        // - Fuel cells (PEMFC / SOFC): fuel crossover consumes *more* H2 than the external current,
        //   so n_dot_H2 = I * N / (2 F * eta_F).
        // - Electrolyzer (PEMWE): gas crossover reduces *net* H2 product,
        //   so n_dot_H2 = eta_F * I * N / (2 F).
        let n_cells_f = self.cfg.n_cells as f64;
        let n_dot_h2 = match self.cfg.tech {
            FuelCellTech::Pemfc | FuelCellTech::Sofc => {
                i_stack * n_cells_f / (2.0 * FARADAY * self.cfg.faraday_eff.clamp(0.1, 1.0))
            }
            FuelCellTech::Pemwe => self.cfg.faraday_eff.clamp(0.0, 1.0) * i_stack * n_cells_f / (2.0 * FARADAY),
        };
        let mdot_h2 = n_dot_h2 * M_H2;
        let mdot_o2 = 0.5 * n_dot_h2 * M_O2;
        let mdot_h2o = n_dot_h2 * M_H2O;

        // Thermoneutral voltage consistent with HHV / LHV constants:
        // E_th = M_H2 * HHV / (2 F) ~= 1.482 V (PEMFC/PEMWE), M_H2 * LHV / (2 F) ~= 1.253 V (SOFC).
        let e_th = match self.cfg.tech {
            FuelCellTech::Pemfc | FuelCellTech::Pemwe => M_H2 * HHV_H2_J_KG / (2.0 * FARADAY),
            FuelCellTech::Sofc => M_H2 * LHV_H2_J_KG / (2.0 * FARADAY),
        };

        let (heat_gen_w, net_bop_power_w, eff_stack, eff_bop, specific_kwh_kg) = match self.cfg.tech {
            FuelCellTech::Pemfc | FuelCellTech::Sofc => {
                let q = (e_th - v_cell) * i_stack * n_cells_f;
                let p_net = p_stack * (1.0 - self.cfg.bop_parasitic_frac.clamp(0.0, 0.99));
                let fuel_lhv_w = mdot_h2 * LHV_H2_J_KG;
                let (e_s, e_b) = if fuel_lhv_w > 1e-12 {
                    ((p_stack / fuel_lhv_w).clamp(0.0, 1.0), (p_net / fuel_lhv_w).clamp(0.0, 1.0))
                } else {
                    (0.0, 0.0)
                };
                (q, p_net, e_s, e_b, 0.0)
            }
            FuelCellTech::Pemwe => {
                // First-Law energy balance: in exothermic operation (V_cell >= E_th, q >= 0), only
                // electrical power enters; in endothermic low-current operation (V_cell < E_th, q < 0),
                // ambient thermal power q_amb = -q > 0 also enters the cell, so First-Law HHV efficiency
                // eta = P_H2,HHV / (P_el + q_amb) <= 1.0 everywhere and equals P_H2,HHV / P_el whenever q >= 0.
                let q = (v_cell - e_th) * i_stack * n_cells_f;
                let q_amb = (-q).max(0.0);
                let p_in_tot = p_stack / (1.0 - self.cfg.bop_parasitic_frac.clamp(0.0, 0.9)).max(0.1);
                let h2_hhv_w = mdot_h2 * HHV_H2_J_KG;
                let spec_kwh_kg = if mdot_h2 > 1e-15 { (p_in_tot / 1000.0) / (mdot_h2 * 3600.0) } else { 0.0 };
                let e_s = if p_stack + q_amb > 1e-12 { (h2_hhv_w / (p_stack + q_amb)).clamp(0.0, 1.0) } else { 0.0 };
                let e_b = if p_in_tot + q_amb > 1e-12 { (h2_hhv_w / (p_in_tot + q_amb)).clamp(0.0, 1.0) } else { 0.0 };
                (q, p_in_tot, e_s, e_b, spec_kwh_kg)
            }
        };

        FuelCellPointResult {
            current_density_a_m2: j,
            stack_current_a: i_stack,
            cell_voltage_v: v_cell,
            stack_voltage_v: v_stack,
            stack_power_w: p_stack,
            net_bop_power_w,
            e_nernst_v: e_rev,
            eta_act_v: eta_act,
            eta_ohm_v: eta_ohm,
            eta_conc_v: eta_conc,
            sigma_electrolyte_s_m: sigma_m,
            lambda_mem: lam,
            mdot_h2_kg_s: mdot_h2,
            mdot_o2_kg_s: mdot_o2,
            mdot_h2o_kg_s: mdot_h2o,
            heat_gen_w,
            efficiency_stack: eff_stack,
            efficiency_bop: eff_bop,
            specific_energy_kwh_kg_h2: specific_kwh_kg,
        }
    }

    /// Sweeps a polarization curve over `j_points` [A/m²].
    pub fn polarization_curve(&self, j_points: &[f64]) -> Vec<FuelCellPointResult> {
        j_points.iter().map(|&j| self.evaluate(j)).collect()
    }

    /// True when the stack operates as a water electrolyzer (electrical load producing H2/O2).
    #[inline]
    pub fn is_electrolyzer(&self) -> bool {
        self.cfg.tech == FuelCellTech::Pemwe
    }

    /// Updates live stack temperature [K] from a wired thermal network node.
    #[inline]
    pub fn set_temp_k(&mut self, t_k: f64) {
        self.cfg.temp_k = t_k.clamp(250.0, 1500.0);
    }

    /// Updates live anode gas total pressure [Pa] and H2 mole fraction [-].
    #[inline]
    pub fn set_anode_gas(&mut self, p_pa: f64, y_h2: f64) {
        self.cfg.p_anode_pa = p_pa.max(100.0);
        self.cfg.y_h2 = y_h2.clamp(1e-4, 1.0);
    }

    /// Updates live cathode gas total pressure [Pa] and O2 mole fraction [-].
    #[inline]
    pub fn set_cathode_gas(&mut self, p_pa: f64, y_o2: f64) {
        self.cfg.p_cathode_pa = p_pa.max(100.0);
        self.cfg.y_o2 = y_o2.clamp(1e-4, 1.0);
    }

    /// Thermoneutral cell voltage $E_{\text{th}}$ [V] consistent with HHV (PEMFC/PEMWE) or LHV (SOFC).
    #[inline]
    pub fn thermoneutral_voltage(&self) -> f64 {
        match self.cfg.tech {
            FuelCellTech::Pemfc | FuelCellTech::Pemwe => M_H2 * HHV_H2_J_KG / (2.0 * FARADAY),
            FuelCellTech::Sofc => M_H2 * LHV_H2_J_KG / (2.0 * FARADAY),
        }
    }

    /// Exact linearized MNA Thévenin equivalent `(r_tan [Ω], e_th [V], point)` at branch current
    /// `i_b` [A] (flowing INTO the positive terminal `elec`, so fuel-cell discharge current is `-i_b`).
    ///
    /// Satisfies `v_p - v_n - r_tan * i_b = e_th` identically at `i_b`, with exact tangent slope
    /// $R_{\text{tan}} = |\partial V_{\text{stack}} / \partial I| > 0$ for Newton-Raphson MNA convergence.
    pub fn thevenin_at(&self, i_b: f64) -> (f64, f64, FuelCellPointResult) {
        let area = self.cfg.active_area_m2.max(1e-9);
        let j_cap = (self.cfg.j_lim_a_m2 * 0.995 - self.cfg.j_leak_a_m2).max(1.0);
        if self.is_electrolyzer() {
            // Electrolyzer absorbs current i_b >= 0; V_stack increases with i_b.
            let i_in = i_b.max(0.0);
            let j = (i_in / area).min(j_cap);
            let pt = self.evaluate(j);
            let dj = (j * 1e-4).max(0.5).min(0.25 * (j_cap - j).max(0.5));
            let jp = (j + dj).min(j_cap);
            let jm = (j - dj).max(0.0);
            let dv_dj = if jp > jm {
                (self.evaluate(jp).stack_voltage_v - self.evaluate(jm).stack_voltage_v) / (jp - jm)
            } else {
                1e-4
            };
            let r_tan = (dv_dj / area).max(1e-5);
            let e_th = pt.stack_voltage_v - r_tan * (j * area);
            (r_tan, e_th, pt)
        } else {
            // Fuel cell delivers discharge current I = -i_b >= 0; V_stack decreases with I.
            let i_dis = (-i_b).max(0.0);
            let j = (i_dis / area).min(j_cap);
            let pt = self.evaluate(j);
            let dj = (j * 1e-4).max(0.5).min(0.25 * (j_cap - j).max(0.5));
            let jp = (j + dj).min(j_cap);
            let jm = (j - dj).max(0.0);
            let dv_dj = if jp > jm {
                (self.evaluate(jm).stack_voltage_v - self.evaluate(jp).stack_voltage_v) / (jp - jm)
            } else {
                1e-4
            };
            let r_tan = (dv_dj / area).max(1e-5);
            let e_th = pt.stack_voltage_v + r_tan * (j * area);
            (r_tan, e_th, pt)
        }
    }
}

/// Output of a 1D along-channel discretization of a PEMFC/SOFC stack.
#[derive(Clone, Debug)]
pub struct FuelCell1dResult {
    pub x_norm: Vec<f64>,
    pub local_j_a_m2: Vec<f64>,
    pub local_y_h2: Vec<f64>,
    pub local_y_o2: Vec<f64>,
    pub cell_voltage_v: f64,
    pub mean_j_a_m2: f64,
}

/// 1D along-channel fuel-cell solver capturing reactant depletion and local current density profile.
pub struct FuelCellChannel1d {
    pub base: FuelCellConfig,
    pub n_seg: usize,
}

impl FuelCellChannel1d {
    pub fn new(base: FuelCellConfig, n_seg: usize) -> Self {
        Self { base, n_seg: n_seg.max(4) }
    }

    /// Solves for uniform equipotential cell voltage $V_{\text{cell}}$ across `n_seg` flow segments
    /// matching mean current density `j_mean_a_m2`.
    pub fn solve_at_mean_current(&self, j_mean_a_m2: f64) -> FuelCell1dResult {
        // Bisection on cell voltage to match sum_k j_k / n_seg == j_mean
        let eval_v = |v_target: f64| -> (f64, Vec<f64>, Vec<f64>, Vec<f64>) {
            let mut yh2 = self.base.y_h2;
            let mut yo2 = self.base.y_o2;
            let mut js = Vec::with_capacity(self.n_seg);
            let mut yh2s = Vec::with_capacity(self.n_seg);
            let mut yo2s = Vec::with_capacity(self.n_seg);

            for _ in 0..self.n_seg {
                let mut seg_cfg = self.base.clone();
                seg_cfg.y_h2 = yh2.max(1e-4);
                seg_cfg.y_o2 = yo2.max(1e-4);
                let seg_solver = FuelCellSolver::new(seg_cfg);
                // Invert V_cell(j) == v_target via bisection on j in [0, j_lim)
                let mut lo = 0.0;
                let mut hi = self.base.j_lim_a_m2 * 0.995;
                for _ in 0..35 {
                    let mid = 0.5 * (lo + hi);
                    let v_mid = seg_solver.evaluate(mid).cell_voltage_v;
                    match self.base.tech {
                        FuelCellTech::Pemwe => {
                            if v_mid < v_target {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        _ => {
                            if v_mid > v_target {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                    }
                }
                let j_seg = 0.5 * (lo + hi);
                js.push(j_seg);
                yh2s.push(yh2);
                yo2s.push(yo2);
                // Reactant depletion along segment
                let frac_seg = (j_seg / j_mean_a_m2.max(1.0)) / self.n_seg as f64;
                yh2 = (yh2 - self.base.y_h2 * frac_seg / self.base.stoich_h2.max(1.0)).max(0.01);
                yo2 = (yo2 - self.base.y_o2 * frac_seg / self.base.stoich_o2.max(1.0)).max(0.01);
            }
            let mean_j = js.iter().sum::<f64>() / self.n_seg as f64;
            (mean_j, js, yh2s, yo2s)
        };

        let mut v_lo = 0.05;
        let mut v_hi = 3.0;
        for _ in 0..40 {
            let v_mid = 0.5 * (v_lo + v_hi);
            let (mj, _, _, _) = eval_v(v_mid);
            match self.base.tech {
                FuelCellTech::Pemwe => {
                    if mj < j_mean_a_m2 {
                        v_lo = v_mid;
                    } else {
                        v_hi = v_mid;
                    }
                }
                _ => {
                    if mj > j_mean_a_m2 {
                        v_lo = v_mid;
                    } else {
                        v_hi = v_mid;
                    }
                }
            }
        }
        let v_cell = 0.5 * (v_lo + v_hi);
        let (mean_j, local_j, local_yh2, local_yo2) = eval_v(v_cell);
        let x_norm = (0..self.n_seg).map(|k| (k as f64 + 0.5) / self.n_seg as f64).collect();
        FuelCell1dResult {
            x_norm,
            local_j_a_m2: local_j,
            local_y_h2: local_yh2,
            local_y_o2: local_yo2,
            cell_voltage_v: v_cell,
            mean_j_a_m2: mean_j,
        }
    }
}
