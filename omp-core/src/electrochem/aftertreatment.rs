//! Exhaust aftertreatment monolith and wall-flow filter physics (`DOC`, `NH3-SCR`, `DPF`/`GPF`).
//!
//! References:
//! * Voltz, Morgan, Liederman & Jacob (1973), *Ind. Eng. Chem. Prod. Res. Dev.* 12(4), 294–301
//!   (platinum CO/hydrocarbon Langmuir–Hinshelwood oxidation with competitive inhibition).
//! * Oh & Cavendish (1982), *Ind. Eng. Chem. Prod. Res. Dev.* 21(1), 29–37 (1D monolith heat/mass).
//! * Nova & Tronconi (2014), *Urea-SCR Technology for deNOx After Treatment of Diesel Exhausts*,
//!   Springer (standard, fast, and $\text{NO}_2$-SCR with $\text{NH}_3$ adsorption/desorption).
//! * Konstandopoulos & Johnson (1989), SAE 890405 (wall-flow DPF Darcy wall & soot cake $\Delta P$).

use super::R_GAS;

/// Exhaust gas stream composition and thermodynamic state.
#[derive(Clone, Copy, Debug)]
pub struct ExhaustGas {
    /// Mass flow rate $\dot{m}$ [kg/s].
    pub mass_flow_kg_s: f64,
    /// Temperature $T_g$ [K].
    pub temp_k: f64,
    /// Absolute pressure $p$ [Pa].
    pub pressure_pa: f64,
    /// Species mole fractions [-].
    pub y_co: f64,
    pub y_hc: f64,
    pub y_no: f64,
    pub y_no2: f64,
    pub y_nh3: f64,
    pub y_o2: f64,
    pub y_h2o: f64,
    pub y_co2: f64,
    /// Soot mass concentration in exhaust gas [kg/m³] (for DPF filtration).
    pub soot_conc_kg_m3: f64,
}

impl Default for ExhaustGas {
    fn default() -> Self {
        Self {
            mass_flow_kg_s: 0.08,
            temp_k: 550.0,
            pressure_pa: 101_325.0,
            y_co: 1.5e-3,
            y_hc: 4.0e-4,
            y_no: 4.0e-4,
            y_no2: 5.0e-5,
            y_nh3: 0.0,
            y_o2: 0.10,
            y_h2o: 0.07,
            y_co2: 0.07,
            soot_conc_kg_m3: 2.0e-5,
        }
    }
}

impl ExhaustGas {
    /// Molar density $C_{\text{tot}} = p / (R T)$ [mol/m³].
    pub fn total_molar_conc(&self) -> f64 {
        self.pressure_pa.max(1e3) / (R_GAS * self.temp_k.max(100.0))
    }

    /// Mean molar mass $\bar M = \sum y_i M_i$ [kg/mol] of the listed species, the remainder taken as N2.
    pub fn mean_molar_mass_kg_mol(&self) -> f64 {
        let listed = self.y_co + self.y_hc + self.y_no + self.y_no2 + self.y_nh3 + self.y_o2 + self.y_h2o + self.y_co2;
        let m = self.y_co * 0.028010
            + self.y_hc * 0.042081 // C3H6
            + self.y_no * 0.030006
            + self.y_no2 * 0.046006
            + self.y_nh3 * 0.017031
            + self.y_o2 * 0.031998
            + self.y_h2o * 0.018015
            + self.y_co2 * 0.044009
            + (1.0 - listed).max(0.0) * 0.0280134;
        m.max(1e-3)
    }

    /// Approximate exhaust gas density [kg/m³] using mean molar mass $\approx 28.9\,\text{g/mol}$.
    pub fn density(&self) -> f64 {
        self.total_molar_conc() * 0.0289
    }

    /// Sutherland-like exhaust viscosity $\mu_g(T)$ [Pa·s].
    pub fn viscosity(&self) -> f64 {
        1.716e-5 * (self.temp_k / 273.15).powf(1.5) * (273.15 + 110.4) / (self.temp_k + 110.4)
    }

    /// Approximate thermal conductivity $k_g(T)$ [W/(m·K)] and $c_p$ [J/(kg·K)].
    pub fn conductivity_cp(&self) -> (f64, f64) {
        let k = 0.0241 * (self.temp_k / 273.15).powf(0.81);
        let cp = 1005.0 + 0.16 * (self.temp_k - 300.0).max(0.0);
        (k, cp)
    }
}

/// Honeycomb monolith geometry and substrate thermal properties.
#[derive(Clone, Debug)]
pub struct MonolithGeometry {
    pub length_m: f64,
    pub frontal_area_m2: f64,
    /// Open frontal area fraction $\varepsilon$ [-] (e.g. 0.72).
    pub void_fraction: f64,
    /// Channel hydraulic diameter $d_h$ [m] (e.g. 1.0 mm).
    pub hydraulic_diam_m: f64,
    /// Geometric catalytic surface area per unit reactor volume $\text{GSA}$ [m²/m³].
    pub gsa_m2_m3: f64,
    /// Washcoat thickness $\delta_w$ [m] and effective diffusivity $D_{\text{eff}}$ [m²/s].
    pub washcoat_thickness_m: f64,
    pub washcoat_diffusivity_m2_s: f64,
    /// Solid substrate bulk density $(1-\varepsilon)\rho_s$ [kg/m³], specific heat [J/(kg·K)], axial conductivity [W/(m·K)].
    pub bulk_density_kg_m3: f64,
    pub solid_cp_j_kg_k: f64,
    pub solid_k_w_m_k: f64,
    /// External ambient heat-loss conductance $U A / V$ [W/(m³·K)] and ambient temperature [K].
    pub ua_per_vol_w_m3_k: f64,
    pub t_ambient_k: f64,
}

impl Default for MonolithGeometry {
    fn default() -> Self {
        Self {
            length_m: 0.15,
            frontal_area_m2: 0.015,
            void_fraction: 0.72,
            hydraulic_diam_m: 1.0e-3,
            gsa_m2_m3: 2800.0,
            washcoat_thickness_m: 3.0e-5,
            washcoat_diffusivity_m2_s: 2.0e-6,
            bulk_density_kg_m3: 520.0,
            solid_cp_j_kg_k: 950.0,
            solid_k_w_m_k: 1.5,
            ua_per_vol_w_m3_k: 5.0,
            t_ambient_k: 298.15,
        }
    }
}

/// Voltz (1973) Langmuir–Hinshelwood DOC oxidation kinetic parameters.
#[derive(Clone, Debug)]
pub struct DocKinetics {
    /// Pre-exponential factor for CO oxidation [mol·K/(m²·s)].
    pub a_co: f64,
    /// Activation energy for CO oxidation [J/mol].
    pub ea_co: f64,
    /// Pre-exponential factor for $\text{C}_3\text{H}_6$ oxidation [mol·K/(m²·s)].
    pub a_hc: f64,
    /// Activation energy for $\text{C}_3\text{H}_6$ oxidation [J/mol].
    pub ea_hc: f64,
    /// Pre-exponential factor for NO $\leftrightarrow$ NO2 oxidation [mol·K/(m²·s)].
    pub a_no: f64,
    pub ea_no: f64,
    /// Inhibition constants $K_{\text{CO}} = K_{10}\exp(T_1/T)$, $K_{\text{HC}} = K_{20}\exp(T_2/T)$.
    pub k_inh_co_0: f64,
    pub t_inh_co: f64,
    pub k_inh_hc_0: f64,
    pub t_inh_hc: f64,
}

impl Default for DocKinetics {
    fn default() -> Self {
        Self {
            // Tuned to Voltz (1973) Pt/Al2O3 light-off around 450–490 K at realistic monolith GSA
            a_co: 1.2e14,
            ea_co: 96_000.0,
            a_hc: 2.0e14,
            ea_hc: 108_000.0,
            a_no: 2.0e9,
            ea_no: 68_000.0,
            k_inh_co_0: 65.5,
            t_inh_co: 961.0,
            k_inh_hc_0: 2.08e3,
            t_inh_hc: 361.0,
        }
    }
}

/// $\text{NH}_3$-SCR kinetic parameters (standard, fast, $\text{NO}_2$-SCR, storage, and oxidation).
#[derive(Clone, Debug)]
pub struct ScrKinetics {
    /// Surface NH3 storage capacity per unit reactor volume $\Omega_{\text{NH}_3}$ [mol/m³].
    pub omega_nh3_mol_m3: f64,
    /// Adsorption rate pre-factor [m³/(mol·s)] (Eley–Rideal/Langmuir).
    pub k_ads: f64,
    /// Desorption pre-factor [1/s] and activation energy [J/mol] (with Temkin coverage factor $\gamma$).
    pub a_des: f64,
    pub ea_des: f64,
    pub temkin_gamma: f64,
    /// Standard SCR ($4\text{NO} + 4\text{NH}_3 + \text{O}_2 \to 4\text{N}_2 + 6\text{H}_2\text{O}$): `a_std`, `ea_std`.
    pub a_std: f64,
    pub ea_std: f64,
    /// Fast SCR ($\text{NO} + \text{NO}_2 + 2\text{NH}_3 \to 2\text{N}_2 + 3\text{H}_2\text{O}$): `a_fast`, `ea_fast`.
    pub a_fast: f64,
    pub ea_fast: f64,
    /// Slow/NO2 SCR ($6\text{NO}_2 + 8\text{NH}_3 \to 7\text{N}_2 + 12\text{H}_2\text{O}$): `a_no2`, `ea_no2`.
    pub a_no2: f64,
    pub ea_no2: f64,
    /// Parasitic NH3 oxidation ($4\text{NH}_3 + 3\text{O}_2 \to 2\text{N}_2 + 6\text{H}_2\text{O}$): `a_ox`, `ea_ox`.
    pub a_ox: f64,
    pub ea_ox: f64,
}

impl Default for ScrKinetics {
    fn default() -> Self {
        Self {
            omega_nh3_mol_m3: 80.0,
            k_ads: 25.0,
            a_des: 1.0e8,
            ea_des: 92_000.0,
            temkin_gamma: 0.35,
            a_std: 4.5e7,
            ea_std: 68_000.0,
            a_fast: 1.2e9,
            ea_fast: 52_000.0,
            a_no2: 6.0e6,
            ea_no2: 78_000.0,
            a_ox: 2.5e9,
            ea_ox: 112_000.0,
        }
    }
}

#[derive(Clone, Debug)]
pub enum CatalystKind {
    Doc(DocKinetics),
    Scr(ScrKinetics),
}

/// Output of one transient or steady-state step through a `CatalystBrick`.
#[derive(Clone, Debug)]
pub struct CatalystStepResult {
    pub outlet: ExhaustGas,
    pub temp_solid_k: Vec<f64>,
    pub temp_gas_k: Vec<f64>,
    pub conversion_co: f64,
    pub conversion_hc: f64,
    pub conversion_nox: f64,
    pub nh3_slip_ppm: f64,
    pub mean_nh3_coverage: f64,
    pub pressure_drop_pa: f64,
    pub exotherm_w: f64,
    /// Net heat rate entering the monolith solid from its outer wall / thermal node [W]
    /// (negative when the hot monolith rejects heat to a cooler thermal node).
    pub wall_heat_in_w: f64,
}

/// 1D monolith `CatalystBrick` plug-flow/washcoat solver (DOC or NH3-SCR).
#[derive(Clone, Debug)]
pub struct CatalystBrick {
    pub geom: MonolithGeometry,
    pub kind: CatalystKind,
    pub n_cells: usize,
    pub t_solid: Vec<f64>,
    pub t_gas: Vec<f64>,
    pub theta_nh3: Vec<f64>,
    pub y_co: Vec<f64>,
    pub y_hc: Vec<f64>,
    pub y_no: Vec<f64>,
    pub y_no2: Vec<f64>,
    pub y_nh3: Vec<f64>,
    pub y_o2: Vec<f64>,
}

impl CatalystBrick {
    pub fn new(geom: MonolithGeometry, kind: CatalystKind, n_cells: usize, t_init_k: f64) -> Self {
        let n = n_cells.max(4);
        Self {
            geom,
            kind,
            n_cells: n,
            t_solid: vec![t_init_k; n],
            t_gas: vec![t_init_k; n],
            theta_nh3: vec![0.0; n],
            y_co: vec![0.0; n],
            y_hc: vec![0.0; n],
            y_no: vec![0.0; n],
            y_no2: vec![0.0; n],
            y_nh3: vec![0.0; n],
            y_o2: vec![0.1; n],
        }
    }

    /// Advances the monolith brick by `dt` seconds with inlet gas `inlet`.
    pub fn step(&mut self, inlet: ExhaustGas, dt: f64) -> CatalystStepResult {
        let n = self.n_cells;
        let dz = self.geom.length_m / n as f64;
        let v_tot = self.geom.length_m * self.geom.frontal_area_m2;
        let v_cell = v_tot / n as f64;
        let rho_g = inlet.density().max(0.1);
        let mu_g = inlet.viscosity();
        let (k_g, cp_g) = inlet.conductivity_cp();
        // Superficial velocity and interstitial channel velocity
        let u_sup = inlet.mass_flow_kg_s / (rho_g * self.geom.frontal_area_m2.max(1e-6));
        let u_int = u_sup / self.geom.void_fraction.max(0.05);
        let dh = self.geom.hydraulic_diam_m.max(1e-5);
        // Laminar square-channel Nusselt & Sherwood (Nu ~ 2.976, Sh ~ 2.976)
        let h_conv = 3.0 * k_g / dh;
        let d_ab = 2.0e-5 * (inlet.temp_k / 300.0).powf(1.75);
        let k_mass = 3.0 * d_ab / dh;

        // Hagen–Poiseuille monolith pressure drop: dP = 28.45 * mu * u_int * L / d_h^2
        let pressure_drop_pa = 28.45 * mu_g * u_int * self.geom.length_m / (dh * dh);

        let mut y_co_up = inlet.y_co;
        let mut y_hc_up = inlet.y_hc;
        let mut y_no_up = inlet.y_no;
        let mut y_no2_up = inlet.y_no2;
        let mut y_nh3_up = inlet.y_nh3;
        let mut y_o2_up = inlet.y_o2;
        let mut y_co2_up = inlet.y_co2;
        let mut y_h2o_up = inlet.y_h2o;
        let mut t_g_up = inlet.temp_k;
        let mut exotherm_w = 0.0;
        let mut wall_heat_in_w = 0.0;
        let flowing = inlet.mass_flow_kg_s > 1e-10;
        // Inlet molar flow [mol/s]. The reaction heat of a cell is dH x (moles converted in the cell), with the moles
        // converted given by the change of mole fraction across the cell times this flow, so that the exotherm
        // telescopes to dH x n_dot x (y_in - y_out) over the brick, the species balance handed to the gas side.
        let n_dot = inlet.mass_flow_kg_s / inlet.mean_molar_mass_kg_mol();

        // Enthalpies of reaction [J/mol]
        const DH_CO: f64 = 283_000.0;
        const DH_HC: f64 = 1_926_000.0; // C3H6 complete oxidation
        const DH_SCR: f64 = 407_000.0;

        for i in 0..n {
            let ts = self.t_solid[i].max(150.0);
            let c_tot = inlet.pressure_pa.max(1e3) / (R_GAS * ts);
            let residence = dz / u_int.max(1e-4);

            let mut q_rxn_vol = 0.0;
            if flowing {
                match &self.kind {
                CatalystKind::Doc(kin) => {
                    // Solve steady-state plug-flow cell step implicitly with sub-stepped scalar/3D Newton
                    let mut yc = y_co_up;
                    let mut yh = y_hc_up;
                    let mut yo = y_o2_up;
                    let mut yno = y_no_up;
                    let mut yno2 = y_no2_up;
                    let sub = 4;
                    let tau_sub = residence / sub as f64;
                    for _ in 0..sub {
                        let (yc_0, yh_0, yo_0, yno_0, yno2_0) = (yc, yh, yo, yno, yno2);
                        // Fixed-point iteration for implicit backward-Euler substep over tau_sub
                        for _ in 0..8 {
                            let inh = (1.0
                                + kin.k_inh_co_0 * (kin.t_inh_co / ts).exp() * yc
                                + kin.k_inh_hc_0 * (kin.t_inh_hc / ts).exp() * yh)
                                .powi(2);
                            let k_co = kin.a_co * (-kin.ea_co / (R_GAS * ts)).exp() / ts;
                            let k_hc = kin.a_hc * (-kin.ea_hc / (R_GAS * ts)).exp() / ts;
                            // Washcoat Thiele effectiveness factor
                            let k_vol_co = self.geom.gsa_m2_m3 * k_co * yo / (inh * c_tot);
                            let phi_co = self.geom.washcoat_thickness_m
                                * (k_vol_co.max(0.0) / self.geom.washcoat_diffusivity_m2_s.max(1e-9)).sqrt();
                            let eta_co = if phi_co > 1e-3 { phi_co.tanh() / phi_co } else { 1.0 };
                            // Combine kinetic rate and external mass transfer resistance
                            let r_co_kin = eta_co * self.geom.gsa_m2_m3 * k_co * yc * yo / inh;
                            let r_co_mt = self.geom.gsa_m2_m3 * k_mass * c_tot * yc.max(0.0);
                            let r_co = if r_co_kin + r_co_mt > 0.0 {
                                (r_co_kin * r_co_mt) / (r_co_kin + r_co_mt)
                            } else {
                                0.0
                            };

                            let r_hc_kin = eta_co * self.geom.gsa_m2_m3 * k_hc * yh * yo / inh;
                            let r_hc_mt = self.geom.gsa_m2_m3 * k_mass * c_tot * yh.max(0.0);
                            let r_hc = if r_hc_kin + r_hc_mt > 0.0 {
                                (r_hc_kin * r_hc_mt) / (r_hc_kin + r_hc_mt)
                            } else {
                                0.0
                            };

                            // NO oxidation to NO2 (reversible equilibrium limited at high T)
                            let k_no = kin.a_no * (-kin.ea_no / (R_GAS * ts)).exp() / ts;
                            let k_eq_no = 1.5e-4 * (6880.0 / ts).exp(); // atmospheric O2 basis approx
                            let drive_no = (yno * yo.sqrt() - yno2 / k_eq_no.max(1e-6)).max(0.0);
                            let r_no = self.geom.gsa_m2_m3 * k_no * drive_no / inh.sqrt();

                            // Implicit linear update on mole fractions: y_new = y_prev / (1 + tau_sub * r / (c_tot * y))
                            let rate_fac_co = if yc > 1e-12 { r_co / (c_tot * yc) } else { 0.0 };
                            let rate_fac_hc = if yh > 1e-12 { r_hc / (c_tot * yh) } else { 0.0 };
                            let rate_fac_no = if yno > 1e-12 { r_no / (c_tot * yno) } else { 0.0 };
                            let yc_new = (yc_0 / (1.0 + tau_sub * rate_fac_co)).max(0.0);
                            let yh_new = (yh_0 / (1.0 + tau_sub * rate_fac_hc)).max(0.0);
                            let yno_new = (yno_0 / (1.0 + tau_sub * rate_fac_no)).max(0.0);
                            let d_no = yno_0 - yno_new;
                            yno2 = (yno2_0 + d_no).max(0.0);
                            let d_co = yc_0 - yc_new;
                            let d_hc = yh_0 - yh_new;
                            yo = (yo_0 - 0.5 * d_co - 4.5 * d_hc - 0.5 * d_no).max(0.0);
                            let diff = (yc_new - yc).abs().max((yh_new - yh).abs()).max((yno_new - yno).abs());
                            yc = yc_new;
                            yh = yh_new;
                            yno = yno_new;
                            if diff < 1e-13 {
                                break;
                            }
                        }
                    }
                    let q_cell_w = n_dot * (DH_CO * (y_co_up - yc) + DH_HC * (y_hc_up - yh));
                    q_rxn_vol = q_cell_w / v_cell;
                    self.y_co[i] = yc;
                    self.y_hc[i] = yh;
                    self.y_no[i] = yno;
                    self.y_no2[i] = yno2;
                    self.y_nh3[i] = y_nh3_up;
                    self.y_o2[i] = yo;
                    y_co2_up += (y_co_up - yc).max(0.0) + 3.0 * (y_hc_up - yh).max(0.0);
                    y_h2o_up += 3.0 * (y_hc_up - yh).max(0.0);
                }
                CatalystKind::Scr(kin) => {
                    let th = self.theta_nh3[i].clamp(0.0, 1.0);
                    let c_nh3 = y_nh3_up * c_tot;
                    let c_no = y_no_up * c_tot;
                    let c_no2 = y_no2_up * c_tot;
                    let c_o2 = y_o2_up * c_tot;

                    let r_ads = kin.k_ads * c_nh3 * (1.0 - th) * kin.omega_nh3_mol_m3;
                    let ea_des_eff = kin.ea_des * (1.0 - kin.temkin_gamma * th);
                    let r_des = kin.a_des * (-ea_des_eff / (R_GAS * ts)).exp() * th * kin.omega_nh3_mol_m3;

                    let k_std = kin.a_std * (-kin.ea_std / (R_GAS * ts)).exp();
                    let k_fast = kin.a_fast * (-kin.ea_fast / (R_GAS * ts)).exp();
                    let k_no2 = kin.a_no2 * (-kin.ea_no2 / (R_GAS * ts)).exp();
                    let k_ox = kin.a_ox * (-kin.ea_ox / (R_GAS * ts)).exp();

                    let r_std = k_std * c_no * th * kin.omega_nh3_mol_m3;
                    // Fast SCR consumes equimolar NO + NO2 + 2 NH3
                    let r_fast = k_fast * c_no.min(c_no2) * th * kin.omega_nh3_mol_m3;
                    let excess_no2 = (c_no2 - c_no).max(0.0);
                    let r_no2 = k_no2 * excess_no2 * th * kin.omega_nh3_mol_m3;
                    let r_ox = k_ox * c_o2 * th * kin.omega_nh3_mol_m3;

                    // Update NH3 surface coverage implicitly in [0, 1]
                    let sink_rate = (r_des + r_std + 2.0 * r_fast + (4.0 / 3.0) * r_no2 + r_ox)
                        / (th.max(1e-9) * kin.omega_nh3_mol_m3);
                    let th_new =
                        ((th + dt * r_ads / kin.omega_nh3_mol_m3) / (1.0 + dt * sink_rate.max(0.0))).clamp(0.0, 1.0);
                    self.theta_nh3[i] = th_new;

                    // Update gas mole fractions over axial cell residence time
                    let d_nh3 = ((r_ads - r_des) * residence / c_tot).clamp(-1.0, y_nh3_up);
                    let d_no = ((r_std + r_fast) * residence / c_tot).min(y_no_up);
                    let d_no2 = ((r_fast + r_no2) * residence / c_tot).min(y_no2_up);

                    self.y_co[i] = y_co_up;
                    self.y_hc[i] = y_hc_up;
                    self.y_nh3[i] = (y_nh3_up - d_nh3).max(0.0);
                    self.y_no[i] = (y_no_up - d_no).max(0.0);
                    self.y_no2[i] = (y_no2_up - d_no2).max(0.0);
                    self.y_o2[i] = (y_o2_up - 0.25 * d_no).max(0.0);

                    q_rxn_vol = DH_SCR * n_dot * (d_no + d_no2) / v_cell;
                    y_h2o_up += 1.5 * (d_no + d_no2).max(0.0);
                }
                }
            }
            exotherm_w += q_rxn_vol * v_cell;

            // Gas-to-solid heat exchange & solid transient energy balance
            let (tg_out, q_gas_to_solid) = if flowing {
                let mdot_cp = inlet.mass_flow_kg_s * cp_g;
                let ha_vol = self.geom.gsa_m2_m3 * h_conv;
                let ntu = ha_vol * v_cell / mdot_cp.max(1e-6);
                let tg = ts + (t_g_up - ts) * (-ntu).exp();
                (tg, mdot_cp * (t_g_up - tg) / v_cell)
            } else {
                (ts, 0.0)
            };

            // Implicit update of solid temperature (including axial conduction to neighbors)
            let cap_s = self.geom.bulk_density_kg_m3 * self.geom.solid_cp_j_kg_k / dt.max(1e-6);
            let g_ax = self.geom.solid_k_w_m_k * (1.0 - self.geom.void_fraction) / (dz * dz);
            let mut rhs = cap_s * ts + q_gas_to_solid + q_rxn_vol + self.geom.ua_per_vol_w_m3_k * self.geom.t_ambient_k;
            let mut diag = cap_s + self.geom.ua_per_vol_w_m3_k;
            if i > 0 {
                diag += g_ax;
                rhs += g_ax * self.t_solid[i - 1];
            }
            if i + 1 < n {
                diag += g_ax;
                rhs += g_ax * self.t_solid[i + 1];
            }
            self.t_solid[i] = rhs / diag;
            self.t_gas[i] = tg_out;
            wall_heat_in_w += self.geom.ua_per_vol_w_m3_k * v_cell * (self.geom.t_ambient_k - self.t_solid[i]);

            t_g_up = tg_out;
            y_co_up = self.y_co[i];
            y_hc_up = self.y_hc[i];
            y_no_up = self.y_no[i];
            y_no2_up = self.y_no2[i];
            y_nh3_up = self.y_nh3[i];
            y_o2_up = self.y_o2[i];
        }

        let nox_in = (inlet.y_no + inlet.y_no2).max(1e-12);
        let nox_out = y_no_up + y_no2_up;
        let outlet = ExhaustGas {
            temp_k: t_g_up,
            pressure_pa: (inlet.pressure_pa - pressure_drop_pa).max(1000.0),
            y_co: y_co_up,
            y_hc: y_hc_up,
            y_no: y_no_up,
            y_no2: y_no2_up,
            y_nh3: y_nh3_up,
            y_o2: y_o2_up,
            y_h2o: y_h2o_up,
            y_co2: y_co2_up,
            ..inlet
        };

        CatalystStepResult {
            outlet,
            temp_solid_k: self.t_solid.clone(),
            temp_gas_k: self.t_gas.clone(),
            conversion_co: if inlet.y_co > 1e-12 { (1.0 - y_co_up / inlet.y_co).clamp(0.0, 1.0) } else { 0.0 },
            conversion_hc: if inlet.y_hc > 1e-12 { (1.0 - y_hc_up / inlet.y_hc).clamp(0.0, 1.0) } else { 0.0 },
            conversion_nox: (1.0 - nox_out / nox_in).clamp(0.0, 1.0),
            nh3_slip_ppm: y_nh3_up * 1.0e6,
            mean_nh3_coverage: self.theta_nh3.iter().sum::<f64>() / n as f64,
            pressure_drop_pa,
            exotherm_w,
            wall_heat_in_w,
        }
    }

    /// Updates outer shell / wall sink temperature $T_{\text{wall}}$ [K] from a wired thermal node.
    #[inline]
    pub fn set_wall_temp_k(&mut self, t_wall_k: f64) {
        self.geom.t_ambient_k = t_wall_k.clamp(150.0, 2500.0);
    }

    /// Mean solid monolith substrate temperature $\bar{T}_s$ [K].
    #[inline]
    pub fn mean_solid_temp_k(&self) -> f64 {
        self.t_solid.iter().sum::<f64>() / self.n_cells.max(1) as f64
    }

    /// Total monolith solid heat capacity $C_s = (1-\varepsilon)\rho_s c_{p,s} V_{\text{tot}}$ [J/K].
    #[inline]
    pub fn solid_heat_capacity_j_k(&self) -> f64 {
        self.geom.bulk_density_kg_m3 * self.geom.solid_cp_j_kg_k * self.geom.length_m * self.geom.frontal_area_m2
    }

    /// Total outer-wall thermal conductance $U A_{\text{wall}}$ [W/K].
    #[inline]
    pub fn total_wall_conductance_w_k(&self) -> f64 {
        self.geom.ua_per_vol_w_m3_k * self.geom.length_m * self.geom.frontal_area_m2
    }

    /// Linear Hagen–Poiseuille hydraulic resistance $R_{\text{hyd}} = \Delta p / \dot{m}$ [Pa·s/kg].
    #[inline]
    pub fn hydraulic_resistance_pa_s_kg(&self, rho_g: f64, mu_g: f64) -> f64 {
        let dh = self.geom.hydraulic_diam_m.max(1e-5);
        let a_open = (self.geom.frontal_area_m2 * self.geom.void_fraction).max(1e-6);
        28.45 * mu_g * self.geom.length_m / (rho_g.max(0.05) * a_open * dh * dh)
    }
}

/// Configuration of a wall-flow Diesel/Gasoline Particulate Filter (`WallFlowDpf`).
#[derive(Clone, Debug)]
pub struct DpfConfig {
    pub length_m: f64,
    pub frontal_area_m2: f64,
    /// Open inlet-channel area fraction $\alpha_{\text{open}}$ [-] (typically ~0.40 for checkerboard).
    pub open_fraction: f64,
    /// Channel width $a$ [m].
    pub channel_width_m: f64,
    /// Porous wall thickness $w_w$ [m] and permeability $k_w$ [m²].
    pub wall_thickness_m: f64,
    pub wall_permeability_m2: f64,
    /// Soot cake density $\rho_{\text{cake}}$ [kg/m³] and Darcy permeability $k_{\text{cake}}$ [m²].
    pub soot_cake_density_kg_m3: f64,
    pub soot_cake_permeability_m2: f64,
    /// Filtration efficiency $\eta_{\text{filt}} \in (0, 1]$.
    pub filtration_efficiency: f64,
    /// Substrate thermal mass $m_{\text{dpf}} c_p$ [J/K].
    pub thermal_capacity_j_k: f64,
    /// Passive $\text{NO}_2$ soot oxidation: $A_{\text{NO2}}$ [m³/(mol·s)], $E_{a,\text{NO2}}$ [J/mol].
    pub a_no2_regen: f64,
    pub ea_no2_regen: f64,
    /// Active $\text{O}_2$ soot oxidation: $A_{\text{O2}}$ [m³/(mol·s)], $E_{a,\text{O2}}$ [J/mol].
    pub a_o2_regen: f64,
    pub ea_o2_regen: f64,
    pub ua_loss_w_k: f64,
    pub t_ambient_k: f64,
}

impl Default for DpfConfig {
    fn default() -> Self {
        Self {
            length_m: 0.25,
            frontal_area_m2: 0.020,
            open_fraction: 0.40,
            channel_width_m: 1.5e-3,
            wall_thickness_m: 3.0e-4,
            wall_permeability_m2: 2.5e-13,
            soot_cake_density_kg_m3: 120.0,
            soot_cake_permeability_m2: 1.5e-14,
            filtration_efficiency: 0.99,
            thermal_capacity_j_k: 2500.0,
            a_no2_regen: 1.2e4,
            ea_no2_regen: 72_000.0,
            a_o2_regen: 2.5e8,
            ea_o2_regen: 150_000.0,
            ua_loss_w_k: 4.0,
            t_ambient_k: 298.15,
        }
    }
}

/// Output from one DPF step.
#[derive(Clone, Debug)]
pub struct DpfStepResult {
    pub outlet: ExhaustGas,
    pub soot_mass_kg: f64,
    pub soot_cake_thickness_m: f64,
    pub wall_velocity_m_s: f64,
    pub dp_wall_pa: f64,
    pub dp_cake_pa: f64,
    pub dp_channel_pa: f64,
    pub dp_total_pa: f64,
    pub temp_substrate_k: f64,
    pub regen_rate_kg_s: f64,
    pub regen_exotherm_w: f64,
}

/// Wall-flow DPF/GPF soot filtration, Darcy cake pressure-drop, and regeneration solver.
#[derive(Clone, Debug)]
pub struct WallFlowDpf {
    pub cfg: DpfConfig,
    pub soot_mass_kg: f64,
    pub temp_k: f64,
}

impl WallFlowDpf {
    pub fn new(cfg: DpfConfig, initial_soot_kg: f64, t_init_k: f64) -> Self {
        Self { cfg, soot_mass_kg: initial_soot_kg.max(0.0), temp_k: t_init_k }
    }

    /// Total porous wall filtration area $A_{\text{filt}} = 4 n_{\text{in}} a L$ [m²].
    pub fn filtration_area(&self) -> f64 {
        let a = self.cfg.channel_width_m.max(1e-4);
        let n_in = self.cfg.open_fraction * self.cfg.frontal_area_m2 / (a * a);
        4.0 * n_in * a * self.cfg.length_m
    }

    /// Current soot cake thickness $w_{\text{cake}}$ [m].
    pub fn cake_thickness(&self) -> f64 {
        let a_filt = self.filtration_area().max(1e-6);
        self.soot_mass_kg / (self.cfg.soot_cake_density_kg_m3.max(1.0) * a_filt)
    }

    /// Linear Darcy wall + soot-cake + channel hydraulic resistance $\Delta p / \dot{m}$ [Pa·s/kg].
    pub fn hydraulic_resistance_pa_s_kg(&self, rho_g: f64, mu_g: f64) -> f64 {
        let rho = rho_g.max(0.05);
        let a_filt = self.filtration_area().max(1e-6);
        let w_cake = self.cake_thickness();
        let r_wall = mu_g * self.cfg.wall_thickness_m / (rho * a_filt * self.cfg.wall_permeability_m2.max(1e-18));
        let r_cake = mu_g * w_cake / (rho * a_filt * self.cfg.soot_cake_permeability_m2.max(1e-18));
        let a_open = (self.cfg.open_fraction * self.cfg.frontal_area_m2).max(1e-6);
        let r_ch = 28.45 * mu_g * self.cfg.length_m / (3.0 * rho * a_open * self.cfg.channel_width_m.powi(2));
        r_wall + r_cake + r_ch
    }

    /// Advances the DPF by `dt` seconds.
    pub fn step(&mut self, inlet: ExhaustGas, dt: f64) -> DpfStepResult {
        let rho_g = inlet.density().max(0.1);
        let mu_g = inlet.viscosity();
        let (_, cp_g) = inlet.conductivity_cp();
        let q_vol = inlet.mass_flow_kg_s / rho_g;
        let a_filt = self.filtration_area().max(1e-6);
        let v_w = q_vol / a_filt;

        // Darcy wall and soot-cake pressure drops (Konstandopoulos & Johnson 1989)
        let w_cake = self.cake_thickness();
        let dp_wall = mu_g * v_w * self.cfg.wall_thickness_m / self.cfg.wall_permeability_m2.max(1e-18);
        let dp_cake = mu_g * v_w * w_cake / self.cfg.soot_cake_permeability_m2.max(1e-18);
        let u_ch = q_vol / (self.cfg.open_fraction * self.cfg.frontal_area_m2).max(1e-6);
        let dp_channel = 28.45 * mu_g * u_ch * self.cfg.length_m / (3.0 * self.cfg.channel_width_m.powi(2));
        let dp_total = dp_wall + dp_cake + dp_channel;

        // Soot deposition vs passive NO2 + active O2 regeneration
        let m_dep = q_vol * inlet.soot_conc_kg_m3 * self.cfg.filtration_efficiency;
        let c_tot = inlet.total_molar_conc();
        let c_no2 = inlet.y_no2 * c_tot;
        let c_o2 = inlet.y_o2 * c_tot;

        let k_no2 = self.cfg.a_no2_regen * (-self.cfg.ea_no2_regen / (R_GAS * self.temp_k)).exp();
        let k_o2 = self.cfg.a_o2_regen * (-self.cfg.ea_o2_regen / (R_GAS * self.temp_k)).exp();
        let r_frac = k_no2 * c_no2 + k_o2 * c_o2;
        // Implicit decay for stability at high regeneration temperature
        let soot_after_dep = self.soot_mass_kg + m_dep * dt;
        let soot_new = soot_after_dep / (1.0 + r_frac * dt);
        let regen_rate_kg_s = (soot_after_dep - soot_new) / dt.max(1e-9);
        self.soot_mass_kg = soot_new.max(0.0);

        // Carbon oxidation enthalpy ~ 32.8 MJ/kg (C + O2 -> CO2)
        const DH_SOOT_J_KG: f64 = 32.8e6;
        let regen_exotherm_w = regen_rate_kg_s * DH_SOOT_J_KG;

        // Thermal balance of DPF substrate with exhaust gas and regeneration exotherm
        let mdot_cp = inlet.mass_flow_kg_s * cp_g;
        let cap = self.cfg.thermal_capacity_j_k / dt.max(1e-6);
        let t_new = (cap * self.temp_k
            + mdot_cp * inlet.temp_k
            + regen_exotherm_w
            + self.cfg.ua_loss_w_k * self.cfg.t_ambient_k)
            / (cap + mdot_cp + self.cfg.ua_loss_w_k);
        self.temp_k = t_new;

        let outlet = ExhaustGas {
            temp_k: t_new,
            pressure_pa: (inlet.pressure_pa - dp_total).max(1000.0),
            soot_conc_kg_m3: inlet.soot_conc_kg_m3 * (1.0 - self.cfg.filtration_efficiency),
            ..inlet
        };

        DpfStepResult {
            outlet,
            soot_mass_kg: self.soot_mass_kg,
            soot_cake_thickness_m: self.cake_thickness(),
            wall_velocity_m_s: v_w,
            dp_wall_pa: dp_wall,
            dp_cake_pa: dp_cake,
            dp_channel_pa: dp_channel,
            dp_total_pa: dp_total,
            temp_substrate_k: self.temp_k,
            regen_rate_kg_s,
            regen_exotherm_w,
        }
    }
}

/// Summary of an integrated DOC + SCR + DPF aftertreatment train step.
#[derive(Clone, Debug)]
pub struct AftertreatmentTrainResult {
    pub doc: CatalystStepResult,
    pub scr: CatalystStepResult,
    pub dpf: DpfStepResult,
    pub total_dp_pa: f64,
}
