//! Two-zone stratified cryogenic propellant tank thermodynamics, boil-off, self-pressurization,
//! and Abramson (NASA SP-106) lateral slosh equivalent mechanical model.
//!
//! References:
//! * H. N. Abramson (ed.), *The Dynamic Behavior of Liquids in Moving Containers*, NASA SP-106, 1966.
//! * N. T. Van Dresar, M. M. Hasan & C.-S. Lin, *Self-Pressurization of a Flightweight Liquid
//!   Hydrogen Tank: Effects of Fill Level at Low Wall Heat Flux*, NASA TM-105411, 1992.
//! * R. D. McCarty, J. Hord & H. M. Roder, *Selected Properties of Hydrogen (Engineering Design
//!   Data)*, NBS Monograph 168, 1981; NIST Chemistry WebBook saturation properties.
//!
//! All quantities use SI units (kg, m, s, K, Pa, J, W, N).

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Built-in cryogenic fluids (saturated properties from open NBS/NIST reference data).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CryogenKind {
    /// Para-hydrogen (LH2), NBP 20.28 K.
    Lh2,
    /// Liquid oxygen (LOX), NBP 90.19 K.
    Lox,
    /// Liquid nitrogen (LN2), NBP 77.36 K.
    Ln2,
    /// Liquid methane (LCH4), NBP 111.67 K.
    Lch4,
}

/// Thermophysical property bundle of a cryogenic fluid around normal boiling conditions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CryogenProps {
    pub kind: CryogenKind,
    /// Molecular mass [kg/mol].
    pub molar_mass_kg_mol: f64,
    /// Specific gas constant $R_g = R_u / M$ [J/(kg·K)].
    pub r_gas: f64,
    /// Normal boiling point at 101.325 kPa [K].
    pub t_nbp_k: f64,
    /// Critical temperature [K].
    pub t_crit_k: f64,
    /// Saturated liquid density at NBP [kg/m³].
    pub rho_l_nbp: f64,
    /// Enthalpy of vaporization at NBP [J/kg].
    pub h_fg_nbp: f64,
    /// Liquid specific heat $c_{p,l}$ near NBP [J/(kg·K)].
    pub cp_l: f64,
    /// Vapor constant-volume specific heat $c_{v,v}$ [J/(kg·K)].
    pub cv_v: f64,
    /// Vapor constant-pressure specific heat $c_{p,v} = c_{v,v} + R_g$ [J/(kg·K)].
    pub cp_v: f64,
    /// Liquid kinematic viscosity $\nu_l$ [m²/s].
    pub nu_l_m2s: f64,
    /// Surface tension $\sigma$ near NBP [N/m].
    pub surface_tension_n_m: f64,
}

impl CryogenProps {
    /// Returns standard open NBS/NIST thermophysical properties at the normal boiling point.
    pub fn from_kind(kind: CryogenKind) -> Self {
        match kind {
            CryogenKind::Lh2 => {
                let r_gas = 8.314462618 / 0.00201588;
                let cv_v = 6490.0;
                Self {
                    kind,
                    molar_mass_kg_mol: 0.00201588,
                    r_gas,
                    t_nbp_k: 20.28,
                    t_crit_k: 32.938,
                    rho_l_nbp: 70.85,
                    h_fg_nbp: 445_600.0,
                    cp_l: 9680.0,
                    cv_v,
                    cp_v: cv_v + r_gas,
                    nu_l_m2s: 1.88e-7,
                    surface_tension_n_m: 1.94e-3,
                }
            }
            CryogenKind::Lox => {
                let r_gas = 8.314462618 / 0.0319988;
                let cv_v = 658.0;
                Self {
                    kind,
                    molar_mass_kg_mol: 0.0319988,
                    r_gas,
                    t_nbp_k: 90.19,
                    t_crit_k: 154.581,
                    rho_l_nbp: 1141.0,
                    h_fg_nbp: 213_050.0,
                    cp_l: 1699.0,
                    cv_v,
                    cp_v: cv_v + r_gas,
                    nu_l_m2s: 1.72e-7,
                    surface_tension_n_m: 1.32e-2,
                }
            }
            CryogenKind::Ln2 => {
                let r_gas = 8.314462618 / 0.0280134;
                let cv_v = 743.0;
                Self {
                    kind,
                    molar_mass_kg_mol: 0.0280134,
                    r_gas,
                    t_nbp_k: 77.36,
                    t_crit_k: 126.192,
                    rho_l_nbp: 806.1,
                    h_fg_nbp: 199_180.0,
                    cp_l: 2041.0,
                    cv_v,
                    cp_v: cv_v + r_gas,
                    nu_l_m2s: 1.99e-7,
                    surface_tension_n_m: 8.85e-3,
                }
            }
            CryogenKind::Lch4 => {
                let r_gas = 8.314462618 / 0.0160425;
                let cv_v = 1580.0;
                Self {
                    kind,
                    molar_mass_kg_mol: 0.0160425,
                    r_gas,
                    t_nbp_k: 111.67,
                    t_crit_k: 190.564,
                    rho_l_nbp: 422.4,
                    h_fg_nbp: 510_800.0,
                    cp_l: 3481.0,
                    cv_v,
                    cp_v: cv_v + r_gas,
                    nu_l_m2s: 2.75e-7,
                    surface_tension_n_m: 1.35e-2,
                }
            }
        }
    }

    /// Clausius–Clapeyron saturation vapor pressure $p_{\text{sat}}(T)$ [Pa].
    #[inline]
    pub fn p_sat(&self, t_k: f64) -> f64 {
        let t = t_k.clamp(0.5 * self.t_nbp_k, 0.99 * self.t_crit_k);
        101_325.0 * (-(self.h_fg_nbp / self.r_gas) * (1.0 / t - 1.0 / self.t_nbp_k)).exp()
    }

    /// Inverse saturation temperature $T_{\text{sat}}(P)$ [K].
    #[inline]
    pub fn t_sat(&self, p_pa: f64) -> f64 {
        let p = p_pa.max(10.0);
        let inv_t = 1.0 / self.t_nbp_k - (self.r_gas / self.h_fg_nbp) * (p / 101_325.0).ln();
        (1.0 / inv_t.max(1e-6)).clamp(0.5 * self.t_nbp_k, 0.99 * self.t_crit_k)
    }

    /// Specific enthalpy of saturated/subcooled liquid [J/kg] relative to NBP liquid ($h_l(T_{\text{nbp}}) = 0$).
    #[inline]
    pub fn h_liq(&self, t_l: f64) -> f64 {
        self.cp_l * (t_l - self.t_nbp_k)
    }

    /// Specific internal energy of vapor [J/kg] consistent with ideal-gas $h_v - u_v = R_g T_v$.
    #[inline]
    pub fn u_vap(&self, t_v: f64) -> f64 {
        (self.h_fg_nbp - self.r_gas * self.t_nbp_k) + self.cv_v * (t_v - self.t_nbp_k)
    }

    /// Specific enthalpy of vapor [J/kg] relative to NBP liquid.
    #[inline]
    pub fn h_vap(&self, t_v: f64) -> f64 {
        self.h_fg_nbp + self.cp_v * (t_v - self.t_nbp_k)
    }
}

/// Geometry and thermal boundary parameters for a two-zone cryogenic tank.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CryoTankSpec {
    pub fluid: CryogenProps,
    /// Total internal tank volume [m³].
    pub volume_m3: f64,
    /// Outer/wetted-equivalent tank surface area [m²].
    pub wall_area_m2: f64,
    /// Liquid-vapor interfacial area [m²].
    pub interface_area_m2: f64,
    /// Total environmental/insulation heat ingress [W].
    pub heat_ingress_w: f64,
    /// Fraction of `heat_ingress_w` entering the liquid zone (remainder enters ullage).
    pub liquid_heat_fraction: f64,
    /// Ullage-to-interface heat transfer coefficient $h_{vi}$ [W/(m²·K)].
    pub h_vi_w_m2k: f64,
    /// Liquid-to-interface heat transfer coefficient $h_{li}$ [W/(m²·K)].
    pub h_li_w_m2k: f64,
    /// Relief valve opening pressure [Pa].
    pub p_relief_pa: f64,
    /// Proportional PRV vent coefficient ($\dot{m} = k_{\text{prv}} (P - P_{\text{relief}})/P_{\text{relief}}$) [kg/s].
    pub prv_gain_kg_s: f64,
    /// Propellant drain mass flow rate [kg/s] (0.0 during storage/coast).
    pub m_dot_drain_kg_s: f64,
    /// Pressurant vapor inflow rate [kg/s] and temperature [K] (0.0 for self-pressurization).
    pub m_dot_press_kg_s: f64,
    pub t_press_k: f64,
}

/// NASA Glenn K-Site 4.89 m³ flightweight LH2 tank self-pressurization test preset
/// (Van Dresar, Hasan & Lin, NASA TM-105411, 1992).
pub fn nasa_ksite_lh2_preset(fill_fraction: f64, wall_heat_flux_w_m2: f64) -> CryoTankSpec {
    let volume_m3 = 4.89;
    let r = (3.0 * volume_m3 / (4.0 * PI)).cbrt();
    let wall_area_m2 = 4.0 * PI * r * r;
    let f = fill_fraction.clamp(0.05, 0.95);
    // Spherical segment interfacial chord area at fill fraction f
    let h_over_r = 2.0 * f; // approximate smooth fill mapping for interface area
    let a_i = PI * r * r * (1.0 - (1.0 - h_over_r).powi(2)).max(0.2);
    CryoTankSpec {
        fluid: CryogenProps::from_kind(CryogenKind::Lh2),
        volume_m3,
        wall_area_m2,
        interface_area_m2: a_i,
        heat_ingress_w: wall_heat_flux_w_m2.max(0.0) * wall_area_m2,
        liquid_heat_fraction: f.powf(0.67),
        h_vi_w_m2k: 2.5,
        h_li_w_m2k: 18.0,
        p_relief_pa: 220_000.0,
        prv_gain_kg_s: 0.02,
        m_dot_drain_kg_s: 0.0,
        m_dot_press_kg_s: 0.0,
        t_press_k: 20.28,
    }
}

/// Conservative thermodynamic state variables $(m_l, m_v, U_l, U_v)$ and cumulative budgets.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CryoTankState {
    pub time_s: f64,
    pub m_l_kg: f64,
    pub m_v_kg: f64,
    pub u_l_j: f64,
    pub u_v_j: f64,
    pub m_vented_kg: f64,
    pub h_vented_j: f64,
    pub m_drained_kg: f64,
    pub h_drained_j: f64,
    pub q_in_cum_j: f64,
}

impl CryoTankState {
    /// Initializes saturated two-zone tank equilibrium at `p0_pa` and `fill_fraction`.
    pub fn equilibrium(spec: &CryoTankSpec, fill_fraction: f64, p0_pa: f64) -> Self {
        let f = fill_fraction.clamp(0.01, 0.99);
        let t0 = spec.fluid.t_sat(p0_pa);
        let v_l = f * spec.volume_m3;
        let v_v = spec.volume_m3 - v_l;
        let m_l = v_l * spec.fluid.rho_l_nbp;
        let m_v = (p0_pa * v_v / (spec.fluid.r_gas * t0)).max(1e-9);
        Self {
            time_s: 0.0,
            m_l_kg: m_l,
            m_v_kg: m_v,
            u_l_j: m_l * spec.fluid.h_liq(t0),
            u_v_j: m_v * spec.fluid.u_vap(t0),
            m_vented_kg: 0.0,
            h_vented_j: 0.0,
            m_drained_kg: 0.0,
            h_drained_j: 0.0,
            q_in_cum_j: 0.0,
        }
    }

    /// Recovers intensive temperatures, pressure, and volumes $(T_l, T_v, P, V_l, V_v)$.
    pub fn recover(&self, spec: &CryoTankSpec) -> (f64, f64, f64, f64, f64) {
        let fl = &spec.fluid;
        let ml = self.m_l_kg.max(1e-9);
        let mv = self.m_v_kg.max(1e-12);
        let t_l = fl.t_nbp_k + self.u_l_j / (ml * fl.cp_l);
        let u0_v = fl.h_fg_nbp - fl.r_gas * fl.t_nbp_k;
        let t_v = fl.t_nbp_k + (self.u_v_j / mv - u0_v) / fl.cv_v;
        let v_l = (ml / fl.rho_l_nbp).clamp(1e-9, spec.volume_m3 * 0.999);
        let v_v = (spec.volume_m3 - v_l).max(1e-9);
        let p = (mv * fl.r_gas * t_v.max(1.0) / v_v).max(10.0);
        (t_l, t_v, p, v_l, v_v)
    }
}

/// Time-history sample of a cryogenic tank simulation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CryoTankSample {
    pub time_s: f64,
    pub pressure_pa: f64,
    pub t_liquid_k: f64,
    pub t_ullage_k: f64,
    pub t_sat_k: f64,
    pub fill_fraction: f64,
    pub m_l_kg: f64,
    pub m_v_kg: f64,
    pub m_dot_evap_kg_s: f64,
    pub m_dot_vent_kg_s: f64,
    pub mass_balance_error_rel: f64,
    pub energy_balance_error_rel: f64,
}

fn cryo_rhs(
    spec: &CryoTankSpec,
    ml: f64,
    mv: f64,
    ul: f64,
    uv: f64,
) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let st = CryoTankState {
        time_s: 0.0,
        m_l_kg: ml,
        m_v_kg: mv,
        u_l_j: ul,
        u_v_j: uv,
        m_vented_kg: 0.0,
        h_vented_j: 0.0,
        m_drained_kg: 0.0,
        h_drained_j: 0.0,
        q_in_cum_j: 0.0,
    };
    let fl = &spec.fluid;
    let (t_l, t_v, p, _, _) = st.recover(spec);
    let t_s = fl.t_sat(p);
    let h_l = fl.h_liq(t_l);
    let h_v = fl.h_vap(t_v);
    let h_fs = fl.h_liq(t_s);
    let h_gs = fl.h_vap(t_s);
    let h_fgs = (h_gs - h_fs).max(1.0);

    let f_l = spec.liquid_heat_fraction.clamp(0.0, 1.0);
    let q_l = f_l * spec.heat_ingress_w;
    let q_v = (1.0 - f_l) * spec.heat_ingress_w;

    let q_vi = spec.h_vi_w_m2k * spec.interface_area_m2 * (t_v - t_s);
    let q_li = spec.h_li_w_m2k * spec.interface_area_m2 * (t_l - t_s);
    let m_evap = if ml > 1e-6 { (q_li + q_vi) / h_fgs } else { 0.0 };

    let m_vent = if p > spec.p_relief_pa {
        spec.prv_gain_kg_s * (p - spec.p_relief_pa) / spec.p_relief_pa.max(1.0)
    } else {
        0.0
    };
    let m_drain = if ml > 1e-4 { spec.m_dot_drain_kg_s.max(0.0) } else { 0.0 };
    let m_press = spec.m_dot_press_kg_s.max(0.0);
    let h_press = fl.h_vap(spec.t_press_k);

    let dml = -m_evap - m_drain;
    let dmv = m_evap - m_vent + m_press;
    let dv_l_dt = dml / fl.rho_l_nbp;
    let dv_v_dt = -dv_l_dt;

    let dul = q_l - q_li - p * dv_l_dt - m_evap * h_fs - m_drain * h_l;
    let duv = q_v - q_vi - p * dv_v_dt + m_evap * h_gs - m_vent * h_v + m_press * h_press;
    (dml, dmv, dul, duv, m_vent, m_vent * h_v, m_drain, m_drain * h_l, m_evap, p)
}

/// Integrates the two-zone cryogenic tank ODE system over `[0, duration_s]` using 4th-order RK4.
pub fn simulate_cryo_tank(
    spec: &CryoTankSpec,
    initial: CryoTankState,
    duration_s: f64,
    dt_s: f64,
    sample_stride: usize,
) -> (CryoTankState, Vec<CryoTankSample>) {
    let dt = dt_s.max(1e-4);
    let n_steps = (duration_s / dt).round().max(1.0) as usize;
    let stride = sample_stride.max(1);
    let mut s = initial;
    let m0 = initial.m_l_kg + initial.m_v_kg;
    let e0 = initial.u_l_j + initial.u_v_j;
    let mut out = Vec::with_capacity(n_steps / stride + 2);

    let push_sample = |s: &CryoTankState, m_evap: f64, m_vent: f64, out: &mut Vec<CryoTankSample>| {
        let (t_l, t_v, p, v_l, _) = s.recover(spec);
        let t_s = spec.fluid.t_sat(p);
        let m_tot = s.m_l_kg + s.m_v_kg + s.m_vented_kg + s.m_drained_kg;
        let m_in = spec.m_dot_press_kg_s * s.time_s;
        let mass_err = (m_tot - (m0 + m_in)).abs() / m0.max(1.0);
        let e_tot = s.u_l_j + s.u_v_j + s.h_vented_j + s.h_drained_j;
        let e_in = s.q_in_cum_j + spec.m_dot_press_kg_s * spec.fluid.h_vap(spec.t_press_k) * s.time_s;
        let ener_scale = s.q_in_cum_j.abs().max(e0.abs()).max(1.0);
        let ener_err = ((e_tot - e0) - e_in).abs() / ener_scale;
        out.push(CryoTankSample {
            time_s: s.time_s,
            pressure_pa: p,
            t_liquid_k: t_l,
            t_ullage_k: t_v,
            t_sat_k: t_s,
            fill_fraction: v_l / spec.volume_m3,
            m_l_kg: s.m_l_kg,
            m_v_kg: s.m_v_kg,
            m_dot_evap_kg_s: m_evap,
            m_dot_vent_kg_s: m_vent,
            mass_balance_error_rel: mass_err,
            energy_balance_error_rel: ener_err,
        });
    };

    push_sample(&s, 0.0, 0.0, &mut out);

    for step in 1..=n_steps {
        let k1 = cryo_rhs(spec, s.m_l_kg, s.m_v_kg, s.u_l_j, s.u_v_j);
        let k2 = cryo_rhs(
            spec,
            s.m_l_kg + 0.5 * dt * k1.0,
            s.m_v_kg + 0.5 * dt * k1.1,
            s.u_l_j + 0.5 * dt * k1.2,
            s.u_v_j + 0.5 * dt * k1.3,
        );
        let k3 = cryo_rhs(
            spec,
            s.m_l_kg + 0.5 * dt * k2.0,
            s.m_v_kg + 0.5 * dt * k2.1,
            s.u_l_j + 0.5 * dt * k2.2,
            s.u_v_j + 0.5 * dt * k2.3,
        );
        let k4 = cryo_rhs(
            spec,
            s.m_l_kg + dt * k3.0,
            s.m_v_kg + dt * k3.1,
            s.u_l_j + dt * k3.2,
            s.u_v_j + dt * k3.3,
        );

        s.m_l_kg += (dt / 6.0) * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0);
        s.m_v_kg += (dt / 6.0) * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1);
        s.u_l_j += (dt / 6.0) * (k1.2 + 2.0 * k2.2 + 2.0 * k3.2 + k4.2);
        s.u_v_j += (dt / 6.0) * (k1.3 + 2.0 * k2.3 + 2.0 * k3.3 + k4.3);
        s.m_vented_kg += (dt / 6.0) * (k1.4 + 2.0 * k2.4 + 2.0 * k3.4 + k4.4);
        s.h_vented_j += (dt / 6.0) * (k1.5 + 2.0 * k2.5 + 2.0 * k3.5 + k4.5);
        s.m_drained_kg += (dt / 6.0) * (k1.6 + 2.0 * k2.6 + 2.0 * k3.6 + k4.6);
        s.h_drained_j += (dt / 6.0) * (k1.7 + 2.0 * k2.7 + 2.0 * k3.7 + k4.7);
        s.q_in_cum_j += spec.heat_ingress_w * dt;
        s.time_s = step as f64 * dt;

        if step % stride == 0 || step == n_steps {
            let mv_avg = (k1.4 + 2.0 * k2.4 + 2.0 * k3.4 + k4.4) / 6.0;
            let me_avg = (k1.8 + 2.0 * k2.8 + 2.0 * k3.8 + k4.8) / 6.0;
            push_sample(&s, me_avg, mv_avg, &mut out);
        }
    }

    (s, out)
}

/// First five roots $\lambda_n$ of $J_1'(\lambda_n) = 0$ for cylindrical lateral sloshing
/// (Abramson, NASA SP-106, Table 2.1).
pub const CYLINDRICAL_SLOSH_ROOTS: [f64; 5] = [
    1.841_183_781_340_659,
    5.331_442_773_525_033,
    8.536_316_366_346_286,
    11.706_004_902_592_06,
    14.863_588_633_909_04,
];

/// Capillary Bond-number free-surface regime classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BondRegime {
    /// $\mathrm{Bo} > 10$: gravity-dominated flat free surface (linear Abramson slosh valid).
    GravityDominated,
    /// $1 \le \mathrm{Bo} \le 10$: transitional meniscus curvature regime.
    Transitional,
    /// $\mathrm{Bo} < 1$: capillary / surface-tension dominated micro-g regime.
    CapillaryDominated,
}

/// Single lateral slosh mode of an upright circular cylindrical tank (Abramson, NASA SP-106, Ch. 6).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SloshMode {
    pub mode_index: usize,
    /// Root $\lambda_n$ of $J_1'(\lambda_n) = 0$.
    pub lambda_n: f64,
    /// Sloshing mass $m_n$ [kg].
    pub mass_kg: f64,
    /// Modal natural angular frequency $\omega_n$ [rad/s].
    pub omega_rad_s: f64,
    /// Modal frequency $f_n = \omega_n / (2\pi)$ [Hz].
    pub freq_hz: f64,
    /// Spring-mass attachment height above tank bottom $h_n$ [m].
    pub height_from_bottom_m: f64,
    /// Spring stiffness $k_n = m_n \omega_n^2$ [N/m].
    pub stiffness_n_m: f64,
    /// Equivalent pendulum length $L_n = g_{\text{eff}} / \omega_n^2$ [m].
    pub pendulum_length_m: f64,
    /// Bare smooth-wall viscous damping ratio $\zeta_n$ (Miles / Stephens–Leonard–Silveira).
    pub damping_ratio: f64,
}

/// Complete equivalent spring-mass / pendulum mechanical model of a cylindrical tank.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SloshModel {
    pub total_liquid_mass_kg: f64,
    /// Rigid (impulsive) mass $m_0 = m - \sum m_n$ [kg].
    pub rigid_mass_kg: f64,
    /// Vertical center of rigid mass above tank bottom $h_0$ [m] (from first moment conservation).
    pub rigid_height_from_bottom_m: f64,
    /// Capillary Bond number $\mathrm{Bo} = \rho_l g_{\text{eff}} R^2 / \sigma$.
    pub bond_number: f64,
    pub bond_regime: BondRegime,
    pub modes: Vec<SloshMode>,
}

/// Computes equivalent spring-mass & pendulum parameters for an upright circular cylindrical tank
/// of radius `radius_m` and liquid depth `depth_m` under effective axial acceleration `g_eff_m_s2`.
pub fn cylindrical_slosh_modes(
    fluid: &CryogenProps,
    radius_m: f64,
    depth_m: f64,
    g_eff_m_s2: f64,
    n_modes: usize,
) -> SloshModel {
    let r = radius_m.max(1e-4);
    let h = depth_m.max(1e-4);
    let g = g_eff_m_s2.abs().max(1e-9);
    let m_tot = fluid.rho_l_nbp * PI * r * r * h;
    let bo = fluid.rho_l_nbp * g * r * r / fluid.surface_tension_n_m.max(1e-12);
    let regime = if bo > 10.0 {
        BondRegime::GravityDominated
    } else if bo >= 1.0 {
        BondRegime::Transitional
    } else {
        BondRegime::CapillaryDominated
    };

    let count = n_modes.clamp(1, CYLINDRICAL_SLOSH_ROOTS.len());
    let mut modes = Vec::with_capacity(count);
    let mut sum_m = 0.0;
    let mut sum_mh = 0.0;
    // Stephens, Leonard & Silveira (NASA TN D-1197 / SP-106 Eq. 4.35) smooth-wall damping correlation
    let gal_inv = fluid.nu_l_m2s / (g.sqrt() * r.powf(1.5));
    let zeta_base = 0.79 * gal_inv.sqrt() * (1.0 + 0.318 / (h / r).sinh().max(1e-6));

    for (idx, &lam) in CYLINDRICAL_SLOSH_ROOTS.iter().take(count).enumerate() {
        let th = (lam * h / r).tanh();
        let omega = (lam * g / r * th).sqrt();
        let mn = m_tot * (2.0 * r / (lam * h * (lam * lam - 1.0))) * th;
        let hn = h - (r / lam) * (0.5 * lam * h / r).tanh();
        let kn = mn * omega * omega;
        let ln = g / (omega * omega);
        sum_m += mn;
        sum_mh += mn * hn;
        modes.push(SloshMode {
            mode_index: idx + 1,
            lambda_n: lam,
            mass_kg: mn,
            omega_rad_s: omega,
            freq_hz: omega / (2.0 * PI),
            height_from_bottom_m: hn,
            stiffness_n_m: kn,
            pendulum_length_m: ln,
            damping_ratio: zeta_base.clamp(1e-5, 0.25),
        });
    }

    let m0 = (m_tot - sum_m).max(1e-9);
    let h0 = ((m_tot * 0.5 * h - sum_mh) / m0).clamp(0.0, h);

    SloshModel {
        total_liquid_mass_kg: m_tot,
        rigid_mass_kg: m0,
        rigid_height_from_bottom_m: h0,
        bond_number: bo,
        bond_regime: regime,
        modes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cryo_boiloff_and_slosh_sanity() {
        let spec = nasa_ksite_lh2_preset(0.49, 3.5);
        let init = CryoTankState::equilibrium(&spec, 0.49, 101_325.0);
        let (_, samples) = simulate_cryo_tank(&spec, init, 200.0, 0.5, 50);
        let last = samples.last().unwrap();
        assert!(last.mass_balance_error_rel < 1e-12);
        assert!(last.energy_balance_error_rel < 1e-10);
        assert!(last.pressure_pa > 101_325.0);

        let slosh = cylindrical_slosh_modes(&spec.fluid, 1.5, 2.0, 9.81, 3);
        let lam1: f64 = 1.841_183_781_340_659;
        let w1_ex = (lam1 * 9.81 / 1.5 * (lam1 * 2.0 / 1.5).tanh()).sqrt();
        assert!((slosh.modes[0].omega_rad_s - w1_ex).abs() < 1e-12);
        assert!(matches!(slosh.bond_regime, BondRegime::GravityDominated));
    }
}
