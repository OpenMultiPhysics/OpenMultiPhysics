//! Johnson-Cook strain-rate & thermal-softening viscoplasticity with Taylor-Quinney
//! adiabatic heating and cumulative fracture damage.
//!
//! References:
//! - Johnson, G. R. & Cook, W. H., "A constitutive model and data for metals subjected to
//!   large strains, high strain rates and high temperatures", The Hague (1983).
//! - Johnson, G. R. & Cook, W. H., "Fracture characteristics of three metals subjected to
//!   various strains, strain rates, temperatures and pressures", Eng. Fract. Mech. 21(1), 31-48 (1985).

/// Johnson-Cook plasticity, thermal, and cumulative damage parameters.
#[derive(Debug, Clone, Copy)]
pub struct JohnsonCookParams {
    pub name: &'static str,
    /// Young's modulus (Pa) and Poisson's ratio (-).
    pub e_pa: f64,
    pub nu: f64,
    /// Density (kg/m^3) and specific heat capacity (J/(kg*K)).
    pub rho_kg_m3: f64,
    pub cp_j_kg_k: f64,
    /// Taylor-Quinney fraction of plastic work converted to heat (typically 0.90).
    pub beta_tq: f64,
    /// Johnson-Cook strength constants: `A` (Pa), `B` (Pa), `n` (-), `C` (-), `m` (-).
    pub a_pa: f64,
    pub b_pa: f64,
    pub n: f64,
    pub c: f64,
    pub m: f64,
    /// Reference strain rate (1/s, typically 1.0), reference temp (K), melt temp (K).
    pub eps_dot_0: f64,
    pub t_ref_k: f64,
    pub t_melt_k: f64,
    /// Johnson-Cook cumulative damage constants `[D1, D2, D3, D4, D5]` in
    /// `eps_f = (D1 + D2 * exp(D3 * sigma*)) * (1 + D4 * ln(eps_dot*)) * (1 + D5 * T*)`
    /// where `sigma* = sigma_mean / sigma_eq` (with `D3 < 0` so tension decreases `eps_f`).
    pub d_damage: [f64; 5],
}

impl JohnsonCookParams {
    /// Standard OFHC Copper preset (Johnson & Cook 1983, 1985 open literature parameters).
    pub fn ofhc_copper() -> Self {
        Self {
            name: "OFHC Copper",
            e_pa: 124.0e9,
            nu: 0.34,
            rho_kg_m3: 8960.0,
            cp_j_kg_k: 383.0,
            beta_tq: 0.90,
            a_pa: 90.0e6,
            b_pa: 292.0e6,
            n: 0.31,
            c: 0.025,
            m: 1.09,
            eps_dot_0: 1.0,
            t_ref_k: 298.0,
            t_melt_k: 1356.0,
            d_damage: [0.54, 4.89, -3.03, 0.014, 1.12],
        }
    }

    /// Standard Aluminum 6061-T6 automotive crash-rail alloy (open Lesuer / Schwer J-C fit).
    pub fn al_6061_t6() -> Self {
        Self {
            name: "Al 6061-T6",
            e_pa: 68.9e9,
            nu: 0.33,
            rho_kg_m3: 2700.0,
            cp_j_kg_k: 896.0,
            beta_tq: 0.90,
            a_pa: 324.0e6,
            b_pa: 114.0e6,
            n: 0.42,
            c: 0.002,
            m: 1.34,
            eps_dot_0: 1.0,
            t_ref_k: 298.0,
            t_melt_k: 925.0,
            d_damage: [-0.77, 1.45, -0.47, 0.0, 1.60],
        }
    }

    /// Standard AISI 4340 high-strength structural steel (Johnson & Cook 1983, 1985).
    pub fn steel_4340() -> Self {
        Self {
            name: "AISI 4340 Steel",
            e_pa: 205.0e9,
            nu: 0.29,
            rho_kg_m3: 7850.0,
            cp_j_kg_k: 477.0,
            beta_tq: 0.90,
            a_pa: 792.0e6,
            b_pa: 510.0e6,
            n: 0.26,
            c: 0.014,
            m: 1.03,
            eps_dot_0: 1.0,
            t_ref_k: 298.0,
            t_melt_k: 1793.0,
            d_damage: [0.05, 3.44, -2.12, 0.002, 0.61],
        }
    }

    /// Shear modulus `G = E / (2 * (1 + nu))` (Pa).
    #[inline]
    pub fn shear_modulus(&self) -> f64 {
        self.e_pa / (2.0 * (1.0 + self.nu))
    }

    /// Bulk modulus `K = E / (3 * (1 - 2*nu))` (Pa).
    #[inline]
    pub fn bulk_modulus(&self) -> f64 {
        self.e_pa / (3.0 * (1.0 - 2.0 * self.nu))
    }

    /// Homologous temperature `T* = clamp((T - T_ref) / (T_melt - T_ref), 0, 1)`.
    #[inline]
    pub fn homologous_temp(&self, temp_k: f64) -> f64 {
        ((temp_k - self.t_ref_k) / (self.t_melt_k - self.t_ref_k).max(1.0)).clamp(0.0, 1.0)
    }

    /// Johnson-Cook equivalent flow stress `sigma_y(eps_p, eps_dot_p, T)` (Pa).
    pub fn flow_stress(&self, eps_p: f64, eps_dot_p: f64, temp_k: f64) -> f64 {
        let ep = eps_p.max(0.0);
        let strain_term = self.a_pa + self.b_pa * ep.powf(self.n);
        let ed_star = (eps_dot_p / self.eps_dot_0.max(1e-12)).max(1.0);
        let rate_term = 1.0 + self.c * ed_star.ln();
        let t_star = self.homologous_temp(temp_k);
        let thermal_term = (1.0 - t_star.powf(self.m)).max(0.0);
        strain_term * rate_term * thermal_term
    }

    /// Johnson-Cook fracture equivalent strain `eps_f(sigma*, eps_dot_p, T)`.
    pub fn fracture_strain(&self, triaxiality: f64, eps_dot_p: f64, temp_k: f64) -> f64 {
        let [d1, d2, d3, d4, d5] = self.d_damage;
        let tri = triaxiality.clamp(-2.0, 3.0);
        let term1 = (d1 + d2 * (d3 * tri).exp()).max(1e-4);
        let ed_star = (eps_dot_p / self.eps_dot_0.max(1e-12)).max(1.0);
        let term2 = (1.0 + d4 * ed_star.ln()).max(0.1);
        let t_star = self.homologous_temp(temp_k);
        let term3 = (1.0 + d5 * t_star).max(0.1);
        term1 * term2 * term3
    }
}

/// 1D uniaxial Johnson-Cook material state.
#[derive(Debug, Clone, Copy)]
pub struct JcState1d {
    pub strain_total: f64,
    pub strain_plastic: f64,
    pub stress_pa: f64,
    pub temp_k: f64,
    pub damage: f64,
    pub fractured: bool,
}

impl JcState1d {
    pub fn new(t_init_k: f64) -> Self {
        Self {
            strain_total: 0.0,
            strain_plastic: 0.0,
            stress_pa: 0.0,
            temp_k: t_init_k,
            damage: 0.0,
            fractured: false,
        }
    }
}

/// 3D Voigt (`[xx, yy, zz, xy, yz, xz]`) Johnson-Cook material state.
#[derive(Debug, Clone, Copy)]
pub struct JcState3d {
    /// Elastic total strain in Voigt vector with engineering shear `[exx, eyy, ezz, gxy, gyz, gxz]`.
    pub stress_pa: [f64; 6],
    pub eq_plastic_strain: f64,
    pub temp_k: f64,
    pub damage: f64,
    pub fractured: bool,
}

impl JcState3d {
    pub fn new(t_init_k: f64) -> Self {
        Self {
            stress_pa: [0.0; 6],
            eq_plastic_strain: 0.0,
            temp_k: t_init_k,
            damage: 0.0,
            fractured: false,
        }
    }
}

/// Exact implicit radial-return update for 1D uniaxial Johnson-Cook with adiabatic heating.
pub fn step_jc_uniaxial(
    mat: &JohnsonCookParams,
    state: &mut JcState1d,
    d_eps_total: f64,
    dt_s: f64,
    adiabatic: bool,
) {
    state.strain_total += d_eps_total;
    if state.fractured {
        state.stress_pa = 0.0;
        return;
    }

    let sig_trial = state.stress_pa + mat.e_pa * d_eps_total;
    let abs_trial = sig_trial.abs();
    let sign = if sig_trial >= 0.0 { 1.0 } else { -1.0 };

    // Trial yield at zero increment rate (use dt strain-rate estimate threshold).
    let eps_dot_min = (d_eps_total.abs() / dt_s.max(1e-12)).min(mat.eps_dot_0);
    let sig_y0 = mat.flow_stress(state.strain_plastic, eps_dot_min, state.temp_k);
    if abs_trial <= sig_y0 {
        state.stress_pa = sig_trial;
        return;
    }

    let inv_rho_cp = if adiabatic {
        mat.beta_tq / (mat.rho_kg_m3 * mat.cp_j_kg_k)
    } else {
        0.0
    };
    let d_eps_max = (abs_trial / mat.e_pa).max(1e-15);

    // Consistency residual g(d_p) = (abs_trial - E * d_p) - sigma_JC(ep_n + d_p, d_p/dt, T_n + dT)
    let eval_g = |d_p: f64| -> (f64, f64, f64) {
        let sig_cand = (abs_trial - mat.e_pa * d_p).max(0.0);
        let d_t = 0.5 * (abs_trial.min(sig_cand) + sig_cand) * d_p * inv_rho_cp;
        let t_new = state.temp_k + d_t;
        let ed_p = d_p / dt_s.max(1e-12);
        let sig_y = mat.flow_stress(state.strain_plastic + d_p, ed_p, t_new);
        (sig_cand - sig_y, sig_cand, t_new)
    };

    let mut lo = 0.0;
    let mut hi = d_eps_max;
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        let (g_mid, _, _) = eval_g(mid);
        if g_mid > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-14 {
            break;
        }
    }
    let d_p = 0.5 * (lo + hi);
    let (_, sig_final_abs, t_new) = eval_g(d_p);

    state.strain_plastic += d_p;
    state.stress_pa = sign * sig_final_abs;
    state.temp_k = t_new;

    // Uniaxial triaxiality = sign * (1/3).
    let tri = sign / 3.0;
    let eps_f = mat.fracture_strain(tri, d_p / dt_s.max(1e-12), t_new);
    state.damage += d_p / eps_f;
    if state.damage >= 1.0 {
        state.damage = 1.0;
        state.fractured = true;
        state.stress_pa = 0.0;
    }
}

/// 3D J2 radial return mapping with Johnson-Cook strain-rate & adiabatic thermal softening.
///
/// `d_eps_voigt = [dexx, deyy, dezz, dgxy, dgyz, dgxz]` (engineering shear components).
pub fn step_jc_3d(
    mat: &JohnsonCookParams,
    state: &mut JcState3d,
    d_eps_voigt: [f64; 6],
    dt_s: f64,
    adiabatic: bool,
) {
    if state.fractured {
        state.stress_pa = [0.0; 6];
        return;
    }
    let g = mat.shear_modulus();
    let k_bulk = mat.bulk_modulus();
    let de_v = d_eps_voigt[0] + d_eps_voigt[1] + d_eps_voigt[2];
    let mean_de = de_v / 3.0;

    // Trial stress
    let sig_tr = [
        state.stress_pa[0] + 2.0 * g * (d_eps_voigt[0] - mean_de) + k_bulk * de_v,
        state.stress_pa[1] + 2.0 * g * (d_eps_voigt[1] - mean_de) + k_bulk * de_v,
        state.stress_pa[2] + 2.0 * g * (d_eps_voigt[2] - mean_de) + k_bulk * de_v,
        state.stress_pa[3] + g * d_eps_voigt[3],
        state.stress_pa[4] + g * d_eps_voigt[4],
        state.stress_pa[5] + g * d_eps_voigt[5],
    ];
    let p_tr = (sig_tr[0] + sig_tr[1] + sig_tr[2]) / 3.0;
    let s_tr = [
        sig_tr[0] - p_tr,
        sig_tr[1] - p_tr,
        sig_tr[2] - p_tr,
        sig_tr[3],
        sig_tr[4],
        sig_tr[5],
    ];
    let s_norm_sq = s_tr[0] * s_tr[0]
        + s_tr[1] * s_tr[1]
        + s_tr[2] * s_tr[2]
        + 2.0 * (s_tr[3] * s_tr[3] + s_tr[4] * s_tr[4] + s_tr[5] * s_tr[5]);
    let seq_tr = (1.5 * s_norm_sq).sqrt();

    let sig_y0 = mat.flow_stress(state.eq_plastic_strain, mat.eps_dot_0, state.temp_k);
    if seq_tr <= sig_y0 || seq_tr < 1e-12 {
        state.stress_pa = sig_tr;
        return;
    }

    let inv_rho_cp = if adiabatic {
        mat.beta_tq / (mat.rho_kg_m3 * mat.cp_j_kg_k)
    } else {
        0.0
    };
    let d_p_max = seq_tr / (3.0 * g);

    let eval_g = |d_p: f64| -> (f64, f64, f64) {
        let sig_cand = (seq_tr - 3.0 * g * d_p).max(0.0);
        let d_t = sig_cand * d_p * inv_rho_cp;
        let t_new = state.temp_k + d_t;
        let ed_p = d_p / dt_s.max(1e-12);
        let sig_y = mat.flow_stress(state.eq_plastic_strain + d_p, ed_p, t_new);
        (sig_cand - sig_y, sig_cand, t_new)
    };

    let mut lo = 0.0;
    let mut hi = d_p_max;
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        if eval_g(mid).0 > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-14 {
            break;
        }
    }
    let d_p = 0.5 * (lo + hi);
    let (_, sig_eq, t_new) = eval_g(d_p);
    let scale = (sig_eq / seq_tr).clamp(0.0, 1.0);

    state.stress_pa = [
        p_tr + scale * s_tr[0],
        p_tr + scale * s_tr[1],
        p_tr + scale * s_tr[2],
        scale * s_tr[3],
        scale * s_tr[4],
        scale * s_tr[5],
    ];
    state.eq_plastic_strain += d_p;
    state.temp_k = t_new;

    let tri = p_tr / sig_eq.max(1.0);
    let eps_f = mat.fracture_strain(tri, d_p / dt_s.max(1e-12), t_new);
    state.damage += d_p / eps_f;
    if state.damage >= 1.0 {
        state.damage = 1.0;
        state.fractured = true;
        state.stress_pa = [0.0; 6];
    }
}

/// Trace of uniaxial Johnson-Cook tensile/compression experiment at constant engineering/true strain rate.
#[derive(Debug, Clone)]
pub struct JcUniaxialTrace {
    pub strain: Vec<f64>,
    pub plastic_strain: Vec<f64>,
    pub stress_pa: Vec<f64>,
    pub temp_k: Vec<f64>,
    pub damage: Vec<f64>,
}

/// Simulates uniaxial constant strain-rate Johnson-Cook stress-strain loading up to `max_strain`.
pub fn simulate_adiabatic_uniaxial_jc(
    mat: &JohnsonCookParams,
    max_strain: f64,
    strain_rate: f64,
    n_steps: usize,
    adiabatic: bool,
) -> JcUniaxialTrace {
    let n = n_steps.max(10);
    let dt_s = max_strain.abs() / (strain_rate.abs().max(1e-9) * n as f64);
    let d_eps = max_strain / n as f64;
    let mut state = JcState1d::new(mat.t_ref_k);

    let mut trace = JcUniaxialTrace {
        strain: Vec::with_capacity(n + 1),
        plastic_strain: Vec::with_capacity(n + 1),
        stress_pa: Vec::with_capacity(n + 1),
        temp_k: Vec::with_capacity(n + 1),
        damage: Vec::with_capacity(n + 1),
    };
    trace.strain.push(0.0);
    trace.plastic_strain.push(0.0);
    trace.stress_pa.push(0.0);
    trace.temp_k.push(state.temp_k);
    trace.damage.push(0.0);

    for _ in 0..n {
        step_jc_uniaxial(mat, &mut state, d_eps, dt_s, adiabatic);
        trace.strain.push(state.strain_total);
        trace.plastic_strain.push(state.strain_plastic);
        trace.stress_pa.push(state.stress_pa);
        trace.temp_k.push(state.temp_k);
        trace.damage.push(state.damage);
    }
    trace
}
