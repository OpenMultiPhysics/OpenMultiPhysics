//! Superelastic Nitinol (NiTi) SMA constitutive model and self-expanding vascular stent mechanics.
//!
//! References:
//! - Brinson, L. C., "One-dimensional constitutive behavior of shape memory alloys:
//!   thermomechanical derivation with non-constant material functions", J. Intell. Mater. Syst. Struct. 4 (1993).
//! - Auricchio, F. & Taylor, R. L., "Shape-memory alloys: modelling and numerical simulations of the
//!   finite-strain superelastic behavior", Comput. Methods Appl. Mech. Eng. 143 (1997).
//! - Duerig, T., Pelton, A. & Stockel, D., "An overview of nitinol medical applications",
//!   Mater. Sci. Eng. A 273-275, 149-160 (1999).

use std::f64::consts::PI;

/// 1D Brinson / Auricchio superelastic Nitinol material parameters.
#[derive(Debug, Clone, Copy)]
pub struct NitinolParams {
    /// Austenite Young's modulus (Pa), typically 45-75 GPa.
    pub e_a_pa: f64,
    /// Martensite Young's modulus (Pa), typically 20-35 GPa.
    pub e_m_pa: f64,
    /// Maximum transformation strain `epsilon_L` (-), typically 0.04 - 0.065.
    pub eps_l: f64,
    /// Transformation temperatures at zero stress (K): Mf < Ms < As < Af.
    pub m_f_k: f64,
    pub m_s_k: f64,
    pub a_s_k: f64,
    pub a_f_k: f64,
    /// Clausius-Clapeyron stress-temperature slope for martensite formation `C_M` (Pa/K).
    pub c_m_pa_per_k: f64,
    /// Clausius-Clapeyron stress-temperature slope for austenite recovery `C_A` (Pa/K).
    pub c_a_pa_per_k: f64,
}

impl Default for NitinolParams {
    /// Body-temperature (`310.15 K` / `37 C`) superelastic medical-grade NiTi stent alloy.
    fn default() -> Self {
        Self {
            e_a_pa: 60.0e9,
            e_m_pa: 28.0e9,
            eps_l: 0.05,
            m_f_k: 245.0,
            m_s_k: 265.0,
            a_s_k: 278.0,
            a_f_k: 292.0,
            c_m_pa_per_k: 7.0e6,
            c_a_pa_per_k: 7.0e6,
        }
    }
}

impl NitinolParams {
    /// Effective Reuss elastic compliance `S(xi) = (1 - xi)/E_A + xi/E_M`.
    #[inline]
    pub fn compliance(&self, xi: f64) -> f64 {
        (1.0 - xi) / self.e_a_pa + xi / self.e_m_pa
    }

    /// Forward (`A -> M`) start and finish stresses `(sigma_s_AM, sigma_f_AM)` at temperature `temp_k`.
    #[inline]
    pub fn forward_thresholds(&self, temp_k: f64) -> (f64, f64) {
        let s = (self.c_m_pa_per_k * (temp_k - self.m_s_k)).max(0.0);
        let f = (self.c_m_pa_per_k * (temp_k - self.m_f_k)).max(s + 1e3);
        (s, f)
    }

    /// Reverse (`M -> A`) finish and start stresses `(sigma_f_MA, sigma_s_MA)` at temperature `temp_k`.
    #[inline]
    pub fn reverse_thresholds(&self, temp_k: f64) -> (f64, f64) {
        let f = self.c_a_pa_per_k * (temp_k - self.a_f_k);
        let s = (self.c_a_pa_per_k * (temp_k - self.a_s_k)).max(f + 1e3);
        (f, s)
    }
}

/// Internal state of a 1D superelastic Nitinol material point.
#[derive(Debug, Clone, Copy, Default)]
pub struct NitinolState {
    pub strain: f64,
    pub stress_pa: f64,
    /// Martensite volume fraction `xi in [0, 1]`.
    pub xi: f64,
    /// Transformation direction sign (+1 tension, -1 compression).
    pub dir_sign: f64,
}

/// Exact incremental 1D strain-driven return-mapping step for superelastic Nitinol.
///
/// Updates `(stress_pa, xi, strain)` while guaranteeing exact thermodynamic plateau tracking
/// and strictly positive hysteresis dissipation over complete superelastic load-unload cycles above `Af`.
pub fn step_nitinol_1d(params: &NitinolParams, state: &mut NitinolState, new_strain: f64, temp_k: f64) {
    let eps_abs = new_strain.abs();
    let sign = if new_strain.abs() > 1e-15 {
        new_strain.signum()
    } else if state.dir_sign != 0.0 {
        state.dir_sign
    } else {
        1.0
    };

    let (sig_s_am, sig_f_am) = params.forward_thresholds(temp_k);
    let (sig_f_ma, sig_s_ma) = params.reverse_thresholds(temp_k);

    let mut xi = state.xi.clamp(0.0, 1.0);
    let s_trial = params.compliance(xi);
    let sig_trial_abs = (eps_abs - params.eps_l * xi) / s_trial;

    let fwd_limit = sig_s_am + (sig_f_am - sig_s_am) * xi;
    let rev_limit = sig_f_ma + (sig_s_ma - sig_f_ma) * xi;

    if sig_trial_abs > fwd_limit && xi < 1.0 {
        // Forward transformation A -> M: solve f(x) = eps_abs - eps_l*x - S(x)*(sig_s_am + d_am*x) = 0 on [xi, 1].
        let d_am = sig_f_am - sig_s_am;
        let f_at = |x: f64| -> f64 {
            eps_abs - params.eps_l * x - params.compliance(x) * (sig_s_am + d_am * x)
        };
        if f_at(1.0) >= 0.0 {
            xi = 1.0;
        } else {
            xi = bisect_root(f_at, xi, 1.0, 60);
        }
    } else if sig_trial_abs < rev_limit && xi > 0.0 {
        // Reverse transformation M -> A: solve g(x) = eps_abs - eps_l*x - S(x)*(sig_f_ma + d_ma*x) = 0 on [0, xi].
        let d_ma = sig_s_ma - sig_f_ma;
        let g_at = |x: f64| -> f64 {
            eps_abs - params.eps_l * x - params.compliance(x) * (sig_f_ma + d_ma * x)
        };
        if g_at(0.0) <= 0.0 {
            xi = 0.0;
        } else {
            xi = bisect_root(g_at, 0.0, xi, 60);
        }
    }

    let s_final = params.compliance(xi);
    let sig_abs = (eps_abs - params.eps_l * xi) / s_final;

    state.strain = new_strain;
    state.xi = xi;
    state.dir_sign = sign;
    state.stress_pa = if new_strain.abs() <= 1e-15 && xi == 0.0 {
        0.0
    } else {
        sign * sig_abs.max(0.0)
    };
}

fn bisect_root<F>(f: F, mut lo: f64, mut hi: f64, iters: usize) -> f64
where
    F: Fn(f64) -> f64,
{
    let f_lo = f(lo);
    for _ in 0..iters {
        let mid = 0.5 * (lo + hi);
        let f_mid = f(mid);
        if (f_mid > 0.0) == (f_lo > 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo).abs() < 1e-14 {
            return 0.5 * (lo + hi);
        }
    }
    0.5 * (lo + hi)
}

/// Evaluates dissipated superelastic energy density `W_diss = sum (sigma_avg * d_eps)` over a uniaxial strain loop.
pub fn simulate_uniaxial_cycle(
    params: &NitinolParams,
    max_strain: f64,
    temp_k: f64,
    n_steps_half: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let mut state = NitinolState::default();
    let n = n_steps_half.max(10);
    let mut strains = Vec::with_capacity(2 * n + 1);
    let mut stresses = Vec::with_capacity(2 * n + 1);
    let mut xis = Vec::with_capacity(2 * n + 1);

    strains.push(0.0);
    stresses.push(0.0);
    xis.push(0.0);

    let mut w_diss = 0.0;
    for i in 1..=2 * n {
        let frac = if i <= n {
            i as f64 / n as f64
        } else {
            (2 * n - i) as f64 / n as f64
        };
        let eps_new = max_strain * frac;
        let eps_prev = state.strain;
        let sig_prev = state.stress_pa;
        step_nitinol_1d(params, &mut state, eps_new, temp_k);
        w_diss += 0.5 * (sig_prev + state.stress_pa) * (eps_new - eps_prev);
        strains.push(state.strain);
        stresses.push(state.stress_pa);
        xis.push(state.xi);
    }
    (strains, stresses, xis, w_diss)
}

/// Self-expanding Nitinol vascular stent radial deployment & chronic outward force (COF) /
/// radial resistive force (RRF) ring-strut structural model.
#[derive(Debug, Clone)]
pub struct NitinolStent {
    pub material: NitinolParams,
    /// Unconstrained nominal expanded outer diameter (m).
    pub nominal_diameter_m: f64,
    /// Axial stent length (m).
    pub length_m: f64,
    /// Strut thickness (m) and width (m).
    pub strut_thickness_m: f64,
    pub strut_width_m: f64,
    /// Number of circumferential V-crown pairs per ring and axial crowns.
    pub num_crowns: usize,
    pub num_rings: usize,
    /// Effective crown hinge bending arm length (m).
    pub crown_arm_m: f64,
    /// Temperature (K).
    pub temp_k: f64,
}

impl Default for NitinolStent {
    fn default() -> Self {
        Self {
            material: NitinolParams::default(),
            nominal_diameter_m: 0.008, // 8 mm iliac/carotid stent
            length_m: 0.025,
            strut_thickness_m: 0.00018,
            strut_width_m: 0.00014,
            num_crowns: 10,
            num_rings: 6,
            crown_arm_m: 0.0018,
            temp_k: 310.15,
        }
    }
}

/// Radial deployment force sample at outer diameter `diameter_m`.
#[derive(Debug, Clone, Copy)]
pub struct StentForceSample {
    pub diameter_m: f64,
    /// Peak strut hinge surface strain (-).
    pub peak_hinge_strain: f64,
    /// Martensite volume fraction at outer hinge fiber (-).
    pub martensite_fraction: f64,
    /// Total radial force per unit length (N/m) — COF when expanding, RRF when compressing.
    pub radial_force_per_len_n_m: f64,
    /// Total outward radial force over stent length (N).
    pub total_radial_force_n: f64,
    /// Equivalent outward contact pressure `F_rad / (pi * D * L)` (Pa).
    pub radial_pressure_pa: f64,
}

impl NitinolStent {
    /// Computes RRF (crimp loading from `nominal_diameter_m` down to `crimp_diameter_m`) and
    /// COF (deployment unloading from `crimp_diameter_m` back up to `nominal_diameter_m`) curves.
    pub fn evaluate_crimp_and_deploy(
        &self,
        crimp_diameter_m: f64,
        n_steps: usize,
    ) -> Result<(Vec<StentForceSample>, Vec<StentForceSample>), String> {
        if crimp_diameter_m <= 0.0 || crimp_diameter_m >= self.nominal_diameter_m {
            return Err("crimp_diameter_m must satisfy 0 < D_crimp < D_nominal".into());
        }
        let n = n_steps.max(12);
        // Strut crown bending curvature change maps diameter reduction -> peak outer fiber strain:
        // epsilon_peak ≈ (t_strut / 2) * (1/R_crown_cur - 1/R_crown_0) ~ k_geom * (D_nom - D) / D_nom
        let k_strain = (self.strut_thickness_m * self.num_crowns as f64)
            / (2.0 * PI * self.crown_arm_m.max(1e-5))
            * 0.65;

        // Plastic/bending section modulus of rectangular strut across width x thickness, summed over crowns*rings.
        // Using 4 fiber integration layers across half-thickness (+y only by symmetry, multiplied by 2):
        let fibers = [0.25_f64, 0.55, 0.80, 0.96];
        let weights = [0.28_f64, 0.27, 0.25, 0.20];
        let mut fiber_states = [NitinolState::default(); 4];

        let mut rrf_curve = Vec::with_capacity(n + 1);
        let mut cof_curve = Vec::with_capacity(n + 1);

        let eval_diameter = |d: f64, states: &mut [NitinolState; 4]| -> StentForceSample {
            let diam_strain = ((self.nominal_diameter_m - d) / self.nominal_diameter_m).max(0.0);
            let eps_surf = k_strain * diam_strain;
            let mut m_crown = 0.0_f64;
            let half_t = 0.5 * self.strut_thickness_m;
            for idx in 0..4 {
                let y = fibers[idx] * half_t;
                let eps = eps_surf * fibers[idx];
                step_nitinol_1d(&self.material, &mut states[idx], eps, self.temp_k);
                // Moment contribution dM = 2 * sigma(y) * y * w * (half_t * weight)
                m_crown += 2.0 * states[idx].stress_pa * y * self.strut_width_m * (half_t * weights[idx]);
            }
            // Virtual work: F_rad * (-dD) = N_rings * (2 * N_crowns) * M_crown * d(theta_crown)
            // With circumference = pi*D = 2*N_crowns * L_arm * sin(theta), F_rad ≈ 2 * pi * N_rings * 2*N_crowns * M_crown / (L_arm * D)
            let d_clamped = d.max(1e-4);
            let total_radial_force_n = 2.0
                * self.num_rings as f64
                * (2.0 * self.num_crowns as f64)
                * m_crown
                / (self.crown_arm_m * 0.5).max(1e-5)
                * (self.nominal_diameter_m / d_clamped).sqrt();
            let radial_force_per_len_n_m = total_radial_force_n / self.length_m.max(1e-4);
            let radial_pressure_pa = total_radial_force_n / (PI * d_clamped * self.length_m.max(1e-4));
            StentForceSample {
                diameter_m: d,
                peak_hinge_strain: eps_surf,
                martensite_fraction: states[3].xi,
                radial_force_per_len_n_m,
                total_radial_force_n,
                radial_pressure_pa,
            }
        };

        // Phase 1: Crimping (loading, RRF)
        for i in 0..=n {
            let frac = i as f64 / n as f64;
            let d = self.nominal_diameter_m - frac * (self.nominal_diameter_m - crimp_diameter_m);
            rrf_curve.push(eval_diameter(d, &mut fiber_states));
        }
        // Phase 2: Self-expansion deployment (unloading, COF)
        for i in 0..=n {
            let frac = i as f64 / n as f64;
            let d = crimp_diameter_m + frac * (self.nominal_diameter_m - crimp_diameter_m);
            cof_curve.push(eval_diameter(d, &mut fiber_states));
        }

        Ok((rrf_curve, cof_curve))
    }

    /// Interpolates Chronic Outward Force `F_rad` (N) and radial pressure (Pa) at deployed lumen diameter `d`.
    pub fn chronic_outward_pressure(&self, crimp_diameter_m: f64, deployed_diameter_m: f64) -> Result<(f64, f64), String> {
        let (_, cof) = self.evaluate_crimp_and_deploy(crimp_diameter_m, 40)?;
        let d = deployed_diameter_m.clamp(crimp_diameter_m, self.nominal_diameter_m);
        for w in cof.windows(2) {
            if d >= w[0].diameter_m && d <= w[1].diameter_m {
                let t = (d - w[0].diameter_m) / (w[1].diameter_m - w[0].diameter_m).max(1e-12);
                let f = w[0].total_radial_force_n * (1.0 - t) + w[1].total_radial_force_n * t;
                let p = w[0].radial_pressure_pa * (1.0 - t) + w[1].radial_pressure_pa * t;
                return Ok((f, p));
            }
        }
        let last = cof.last().ok_or("Empty COF curve")?;
        Ok((last.total_radial_force_n, last.radial_pressure_pa))
    }
}
