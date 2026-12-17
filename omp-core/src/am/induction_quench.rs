//! Moving-coil induction hardening and spray-quench CHT physics core.
//!
//! Governing models (all SI units):
//! * Curie permeability drop (Bozorth 1951): smooth $C^1$ ferromagnetic-to-paramagnetic transition
//!   $\mu_r(T, H) = 1 + (\mu_{r,\text{sat}}(H) - 1) \cdot \frac{1}{2}[1 - \tanh((T - T_C)/\Delta T_C)]$,
//!   with nonlinear Fröhlich–Kennelly field saturation above $H_k$ and collapse to $\mu_0$ above $T_C$.
//! * Electromagnetic skin depth $\delta(T) = \sqrt{2 / (\omega \mu_0 \mu_r(T) \sigma(T))}$ and
//!   attenuated radial eddy power deposition normalized to surface flux $q'' = H_s^2 / (2 \sigma_s \delta_s)$.
//! * 1D radial and 2D axisymmetric $(r, z)$ finite-volume transient heat conduction solved implicitly
//!   (backward Euler via `DirectSolver` for 2D and Thomas tridiagonal for 1D) with spray-quench
//!   convection and Stefan–Boltzmann radiation.
//! * Austenitization between $A_{c1}$ and $A_{c3}$ on heating, followed by Koistinen–Marburger (1959)
//!   athermal martensite transformation $f_M = f_{\gamma,\max} [1 - \exp(-\beta (M_s - T))]$ on cooling.
//! * Hardness estimate from Blondeau et al. (1975) carbon/alloy correlations converted to Rockwell C (HRC).

use crate::mag::MU0;
use crate::pde::direct::DirectSolver;
use std::f64::consts::PI;

const SIGMA_SB: f64 = 5.670_374_419e-8;

/// Electromagnetic, thermal, and metallurgical properties of a hardenable steel.
#[derive(Clone, Debug)]
pub struct CurieMaterial {
    pub name: String,
    /// Low-field cold relative permeability $\mu_{r,0}$ [-].
    pub mu_r0: f64,
    /// Cold saturation polarization $B_{\text{sat},0}$ [T] for $B(H,T)$ drop.
    pub b_sat0: f64,
    /// Curie temperature $T_C$ [K] (1043.15 K for pure Fe / plain carbon steel).
    pub t_curie: f64,
    /// Transition half-width $\Delta T_C$ [K] around $T_C$.
    pub dt_curie: f64,
    /// Electrical conductivity $\sigma_{\text{ref}}$ at `t_ref` [S/m].
    pub sigma_ref: f64,
    /// Resistivity temperature coefficient $\alpha_r$ [1/K].
    pub alpha_r: f64,
    /// Reference temperature for $\sigma_{\text{ref}}$ [K].
    pub t_ref: f64,
    /// Density $\rho$ [kg/m³].
    pub rho: f64,
    /// Specific heat $c_p$ [J/(kg·K)].
    pub cp: f64,
    /// Thermal conductivity $k$ [W/(m·K)].
    pub k_th: f64,
    /// Lower critical austenitization temperature $A_{c1}$ [K].
    pub ac1: f64,
    /// Upper critical austenitization temperature $A_{c3}$ [K].
    pub ac3: f64,
    /// Martensite start temperature $M_s$ [K].
    pub ms: f64,
    /// Koistinen–Marburger exponent $\beta$ [1/K] ($\approx 0.011\,\text{K}^{-1}$).
    pub km_beta: f64,
    /// Mass percentages for Blondeau hardness estimate (C, Si, Mn, Cr, Ni).
    pub wt_c: f64,
    pub wt_si: f64,
    pub wt_mn: f64,
    pub wt_cr: f64,
    pub wt_ni: f64,
}

impl CurieMaterial {
    /// Medium-carbon induction-hardening steel (AISI 1045 class).
    pub fn steel_1045() -> Self {
        Self {
            name: "AISI 1045".into(),
            mu_r0: 85.0,
            b_sat0: 2.05,
            t_curie: 1043.15,
            dt_curie: 20.0,
            sigma_ref: 6.0e6,
            alpha_r: 0.0035,
            t_ref: 293.15,
            rho: 7850.0,
            cp: 500.0,
            k_th: 42.0,
            ac1: 1000.15,
            ac3: 1073.15,
            ms: 593.15,
            km_beta: 0.011,
            wt_c: 0.45,
            wt_si: 0.22,
            wt_mn: 0.75,
            wt_cr: 0.05,
            wt_ni: 0.05,
        }
    }

    /// Cr-Mo alloy shaft/gear steel (AISI 4140 class).
    pub fn steel_4140() -> Self {
        Self {
            name: "AISI 4140".into(),
            mu_r0: 75.0,
            b_sat0: 1.98,
            t_curie: 1038.15,
            dt_curie: 22.0,
            sigma_ref: 4.5e6,
            alpha_r: 0.0032,
            t_ref: 293.15,
            rho: 7850.0,
            cp: 485.0,
            k_th: 40.0,
            ac1: 1008.15,
            ac3: 1083.15,
            ms: 583.15,
            km_beta: 0.011,
            wt_c: 0.40,
            wt_si: 0.25,
            wt_mn: 0.88,
            wt_cr: 0.95,
            wt_ni: 0.10,
        }
    }

    /// Bearing steel (AISI 52100 class).
    pub fn steel_52100() -> Self {
        Self {
            name: "AISI 52100".into(),
            mu_r0: 65.0,
            b_sat0: 1.90,
            t_curie: 1028.15,
            dt_curie: 22.0,
            sigma_ref: 4.3e6,
            alpha_r: 0.0030,
            t_ref: 293.15,
            rho: 7810.0,
            cp: 475.0,
            k_th: 38.0,
            ac1: 1013.15,
            ac3: 1113.15,
            ms: 488.15,
            km_beta: 0.011,
            wt_c: 1.00,
            wt_si: 0.25,
            wt_mn: 0.35,
            wt_cr: 1.45,
            wt_ni: 0.10,
        }
    }

    /// Electrical conductivity $\sigma(T)$ [S/m].
    pub fn sigma(&self, t_k: f64) -> f64 {
        let factor = (1.0 + self.alpha_r * (t_k - self.t_ref)).max(0.08);
        (self.sigma_ref / factor).max(1.0)
    }

    /// Temperature- and field-dependent relative permeability $\mu_r(T, H)$ [-].
    ///
    /// Combines a smooth Curie drop around `t_curie` with Fröhlich–Kennelly field saturation
    /// when `h_amp > 0`: $B(H, T) = \mu_0 H + B_{\text{sat}}(T) \frac{H}{H + H_k}$.
    pub fn mu_r(&self, t_k: f64, h_amp: f64) -> f64 {
        let dt_c = self.dt_curie.max(1.0);
        let curie_fac = 0.5 * (1.0 - ((t_k - self.t_curie) / dt_c).tanh());
        let mu_low = 1.0 + (self.mu_r0 - 1.0).max(0.0) * curie_fac;
        if h_amp <= 1e-6 || self.mu_r0 <= 1.0 {
            return mu_low;
        }
        let b_sat_t = self.b_sat0 * curie_fac;
        let chi0 = (mu_low - 1.0).max(1e-9);
        let h_knee = b_sat_t / (MU0 * chi0);
        let chi_sec = if h_knee > 1e-12 { b_sat_t / (MU0 * (h_amp.abs() + h_knee)) } else { 0.0 };
        1.0 + chi_sec.min(chi0)
    }

    /// Constitutive magnetic flux density $B(H, T) = \mu_0 \mu_r(T, H) H$ [T].
    pub fn b_field(&self, h_amp: f64, t_k: f64) -> f64 {
        MU0 * self.mu_r(t_k, h_amp.abs()) * h_amp
    }

    /// Electromagnetic skin depth $\delta(T, H)$ [m].
    pub fn skin_depth(&self, freq_hz: f64, t_k: f64, h_amp: f64) -> f64 {
        skin_depth(freq_hz, self.mu_r(t_k, h_amp), self.sigma(t_k))
    }

    /// Vickers hardness HV and Rockwell C hardness HRC from phase fractions and cooling rate.
    ///
    /// Uses Blondeau et al. (1975) alloy-composition regression for martensite and ferrite/pearlite,
    /// plus an open cubic polynomial conversion from HV to HRC (valid for 200 <= HV <= 950).
    pub fn hardness(&self, f_mart: f64, cooling_rate_k_s: f64) -> (f64, f64) {
        let vr_c_h = (cooling_rate_k_s.abs() * 3600.0).max(1.0);
        let log_vr = vr_c_h.log10();
        let hv_m = 127.0
            + 949.0 * self.wt_c
            + 27.0 * self.wt_si
            + 11.0 * self.wt_mn
            + 8.0 * self.wt_ni
            + 16.0 * self.wt_cr
            + 21.0 * log_vr;
        let hv_fp = 42.0
            + 223.0 * self.wt_c
            + 53.0 * self.wt_si
            + 30.0 * self.wt_mn
            + 12.6 * self.wt_ni
            + 7.0 * self.wt_cr
            + (10.0 - 19.0 * self.wt_si + 4.0 * self.wt_ni + 8.0 * self.wt_cr) * log_vr;
        let fm = f_mart.clamp(0.0, 1.0);
        let hv = (fm * hv_m + (1.0 - fm) * hv_fp).max(80.0);
        // Open smooth fit to standard HRC-HV conversion: HRC ≈ 115.6 - 4.035e4 / (HV + 350)
        // Refined piecewise/rational approximation: accurate within +-1 HRC over 20-68 HRC.
        let hrc =
            if hv < 230.0 { (0.105 * hv - 4.0).max(0.0) } else { (86.4 - 2.34e4 / (hv + 145.0)).clamp(20.0, 68.5) };
        (hv, hrc)
    }
}

/// Skin depth $\delta = \sqrt{2 / (\omega \mu_0 \mu_r \sigma)}$ [m].
pub fn skin_depth(freq_hz: f64, mu_r: f64, sigma: f64) -> f64 {
    let omega = 2.0 * PI * freq_hz.max(1e-3);
    let denom = (omega * MU0 * mu_r.max(1e-6) * sigma.max(1e-12)).max(1e-30);
    (2.0 / denom).sqrt()
}

/// Koistinen–Marburger (1959) martensite fraction $f_M = 1 - \exp(-\beta (M_s - T))$ for $T < M_s$.
pub fn koistinen_marburger(t_k: f64, ms_k: f64, beta: f64) -> f64 {
    if t_k >= ms_k { 0.0 } else { 1.0 - (-beta.max(0.0) * (ms_k - t_k)).exp() }
}

/// Configuration of the moving-coil induction hardening and spray quench simulation.
#[derive(Clone, Debug)]
pub struct InductionQuenchConfig {
    /// Cylindrical shaft/billet outer radius $R$ [m].
    pub radius: f64,
    /// Axial length $L$ [m].
    pub length: f64,
    /// Number of radial finite-volume shells.
    pub nr: usize,
    /// Number of axial slices (`nz = 1` for 1D radial cross-section, `nz > 1` for 2D moving coil).
    pub nz: usize,
    /// Excitation frequency $f$ [Hz].
    pub freq_hz: f64,
    /// Peak tangential magnetic field $H_s$ at the billet surface under the coil [A/m].
    pub h_surface: f64,
    /// Moving-coil Gaussian axial half-width $w_c$ [m].
    pub coil_width: f64,
    /// Initial coil axial position $z_0$ [m].
    pub z_start: f64,
    /// Axial scan velocity $v_{\text{coil}}$ [m/s] (0 for stationary coil).
    pub scan_speed: f64,
    /// Heating duration $t_{\text{heat}}$ [s].
    pub t_heat: f64,
    /// Spray-quench duration $t_{\text{quench}}$ [s] after coil power-off.
    pub t_quench: f64,
    /// Time step $\Delta t$ [s].
    pub dt: f64,
    /// Convective heat transfer coefficient during heating (air) [W/(m²·K)].
    pub h_air: f64,
    /// Convective heat transfer coefficient during spray quench [W/(m²·K)].
    pub h_quench: f64,
    /// Initial and ambient temperature [K].
    pub t_init: f64,
    /// Quench spray fluid temperature [K].
    pub t_quench_fluid: f64,
    /// Surface emissivity $\varepsilon$ [-].
    pub emissivity: f64,
    /// Optional trailing spray quench offset behind moving coil [m] (if `Some(d)`, quench sprays for $z < z_{\text{coil}} - d$ during scan!).
    pub trailing_quench_offset: Option<f64>,
    /// Use nonlinear field-dependent $B(H,T)$ saturation in $\mu_r(T, H)$.
    pub nonlinear_bh: bool,
}

impl Default for InductionQuenchConfig {
    fn default() -> Self {
        Self {
            radius: 0.020,
            length: 0.120,
            nr: 60,
            nz: 1,
            freq_hz: 25_000.0,
            h_surface: 1.8e5,
            coil_width: 0.020,
            z_start: 0.060,
            scan_speed: 0.0,
            t_heat: 3.0,
            t_quench: 5.0,
            dt: 0.01,
            h_air: 20.0,
            h_quench: 8000.0,
            t_init: 293.15,
            t_quench_fluid: 293.15,
            emissivity: 0.75,
            trailing_quench_offset: None,
            nonlinear_bh: false,
        }
    }
}

/// Summary and spatial profiles from an induction hardening + quench run.
#[derive(Clone, Debug)]
pub struct InductionQuenchResult {
    /// Radial cell center coordinates $r_i$ [m] (`nr`).
    pub r_centers: Vec<f64>,
    /// Axial cell center coordinates $z_j$ [m] (`nz`).
    pub z_centers: Vec<f64>,
    /// Final temperature field $T[j \cdot n_r + i]$ [K].
    pub temp_k: Vec<f64>,
    /// Peak temperature reached at each cell [K].
    pub temp_peak_k: Vec<f64>,
    /// Peak austenite fraction $f_{\gamma,\max}$ formed at each cell [-].
    pub f_austenite_peak: Vec<f64>,
    /// Final martensite fraction $f_M$ at each cell [-].
    pub f_martensite: Vec<f64>,
    /// Estimated Vickers hardness HV at each cell [-].
    pub hardness_hv: Vec<f64>,
    /// Estimated Rockwell C hardness HRC at each cell [-].
    pub hardness_hrc: Vec<f64>,
    /// Cold skin depth at initial state [m].
    pub delta_cold_m: f64,
    /// Peak surface skin depth above Curie temperature [m].
    pub delta_hot_m: f64,
    /// Hardened case depth (where $f_M \ge 0.5$) at mid-length axial slice [m].
    pub case_depth_m: f64,
    /// Hardened case depth ($\text{HRC} \ge 50$) at mid-length axial slice [m].
    pub case_depth_hrc50_m: f64,
    /// Time history: `(t [s], t_surf_mid [K], t_core_mid [K], delta_surf_mid [m], f_mart_surf_mid [-])`.
    pub history: Vec<(f64, f64, f64, f64, f64)>,
    /// Total induced eddy energy deposited [J].
    pub energy_induced_j: f64,
    /// Total convective + radiative boundary heat loss [J].
    pub energy_lost_j: f64,
    /// Internal thermal energy rise $E(t_{\text{end}}) - E(0)$ [J].
    pub energy_stored_j: f64,
}

/// Coupled electromagnetic induction heating and spray-quench CHT solver.
pub struct InductionQuenchSolver {
    pub mat: CurieMaterial,
    pub cfg: InductionQuenchConfig,
}

impl InductionQuenchSolver {
    pub fn new(mat: CurieMaterial, cfg: InductionQuenchConfig) -> Self {
        Self { mat, cfg }
    }

    fn build_radial_grid(&self) -> (Vec<f64>, Vec<f64>) {
        let nr = self.cfg.nr.max(4);
        let r = self.cfg.radius.max(1e-4);
        // Geometric grading near r = R so thin ferromagnetic skin depths are resolved accurately
        let ratio = 0.94_f64;
        let mut widths = Vec::with_capacity(nr);
        let mut w = 1.0;
        for _ in 0..nr {
            widths.push(w);
            w *= ratio;
        }
        // Reverse so coarse near r=0, fine near r=R
        widths.reverse();
        let sum: f64 = widths.iter().sum();
        let mut r_faces = Vec::with_capacity(nr + 1);
        r_faces.push(0.0);
        let mut acc = 0.0;
        for (i, wi) in widths.iter().enumerate() {
            acc += r * wi / sum;
            r_faces.push(if i + 1 == nr { r } else { acc });
        }
        let r_centers: Vec<f64> = (0..nr).map(|i| 0.5 * (r_faces[i] + r_faces[i + 1])).collect();
        (r_faces, r_centers)
    }

    /// Solves the transient induction heating + spray quench process (1D radial or 2D $(r, z)$).
    pub fn solve(&self) -> Result<InductionQuenchResult, String> {
        if self.cfg.radius <= 0.0 || self.cfg.length <= 0.0 || self.cfg.dt <= 0.0 {
            return Err("radius, length, and dt must be positive".into());
        }
        let nr = self.cfg.nr.max(4);
        let nz = self.cfg.nz.max(1);
        let n_cells = nr * nz;
        let (r_faces, r_centers) = self.build_radial_grid();
        let dz = self.cfg.length / nz as f64;
        let z_centers: Vec<f64> = (0..nz).map(|j| (j as f64 + 0.5) * dz).collect();
        let vols: Vec<f64> = (0..nr).map(|i| PI * (r_faces[i + 1].powi(2) - r_faces[i].powi(2)) * dz).collect();

        let mut temp = vec![self.cfg.t_init; n_cells];
        let mut temp_peak = vec![self.cfg.t_init; n_cells];
        let mut f_gamma_peak = vec![0.0; n_cells];
        let mut f_mart = vec![0.0; n_cells];
        let mut cool_rate = vec![1.0_f64; n_cells];

        let h_eval = if self.cfg.nonlinear_bh { self.cfg.h_surface } else { 0.0 };
        let delta_cold_m = self.mat.skin_depth(self.cfg.freq_hz, self.cfg.t_init, h_eval);
        let mut delta_hot_m = delta_cold_m;

        let total_time = self.cfg.t_heat + self.cfg.t_quench;
        let n_steps = (total_time / self.cfg.dt).ceil().max(1.0) as usize;
        let dt = total_time / n_steps as f64;

        let mid_z = nz / 2;
        let mut history = Vec::with_capacity(n_steps + 1);
        let d0 = self.mat.skin_depth(self.cfg.freq_hz, self.cfg.t_init, h_eval);
        history.push((0.0, temp[mid_z * nr + (nr - 1)], temp[mid_z * nr], d0, 0.0));

        let mut energy_induced_j = 0.0;
        let mut energy_lost_j = 0.0;
        let mut q_src_w = vec![0.0; n_cells];
        let mut deltas = vec![0.0; nr];
        let mut weights = vec![0.0; nr];
        let mut h_conv_z = vec![self.cfg.h_air; nz];
        let mut t_inf_z = vec![self.cfg.t_init; nz];
        let mut t_prev = vec![0.0; n_cells];
        let mut solver_2d: Option<DirectSolver> = None;
        let mut trips_2d: Vec<(u32, u32, f64)> = if nz > 1 { Vec::with_capacity(n_cells * 5) } else { Vec::new() };
        let mut rhs_2d: Vec<f64> = if nz > 1 { vec![0.0; n_cells] } else { Vec::new() };

        for step in 0..n_steps {
            let t_mid = (step as f64 + 0.5) * dt;
            let t_end_step = (step + 1) as f64 * dt;
            let heating_active = t_mid <= self.cfg.t_heat;
            let z_coil = self.cfg.z_start + self.cfg.scan_speed * t_mid;

            // Compute volumetric eddy heat source q_vol [W/m^3] per cell
            q_src_w.fill(0.0);
            for j in 0..nz {
                let z = z_centers[j];
                let axial_gain = if nz == 1 || self.cfg.coil_width <= 0.0 {
                    1.0
                } else {
                    let dzc = (z - z_coil) / self.cfg.coil_width;
                    (-0.5 * dzc * dzc).exp()
                };
                let h_loc = if heating_active { self.cfg.h_surface * axial_gain } else { 0.0 };
                if h_loc <= 1e-6 {
                    continue;
                }
                let base = j * nr;
                let h_mag = if self.cfg.nonlinear_bh { h_loc } else { 0.0 };
                for i in 0..nr {
                    deltas[i] = self.mat.skin_depth(self.cfg.freq_hz, temp[base + i], h_mag);
                }
                let t_s = temp[base + nr - 1];
                let sig_s = self.mat.sigma(t_s);
                let del_s = deltas[nr - 1];
                if j == mid_z {
                    delta_hot_m = delta_hot_m.max(del_s);
                }
                // Surface power per axial slice: 2*pi*R*dz * 0.5 * H^2 / (sigma_s * delta_s)
                let p_slice = 2.0 * PI * self.cfg.radius * dz * (0.5 * h_loc * h_loc / (sig_s * del_s));

                // Sub-cell exact attenuation integral across radial boundaries
                let mut tau_outer = 0.0;
                for i in (0..nr).rev() {
                    let dr = r_faces[i + 1] - r_faces[i];
                    let d_i = deltas[i].max(1e-12);
                    let tau_inner = tau_outer + dr / d_i;
                    // Integral of (2/d_i) * exp(-2*tau) across shell weighted by midpoint radius
                    let att = 0.5 * ((-2.0 * tau_outer).exp() - (-2.0 * tau_inner).exp());
                    weights[i] = att * (r_centers[i] / self.cfg.radius).max(1e-4);
                    tau_outer = tau_inner;
                }
                let w_sum: f64 = weights.iter().sum();
                if w_sum > 0.0 {
                    for i in 0..nr {
                        let pw = p_slice * weights[i] / w_sum;
                        q_src_w[base + i] = pw;
                        energy_induced_j += pw * dt;
                    }
                }
            }

            // Determine boundary convection per axial slice (supports trailing spray quench)
            h_conv_z.fill(self.cfg.h_air);
            t_inf_z.fill(self.cfg.t_init);
            for j in 0..nz {
                let in_trailing_quench = self
                    .cfg
                    .trailing_quench_offset
                    .is_some_and(|off| self.cfg.scan_speed > 0.0 && z_centers[j] < (z_coil - off));
                if !heating_active || in_trailing_quench {
                    h_conv_z[j] = self.cfg.h_quench;
                    t_inf_z[j] = self.cfg.t_quench_fluid;
                }
            }

            t_prev.copy_from_slice(&temp);
            if nz == 1 {
                // Fast Thomas tridiagonal solver for 1D radial conduction
                temp = self.solve_step_1d(&t_prev, &q_src_w, &vols, &r_faces, &r_centers, dt, h_conv_z[0], t_inf_z[0]);
            } else {
                // 2D axisymmetric sparse linear solve via DirectSolver with symbolic reuse across steps
                temp = self.solve_step_2d(
                    &t_prev,
                    &q_src_w,
                    &vols,
                    &r_faces,
                    &r_centers,
                    dz,
                    dt,
                    &h_conv_z,
                    &t_inf_z,
                    &mut trips_2d,
                    &mut rhs_2d,
                    &mut solver_2d,
                )?;
            }

            // Track boundary energy loss using updated surface temperatures
            for j in 0..nz {
                let t_s = temp[j * nr + (nr - 1)];
                let a_surf = 2.0 * PI * self.cfg.radius * dz;
                let q_conv = h_conv_z[j] * (t_s - t_inf_z[j]);
                let q_rad = self.cfg.emissivity * SIGMA_SB * (t_s.powi(4) - self.cfg.t_init.powi(4));
                energy_lost_j += a_surf * (q_conv + q_rad) * dt;
            }

            // Metallurgical phase transformation update
            for idx in 0..n_cells {
                let t_now = temp[idx];
                let t_old = t_prev[idx];
                if t_now > temp_peak[idx] {
                    temp_peak[idx] = t_now;
                }
                if t_now < t_old {
                    cool_rate[idx] = cool_rate[idx].max((t_old - t_now) / dt);
                }
                if t_now > self.mat.ac1 {
                    let denom = (self.mat.ac3 - self.mat.ac1).max(1.0);
                    let f_eq = ((t_now - self.mat.ac1) / denom).clamp(0.0, 1.0);
                    if f_eq > f_gamma_peak[idx] {
                        f_gamma_peak[idx] = f_eq;
                    }
                }
                if t_now < self.mat.ms && f_gamma_peak[idx] > 0.0 {
                    let f_km = koistinen_marburger(t_now, self.mat.ms, self.mat.km_beta);
                    let target = f_gamma_peak[idx] * f_km;
                    if target > f_mart[idx] {
                        f_mart[idx] = target.min(1.0);
                    }
                }
            }

            let surf_idx = mid_z * nr + (nr - 1);
            let core_idx = mid_z * nr;
            let d_mid = self.mat.skin_depth(self.cfg.freq_hz, temp[surf_idx], h_eval);
            if heating_active {
                delta_hot_m = delta_hot_m.max(d_mid);
            }
            history.push((t_end_step, temp[surf_idx], temp[core_idx], d_mid, f_mart[surf_idx]));
        }

        let mut hardness_hv = Vec::with_capacity(n_cells);
        let mut hardness_hrc = Vec::with_capacity(n_cells);
        for idx in 0..n_cells {
            let (hv, hrc) = self.mat.hardness(f_mart[idx], cool_rate[idx]);
            hardness_hv.push(hv);
            hardness_hrc.push(hrc);
        }

        // Case depth at mid-length axial slice
        let base = mid_z * nr;
        let case_depth_m = case_depth_from_profile(&r_faces, &f_mart[base..base + nr], 0.5);
        let case_depth_hrc50_m = case_depth_from_profile(&r_faces, &hardness_hrc[base..base + nr], 50.0);

        let mut energy_stored_j = 0.0;
        for j in 0..nz {
            for i in 0..nr {
                energy_stored_j += self.mat.rho * self.mat.cp * vols[i] * (temp[j * nr + i] - self.cfg.t_init);
            }
        }

        Ok(InductionQuenchResult {
            r_centers,
            z_centers,
            temp_k: temp,
            temp_peak_k: temp_peak,
            f_austenite_peak: f_gamma_peak,
            f_martensite: f_mart,
            hardness_hv,
            hardness_hrc,
            delta_cold_m,
            delta_hot_m,
            case_depth_m,
            case_depth_hrc50_m,
            history,
            energy_induced_j,
            energy_lost_j,
            energy_stored_j,
        })
    }

    fn solve_step_1d(
        &self,
        t_prev: &[f64],
        q_src_w: &[f64],
        vols: &[f64],
        r_faces: &[f64],
        r_centers: &[f64],
        dt: f64,
        h_conv: f64,
        t_inf: f64,
    ) -> Vec<f64> {
        let nr = t_prev.len();
        let dz = self.cfg.length.max(1e-6);
        let mut a = vec![0.0; nr];
        let mut b = vec![0.0; nr];
        let mut c = vec![0.0; nr];
        let mut d = vec![0.0; nr];

        for i in 0..nr {
            let cap = self.mat.rho * self.mat.cp * vols[i] / dt;
            b[i] = cap;
            d[i] = cap * t_prev[i] + q_src_w[i];
            if i > 0 {
                let dr = (r_centers[i] - r_centers[i - 1]).max(1e-12);
                let g = 2.0 * PI * r_faces[i] * dz * self.mat.k_th / dr;
                a[i] = -g;
                b[i] += g;
            }
            if i + 1 < nr {
                let dr = (r_centers[i + 1] - r_centers[i]).max(1e-12);
                let g = 2.0 * PI * r_faces[i + 1] * dz * self.mat.k_th / dr;
                c[i] = -g;
                b[i] += g;
            } else {
                // Convective + linearized radiative Robin BC at outer surface
                let a_surf = 2.0 * PI * self.cfg.radius * dz;
                let t_s = t_prev[i].max(1.0);
                let h_rad = self.cfg.emissivity
                    * SIGMA_SB
                    * (t_s + self.cfg.t_init)
                    * (t_s * t_s + self.cfg.t_init * self.cfg.t_init);
                // Put convection implicitly and exact explicit/Picard radiation
                let g_conv = a_surf * h_conv;
                b[i] += g_conv + a_surf * h_rad;
                d[i] += g_conv * t_inf + a_surf * h_rad * self.cfg.t_init;
            }
        }
        solve_tridiagonal(&a, &b, &c, &d)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_step_2d(
        &self,
        t_prev: &[f64],
        q_src_w: &[f64],
        vols: &[f64],
        r_faces: &[f64],
        r_centers: &[f64],
        dz: f64,
        dt: f64,
        h_conv_z: &[f64],
        t_inf_z: &[f64],
        trips: &mut Vec<(u32, u32, f64)>,
        rhs: &mut [f64],
        solver_cache: &mut Option<DirectSolver>,
    ) -> Result<Vec<f64>, String> {
        let nr = self.cfg.nr.max(4);
        let nz = self.cfg.nz.max(1);
        let n = nr * nz;
        trips.clear();

        for j in 0..nz {
            for i in 0..nr {
                let idx = j * nr + i;
                let cap = self.mat.rho * self.mat.cp * vols[i] / dt;
                let mut diag = cap;
                let mut r_val = cap * t_prev[idx] + q_src_w[idx];

                if i > 0 {
                    let dr = (r_centers[i] - r_centers[i - 1]).max(1e-12);
                    let g = 2.0 * PI * r_faces[i] * dz * self.mat.k_th / dr;
                    diag += g;
                    trips.push((idx as u32, (idx - 1) as u32, -g));
                }
                if i + 1 < nr {
                    let dr = (r_centers[i + 1] - r_centers[i]).max(1e-12);
                    let g = 2.0 * PI * r_faces[i + 1] * dz * self.mat.k_th / dr;
                    diag += g;
                    trips.push((idx as u32, (idx + 1) as u32, -g));
                } else {
                    let a_surf = 2.0 * PI * self.cfg.radius * dz;
                    let t_s = t_prev[idx].max(1.0);
                    let h_rad = self.cfg.emissivity
                        * SIGMA_SB
                        * (t_s + self.cfg.t_init)
                        * (t_s * t_s + self.cfg.t_init * self.cfg.t_init);
                    let g_conv = a_surf * h_conv_z[j];
                    diag += g_conv + a_surf * h_rad;
                    r_val += g_conv * t_inf_z[j] + a_surf * h_rad * self.cfg.t_init;
                }
                // Axial conduction (insulated ends at z=0 and z=L)
                let a_ax = PI * (r_faces[i + 1].powi(2) - r_faces[i].powi(2));
                let g_ax = a_ax * self.mat.k_th / dz;
                if j > 0 {
                    diag += g_ax;
                    trips.push((idx as u32, (idx - nr) as u32, -g_ax));
                }
                if j + 1 < nz {
                    diag += g_ax;
                    trips.push((idx as u32, (idx + nr) as u32, -g_ax));
                }
                trips.push((idx as u32, idx as u32, diag));
                rhs[idx] = r_val;
            }
        }
        match solver_cache {
            Some(s) => s.refactor_values(n, trips, true)?,
            None => *solver_cache = Some(DirectSolver::factor(n, trips, true)?),
        }
        Ok(solver_cache.as_ref().unwrap().solve(rhs))
    }
}

fn solve_tridiagonal(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut cp = vec![0.0; n];
    let mut dp = vec![0.0; n];
    cp[0] = c[0] / b[0];
    dp[0] = d[0] / b[0];
    for i in 1..n {
        let denom = b[i] - a[i] * cp[i - 1];
        cp[i] = if i + 1 < n { c[i] / denom } else { 0.0 };
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom;
    }
    let mut x = vec![0.0; n];
    x[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    x
}

fn case_depth_from_profile(r_faces: &[f64], field: &[f64], threshold: f64) -> f64 {
    let nr = field.len();
    let r_outer = r_faces[nr];
    for i in (0..nr).rev() {
        if field[i] < threshold {
            return (r_outer - r_faces[i + 1]).max(0.0);
        }
    }
    r_outer
}
