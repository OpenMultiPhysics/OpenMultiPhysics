//! Pennes (1948) bioheat transfer solver in 1D planar, cylindrical, and spherical tissue geometries
//! with Sapareto & Dewey (1984) CEM43 thermal dose evaluation.
//!
//! Governing equation:
//! $$\rho c \frac{\partial T}{\partial t} = \frac{1}{r^d}\frac{\partial}{\partial r}\left(k r^d \frac{\partial T}{\partial r}\right) - \omega_b \rho_b c_b (T - T_a) + Q_m + Q_{\text{ext}}(r, t)$$
//! where $d = 0$ (planar), $1$ (cylindrical), $2$ (spherical).
//!
//! References:
//! * H. H. Pennes, "Analysis of tissue and arterial blood temperatures in the resting human
//!   forearm," *J. Appl. Physiol.* 1(2), 93–122, 1948.
//! * S. A. Sapareto & W. C. Dewey, "Thermal dose determination in cancer therapy," *Int. J.
//!   Radiat. Oncol. Biol. Phys.* 10(6), 787–800, 1984.
//!
//! All quantities use SI units (m, s, kg, K, W).

use serde::{Deserialize, Serialize};

/// Coordinate symmetry dimension for the 1D bioheat finite-volume solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TissueGeometry {
    /// Planar slab $x \in [0, R]$ ($d = 0$).
    Planar,
    /// Solid radial cylinder $r \in [0, R]$ with symmetry at $r = 0$ ($d = 1$).
    Cylindrical,
    /// Solid radial sphere $r \in [0, R]$ with symmetry at $r = 0$ ($d = 2$).
    Spherical,
}

/// Tissue thermal & blood-perfusion parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BioheatMaterial {
    /// Tissue density $\rho$ [kg/m³].
    pub rho_kg_m3: f64,
    /// Tissue specific heat $c$ [J/(kg·K)].
    pub cp_j_kgk: f64,
    /// Tissue thermal conductivity $k$ [W/(m·K)].
    pub k_w_mk: f64,
    /// Volumetric blood perfusion rate $\omega_b$ [1/s].
    pub omega_b_1_s: f64,
    /// Blood density $\rho_b$ [kg/m³].
    pub rho_b_kg_m3: f64,
    /// Blood specific heat $c_b$ [J/(kg·K)].
    pub cp_b_j_kgk: f64,
    /// Arterial blood temperature $T_a$ [K].
    pub t_arterial_k: f64,
    /// Basal metabolic heat generation $Q_m$ [W/m³].
    pub q_metabolic_w_m3: f64,
}

impl Default for BioheatMaterial {
    fn default() -> Self {
        Self {
            rho_kg_m3: 1050.0,
            cp_j_kgk: 3600.0,
            k_w_mk: 0.50,
            omega_b_1_s: 5.0e-4,
            rho_b_kg_m3: 1060.0,
            cp_b_j_kgk: 3617.0,
            t_arterial_k: 310.15,
            q_metabolic_w_m3: 420.0,
        }
    }
}

impl BioheatMaterial {
    /// Effective perfusion sink coefficient $\omega_b \rho_b c_b$ [W/(m³·K)].
    #[inline]
    pub fn perfusion_coeff(&self) -> f64 {
        (self.omega_b_1_s * self.rho_b_kg_m3 * self.cp_b_j_kgk).max(0.0)
    }

    /// Characteristic Pennes penetration inverse length $\lambda = \sqrt{\omega_b \rho_b c_b / k}$ [1/m].
    #[inline]
    pub fn lambda(&self) -> f64 {
        (self.perfusion_coeff() / self.k_w_mk.max(1e-9)).sqrt()
    }
}

/// Boundary condition at a 1D domain end (`inner = 0` or `outer = R`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum BioheatBc {
    /// Fixed temperature $T = T_w$ [K].
    Dirichlet(f64),
    /// Specified inward boundary heat flux $q''$ [W/m²] (0.0 = adiabatic / symmetry).
    Neumann(f64),
    /// Robin convection $-k \partial_n T = h (T - T_\infty)$.
    Convection { h_w_m2k: f64, t_inf_k: f64 },
}

/// Problem setup for transient/steady 1D Pennes bioheat finite-volume simulation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BioheatProblem {
    pub geometry: TissueGeometry,
    pub material: BioheatMaterial,
    /// Domain thickness or outer radius $R$ [m].
    pub radius_m: f64,
    /// Number of uniform finite-volume cells.
    pub n_cells: usize,
    pub inner_bc: BioheatBc,
    pub outer_bc: BioheatBc,
    /// Initial uniform tissue temperature [K].
    pub t_init_k: f64,
    /// Crank–Nicolson weight (`0.5` = Crank–Nicolson, `1.0` = Backward Euler).
    pub theta_time: f64,
}

/// Result of a transient Pennes bioheat solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BioheatResult {
    /// Cell-center radial/axial coordinates [m].
    pub coords_m: Vec<f64>,
    /// Output sample times [s].
    pub times_s: Vec<f64>,
    /// Temperature profiles `[step][cell]` [K].
    pub temp_history_k: Vec<Vec<f64>>,
    /// Final temperature profile [K].
    pub final_temp_k: Vec<f64>,
    /// Sapareto–Dewey CEM43 cumulative thermal dose [equivalent minutes at 43 °C] per cell.
    pub cem43_min: Vec<f64>,
}

/// Modified Bessel function of the first kind $I_0(x)$ for analytical cylindrical bioheat verification.
#[inline]
pub fn bessel_i0(x: f64) -> f64 {
    let h = 0.5 * x.abs();
    let h2 = h * h;
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..60 {
        let kf = k as f64;
        term *= h2 / (kf * kf);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Closed-form steady-state Pennes temperature $T(r)$ in a solid cylinder $r \in [0, R]$
/// with $T(R) = T_w$ and symmetry at $r = 0$ (Pennes 1948).
pub fn steady_cylindrical_analytical(
    r_m: f64,
    radius_m: f64,
    mat: &BioheatMaterial,
    q_ext_w_m3: f64,
    t_wall_k: f64,
) -> f64 {
    let wbc = mat.perfusion_coeff();
    let r = r_m.clamp(0.0, radius_m);
    if wbc < 1e-12 {
        let q = mat.q_metabolic_w_m3 + q_ext_w_m3;
        return t_wall_k + q * (radius_m * radius_m - r * r) / (4.0 * mat.k_w_mk.max(1e-9));
    }
    let lam = mat.lambda();
    let t_eq = mat.t_arterial_k + (mat.q_metabolic_w_m3 + q_ext_w_m3) / wbc;
    t_eq + (t_wall_k - t_eq) * (bessel_i0(lam * r) / bessel_i0(lam * radius_m))
}

/// Closed-form steady-state Pennes temperature $T(r)$ in a solid sphere $r \in [0, R]$ with $T(R) = T_w$.
pub fn steady_spherical_analytical(
    r_m: f64,
    radius_m: f64,
    mat: &BioheatMaterial,
    q_ext_w_m3: f64,
    t_wall_k: f64,
) -> f64 {
    let wbc = mat.perfusion_coeff();
    let r = r_m.clamp(0.0, radius_m);
    if wbc < 1e-12 {
        let q = mat.q_metabolic_w_m3 + q_ext_w_m3;
        return t_wall_k + q * (radius_m * radius_m - r * r) / (6.0 * mat.k_w_mk.max(1e-9));
    }
    let lam = mat.lambda();
    let t_eq = mat.t_arterial_k + (mat.q_metabolic_w_m3 + q_ext_w_m3) / wbc;
    let lr = lam * r;
    let lbig = lam * radius_m;
    let ratio = if lr < 1e-6 {
        (lbig / lbig.sinh()) * (1.0 + lr * lr / 6.0)
    } else {
        (radius_m / r) * (lr.sinh() / lbig.sinh())
    };
    t_eq + (t_wall_k - t_eq) * ratio
}

/// Closed-form steady-state Pennes temperature $T(x)$ in a planar slab $x \in [0, L]$
/// with $T(0) = T_0$, $T(L) = T_L$.
pub fn steady_planar_analytical(
    x_m: f64,
    length_m: f64,
    mat: &BioheatMaterial,
    q_ext_w_m3: f64,
    t0_k: f64,
    tl_k: f64,
) -> f64 {
    let wbc = mat.perfusion_coeff();
    let x = x_m.clamp(0.0, length_m);
    if wbc < 1e-12 {
        let q = mat.q_metabolic_w_m3 + q_ext_w_m3;
        let lin = t0_k + (tl_k - t0_k) * (x / length_m);
        return lin + 0.5 * q * x * (length_m - x) / mat.k_w_mk.max(1e-9);
    }
    let lam = mat.lambda();
    let t_eq = mat.t_arterial_k + (mat.q_metabolic_w_m3 + q_ext_w_m3) / wbc;
    let sh = (lam * length_m).sinh();
    t_eq + ((t0_k - t_eq) * (lam * (length_m - x)).sinh() + (tl_k - t_eq) * (lam * x).sinh()) / sh
}

/// Computes Sapareto & Dewey (1984) Cumulative Equivalent Minutes at 43 °C (CEM43) [min]
/// from sampled `(times_s, temps_k)` using midpoint integration over each interval.
pub fn compute_cem43_minutes(times_s: &[f64], temps_k: &[f64]) -> f64 {
    let n = times_s.len().min(temps_k.len());
    if n < 2 {
        return 0.0;
    }
    let mut cem = 0.0;
    for i in 1..n {
        let dt_min = (times_s[i] - times_s[i - 1]).max(0.0) / 60.0;
        let t_c = 0.5 * (temps_k[i] + temps_k[i - 1]) - 273.15;
        let r_base: f64 = if t_c >= 43.0 { 0.5 } else { 0.25 };
        cem += dt_min * r_base.powf(43.0 - t_c);
    }
    cem
}

fn solve_tridiag(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut cp = vec![0.0; n];
    let mut dp = vec![0.0; n];
    let mut x = vec![0.0; n];
    cp[0] = c[0] / b[0];
    dp[0] = d[0] / b[0];
    for i in 1..n {
        let denom = b[i] - a[i] * cp[i - 1];
        cp[i] = if i + 1 < n { c[i] / denom } else { 0.0 };
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom;
    }
    x[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    x
}

/// Solves the 1D transient Pennes bioheat equation using conservative cell-centered finite volumes
/// with external heat deposition `q_ext(r_m, t_s)` [W/m³].
pub fn solve_bioheat_transient<Fq>(
    prob: &BioheatProblem,
    duration_s: f64,
    dt_s: f64,
    sample_stride: usize,
    q_ext: Fq,
) -> BioheatResult
where
    Fq: Fn(f64, f64) -> f64,
{
    let n = prob.n_cells.max(4);
    let r_max = prob.radius_m.max(1e-6);
    let dr = r_max / (n as f64);
    let k = prob.material.k_w_mk.max(1e-9);
    let rho_cp = (prob.material.rho_kg_m3 * prob.material.cp_j_kgk).max(1.0);
    let wbc = prob.material.perfusion_coeff();
    let ta = prob.material.t_arterial_k;
    let qm = prob.material.q_metabolic_w_m3;
    let th = prob.theta_time.clamp(0.5, 1.0);

    let area_at = |r: f64| -> f64 {
        match prob.geometry {
            TissueGeometry::Planar => 1.0,
            TissueGeometry::Cylindrical => r,
            TissueGeometry::Spherical => r * r,
        }
    };
    let vol_cell = |rw: f64, re: f64| -> f64 {
        match prob.geometry {
            TissueGeometry::Planar => re - rw,
            TissueGeometry::Cylindrical => 0.5 * (re * re - rw * rw),
            TissueGeometry::Spherical => (re.powi(3) - rw.powi(3)) / 3.0,
        }
    };

    let mut coords = Vec::with_capacity(n);
    let mut vols = Vec::with_capacity(n);
    let mut g_west = vec![0.0; n];
    let mut g_east = vec![0.0; n];
    let mut bc_coeff_in = 0.0;
    let mut bc_src_in = 0.0;
    let mut bc_coeff_out = 0.0;
    let bc_src_out;

    for i in 0..n {
        let rw = i as f64 * dr;
        let re = (i + 1) as f64 * dr;
        coords.push((i as f64 + 0.5) * dr);
        vols.push(vol_cell(rw, re));
        if i > 0 {
            g_west[i] = k * area_at(rw) / dr;
        }
        if i + 1 < n {
            g_east[i] = k * area_at(re) / dr;
        }
    }

    // Inner boundary at r = 0 (only planar has non-zero face area at r = 0)
    let a0 = area_at(0.0);
    if a0 > 0.0 {
        match prob.inner_bc {
            BioheatBc::Dirichlet(tw) => {
                let g = k * a0 / (0.5 * dr);
                bc_coeff_in = g;
                bc_src_in = g * tw;
            }
            BioheatBc::Neumann(q_in) => {
                bc_src_in = a0 * q_in;
            }
            BioheatBc::Convection { h_w_m2k, t_inf_k } => {
                let g = a0 / (1.0 / h_w_m2k.max(1e-9) + 0.5 * dr / k);
                bc_coeff_in = g;
                bc_src_in = g * t_inf_k;
            }
        }
    }
    let an = area_at(r_max);
    match prob.outer_bc {
        BioheatBc::Dirichlet(tw) => {
            let g = k * an / (0.5 * dr);
            bc_coeff_out = g;
            bc_src_out = g * tw;
        }
        BioheatBc::Neumann(q_in) => {
            bc_src_out = an * q_in;
        }
        BioheatBc::Convection { h_w_m2k, t_inf_k } => {
            let g = an / (1.0 / h_w_m2k.max(1e-9) + 0.5 * dr / k);
            bc_coeff_out = g;
            bc_src_out = g * t_inf_k;
        }
    }

    let dt = dt_s.max(1e-6);
    let n_steps = (duration_s / dt).round().max(1.0) as usize;
    let stride = sample_stride.max(1);
    let mut t_cur = vec![prob.t_init_k; n];
    let mut times = vec![0.0];
    let mut history = vec![t_cur.clone()];
    let mut cem43 = vec![0.0; n];

    let mut a = vec![0.0; n];
    let mut b = vec![0.0; n];
    let mut c = vec![0.0; n];
    let mut d = vec![0.0; n];

    for step in 1..=n_steps {
        let t_prev = (step - 1) as f64 * dt;
        let t_next = step as f64 * dt;
        let t_eval = (1.0 - th) * t_prev + th * t_next;
        for i in 0..n {
            let cap = rho_cp * vols[i] / dt;
            let sink = wbc * vols[i];
            let mut diag_l = g_west[i] + g_east[i] + sink;
            let mut src = (wbc * ta + qm + q_ext(coords[i], t_eval)) * vols[i];
            if i == 0 {
                diag_l += bc_coeff_in;
                src += bc_src_in;
            }
            if i + 1 == n {
                diag_l += bc_coeff_out;
                src += bc_src_out;
            }
            let lap_old = if i > 0 { g_west[i] * (t_cur[i - 1] - t_cur[i]) } else { 0.0 }
                + if i + 1 < n { g_east[i] * (t_cur[i + 1] - t_cur[i]) } else { 0.0 };
            let mut exp_rhs = lap_old - sink * t_cur[i];
            if i == 0 {
                exp_rhs -= bc_coeff_in * t_cur[i];
            }
            if i + 1 == n {
                exp_rhs -= bc_coeff_out * t_cur[i];
            }
            a[i] = -th * g_west[i];
            c[i] = -th * g_east[i];
            b[i] = cap + th * diag_l;
            d[i] = cap * t_cur[i] + (1.0 - th) * exp_rhs + src;
        }
        let t_new = solve_tridiag(&a, &b, &c, &d);
        let dt_min = dt / 60.0;
        for i in 0..n {
            let tc = 0.5 * (t_cur[i] + t_new[i]) - 273.15;
            let r_base: f64 = if tc >= 43.0 { 0.5 } else { 0.25 };
            cem43[i] += dt_min * r_base.powf(43.0 - tc);
        }
        t_cur = t_new;
        if step % stride == 0 || step == n_steps {
            times.push(t_next);
            history.push(t_cur.clone());
        }
    }

    BioheatResult {
        coords_m: coords,
        times_s: times,
        temp_history_k: history,
        final_temp_k: t_cur,
        cem43_min: cem43,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pennes_cylindrical_convergence() {
        let mat = BioheatMaterial {
            rho_kg_m3: 1000.0,
            cp_j_kgk: 3600.0,
            k_w_mk: 0.5,
            omega_b_1_s: 5.0e-4,
            rho_b_kg_m3: 1000.0,
            cp_b_j_kgk: 4000.0,
            t_arterial_k: 310.15,
            q_metabolic_w_m3: 1000.0,
        };
        let prob = BioheatProblem {
            geometry: TissueGeometry::Cylindrical,
            material: mat,
            radius_m: 0.02,
            n_cells: 80,
            inner_bc: BioheatBc::Neumann(0.0),
            outer_bc: BioheatBc::Dirichlet(305.15),
            t_init_k: 310.15,
            theta_time: 1.0,
        };
        let res = solve_bioheat_transient(&prob, 5000.0, 10.0, 50, |_, _| 0.0);
        let max_err = res
            .coords_m
            .iter()
            .zip(&res.final_temp_k)
            .map(|(&r, &t)| (t - steady_cylindrical_analytical(r, 0.02, &mat, 0.0, 305.15)).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 2e-4, "max steady radial error {max_err}");
    }
}
