//! Liquid-metal magnetohydrodynamics (MHD) duct flow, Hartmann/Shercliff/Hunt pressure drop, and CHT.
//!
//! References:
//! * Hartmann (1937), *K. Dan. Vidensk. Selsk. Mat. Fys. Medd.* 15(6) (1D Hartmann channel).
//! * Shercliff (1953), *Proc. Cambridge Philos. Soc.* 49, 136–144 (insulating rectangular duct).
//! * Hunt (1965), *J. Fluid Mech.* 21(4), 577–590 (conducting-wall rectangular duct & side-wall jets).
//! * Jauch, Karcher, Schulz & Haase (1986), *KfK Report 4144*; Schulz (1991), *Fusion Eng. Des.* 14
//!   ($\text{Pb-17Li}$ properties).
//! * Serrano-López, Fradera & Cuesta-López (2013), *Chem. Eng. Process.* 73, 87–102 ($\text{FLiBe}$).

use crate::mag::MU0;
use crate::pde::direct::DirectSolver;
use std::f64::consts::PI;

/// Liquid-metal / molten-salt working fluid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MhdFluid {
    /// Eutectic lead-lithium $\text{Pb-17Li}$ (508–900 K).
    PbLi,
    /// Eutectic sodium-potassium $\text{NaK-78}$ (260–900 K).
    NaK78,
    /// Molten fluoride salt $\text{FLiBe}$ ($2\text{LiF–BeF}_2$, 732–1100 K).
    Flibe,
}

/// Thermophysical and magnetohydrodynamic properties at temperature `T` [K].
#[derive(Clone, Copy, Debug)]
pub struct MhdFluidProps {
    pub rho_kg_m3: f64,
    pub mu_pa_s: f64,
    pub cp_j_kg_k: f64,
    pub k_w_m_k: f64,
    pub sigma_s_m: f64,
    pub prandtl: f64,
}

impl MhdFluid {
    /// Evaluates open-literature thermophysical correlations at `temp_k` [K].
    pub fn props(&self, temp_k: f64) -> MhdFluidProps {
        match self {
            MhdFluid::PbLi => {
                // Jauch et al. (1986) / Schulz (1991) open correlations for Pb-17Li
                let t = temp_k.clamp(510.0, 1000.0);
                let rho = 10_520.0 - 1.19 * t;
                let mu = (0.187e-3 * (11_640.0 / (8.31446 * t)).exp()).max(2.0e-4);
                let cp = 195.0 - 9.116e-3 * t;
                let k = 14.51 + 0.01963 * (t - 273.15);
                let rho_e = 1.023e-6 + 4.26e-10 * (t - 273.15);
                let sigma = 1.0 / rho_e;
                MhdFluidProps {
                    rho_kg_m3: rho,
                    mu_pa_s: mu,
                    cp_j_kg_k: cp,
                    k_w_m_k: k,
                    sigma_s_m: sigma,
                    prandtl: mu * cp / k,
                }
            }
            MhdFluid::NaK78 => {
                // Foust / ANL NaK-78 eutectic open handbook correlations
                let t = temp_k.clamp(265.0, 1050.0);
                let tc = t - 273.15;
                let rho = 872.85 - 0.2349 * tc;
                let mu = 1.15e-4 * (620.0 / t).exp();
                let cp = 980.0 - 0.14 * tc;
                let k = 21.4 + 0.009 * tc;
                let rho_e = (36.5 + 0.064 * tc) * 1.0e-8;
                let sigma = 1.0 / rho_e;
                MhdFluidProps {
                    rho_kg_m3: rho,
                    mu_pa_s: mu,
                    cp_j_kg_k: cp,
                    k_w_m_k: k,
                    sigma_s_m: sigma,
                    prandtl: mu * cp / k,
                }
            }
            MhdFluid::Flibe => {
                // Serrano-López et al. (2013) open correlations for FLiBe
                let t = temp_k.clamp(735.0, 1150.0);
                let tc = t - 273.15;
                let rho = 2413.0 - 0.488 * t;
                let mu = 1.16e-4 * (3755.0 / t).exp();
                let cp = 2386.0;
                let k = 0.7662 + 0.0005 * tc;
                // Low ionic conductivity (~150-220 S/m)
                let sigma = 380.0 * (-850.0 / t).exp();
                MhdFluidProps {
                    rho_kg_m3: rho,
                    mu_pa_s: mu,
                    cp_j_kg_k: cp,
                    k_w_m_k: k,
                    sigma_s_m: sigma,
                    prandtl: mu * cp / k,
                }
            }
        }
    }
}

/// Hartmann number $Ha = B L \sqrt{\sigma / \mu}$ [-].
pub fn hartmann_number(b_t: f64, length_m: f64, sigma_s_m: f64, mu_pa_s: f64) -> f64 {
    b_t.abs() * length_m.max(0.0) * (sigma_s_m.max(0.0) / mu_pa_s.max(1e-12)).sqrt()
}

/// Stuart / magnetic interaction parameter $N = Ha^2 / Re = \sigma B^2 L / (\rho U)$ [-].
pub fn stuart_number(ha: f64, re: f64) -> f64 {
    (ha * ha) / re.abs().max(1e-12)
}

/// Magnetic Reynolds number $Re_m = \mu_0 \sigma U L$ [-].
pub fn magnetic_reynolds(u_m_s: f64, length_m: f64, sigma_s_m: f64) -> f64 {
    MU0 * sigma_s_m.max(0.0) * u_m_s.abs() * length_m.max(0.0)
}

/// Exact 1D Hartmann channel velocity $u(y)$ [m/s] on $y \in [-a, a]$ and pressure gradient $-dp/dx$ [Pa/m]
/// for insulating parallel plates with zero net transverse current ($\bar{J}_z = 0$).
///
/// Reduces smoothly to Poiseuille flow ($u = \frac{3}{2}\bar{u}(1 - (y/a)^2)$, $-dp/dx = 3\mu \bar{u}/a^2$) as $Ha \to 0$.
pub fn hartmann_channel_exact(y_m: f64, a_m: f64, ha: f64, u_mean_m_s: f64, mu_pa_s: f64) -> (f64, f64) {
    let a = a_m.max(1e-9);
    let eta = (y_m / a).clamp(-1.0, 1.0);
    if ha < 1e-4 {
        let u = 1.5 * u_mean_m_s * (1.0 - eta * eta);
        let dpdx = 3.0 * mu_pa_s * u_mean_m_s / (a * a);
        return (u, dpdx);
    }
    // Overflow-safe hyperbolic evaluation for arbitrarily large Ha
    let u = if ha > 40.0 {
        let ratio = (-(ha * (1.0 - eta.abs()))).exp();
        u_mean_m_s * (ha / (ha - 1.0)) * (1.0 - ratio)
    } else {
        let denom = ha * ha.cosh() - ha.sinh();
        u_mean_m_s * ha * (ha.cosh() - (ha * eta).cosh()) / denom
    };
    let th = ha.tanh();
    let dpdx = (mu_pa_s * u_mean_m_s / (a * a)) * (ha * ha * th) / (ha - th);
    (u, dpdx)
}

/// Exact Shercliff (1953) analytical series pressure gradient $-dp/dx$ [Pa/m] for an insulating
/// rectangular duct $[-a, a] \times [-b, b]$ under magnetic field $B_y$ ($Ha = B a \sqrt{\sigma/\mu}$).
pub fn shercliff_series_dpdx(a_m: f64, b_m: f64, ha: f64, u_mean_m_s: f64, mu_pa_s: f64) -> f64 {
    hunt_1965_series_dpdx(a_m, b_m, ha, 0.0, u_mean_m_s, mu_pa_s)
}

/// Exact Hunt (1965) analytical series pressure gradient $-dp/dx$ [Pa/m] for a rectangular duct
/// $[-a, a] \times [-b, b]$ with conducting Hartmann walls ($y = \pm a$, conductance ratio $c_H$)
/// and insulating side walls ($z = \pm b$). Reduces to Shercliff (1953) when $c_H = 0$.
pub fn hunt_1965_series_dpdx(a_m: f64, b_m: f64, ha: f64, c_hartmann: f64, u_mean_m_s: f64, mu_pa_s: f64) -> f64 {
    let a = a_m.max(1e-9);
    let l = (b_m / a).max(1e-4);
    let m_ha = ha.max(1e-6);
    let c_h = c_hartmann.max(0.0);
    let mut q_mean = 0.0;

    for n in 0..160 {
        let alpha = (n as f64 + 0.5) * PI / l;
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        let c_n = 2.0 * sign / (alpha * l);
        let m = (0.25 * m_ha * m_ha + alpha * alpha).sqrt();
        let r1 = m - 0.5 * m_ha;
        let r2 = -(m + 0.5 * m_ha);
        let t1 = r1.tanh();
        let t2 = r2.tanh();
        let a21 = c_h * r1 + t1;
        let a22 = c_h * r2 + t2;
        let det = a22 - a21;
        let k1_s = -a22 / det;
        let k2_s = a21 / det;
        let m1 = if r1.abs() > 1e-12 { t1 / r1 } else { 1.0 };
        let m2 = if r2.abs() > 1e-12 { t2 / r2 } else { 1.0 };
        let u_mean_y = 1.0 + k1_s * m1 + k2_s * m2;
        let z_bar = sign / (alpha * l);
        q_mean += (c_n / (alpha * alpha)) * u_mean_y * z_bar;
    }
    mu_pa_s * u_mean_m_s / (a * a * q_mean.max(1e-30))
}

/// Output of the 2D coupled $(u, b_x)$ Shercliff/Hunt MHD duct cross-section solver.
#[derive(Clone, Debug)]
pub struct MhdDuct2dResult {
    pub y_centers: Vec<f64>,
    pub z_centers: Vec<f64>,
    /// Axial velocity $u(y, z)$ [m/s] on $[0, a] \times [0, b]$ (`ny * nz`).
    pub u_m_s: Vec<f64>,
    /// Induced axial magnetic field $b_x$ (normalized to $B_0$ units) on $[0, a] \times [0, b]$.
    pub bx_induced_t: Vec<f64>,
    /// Axial pressure gradient $-dp/dx$ [Pa/m].
    pub dp_dx_pa_m: f64,
    /// Peak-to-mean velocity ratio (captures Hunt side-wall jets when $c_H > 0$).
    pub peak_to_mean_velocity: f64,
}

/// Coupled 2D $(u, b_x)$ sparse finite-volume solver for rectangular MHD ducts via `DirectSolver` (`faer`).
///
/// Solves on quarter duct $[0, a] \times [0, b]$ with thin-wall Shercliff/Hunt Robin boundary conditions
/// $c_H a \frac{\partial b_x}{\partial y} + b_x = 0$ at $y = a$ and $c_S a \frac{\partial b_x}{\partial z} + b_x = 0$ at $z = b$.
#[derive(Clone, Debug)]
pub struct MhdDuctSolver2d {
    pub half_height_a_m: f64,
    pub half_width_b_m: f64,
    pub ny: usize,
    pub nz: usize,
    pub c_hartmann: f64,
    pub c_side: f64,
}

impl MhdDuctSolver2d {
    pub fn solve(&self, b0_t: f64, u_mean_m_s: f64, props: MhdFluidProps) -> Result<MhdDuct2dResult, String> {
        let a = self.half_height_a_m.max(1e-6);
        let b = self.half_width_b_m.max(1e-6);
        let ny = self.ny.max(8);
        let nz = self.nz.max(8);
        let dy = a / ny as f64;
        let dz = b / nz as f64;
        let n = ny * nz;
        let ha = hartmann_number(b0_t, a, props.sigma_s_m, props.mu_pa_s);
        let m_h = ha / a;
        let idx = |iy: usize, iz: usize| iy * nz + iz;

        let mut trips: Vec<(u32, u32, f64)> = Vec::with_capacity(n * 10);
        let mut rhs = vec![0.0; 2 * n];

        for iy in 0..ny {
            for iz in 0..nz {
                let ru = idx(iy, iz);
                let rb = n + ru;
                rhs[ru] = 1.0;

                // Momentum -nabla^2 u - M_h db/dy = 1
                let mut diag_u = 0.0;
                if iy > 0 {
                    let g = 1.0 / (dy * dy);
                    diag_u += g;
                    trips.push((ru as u32, idx(iy - 1, iz) as u32, -g));
                }
                if iy + 1 < ny {
                    let g = 1.0 / (dy * dy);
                    diag_u += g;
                    trips.push((ru as u32, idx(iy + 1, iz) as u32, -g));
                } else {
                    diag_u += 2.0 / (dy * dy);
                }
                if iz > 0 {
                    let g = 1.0 / (dz * dz);
                    diag_u += g;
                    trips.push((ru as u32, idx(iy, iz - 1) as u32, -g));
                }
                if iz + 1 < nz {
                    let g = 1.0 / (dz * dz);
                    diag_u += g;
                    trips.push((ru as u32, idx(iy, iz + 1) as u32, -g));
                } else {
                    diag_u += 2.0 / (dz * dz);
                }
                trips.push((ru as u32, ru as u32, diag_u));

                if iy > 0 {
                    trips.push((ru as u32, (n + idx(iy, iz)) as u32, 0.5 * m_h / dy));
                    trips.push((ru as u32, (n + idx(iy - 1, iz)) as u32, 0.5 * m_h / dy));
                }
                if iy + 1 < ny {
                    trips.push((ru as u32, (n + idx(iy, iz)) as u32, -0.5 * m_h / dy));
                    trips.push((ru as u32, (n + idx(iy + 1, iz)) as u32, -0.5 * m_h / dy));
                } else {
                    let theta_h = (self.c_hartmann * a) / (self.c_hartmann * a + 0.5 * dy);
                    trips.push((ru as u32, (n + idx(iy, iz)) as u32, -theta_h * m_h / dy));
                }

                // Induction -nabla^2 b - M_h du/dy = 0
                let mut diag_b = 0.0;
                if iy == 0 {
                    diag_b += 2.0 / (dy * dy);
                } else {
                    let g = 1.0 / (dy * dy);
                    diag_b += g;
                    trips.push((rb as u32, (n + idx(iy - 1, iz)) as u32, -g));
                }
                if iy + 1 < ny {
                    let g = 1.0 / (dy * dy);
                    diag_b += g;
                    trips.push((rb as u32, (n + idx(iy + 1, iz)) as u32, -g));
                } else {
                    diag_b += 1.0 / ((self.c_hartmann * a + 0.5 * dy) * dy);
                }
                if iz > 0 {
                    let g = 1.0 / (dz * dz);
                    diag_b += g;
                    trips.push((rb as u32, (n + idx(iy, iz - 1)) as u32, -g));
                }
                if iz + 1 < nz {
                    let g = 1.0 / (dz * dz);
                    diag_b += g;
                    trips.push((rb as u32, (n + idx(iy, iz + 1)) as u32, -g));
                } else {
                    diag_b += 1.0 / ((self.c_side * a + 0.5 * dz) * dz);
                }
                trips.push((rb as u32, rb as u32, diag_b));

                if iy == 0 {
                    trips.push((rb as u32, idx(iy, iz) as u32, m_h / dy));
                } else {
                    trips.push((rb as u32, idx(iy, iz) as u32, 0.5 * m_h / dy));
                    trips.push((rb as u32, idx(iy - 1, iz) as u32, 0.5 * m_h / dy));
                }
                if iy + 1 < ny {
                    trips.push((rb as u32, idx(iy, iz) as u32, -0.5 * m_h / dy));
                    trips.push((rb as u32, idx(iy + 1, iz) as u32, -0.5 * m_h / dy));
                }
            }
        }

        let solver = DirectSolver::factor(2 * n, &trips, false)?;
        let sol = solver.solve(&rhs);
        let u_unit = &sol[0..n];
        let b_unit = &sol[n..2 * n];
        let u_unit_mean = (u_unit.iter().sum::<f64>() / n as f64).max(1e-30);
        let dp_dx_pa_m = props.mu_pa_s * u_mean_m_s / u_unit_mean;
        let k_scale = dp_dx_pa_m / props.mu_pa_s;
        let b_scale = k_scale * MU0 * (props.sigma_s_m * props.mu_pa_s).sqrt();

        let u_m_s: Vec<f64> = u_unit.iter().map(|&v| v * k_scale).collect();
        let bx_induced_t: Vec<f64> = b_unit.iter().map(|&v| v * b_scale).collect();
        let u_peak = u_m_s.iter().copied().fold(0.0_f64, f64::max);
        let y_centers = (0..ny).map(|i| (i as f64 + 0.5) * dy).collect();
        let z_centers = (0..nz).map(|k| (k as f64 + 0.5) * dz).collect();

        Ok(MhdDuct2dResult {
            y_centers,
            z_centers,
            u_m_s,
            bx_induced_t,
            dp_dx_pa_m,
            peak_to_mean_velocity: u_peak / u_mean_m_s.abs().max(1e-12),
        })
    }
}

/// Nusselt number for laminar liquid-metal MHD channel flow with uniform wall heat flux.
///
/// Smoothly bridges Poiseuille ($Nu = 8.235$ at $Ha \to 0$) to slug/Hartmann plug flow ($Nu = 12$ at $Ha \gg 1$),
/// and includes Lyon liquid-metal turbulent Peclet enhancement ($Nu_{\text{turb}} = 7 + 0.025 Pe^{0.8}$)
/// when flow is turbulent outside strong magnetic suppression.
pub fn mhd_nusselt_parallel_plates(pe: f64, ha: f64) -> f64 {
    let nu_lam = 8.235 + (12.0 - 8.235) * (ha / (ha + 8.0));
    let nu_turb = 7.0 + 0.025 * pe.max(0.0).powf(0.8);
    // Magnetic suppression dampens turbulent eddies at high Ha/Re
    let turb_wt = 1.0 / (1.0 + (ha / 25.0).powi(2));
    nu_lam + turb_wt * (nu_turb - nu_lam).max(0.0)
}

/// Axial 1D liquid-metal fusion blanket MHD + CHT duct solver.
#[derive(Clone, Debug)]
pub struct MhdBlanketDuct {
    pub fluid: MhdFluid,
    pub length_m: f64,
    pub half_height_a_m: f64,
    pub half_width_b_m: f64,
    pub wall_conductance_c_h: f64,
    pub b_field_t: f64,
    pub wall_heat_flux_w_m2: f64,
    pub volumetric_nuclear_heat_w_m3: f64,
    pub t_inlet_k: f64,
    pub mass_flow_kg_s: f64,
    pub n_axial: usize,
}

#[derive(Clone, Debug)]
pub struct MhdBlanketResult {
    pub x_m: Vec<f64>,
    pub t_bulk_k: Vec<f64>,
    pub t_wall_k: Vec<f64>,
    /// Exit-face bulk fluid temperature at `x = L` [K].
    pub t_outlet_k: f64,
    pub dp_total_pa: f64,
    pub pumping_power_w: f64,
    pub heat_removed_w: f64,
    pub hartmann: f64,
    pub stuart: f64,
}

impl MhdBlanketDuct {
    pub fn solve(&self) -> MhdBlanketResult {
        let n = self.n_axial.max(4);
        let dx = self.length_m / n as f64;
        let area = 4.0 * self.half_height_a_m * self.half_width_b_m;
        let perim = 4.0 * (self.half_height_a_m + self.half_width_b_m);
        let dh = 4.0 * area / perim;

        let mut x_m = Vec::with_capacity(n);
        let mut t_bulk_k = Vec::with_capacity(n);
        let mut t_wall_k = Vec::with_capacity(n);
        let mut t_b = self.t_inlet_k;
        let mut dp_total = 0.0;
        let mut heat_removed = 0.0;
        let mut ha_mid = 0.0;
        let mut n_stuart_mid = 0.0;

        for i in 0..n {
            let props = self.fluid.props(t_b);
            let u_mean = self.mass_flow_kg_s / (props.rho_kg_m3 * area);
            let ha = hartmann_number(self.b_field_t, self.half_height_a_m, props.sigma_s_m, props.mu_pa_s);
            let re = props.rho_kg_m3 * u_mean * dh / props.mu_pa_s;
            let pe = re * props.prandtl;
            if i == n / 2 {
                ha_mid = ha;
                n_stuart_mid = stuart_number(ha, re);
            }
            let dpdx = hunt_1965_series_dpdx(
                self.half_height_a_m,
                self.half_width_b_m,
                ha,
                self.wall_conductance_c_h,
                u_mean,
                props.mu_pa_s,
            );
            dp_total += dpdx * dx;

            let q_step_w = self.wall_heat_flux_w_m2 * perim * dx + self.volumetric_nuclear_heat_w_m3 * area * dx;
            let t_b_next = t_b + q_step_w / (self.mass_flow_kg_s * props.cp_j_kg_k).max(1.0);
            let t_b_cell = 0.5 * (t_b + t_b_next);
            let nu = mhd_nusselt_parallel_plates(pe, ha);
            let h_cht = nu * props.k_w_m_k / dh;
            let t_w = t_b_cell + self.wall_heat_flux_w_m2 / h_cht.max(1.0);

            x_m.push((i as f64 + 0.5) * dx);
            t_bulk_k.push(t_b_cell);
            t_wall_k.push(t_w);
            heat_removed += q_step_w;
            t_b = t_b_next;
        }
        let props_in = self.fluid.props(self.t_inlet_k);
        let q_vol = self.mass_flow_kg_s / props_in.rho_kg_m3;
        MhdBlanketResult {
            x_m,
            t_bulk_k,
            t_wall_k,
            t_outlet_k: t_b,
            dp_total_pa: dp_total,
            pumping_power_w: dp_total * q_vol,
            heat_removed_w: heat_removed,
            hartmann: ha_mid,
            stuart: n_stuart_mid,
        }
    }
}
