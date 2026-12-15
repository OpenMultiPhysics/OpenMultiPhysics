//! Dielectrophoresis (DEP) polarizability, crossover frequency, and microfluidic trajectory solver
//! (Pohl 1978; Jones, *Electromechanics of Particles*, Cambridge University Press, 1995).
//!
//! All quantities use SI units (m, s, kg, F/m, S/m, Pa·s, N, Hz).

use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Vacuum permittivity $\varepsilon_0$ [F/m].
pub const EPS0: f64 = 8.854_187_812_8e-12;

/// Suspending microfluidic electrolyte medium properties.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DepMedium {
    /// Relative permittivity $\varepsilon_{r,m}$ [-].
    pub rel_perm: f64,
    /// Electrical conductivity $\sigma_m$ [S/m].
    pub sigma_s_m: f64,
    /// Dynamic viscosity $\mu$ [Pa·s].
    pub viscosity_pa_s: f64,
    /// Fluid mass density $\rho_m$ [kg/m³].
    pub density_kg_m3: f64,
}

impl Default for DepMedium {
    fn default() -> Self {
        Self { rel_perm: 78.0, sigma_s_m: 0.05, viscosity_pa_s: 1.0e-3, density_kg_m3: 998.0 }
    }
}

/// Dielectric model of a suspended spherical particle or biological cell.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DepParticle {
    Homogeneous {
        radius_m: f64,
        rel_perm: f64,
        sigma_s_m: f64,
        density_kg_m3: f64,
    },
    SingleShell {
        /// Outer cell radius $r$ [m].
        radius_m: f64,
        /// Plasma membrane thickness $d \ll r$ [m].
        membrane_thickness_m: f64,
        /// Cytoplasm relative permittivity [-].
        cyt_rel_perm: f64,
        /// Cytoplasm conductivity [S/m].
        cyt_sigma_s_m: f64,
        /// Membrane relative permittivity [-].
        mem_rel_perm: f64,
        /// Membrane conductivity [S/m].
        mem_sigma_s_m: f64,
        /// Cell average mass density [kg/m³].
        density_kg_m3: f64,
    },
}

impl DepParticle {
    /// Outer radius [m].
    #[inline]
    pub fn radius_m(&self) -> f64 {
        match *self {
            DepParticle::Homogeneous { radius_m, .. }
            | DepParticle::SingleShell { radius_m, .. } => radius_m.max(1e-9),
        }
    }

    /// Mass density [kg/m³].
    #[inline]
    pub fn density_kg_m3(&self) -> f64 {
        match *self {
            DepParticle::Homogeneous { density_kg_m3, .. }
            | DepParticle::SingleShell { density_kg_m3, .. } => density_kg_m3.max(1.0),
        }
    }
}

#[inline]
fn complex_perm(rel_perm: f64, sigma: f64, omega: f64) -> Complex64 {
    Complex64::new(rel_perm * EPS0, -sigma / omega.max(1e-12))
}

/// Evaluates the complex Clausius–Mossotti factor $f_{\text{CM}}(\omega)$ at frequency `freq_hz` [Hz].
pub fn clausius_mossotti(particle: &DepParticle, medium: &DepMedium, freq_hz: f64) -> Complex64 {
    let omega = 2.0 * PI * freq_hz.max(1e-6);
    let eps_m = complex_perm(medium.rel_perm, medium.sigma_s_m, omega);
    let eps_eff = match *particle {
        DepParticle::Homogeneous { rel_perm, sigma_s_m, .. } => {
            complex_perm(rel_perm, sigma_s_m, omega)
        }
        DepParticle::SingleShell {
            radius_m,
            membrane_thickness_m,
            cyt_rel_perm,
            cyt_sigma_s_m,
            mem_rel_perm,
            mem_sigma_s_m,
            ..
        } => {
            let r = radius_m.max(1e-9);
            let d = membrane_thickness_m.clamp(1e-11, 0.5 * r);
            let gamma3 = (r / (r - d)).powi(3);
            let e_cyt = complex_perm(cyt_rel_perm, cyt_sigma_s_m, omega);
            let e_mem = complex_perm(mem_rel_perm, mem_sigma_s_m, omega);
            let k_cm = (e_cyt - e_mem) / (e_cyt + 2.0 * e_mem);
            e_mem * (gamma3 + 2.0 * k_cm) / (gamma3 - k_cm)
        }
    };
    (eps_eff - eps_m) / (eps_eff + 2.0 * eps_m)
}

/// Finds all crossover frequencies $f_c$ [Hz] inside `[f_min_hz, f_max_hz]` where $\text{Re}[f_{\text{CM}}(2\pi f)] = 0$.
pub fn crossover_frequencies_hz(
    particle: &DepParticle,
    medium: &DepMedium,
    f_min_hz: f64,
    f_max_hz: f64,
) -> Vec<f64> {
    let f0 = f_min_hz.max(1.0);
    let f1 = f_max_hz.max(f0 * 1.1);
    let n_scan = 400;
    let r_log = (f1 / f0).ln();
    let eval = |f: f64| clausius_mossotti(particle, medium, f).re;
    let mut roots = Vec::new();
    let mut prev_f = f0;
    let mut prev_v = eval(prev_f);
    for k in 1..=n_scan {
        let f = f0 * (r_log * (k as f64 / n_scan as f64)).exp();
        let v = eval(f);
        if prev_v * v <= 0.0 && (prev_v != 0.0 || v != 0.0) {
            let mut a = prev_f;
            let mut b = f;
            let mut fa = prev_v;
            for _ in 0..64 {
                let m = (a * b).sqrt();
                let fm = eval(m);
                if fa * fm <= 0.0 {
                    b = m;
                } else {
                    a = m;
                    fa = fm;
                }
            }
            roots.push((a * b).sqrt());
        }
        prev_f = f;
        prev_v = v;
    }
    roots
}

/// Time-averaged dielectrophoretic force $\mathbf{F}_{\text{DEP}} = 2\pi r^3 \varepsilon_m \text{Re}[f_{\text{CM}}(\omega)] \nabla |\mathbf{E}_{\text{rms}}|^2$ [N].
#[inline]
pub fn dep_force(
    particle: &DepParticle,
    medium: &DepMedium,
    freq_hz: f64,
    grad_e_rms_sq: [f64; 3],
) -> [f64; 3] {
    let r = particle.radius_m();
    let re_cm = clausius_mossotti(particle, medium, freq_hz).re;
    let factor = 2.0 * PI * r * r * r * medium.rel_perm * EPS0 * re_cm;
    [
        factor * grad_e_rms_sq[0],
        factor * grad_e_rms_sq[1],
        factor * grad_e_rms_sq[2],
    ]
}

/// Single state sample of a microfluidic particle trajectory.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DepTrajectoryPoint {
    pub time_s: f64,
    pub pos_m: [f64; 3],
    pub vel_mps: [f64; 3],
}

/// Simulates 3D microfluidic particle trajectory under Stokes drag, buoyancy/gravity, and DEP force
/// with user-supplied fluid velocity field `flow_field(pos)` [m/s] and field gradient `grad_e2(pos)` [V²/m³].
#[allow(clippy::too_many_arguments)]
pub fn simulate_dep_trajectory<Ff, Fg>(
    particle: &DepParticle,
    medium: &DepMedium,
    freq_hz: f64,
    pos0_m: [f64; 3],
    vel0_mps: [f64; 3],
    gravity_mps2: [f64; 3],
    duration_s: f64,
    dt_s: f64,
    flow_field: Ff,
    grad_e2: Fg,
) -> Vec<DepTrajectoryPoint>
where
    Ff: Fn([f64; 3]) -> [f64; 3],
    Fg: Fn([f64; 3]) -> [f64; 3],
{
    let r = particle.radius_m();
    let vol = (4.0 / 3.0) * PI * r * r * r;
    let m_p = vol * particle.density_kg_m3();
    let k_stokes = 6.0 * PI * medium.viscosity_pa_s.max(1e-9) * r;
    let f_buoy = [
        vol * (particle.density_kg_m3() - medium.density_kg_m3) * gravity_mps2[0],
        vol * (particle.density_kg_m3() - medium.density_kg_m3) * gravity_mps2[1],
        vol * (particle.density_kg_m3() - medium.density_kg_m3) * gravity_mps2[2],
    ];
    let re_cm = clausius_mossotti(particle, medium, freq_hz).re;
    let dep_pref = 2.0 * PI * r * r * r * medium.rel_perm * EPS0 * re_cm;

    let tau_p = m_p / k_stokes;
    let dt = dt_s.max(1e-9);
    let n_steps = (duration_s / dt).round().max(1.0) as usize;
    let mut pos = pos0_m;
    let mut vel = vel0_mps;
    let mut out = Vec::with_capacity(n_steps + 1);
    out.push(DepTrajectoryPoint { time_s: 0.0, pos_m: pos, vel_mps: vel });

    let z_half = 0.5 * dt / tau_p;
    let z_full = dt / tau_p;
    let exp_full = (-z_full).exp();
    // phi_1(-z) = (1 - exp(-z)) / z computed stably for all z in (0, inf)
    let phi1_full = if z_full < 1e-6 {
        1.0 - 0.5 * z_full + z_full * z_full / 6.0
    } else {
        -(-z_full).exp_m1() / z_full
    };
    let one_m_exp_half = -(-z_half).exp_m1();
    let one_m_exp_full = -(-z_full).exp_m1();

    let v_target = |p: [f64; 3]| -> [f64; 3] {
        let u = flow_field(p);
        let g2 = grad_e2(p);
        [
            u[0] + (dep_pref * g2[0] + f_buoy[0]) / k_stokes,
            u[1] + (dep_pref * g2[1] + f_buoy[1]) / k_stokes,
            u[2] + (dep_pref * g2[2] + f_buoy[2]) / k_stokes,
        ]
    };

    for step in 1..=n_steps {
        let vt0 = v_target(pos);
        // Predictor position at half-step using exact exponential relaxation of initial velocity mismatch
        let mut p_mid = [0.0; 3];
        for a in 0..3 {
            p_mid[a] = pos[a] + vt0[a] * (0.5 * dt) + (vel[a] - vt0[a]) * tau_p * one_m_exp_half;
        }
        let vt_mid = v_target(p_mid);

        // Second-order ETD midpoint position & end-of-step linearly ramped exact velocity
        let mut pos_next = [0.0; 3];
        for a in 0..3 {
            pos_next[a] = pos[a] + vt_mid[a] * dt + (vel[a] - vt0[a]) * tau_p * one_m_exp_full;
        }
        let vt1 = v_target(pos_next);
        let mut vel_next = [0.0; 3];
        for a in 0..3 {
            vel_next[a] = vel[a] * exp_full
                + vt0[a] * one_m_exp_full
                + (vt1[a] - vt0[a]) * (1.0 - phi1_full);
        }
        pos = pos_next;
        vel = vel_next;
        out.push(DepTrajectoryPoint { time_s: step as f64 * dt, pos_m: pos, vel_mps: vel });
    }
    out
}

/// Exact analytical transverse position & velocity $(y(t), v_y(t))$ of a spherical particle
/// starting from `(y0, vy0)` in stagnant fluid under constant $\nabla|E_{\text{rms}}|^2 = (0, g_y, 0)$
/// and zero gravity.
pub fn uniform_grad_analytical_y(
    particle: &DepParticle,
    medium: &DepMedium,
    freq_hz: f64,
    grad_e2_y: f64,
    y0: f64,
    vy0: f64,
    t_s: f64,
) -> (f64, f64) {
    let r = particle.radius_m();
    let f_y = dep_force(particle, medium, freq_hz, [0.0, grad_e2_y, 0.0])[1];
    let k_stokes = 6.0 * PI * medium.viscosity_pa_s.max(1e-9) * r;
    let m_p = (4.0 / 3.0) * PI * r * r * r * particle.density_kg_m3();
    let tau = m_p / k_stokes;
    let v_term = f_y / k_stokes;
    let exp_m = (-t_s / tau).exp();
    let vy = v_term + (vy0 - v_term) * exp_m;
    let y = y0 + v_term * t_s + (vy0 - v_term) * tau * (1.0 - exp_m);
    (y, vy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dep_crossover_and_trajectory_exact() {
        let cell = DepParticle::SingleShell {
            radius_m: 6e-6,
            membrane_thickness_m: 8e-9,
            cyt_rel_perm: 60.0,
            cyt_sigma_s_m: 0.5,
            mem_rel_perm: 8.0,
            mem_sigma_s_m: 1e-7,
            density_kg_m3: 1050.0,
        };
        let med = DepMedium::default();
        let fc = crossover_frequencies_hz(&cell, &med, 1e2, 1e9);
        assert_eq!(fc.len(), 2);
        assert!(clausius_mossotti(&cell, &med, fc[0]).re.abs() < 1e-8);

        let gy = 1e14;
        let traj = simulate_dep_trajectory(
            &cell,
            &med,
            1e6,
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            1e-3,
            1e-6,
            |_| [0.0; 3],
            |_| [0.0, gy, 0.0],
        );
        let last = traj.last().unwrap();
        let (y_ex, vy_ex) = uniform_grad_analytical_y(&cell, &med, 1e6, gy, 0.0, 0.0, last.time_s);
        assert!((last.pos_m[1] - y_ex).abs() / y_ex.abs().max(1e-12) < 1e-5);
        assert!((last.vel_mps[1] - vy_ex).abs() / vy_ex.abs().max(1e-12) < 1e-5);
    }
}
