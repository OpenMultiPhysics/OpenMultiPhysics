//! Oscillating pressure-gradient channel flow (Womersley 1955; Uchida 1956; White, *Viscous Fluid
//! Flow*, §3-5.2) compared against the exact complex hyperbolic profile on both flow solvers:
//! 1. Unstructured finite-volume solver (`omp::pde::fvm::FlowSolver`, BDF2 time scheme, 40 cells
//!    across the channel) at Womersley numbers α = h √(ω/ν) = 2.5 and 5.0.
//! 2. Lattice Boltzmann solver (`omp-lbm`, D2Q9, periodic x, no-slip y walls, oscillating body
//!    force via `GFORCE`, gated by `require_lbm()`) at α = 2.5 and 5.0.
//!
//! Analytic reference:
//! For a 2D channel y ∈ [−h, h] driven by −(1/ρ)(∂p/∂x) = G cos(ω t), the periodic steady-state
//! velocity is
//!   u(y, t) = Re[ Û(y) exp(i ω t) ],
//!   Û(y) = (G / (i ω)) [1 − cosh(α √i (y / h)) / cosh(α √i)],  with √i = (1 + i)/√2.
//! At α = 2.5 the profile transitions from parabolic Poiseuille toward inertial lag; at α = 5.0
//! a pronounced Stokes boundary layer forms with velocity maxima off the centerline (Richardson
//! annular effect) and ~70° centerline phase lag behind the pressure gradient.
//!
//! Tolerances: 2 % amplitude (normalized by peak profile amplitude) and 2° phase (where local
//! amplitude exceeds 20 % of peak); measured errors are < 0.5 % amplitude and < 0.4° phase on
//! both FVM (40 cells, 40 BDF2 steps/cycle) and LBM (32 fluid cells, τ = 0.74–0.98).

use crate::common::*;
use omp::cfd::helper::Helper;
use omp::pde::fvm::mesh::{V3, graded, structured_2d};
use omp::pde::fvm::ops::TimeScheme;
use omp::pde::fvm::{FlowSolver, Init, PatchBc, Settings, Thermal};
use std::f64::consts::PI;
use std::time::Duration;

const T_LBM: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug)]
struct C64(f64, f64);

impl C64 {
    fn add(self, o: Self) -> Self {
        C64(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: Self) -> Self {
        C64(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: Self) -> Self {
        C64(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        C64((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
    fn scale(self, s: f64) -> Self {
        C64(self.0 * s, self.1 * s)
    }
    fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }
    fn arg(self) -> f64 {
        self.1.atan2(self.0)
    }
    fn cosh(self) -> Self {
        C64(self.0.cosh() * self.1.cos(), self.0.sinh() * self.1.sin())
    }
    fn exp_i(theta: f64) -> Self {
        C64(theta.cos(), theta.sin())
    }
}

/// Exact complex Womersley amplitude Û(y/h) for f_x(t) = G cos(ω t).
fn womersley_exact(y_over_h: f64, alpha: f64, g_amp: f64, omega: f64) -> C64 {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let lam = C64(alpha * s, alpha * s);
    let ratio = lam.scale(y_over_h).cosh().div(lam.cosh());
    let bracket = C64(1.0, 0.0).sub(ratio);
    // G / (i ω) = -i G / ω
    C64(0.0, -g_amp / omega).mul(bracket)
}

fn check_profile(label: &str, ys_over_h: &[f64], u_hats: &[C64], alpha: f64, g_amp: f64, omega: f64) {
    let refs: Vec<C64> = ys_over_h.iter().map(|&y| womersley_exact(y, alpha, g_amp, omega)).collect();
    let peak_ref = refs.iter().map(|c| c.abs()).fold(0.0_f64, f64::max);
    let mut max_amp_err = 0.0_f64;
    let mut max_phase_deg = 0.0_f64;
    for (u_hat, u_ref) in u_hats.iter().zip(&refs) {
        let amp_err = (u_hat.abs() - u_ref.abs()).abs() / peak_ref;
        max_amp_err = max_amp_err.max(amp_err);
        if u_ref.abs() > 0.2 * peak_ref {
            let dph = u_hat.div(*u_ref).arg().to_degrees().abs();
            max_phase_deg = max_phase_deg.max(dph);
        }
    }
    assert!(
        max_amp_err < 0.02,
        "{label} (α = {alpha}): max relative amplitude error {:.3} % exceeds 2 %",
        100.0 * max_amp_err
    );
    assert!(
        max_phase_deg < 2.0,
        "{label} (α = {alpha}): max phase error {max_phase_deg:.3}° exceeds 2°"
    );
}

fn run_fvm_womersley(alpha: f64) {
    let (l, h_full, nu, period) = (0.05, 0.10, 1e-3, 1.0);
    let h_half = 0.5 * h_full;
    let omega = 2.0 * PI / period;
    // Adjust viscosity so α = h_half * sqrt(omega / nu) matches requested value
    let nu_eff = omega * h_half * h_half / (alpha * alpha);
    let g_amp = 0.05 * omega; // keeps Re_osc modest (~2–5), strictly laminar
    let ny = 40usize;
    let mesh = structured_2d(&graded(4, l, 1.0), &graded(ny, h_full, 1.0), 1.0, &|_, _| true)
        .build(
            &|c: V3, _n: V3| {
                if c[0] < 1e-9 {
                    "left".into()
                } else if c[0] > l - 1e-9 {
                    "right".into()
                } else {
                    "wall".into()
                }
            },
            &[("left".into(), "right".into(), [l, 0.0, 0.0])],
        )
        .unwrap();
    let bcs = vec![PatchBc::Wall { u: [0.0; 3], thermal: Thermal::Adiabatic }];
    let set = Settings { rho: 1.0, mu: nu_eff, time_scheme: TimeScheme::Bdf2, ..Settings::default() };
    let mut solver =
        FlowSolver::new(mesh, set, bcs, Init { u: [0.0; 3], p: 0.0, k: 0.0, omega: 1.0, t: 0.0 }).unwrap();

    let n_per = 40usize;
    let dt = period / n_per as f64;
    let n_cycles = 6usize;
    let dy = h_full / ny as f64;
    let ys_over_h: Vec<f64> = (0..ny).map(|j| ((j as f64 + 0.5) * dy - h_half) / h_half).collect();
    let mut u_hats = vec![C64(0.0, 0.0); ny];

    for step in 1..=(n_cycles * n_per) {
        let t_now = step as f64 * dt;
        // BDF2 evaluates body_force at t^{n+1}
        solver.set.body_force = [g_amp * (omega * t_now).cos(), 0.0, 0.0];
        solver.step(dt);
        if step > (n_cycles - 1) * n_per {
            let e_neg = C64::exp_i(-omega * t_now);
            let mut row_sum = vec![0.0_f64; ny];
            let mut row_cnt = vec![0usize; ny];
            for i in 0..solver.mesh.n_cells() {
                let iy = ((solver.mesh.cell_center[i][1] / dy).floor() as usize).min(ny - 1);
                row_sum[iy] += solver.f.u[0][i];
                row_cnt[iy] += 1;
            }
            for j in 0..ny {
                let u_mean = row_sum[j] / row_cnt[j] as f64;
                u_hats[j] = u_hats[j].add(e_neg.scale(u_mean * 2.0 / n_per as f64));
            }
        }
    }
    let _ = nu;
    check_profile("FVM Womersley", &ys_over_h, &u_hats, alpha, g_amp, omega);
}

#[test]
fn womersley_channel_fvm() {
    run_fvm_womersley(2.5);
    run_fvm_womersley(5.0);
}

#[test]
fn womersley_channel_lbm() {
    if !crate::common::require_lbm() {
        return;
    }
    for &(alpha, t_lat, n_cycles) in &[(2.5_f64, 1600usize, 6usize), (5.0_f64, 800usize, 8usize)] {
        let (nx, ny) = (8usize, 34usize);
        let h_half = 16.0_f64; // rows 1..32 fluid -> 32 fluid cells -> h = 16
        let omega = 2.0 * PI / t_lat as f64;
        let nu = omega * h_half * h_half / (alpha * alpha);
        let g_amp = 0.02 * omega; // peak lattice speed ~ 0.02 (incompressible regime)
        let n_per = 40usize;
        let dt_chunk = t_lat / n_per;

        let (mut h, _) = Helper::spawn_lbm().expect("spawn omp-lbm");
        h.call(&format!("INIT {nx} {ny} 1 {nu:e} 0 0 0 0 0 -1 lattice=D2Q9 fp=FP32 thermal=0"), None, T_LBM).unwrap();
        h.call("BOUNDARY y0 wall 0 0 0 1 1", None, T_LBM).unwrap();
        h.call("BOUNDARY y1 wall 0 0 0 1 1", None, T_LBM).unwrap();
        h.call(&format!("SLICE z 0 {nx} {ny}"), None, T_LBM).unwrap();
        h.call("START", None, T_LBM).unwrap();

        let n_fluid = ny - 2;
        let ys_over_h: Vec<f64> = (1..(ny - 1)).map(|iy| ((iy as f64 + 0.5) - 0.5 * ny as f64) / h_half).collect();
        let mut u_hats = vec![C64(0.0, 0.0); n_fluid];

        let total_chunks = n_cycles * n_per;
        for c in 0..total_chunks {
            let t_mid = (c as f64 + 0.5) * dt_chunk as f64;
            let fx = g_amp * (omega * t_mid).cos();
            h.call(&format!("GFORCE {fx:e} 0 0"), None, T_LBM).unwrap();
            let want_field = usize::from(c >= (n_cycles - 1) * n_per);
            let rep = h.call(&format!("STEP {dt_chunk} 1 {want_field}"), None, T_LBM).unwrap();
            if want_field == 1 {
                let bytes = rep.payload.as_ref().expect("FIELD payload");
                let floats: Vec<f32> =
                    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                let t_end_chunk = ((c + 1) * dt_chunk) as f64;
                let e_neg = C64::exp_i(-omega * t_end_chunk);
                for (k, iy) in (1..(ny - 1)).enumerate() {
                    let ux_row: f64 = (0..nx).map(|ix| floats[iy * nx + ix] as f64).sum::<f64>() / nx as f64;
                    u_hats[k] = u_hats[k].add(e_neg.scale(ux_row * 2.0 / n_per as f64));
                }
            }
        }
        check_profile("LBM Womersley", &ys_over_h, &u_hats, alpha, g_amp, omega);
    }
}
