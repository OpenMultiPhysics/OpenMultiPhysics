//! Ffowcs Williams–Hawkings (FW-H) far-field noise from a permeable (porous) integration surface,
//! Farassat's formulation 1A in the retarded-time, source-time-dominant form of Casalino (2003).
//!
//! A closed surface `f = 0` around the sources of a flow computation (a probe surface of a CFD domain)
//! carries the unsteady data `p'`, `ρ'`, `u` of the near field; the noise at observers anywhere outside
//! follows from surface integrals of these data, with no volume integral as long as all sources
//! (and nonlinear flow) are inside. The medium outside is at rest with density `ρ0` and sound speed
//! `c0`; the surface may translate with a constant velocity `v` (`M = v/c0`, `|M| < 1`).
//!
//! # Equations (SI units)
//!
//! With the outward unit normal `n` (into the exterior fluid), the surface velocity `v`, the total
//! density `ρ = ρ0 + ρ'` and `u` the fluid velocity (medium frame):
//! $$U_i=\left(1-\frac{\rho}{\rho_0}\right)v_i+\frac{\rho}{\rho_0}u_i,\qquad
//!   L_i=p'n_i+\rho u_i(u_n-v_n)$$
//! (the viscous stress is neglected). For the observer at `x` and the retarded surface point `y`, with
//! `r = |x − y|`, `r̂ = (x − y)/r`, `M_r = M·r̂`, `L_r = L_i r̂_i`, `L_M = L_i M_i`:
//! $$4\pi p'_T=\int\left[\frac{\rho_0\dot U_n}{r(1-M_r)^2}+\frac{\rho_0U_n\,c_0(M_r-M^2)}{r^2(1-M_r)^3}\right]_{ret}dS,$$
//! $$4\pi p'_L=\int\left[\frac{\dot L_r}{c_0r(1-M_r)^2}+\frac{L_r-L_M}{r^2(1-M_r)^2}
//!   +\frac{L_r(M_r-M^2)}{r^2(1-M_r)^3}\right]_{ret}dS,$$
//! `p' = p'_T + p'_L` (the dots are derivatives with respect to the source time at the moving surface
//! point; `ṅ = 0` and `Ṁ = 0` for a rigidly translating surface, so Farassat's `U_ṅ` and `Ṁ_r` terms vanish).
//! For a stationary surface this reduces to `4π p' = ∫ ρ0 U̇_n / r dS + ∫ (L̇_r/c0r + L_r/r²) dS`.
//!
//! # Algorithm (source-time dominant)
//! For every panel and every source time sample `τ_k` the integrand is evaluated with the data of that
//! sample (the time derivatives `U̇_n`, `L̇_i` by second-order differences of the sampled series) and
//! mapped to its arrival time `t_k = τ_k + r_k/c0`; the contributions of a panel form a piecewise-linear
//! function of the observer time that is sampled on the uniform observer grid `t_j = t0 + j·dt` (the same
//! grid as the data). This needs no retarded-time root search, treats moving panels and observers alike,
//! and conserves the surface integral exactly for the panel quadrature given. The observer grid starts at `t0`
//! and extends beyond the data record by the largest travel time; the series is valid from the latest first
//! arrival to the earliest last arrival over all panels ([`FwhResult::valid`]), outside it is zero.
//!
//! # Data
//! * [`FwhSurface`]: panels (position at `τ = 0`, outward normal, area weight) such that
//!   `Σ_k f(y_k) A_k ≈ ∮ f dS`; [`sphere_panels`] gives a Gauss–Legendre sphere (spectral accuracy
//!   for smooth data). `y(τ) = pos + v τ`.
//! * [`FwhData`]: `p'`, `ρ'`, `u` of every panel at the uniform times `t0 + k·dt`: from a function
//!   ([`FwhData::from_fn`], analytic sources), from the series of CFD probes ([`FwhData::from_series`]), or sampled
//!   from the volume frames of a CFD domain output ([`data_from_vol_frames`], trilinear; the lattice
//!   Boltzmann pressure is weakly compressible and the helper's lattice sound speed differs from the
//!   physical one, so give the physical `c0` and use the pressure fluctuation: `ρ' = p'/c0²`).
//!
//! The pressure series feeds the acoustics tools: [`amplitude_spectrum`], [`oaspl_db`],
//! [`a_weighted_level_db`] and [`write_wav`] reuse `psychoacoustics.rs` / `audio.rs`.

use crate::cfd::geom::{V3, add, dot, norm, scale, sub};
use crate::cfd::viz::VolFrame;
use rayon::prelude::*;
use std::f64::consts::PI;

/// The medium at rest outside the surface.
#[derive(Clone, Copy, Debug)]
pub struct FwhMedium {
    /// density [kg/m³]
    pub rho0: f64,
    /// speed of sound [m/s]
    pub c0: f64,
}

/// One quadrature panel of the integration surface.
#[derive(Clone, Copy, Debug)]
pub struct FwhPanel {
    /// position at source time 0 [m]
    pub pos: V3,
    /// outward unit normal
    pub normal: V3,
    /// area weight [m²]
    pub area: f64,
}

/// The permeable surface: panels moving rigidly with the velocity `velocity` [m/s] (zero: stationary).
#[derive(Clone, Debug)]
pub struct FwhSurface {
    pub panels: Vec<FwhPanel>,
    pub velocity: V3,
}

impl FwhSurface {
    /// Total area [m²].
    pub fn area(&self) -> f64 {
        self.panels.iter().map(|p| p.area).sum()
    }
}

/// Unsteady surface data on a uniform time grid `t0 + k·dt`, panel-major (`panel · nt + k`).
#[derive(Clone, Debug, Default)]
pub struct FwhData {
    pub t0: f64,
    pub dt: f64,
    pub nt: usize,
    /// pressure fluctuation `p'` [Pa]
    pub p: Vec<f64>,
    /// density fluctuation `ρ'` [kg/m³]
    pub rho: Vec<f64>,
    /// fluid velocity [m/s] (medium frame)
    pub u: Vec<V3>,
}

impl FwhData {
    /// Samples `f(position, t) -> (p', ρ', u)` at every panel (at its moving position `pos + v t`) and time.
    pub fn from_fn<F>(surf: &FwhSurface, t0: f64, dt: f64, nt: usize, f: F) -> FwhData
    where
        F: Fn(V3, f64) -> (f64, f64, V3) + Sync,
    {
        let np = surf.panels.len();
        let rows: Vec<Vec<(f64, f64, V3)>> = surf
            .panels
            .par_iter()
            .map(|pan| {
                (0..nt)
                    .map(|k| {
                        let t = t0 + k as f64 * dt;
                        f(add(pan.pos, scale(surf.velocity, t)), t)
                    })
                    .collect()
            })
            .collect();
        let mut d = FwhData {
            t0,
            dt,
            nt,
            p: Vec::with_capacity(np * nt),
            rho: Vec::with_capacity(np * nt),
            u: Vec::with_capacity(np * nt),
        };
        for row in rows {
            for (p, r, u) in row {
                d.p.push(p);
                d.rho.push(r);
                d.u.push(u);
            }
        }
        d
    }

    /// Data from probe series: `p[panel][k]` [Pa] and `u[panel][k]` [m/s], with `ρ' = p'/c0²`
    /// (isentropic acoustics) unless `rho` is given.
    pub fn from_series(
        t0: f64,
        dt: f64,
        p: &[Vec<f64>],
        u: &[Vec<V3>],
        rho: Option<&[Vec<f64>]>,
        c0: f64,
    ) -> Result<FwhData, String> {
        let np = p.len();
        if np == 0 || u.len() != np {
            return Err("one pressure and one velocity series per panel are needed".into());
        }
        let nt = p[0].len();
        if p.iter().any(|s| s.len() != nt) || u.iter().any(|s| s.len() != nt) {
            return Err("all series must have the same length".into());
        }
        let mut d = FwhData { t0, dt, nt, ..Default::default() };
        for i in 0..np {
            d.p.extend_from_slice(&p[i]);
            d.u.extend_from_slice(&u[i]);
            match rho {
                Some(r) => {
                    if r[i].len() != nt {
                        return Err("density series of the wrong length".into());
                    }
                    d.rho.extend_from_slice(&r[i]);
                }
                None => d.rho.extend(p[i].iter().map(|x| x / (c0 * c0))),
            }
        }
        Ok(d)
    }

    /// Removes the time mean of `p'` and `ρ'` of every panel (the hydrostatic / mean-flow part does not radiate).
    pub fn remove_mean(&mut self) {
        let nt = self.nt;
        if nt == 0 {
            return;
        }
        for s in self.p.chunks_mut(nt).chain(self.rho.chunks_mut(nt)) {
            let m = s.iter().sum::<f64>() / nt as f64;
            for x in s.iter_mut() {
                *x -= m;
            }
        }
    }
}

/// Observer pressure series on the grid of the data.
#[derive(Clone, Debug)]
pub struct FwhResult {
    pub t0: f64,
    pub dt: f64,
    /// number of observer samples (the data record plus the largest travel time)
    pub nt: usize,
    /// `p'(x, t_j)` [Pa] per observer on the grid `t0 + j·dt`, `j < nt` (zero outside the valid range)
    pub p: Vec<Vec<f64>>,
    /// valid sample range `(first, last)` (inclusive) per observer
    pub valid: Vec<(usize, usize)>,
}

impl FwhResult {
    /// Observer times of the series [s].
    pub fn times(&self) -> Vec<f64> {
        (0..self.nt).map(|j| self.t0 + j as f64 * self.dt).collect()
    }

    /// Valid part of observer `i`'s series.
    pub fn valid_series(&self, i: usize) -> &[f64] {
        let (a, b) = self.valid[i];
        &self.p[i][a..=b]
    }
}

fn ddt(x: &[f64], dt: f64) -> Vec<f64> {
    let n = x.len();
    let mut d = vec![0.0; n];
    if n < 3 {
        return d;
    }
    for k in 1..n - 1 {
        d[k] = (x[k + 1] - x[k - 1]) / (2.0 * dt);
    }
    d[0] = (-3.0 * x[0] + 4.0 * x[1] - x[2]) / (2.0 * dt);
    d[n - 1] = (3.0 * x[n - 1] - 4.0 * x[n - 2] + x[n - 3]) / (2.0 * dt);
    d
}

/// Farassat 1A pressure fluctuation `p'(x, t)` of the permeable surface at the fixed observers `x` (see the
/// module documentation). Observers must lie outside the surface.
pub fn fwh_pressure(surf: &FwhSurface, data: &FwhData, med: &FwhMedium, observers: &[V3]) -> Result<FwhResult, String> {
    let np = surf.panels.len();
    let (nt, dt, t0) = (data.nt, data.dt, data.t0);
    if np == 0 || nt < 4 || !(dt > 0.0) {
        return Err("the surface needs panels and at least 4 time samples with dt > 0".into());
    }
    if data.p.len() != np * nt || data.rho.len() != np * nt || data.u.len() != np * nt {
        return Err("surface data do not match the panels and the number of time samples".into());
    }
    let (rho0, c0) = (med.rho0, med.c0);
    if !(rho0 > 0.0 && c0 > 0.0) {
        return Err("density and speed of sound must be positive".into());
    }
    let v = surf.velocity;
    let m = scale(v, 1.0 / c0);
    let m2 = dot(m, m);
    if m2 >= 1.0 {
        return Err("the surface moves at or above the speed of sound (|M| >= 1)".into());
    }
    // U_n and L_i of every panel and sample, with their source-time derivatives
    let mut un = vec![0.0; np * nt];
    let mut dun = vec![0.0; np * nt];
    let mut l = vec![[0.0; 3]; np * nt];
    let mut dl = vec![[0.0; 3]; np * nt];
    for (ip, pan) in surf.panels.iter().enumerate() {
        let n = pan.normal;
        let vn = dot(v, n);
        for k in 0..nt {
            let i = ip * nt + k;
            let rho = rho0 + data.rho[i];
            let u = data.u[i];
            let un_k = dot(u, n);
            let a = 1.0 - rho / rho0;
            let b = rho / rho0;
            un[i] = a * vn + b * un_k;
            let f = rho * (un_k - vn);
            l[i] = [data.p[i] * n[0] + f * u[0], data.p[i] * n[1] + f * u[1], data.p[i] * n[2] + f * u[2]];
        }
        let r = ip * nt..(ip + 1) * nt;
        dun[r.clone()].copy_from_slice(&ddt(&un[r.clone()], dt));
        for c in 0..3 {
            let comp: Vec<f64> = l[r.clone()].iter().map(|x| x[c]).collect();
            for (k, d) in ddt(&comp, dt).into_iter().enumerate() {
                dl[ip * nt + k][c] = d;
            }
        }
    }
    // the observer grid extends beyond the data grid by the largest travel time
    let t_abs = t0.abs().max((t0 + nt as f64 * dt).abs());
    let r_max = observers
        .iter()
        .map(|x| surf.panels.iter().map(|p| norm(sub(*x, p.pos))).fold(0.0, f64::max))
        .fold(0.0, f64::max)
        + norm(v) * t_abs;
    let nt_out = nt + (r_max / c0 / dt).ceil() as usize + 3;
    let per_observer: Vec<(Vec<f64>, i64, i64)> = observers
        .par_iter()
        .map(|x| {
            let mut out = vec![0.0; nt_out];
            let mut jlo_all = 0i64;
            let mut jhi_all = nt_out as i64 - 1;
            let mut xs = vec![0.0; nt];
            let mut qs = vec![0.0; nt];
            for (ip, pan) in surf.panels.iter().enumerate() {
                for k in 0..nt {
                    let tau = t0 + k as f64 * dt;
                    let y = add(pan.pos, scale(v, tau));
                    let rv = sub(*x, y);
                    let r = norm(rv);
                    let rh = scale(rv, 1.0 / r);
                    let mr = dot(m, rh);
                    let one = 1.0 - mr;
                    let i = ip * nt + k;
                    let t1 =
                        rho0 * dun[i] / (r * one * one) + rho0 * un[i] * c0 * (mr - m2) / (r * r * one * one * one);
                    let lr = dot(l[i], rh);
                    let lm = dot(l[i], m);
                    let ldr = dot(dl[i], rh);
                    let l1 = ldr / (c0 * r * one * one);
                    let l2 = (lr - lm) / (r * r * one * one);
                    let l3 = lr * (mr - m2) / (r * r * one * one * one);
                    qs[k] = (t1 + l1 + l2 + l3) * pan.area / (4.0 * PI);
                    xs[k] = (tau + r / c0 - t0) / dt;
                }
                jlo_all = jlo_all.max((xs[0] - 1e-9).ceil() as i64);
                jhi_all = jhi_all.min((xs[nt - 1] + 1e-9).floor() as i64);
                for k in 0..nt - 1 {
                    let a = (xs[k] - 1e-9).ceil() as i64;
                    let b = if k == nt - 2 {
                        (xs[nt - 1] + 1e-9).floor() as i64 + 1
                    } else {
                        (xs[k + 1] - 1e-9).ceil() as i64
                    };
                    let span = xs[k + 1] - xs[k];
                    for j in a.max(0)..b.min(nt_out as i64) {
                        let w = ((j as f64 - xs[k]) / span).clamp(0.0, 1.0);
                        out[j as usize] += (1.0 - w) * qs[k] + w * qs[k + 1];
                    }
                }
            }
            (out, jlo_all.max(0), jhi_all.min(nt_out as i64 - 1))
        })
        .collect();
    let mut res = FwhResult { t0, dt, nt: nt_out, p: vec![], valid: vec![] };
    for (o, lo, hi) in per_observer {
        if lo > hi {
            return Err(
                "the record is shorter than the spread of the travel times from the surface to an observer".into()
            );
        }
        res.p.push(o);
        res.valid.push((lo as usize, hi as usize));
    }
    Ok(res)
}

// ------------------------------------------------------------------------------------------------
// Causal evaluation while the data are still coming in
// ------------------------------------------------------------------------------------------------

/// Farassat 1A of a stationary surface evaluated causally: the surface data arrive sample by sample
/// ([`FwhStream::push`]) and the pressure at an observer at the newest time follows from the data at the retarded times
/// `τ = t − r/c0`, which all lie in the past. For `v = 0` the formulation reduces to
/// `4π p' = Σ A [ρ0 U̇_n/r + L̇_r/(c0 r) + L_r/r²]_ret`; the retarded values are linear interpolations of the stored
/// samples and the source-time derivatives are three-point differences of the stored series (one-sided at the newest
/// sample), the same as [`fwh_pressure`] uses. The running means of `p'`, `U_n` and `L_i` (time constant `tau`) are
/// removed on the way in: the steady loading and the mean flux through the surface do not radiate. Before the first sample of a panel has reached the observer its
/// contribution is zero, so the series starts up gradually over the spread of the travel times.
#[derive(Clone, Debug)]
pub struct FwhStream {
    pub panels: Vec<FwhPanel>,
    pub med: FwhMedium,
    /// sample times [s]
    t: Vec<f64>,
    /// `U_n` and `L_i` per sample and panel (index `k * np + panel`) with their running means removed
    un: Vec<f64>,
    l: Vec<V3>,
    /// time constant [s] of the running means of `p'`, `U_n`, `L_i` that are subtracted (steady loading does not radiate)
    tau: f64,
    mean_p: Vec<f64>,
    mean_un: Vec<f64>,
    mean_l: Vec<V3>,
}

impl FwhStream {
    /// `tau`: time constant of the running means subtracted from the data (0: the data are used as given).
    pub fn new(panels: Vec<FwhPanel>, med: FwhMedium, tau: f64) -> FwhStream {
        FwhStream {
            panels,
            med,
            t: vec![],
            un: vec![],
            l: vec![],
            tau: tau.max(0.0),
            mean_p: vec![],
            mean_un: vec![],
            mean_l: vec![],
        }
    }

    /// Number of samples stored.
    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    /// Time of the first sample [s].
    pub fn t_first(&self) -> Option<f64> {
        self.t.first().copied()
    }

    /// Adds the data of time `t` (must be later than the previous one): pressure [Pa] and velocity [m/s] per panel;
    /// the pressure fluctuation is the pressure minus its running mean, `ρ' = p'/c0²`.
    pub fn push(&mut self, t: f64, p: &[f64], u: &[V3]) -> Result<(), String> {
        let np = self.panels.len();
        if p.len() != np || u.len() != np {
            return Err("one pressure and one velocity per panel are needed".into());
        }
        let dt_prev = self.t.last().map(|l| t - *l);
        if dt_prev.is_some_and(|d| d <= 0.0) {
            return Err("the samples must come in increasing time".into());
        }
        let first = self.mean_p.is_empty();
        let remove = self.tau > 0.0;
        if first {
            self.mean_p = if remove { p.to_vec() } else { vec![0.0; np] };
            self.mean_un = vec![0.0; np];
            self.mean_l = vec![[0.0; 3]; np];
        }
        let a = dt_prev.map_or(1.0, |d| d / (self.tau + d));
        let (rho0, c0) = (self.med.rho0, self.med.c0);
        let mut un_new = Vec::with_capacity(np);
        let mut l_new = Vec::with_capacity(np);
        for (i, pan) in self.panels.iter().enumerate() {
            let n = pan.normal;
            if remove && !first {
                self.mean_p[i] += a * (p[i] - self.mean_p[i]);
            }
            let pf = p[i] - self.mean_p[i];
            let rho = rho0 + pf / (c0 * c0);
            let un_k = dot(u[i], n);
            un_new.push(rho / rho0 * un_k);
            let f = rho * un_k;
            l_new.push([pf * n[0] + f * u[i][0], pf * n[1] + f * u[i][1], pf * n[2] + f * u[i][2]]);
        }
        // running means of the data series (the first sample is its own mean: the series starts at zero)
        for i in 0..np {
            if !remove {
                // no mean removal: the means stay zero
            } else if first {
                self.mean_un[i] = un_new[i];
                self.mean_l[i] = l_new[i];
            } else {
                self.mean_un[i] += a * (un_new[i] - self.mean_un[i]);
                for c in 0..3 {
                    self.mean_l[i][c] += a * (l_new[i][c] - self.mean_l[i][c]);
                }
            }
            self.un.push(un_new[i] - self.mean_un[i]);
            self.l.push([
                l_new[i][0] - self.mean_l[i][0],
                l_new[i][1] - self.mean_l[i][1],
                l_new[i][2] - self.mean_l[i][2],
            ]);
        }
        self.t.push(t);
        Ok(())
    }

    /// Value and source-time derivative of a series at sample `k` (`get(k)` returns the series value).
    fn d_at(&self, k: usize, get: &dyn Fn(usize) -> f64) -> f64 {
        let n = self.t.len();
        if n < 2 {
            return 0.0;
        }
        if k == 0 {
            return (get(1) - get(0)) / (self.t[1] - self.t[0]);
        }
        if k + 1 >= n {
            return (get(k) - get(k - 1)) / (self.t[k] - self.t[k - 1]);
        }
        (get(k + 1) - get(k - 1)) / (self.t[k + 1] - self.t[k - 1])
    }

    /// `p'(x, t)` [Pa] at the observer `x` and the newest sample time `t` (or any time that is not later than it).
    pub fn pressure_at(&self, x: V3, t: f64) -> f64 {
        let np = self.panels.len();
        let nt = self.t.len();
        if nt < 2 {
            return 0.0;
        }
        let (rho0, c0) = (self.med.rho0, self.med.c0);
        let mut sum = 0.0;
        for (ip, pan) in self.panels.iter().enumerate() {
            let rv = sub(x, pan.pos);
            let r = norm(rv);
            if r < 1e-12 {
                continue;
            }
            let tau = t - r / c0;
            if tau < self.t[0] {
                continue;
            }
            // bracketing samples: t[k] <= tau <= t[k + 1]
            let k1 = self.t.partition_point(|s| *s <= tau).min(nt - 1);
            let k0 = k1.saturating_sub(1);
            let w = if k1 == k0 { 0.0 } else { ((tau - self.t[k0]) / (self.t[k1] - self.t[k0])).clamp(0.0, 1.0) };
            let rh = scale(rv, 1.0 / r);
            let un = |k: usize| self.un[k * np + ip];
            let lr = |k: usize| dot(self.l[k * np + ip], rh);
            let dun = |k: usize| self.d_at(k, &un);
            let dlr = |k: usize| self.d_at(k, &lr);
            let mix = |f: &dyn Fn(usize) -> f64| (1.0 - w) * f(k0) + w * f(k1);
            let val = rho0 * mix(&dun) / r + mix(&dlr) / (c0 * r) + mix(&lr) / (r * r);
            sum += val * pan.area;
        }
        sum / (4.0 * PI)
    }
}

// ------------------------------------------------------------------------------------------------
// Surfaces
// ------------------------------------------------------------------------------------------------

/// Gauss–Legendre nodes and weights on [−1, 1].
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut pp = 1.0;
        for _ in 0..100 {
            let (mut p1, mut p2) = (1.0, 0.0);
            for j in 0..n {
                let p3 = p2;
                p2 = p1;
                p1 = ((2 * j + 1) as f64 * z * p2 - j as f64 * p3) / (j + 1) as f64;
            }
            pp = n as f64 * (z * p1 - p2) / (z * z - 1.0);
            let dz = p1 / pp;
            z -= dz;
            if dz.abs() < 1e-15 {
                break;
            }
        }
        x[i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * pp * pp);
    }
    (x, w)
}

/// Sphere of radius `r` about `center`: `n_theta` Gauss–Legendre latitudes × `n_phi` equal longitudes
/// (area weights exact: `Σ A = 4πr²`); spectrally accurate for smooth integrands.
pub fn sphere_panels(center: V3, r: f64, n_theta: usize, n_phi: usize) -> Vec<FwhPanel> {
    let (mu, w) = gauss_legendre(n_theta);
    let mut out = Vec::with_capacity(n_theta * n_phi);
    for i in 0..n_theta {
        let st = (1.0 - mu[i] * mu[i]).max(0.0).sqrt();
        for j in 0..n_phi {
            let ph = 2.0 * PI * (j as f64 + 0.5) / n_phi as f64;
            let n = [st * ph.cos(), st * ph.sin(), mu[i]];
            out.push(FwhPanel {
                pos: add(center, scale(n, r)),
                normal: n,
                area: r * r * w[i] * 2.0 * PI / n_phi as f64,
            });
        }
    }
    out
}

/// Box surface `[lo, hi]` with `n[k]` equal cells per axis (midpoint rule, outward normals).
pub fn box_panels(lo: V3, hi: V3, n: [usize; 3]) -> Vec<FwhPanel> {
    let mut out = vec![];
    for ax in 0..3 {
        let (b, c) = ((ax + 1) % 3, (ax + 2) % 3);
        let (db, dc) = ((hi[b] - lo[b]) / n[b] as f64, (hi[c] - lo[c]) / n[c] as f64);
        for side in 0..2 {
            for ib in 0..n[b] {
                for ic in 0..n[c] {
                    let mut pos = [0.0; 3];
                    pos[ax] = if side == 0 { lo[ax] } else { hi[ax] };
                    pos[b] = lo[b] + (ib as f64 + 0.5) * db;
                    pos[c] = lo[c] + (ic as f64 + 0.5) * dc;
                    let mut nrm = [0.0; 3];
                    nrm[ax] = if side == 0 { -1.0 } else { 1.0 };
                    out.push(FwhPanel { pos, normal: nrm, area: db * dc });
                }
            }
        }
    }
    out
}

pub(crate) fn trilinear(v: &[f32], n: [usize; 3], g: [f64; 3]) -> f64 {
    let mut i0 = [0usize; 3];
    let mut i1 = [0usize; 3];
    let mut f = [0.0f64; 3];
    for k in 0..3 {
        let x = if g[k].is_finite() { g[k].clamp(0.0, (n[k] - 1) as f64) } else { 0.0 };
        let i = x.floor() as usize;
        i0[k] = i.min(n[k] - 1);
        i1[k] = (i + 1).min(n[k] - 1);
        f[k] = x - i as f64;
    }
    let at = |i: usize, j: usize, k: usize| v[(k * n[1] + j) * n[0] + i] as f64;
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let x00 = lerp(at(i0[0], i0[1], i0[2]), at(i1[0], i0[1], i0[2]), f[0]);
    let x10 = lerp(at(i0[0], i1[1], i0[2]), at(i1[0], i1[1], i0[2]), f[0]);
    let x01 = lerp(at(i0[0], i0[1], i1[2]), at(i1[0], i0[1], i1[2]), f[0]);
    let x11 = lerp(at(i0[0], i1[1], i1[2]), at(i1[0], i1[1], i1[2]), f[0]);
    lerp(lerp(x00, x10, f[1]), lerp(x01, x11, f[1]), f[2])
}

/// Surface data from the volume frames of a CFD domain output (`FieldFrame::vol`, blocks of the box
/// `[box_lo, box_lo + box_size]`, uniformly spaced in time): trilinear `p'` and `u` at the panel positions
/// `pos + v·t`, `ρ' = p'/c0²`. `frames` are `(time, volume)`; the mean `p'` is not removed (see
/// [`FwhData::remove_mean`]).
pub fn data_from_vol_frames(
    surf: &FwhSurface,
    frames: &[(f64, &VolFrame)],
    box_lo: V3,
    box_size: V3,
    c0: f64,
) -> Result<FwhData, String> {
    let nt = frames.len();
    if nt < 4 {
        return Err("at least 4 volume frames are needed".into());
    }
    let dt = (frames[nt - 1].0 - frames[0].0) / (nt - 1) as f64;
    if !(dt > 0.0) || frames.windows(2).any(|w| ((w[1].0 - w[0].0) - dt).abs() > 1e-6 * dt.abs()) {
        return Err("the volume frames must be uniformly spaced in time".into());
    }
    let np = surf.panels.len();
    let mut d =
        FwhData { t0: frames[0].0, dt, nt, p: vec![0.0; np * nt], rho: vec![0.0; np * nt], u: vec![[0.0; 3]; np * nt] };
    for (k, (t, vf)) in frames.iter().enumerate() {
        let n = vf.n;
        let nb = n[0] * n[1] * n[2];
        if nb == 0 || vf.p.len() != nb || vf.ux.len() != nb || vf.uy.len() != nb || vf.uz.len() != nb {
            return Err("a volume frame is empty or inconsistent".into());
        }
        let (p, ux, uy, uz) = (vf.p.decode(), vf.ux.decode(), vf.uy.decode(), vf.uz.decode());
        for (ip, pan) in surf.panels.iter().enumerate() {
            let y = add(pan.pos, scale(surf.velocity, *t));
            let g = [
                (y[0] - box_lo[0]) / box_size[0] * n[0] as f64 - 0.5,
                (y[1] - box_lo[1]) / box_size[1] * n[1] as f64 - 0.5,
                (y[2] - box_lo[2]) / box_size[2] * n[2] as f64 - 0.5,
            ];
            let i = ip * nt + k;
            d.p[i] = trilinear(&p, n, g);
            d.rho[i] = d.p[i] / (c0 * c0);
            d.u[i] = [trilinear(&ux, n, g), trilinear(&uy, n, g), trilinear(&uz, n, g)];
        }
    }
    Ok(d)
}

// ------------------------------------------------------------------------------------------------
// Spectra and levels (psychoacoustics.rs / audio.rs)
// ------------------------------------------------------------------------------------------------

/// Single-sided amplitude spectrum of a real series sampled with `dt` (no window; exact amplitude for tones
/// that fit an integer number of periods): frequencies [Hz] and amplitudes (same unit as `x`).
pub fn amplitude_spectrum(x: &[f64], dt: f64) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let spec = crate::psychoacoustics::rfft(x);
    let df = 1.0 / (n as f64 * dt);
    let mut f = Vec::with_capacity(spec.len());
    let mut a = Vec::with_capacity(spec.len());
    for (k, c) in spec.iter().enumerate() {
        f.push(k as f64 * df);
        let edge = k == 0 || (n % 2 == 0 && k == n / 2);
        a.push(c.norm() / n as f64 * if edge { 1.0 } else { 2.0 });
    }
    (f, a)
}

/// Overall sound pressure level [dB re 20 µPa] of a pressure series [Pa] (rms over the series).
pub fn oaspl_db(p: &[f64]) -> f64 {
    let n = p.len().max(1) as f64;
    let mean = p.iter().sum::<f64>() / n;
    let ms = p.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    crate::psychoacoustics::pa2_to_db_spl(ms)
}

/// A-weighted equivalent level [dBA] of a pressure series sampled with `dt`.
pub fn a_weighted_level_db(p: &[f64], dt: f64) -> f64 {
    crate::psychoacoustics::equivalent_level(p, 1.0 / dt, crate::psychoacoustics::Weighting::A)
}

/// Writes the pressure series as a mono 16-bit WAV (linearly resampled to `rate` Hz, scaled to 90 % of full
/// scale); returns the peak pressure [Pa] that the full scale corresponds to (divided by 0.9).
pub fn write_wav(path: &std::path::Path, p: &[f64], dt: f64, rate: u32) -> Result<f64, String> {
    if p.len() < 2 || !(dt > 0.0) || rate == 0 {
        return Err("a pressure series of at least two samples, dt > 0 and a rate are needed".into());
    }
    let total = (p.len() - 1) as f64 * dt;
    let n_out = ((total * rate as f64).floor() as usize).max(2);
    let mean = p.iter().sum::<f64>() / p.len() as f64;
    let mut s = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let x = i as f64 / rate as f64 / dt;
        let k = (x.floor() as usize).min(p.len() - 2);
        let w = x - k as f64;
        s.push((1.0 - w) * (p[k] - mean) + w * (p[k + 1] - mean));
    }
    let peak = s.iter().fold(1e-30f64, |a, b| a.max(b.abs()));
    let clip = crate::audio::Clip {
        rate,
        samples: s.iter().map(|v| (0.9 * v / peak) as f32).collect(),
        peak,
        note: "FW-H far-field pressure".into(),
        clipped: false,
    };
    crate::audio::write_wav(path, &clip)?;
    Ok(peak / 0.9)
}

// ------------------------------------------------------------------------------------------------
// Exact solutions for verification
// ------------------------------------------------------------------------------------------------

/// Exact free-field solutions of the linear acoustic equations used to verify the FW-H code.
pub mod analytic {
    use super::*;

    /// Pulsating point source of volume flow rate `Q(t) = q0·sin(ωt)` at the origin: pressure at the distance `r`,
    /// `p = ρ0 Q̇(t − r/c0) / (4π r)`.
    pub fn monopole_p(r: f64, t: f64, q0: f64, omega: f64, rho0: f64, c0: f64) -> f64 {
        rho0 * omega * q0 * (omega * (t - r / c0)).cos() / (4.0 * PI * r)
    }

    /// Radial velocity of the monopole: `Q(τ)/(4π r²) + Q̇(τ)/(4π c0 r)`, `τ = t − r/c0`.
    pub fn monopole_u_radial(r: f64, t: f64, q0: f64, omega: f64, c0: f64) -> f64 {
        let ph = omega * (t - r / c0);
        q0 * ph.sin() / (4.0 * PI * r * r) + q0 * omega * ph.cos() / (4.0 * PI * c0 * r)
    }

    /// Monopole field `(p', ρ', u)` at the position `x` relative to the source.
    pub fn monopole_field(x: V3, t: f64, q0: f64, omega: f64, rho0: f64, c0: f64) -> (f64, f64, V3) {
        let r = norm(x);
        let p = monopole_p(r, t, q0, omega, rho0, c0);
        (p, p / (c0 * c0), scale(x, monopole_u_radial(r, t, q0, omega, c0) / r))
    }

    /// Point force `F(t) = f0·sin(ωt)` along +z acting on the fluid at the origin (compact dipole):
    /// `p = −∂_z[F(t − r/c0)/(4π r)]` and the velocity `u_i = (1/ρ0) ∂_i∂_z[∫F dt (t − r/c0)/(4π r)]`
    /// (closed form). Returns `(p', ρ', u)` at the position `x` relative to the source.
    pub fn dipole_field(x: V3, t: f64, f0: f64, omega: f64, rho0: f64, c0: f64) -> (f64, f64, V3) {
        let r = norm(x);
        let z = x[2];
        let ph = omega * (t - r / c0);
        let f = f0 * ph.sin();
        let fd = f0 * omega * ph.cos();
        let p = z / r * (fd / (4.0 * PI * c0 * r) + f / (4.0 * PI * r * r));
        // H = ∫F dt, Ḣ = F, Ḧ = Ḟ
        let h = -f0 / omega * ph.cos();
        let gr = -(f / c0) / (4.0 * PI * r) - h / (4.0 * PI * r * r);
        let grr = fd / (c0 * c0 * 4.0 * PI * r) + 2.0 * f / (c0 * 4.0 * PI * r * r) + 2.0 * h / (4.0 * PI * r * r * r);
        let mut u = [0.0; 3];
        for (i, ui) in u.iter_mut().enumerate() {
            let delta = if i == 2 { 1.0 } else { 0.0 };
            *ui = (delta * gr / r + x[i] * z * (grr - gr / r) / (r * r)) / rho0;
        }
        (p, p / (c0 * c0), u)
    }

    /// Velocity potential `φ = −Q(τ)/(4π R(1 − M_r))` of the point source `Q(t) = q0 sin(ωt)` moving with the
    /// constant velocity `vel` from `s0` (`s(t) = s0 + vel·t`), at the point `x` and time `t` (retarded time `τ`
    /// from the quadratic `c0²(t − τ)² = |x − s(τ)|²`).
    pub fn moving_monopole_potential(x: V3, t: f64, s0: V3, vel: V3, q0: f64, omega: f64, c0: f64) -> f64 {
        let d = sub(x, s0);
        let a = c0 * c0 - dot(vel, vel);
        let b = c0 * c0 * t - dot(d, vel);
        let cc = c0 * c0 * t * t - dot(d, d);
        let disc = (b * b - a * cc).max(0.0);
        let tau = (b - disc.sqrt()) / a;
        let rv = sub(x, add(s0, scale(vel, tau)));
        let rmr = norm(rv) - dot(vel, rv) / c0;
        -q0 * (omega * tau).sin() / (4.0 * PI * rmr)
    }

    /// Field `(p', ρ', u)` of the moving monopole: `p' = −ρ0 ∂φ/∂t`, `u = ∇φ` by central differences with the
    /// steps `ht` [s] and `hx` [m].
    pub fn moving_monopole_field(
        x: V3,
        t: f64,
        s0: V3,
        vel: V3,
        q0: f64,
        omega: f64,
        rho0: f64,
        c0: f64,
        ht: f64,
        hx: f64,
    ) -> (f64, f64, V3) {
        let phi = |xx: V3, tt: f64| moving_monopole_potential(xx, tt, s0, vel, q0, omega, c0);
        let p = -rho0 * (phi(x, t + ht) - phi(x, t - ht)) / (2.0 * ht);
        let mut u = [0.0; 3];
        for (k, uk) in u.iter_mut().enumerate() {
            let mut xp = x;
            let mut xm = x;
            xp[k] += hx;
            xm[k] -= hx;
            *uk = (phi(xp, t) - phi(xm, t)) / (2.0 * hx);
        }
        (p, p / (c0 * c0), u)
    }
}

/// Self-check used by the scorecard and the tests: a pulsating point source `Q(t) = q0 sin(ωt)` at the origin,
/// sampled exactly on a permeable sphere of radius `a` (`ka = ωa/c0`), and the FW-H pressure at an observer at the
/// distance `r_obs` along the direction `dir` against the exact free-field pressure. Returns the relative rms
/// error over the valid part of the observer series.
pub fn verify_monopole(rho0: f64, c0: f64, a: f64, ka: f64, r_obs: f64, dir: V3) -> Result<f64, String> {
    let omega = ka * c0 / a;
    let q0 = 1.0e-6 * a * a * c0;
    let period = 2.0 * PI / omega;
    let dt = period / 200.0;
    // the valid window is the record length minus the spread of the travel times (2a/c0)
    let nt = ((4.0 * period + 2.0 * a / c0) / dt).ceil() as usize + 1;
    let surf = FwhSurface { panels: sphere_panels([0.0; 3], a, 16, 32), velocity: [0.0; 3] };
    let data = FwhData::from_fn(&surf, 0.0, dt, nt, |x, t| analytic::monopole_field(x, t, q0, omega, rho0, c0));
    let d = crate::cfd::geom::unit(dir);
    let obs = scale(d, r_obs);
    let res = fwh_pressure(&surf, &data, &FwhMedium { rho0, c0 }, &[obs])?;
    let t = res.times();
    let (lo, hi) = res.valid[0];
    let (mut num, mut den) = (0.0, 0.0);
    for j in lo..=hi {
        let e = analytic::monopole_p(r_obs, t[j], q0, omega, rho0, c0);
        num += (res.p[0][j] - e).powi(2);
        den += e * e;
    }
    Ok((num / den.max(1e-300)).sqrt())
}
