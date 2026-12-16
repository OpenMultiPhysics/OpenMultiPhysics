//! Reduced models with physical interfaces: training from full-order data, the implicit step map that
//! couples them to a network, and their passivity.
//!
//! A ROM that replaces part of a physical system exchanges power with the rest of it through
//! interfaces. The causality used here is the impedance / admittance form of a passive subsystem: the
//! inputs are the across variables of the interfaces (temperatures, shaft speeds), the first `m`
//! outputs the conjugate through variables that enter the ROM (heat flows, load torques), so that
//! `Σ_k y_k u_k` is the power taken from the network (for heat interfaces the supply rate of the
//! linear thermal storage `½ Σ C_i θ_i²`, θ the temperature deviation). Further outputs are monitors.
//!
//! * [`fit_interface_rom`]: POD of full-order states, operator inference of `c + A x + H (x⊗x) + B u`
//!   (optionally with exact derivatives of the full model) and a least-squares output map
//!   `y = y₀ + C x + D u` fitted on the measured interface flows;
//! * [`step_jac`] / [`admittance`]: one coupling step with the inputs at the end of the step (backward
//!   Euler for continuous ROMs, the ROM's own map for discrete ones) and its sensitivity, so that the
//!   network sees the interface flows as `y = y_p + G (u − u_p)` and solves for them implicitly;
//! * [`steady_affine`]: the steady state as an affine function of the inputs (Static study);
//! * [`passivity`]: positive-realness of the interface block, `λ_min(G + Gᴴ) ≥ 0`, on the imaginary
//!   axis (continuous ROM) and on the unit circle of the step map at the run step.
//!
//! Backward Euler maps `Re s ≥ 0` onto `|z| ≥ 1` (`s = (1 − z⁻¹)/h`), so a positive-real continuous
//! ROM stays passive after discretization at any step, and an implicitly coupled pair of passive
//! subsystems is stable (Willems 1972; Brogliato et al. 2007, *Dissipative Systems Analysis and
//! Control*, ch. 2). Operator inference does not preserve passivity by construction: check it.

use super::linalg::{C64, DMat, Lu, eig_nonsym, roundoff_ridge, solve_complex, sym_eig, tikhonov_lstsq};
use super::opinf::{OpInfOptions, OutputMap, ReducedSystem, TimeMode, Trajectory, opinf_fit};
use super::pod::{Pod, PodOptions};

/// Full-order data of one trajectory: states, their time derivatives (optional), interface inputs
/// and outputs at the same instants.
#[derive(Clone, Debug, Default)]
pub struct InterfaceData {
    /// sample times [s]
    pub times: Vec<f64>,
    /// full states at the samples (each of the full dimension)
    pub states: Vec<Vec<f64>>,
    /// exact time derivatives of the full states (None: finite differences of the reduced states)
    pub derivs: Option<Vec<Vec<f64>>>,
    /// inputs (interface across variables) at the samples
    pub inputs: Vec<Vec<f64>>,
    /// outputs at the samples: interface flows first, then monitors
    pub outputs: Vec<Vec<f64>>,
}

/// Options of [`fit_interface_rom`].
#[derive(Clone, Debug)]
pub struct InterfaceRomOptions {
    pub pod: PodOptions,
    pub opinf: OpInfOptions,
    /// Tikhonov weight of the output-map fit (0: a round-off ridge only)
    pub reg_output: f64,
    pub input_names: Vec<String>,
    pub input_units: Vec<String>,
    pub output_names: Vec<String>,
    pub output_units: Vec<String>,
    /// keep the POD basis in the ROM (full-field reconstruction; makes embedded ROMs larger)
    pub keep_basis: bool,
}

impl Default for InterfaceRomOptions {
    fn default() -> Self {
        InterfaceRomOptions {
            pod: PodOptions::default(),
            opinf: OpInfOptions {
                mode: TimeMode::Continuous { max_step: 0.0 },
                constant: true,
                quadratic: false,
                reg_linear: 0.0,
                reg_quadratic: 0.0,
            },
            reg_output: 0.0,
            input_names: vec![],
            input_units: vec![],
            output_names: vec![],
            output_units: vec![],
            keep_basis: false,
        }
    }
}

/// `Φᵀ W v` without subtracting the mean (projection of a time derivative).
fn project_delta(pod: &Pod, v: &[f64]) -> Vec<f64> {
    let r = pod.rank;
    let mut a = vec![0.0_f64; r];
    for i in 0..pod.n_dof {
        let mut d = v[i];
        if let Some(w) = &pod.weights {
            d *= w[i];
        }
        let row = &pod.basis[i * r..(i + 1) * r];
        for (ak, p) in a.iter_mut().zip(row) {
            *ak += p * d;
        }
    }
    a
}

/// Trains a reduced model with interfaces on full-order trajectories: POD of every state, operator
/// inference on the reduced trajectories, then the output map `y = y₀ + C x̂ + D u` by regularized
/// least squares over all samples.
pub fn fit_interface_rom(data: &[InterfaceData], opts: &InterfaceRomOptions) -> Result<ReducedSystem, String> {
    let snaps: Vec<Vec<f64>> = data.iter().flat_map(|d| d.states.iter().cloned()).collect();
    if snaps.is_empty() {
        return Err("interface ROM: no state samples".into());
    }
    for (k, d) in data.iter().enumerate() {
        let n = d.states.len();
        if d.times.len() != n
            || d.inputs.len() != n
            || d.outputs.len() != n
            || d.derivs.as_ref().is_some_and(|v| v.len() != n)
        {
            return Err(format!(
                "interface ROM: trajectory {k} has {n} states but times, inputs, outputs or derivatives of another length"
            ));
        }
    }
    let pod = Pod::fit(&snaps, &opts.pod)?;
    let trajs: Vec<Trajectory> = data
        .iter()
        .map(|d| Trajectory {
            times: d.times.clone(),
            states: d.states.iter().map(|s| pod.project(s)).collect(),
            inputs: d.inputs.clone(),
            derivs: d.derivs.as_ref().map(|v| v.iter().map(|s| project_delta(&pod, s)).collect()),
        })
        .collect();
    let mut sys = opinf_fit(&trajs, &opts.opinf)?;
    let r = sys.r;
    let m = sys.m;
    // output map: rows [1, x̂, u] → y
    let p = data.iter().find_map(|d| d.outputs.first().map(|y| y.len())).unwrap_or(0);
    if p == 0 {
        return Err("interface ROM: no outputs".into());
    }
    let mut rows_d: Vec<Vec<f64>> = vec![];
    let mut rows_y: Vec<Vec<f64>> = vec![];
    for (d, t) in data.iter().zip(&trajs) {
        for (j, y) in d.outputs.iter().enumerate() {
            if y.len() != p {
                return Err(format!("interface ROM: output sample of length {}, expected {p}", y.len()));
            }
            let mut row = Vec::with_capacity(1 + r + m);
            row.push(1.0);
            row.extend_from_slice(&t.states[j]);
            row.extend_from_slice(&d.inputs[j]);
            rows_d.push(row);
            rows_y.push(y.clone());
        }
    }
    let q = 1 + r + m;
    if rows_d.len() < q {
        return Err(format!("interface ROM: {} samples for {q} unknowns per output", rows_d.len()));
    }
    let dm = DMat::from_rows(&rows_d)?;
    let ym = DMat::from_rows(&rows_y)?;
    let reg = if opts.reg_output > 0.0 { vec![opts.reg_output; q] } else { roundoff_ridge(&dm) };
    let o = tikhonov_lstsq(&dm, &ym, &reg)?; // q × p
    let offset: Vec<f64> = (0..p).map(|i| o.at(0, i)).collect();
    let c = DMat::from_fn(p, r, |i, j| o.at(1 + j, i));
    let dd = DMat::from_fn(p, m, |i, j| o.at(1 + r + j, i));
    let names = if opts.output_names.len() == p {
        opts.output_names.clone()
    } else {
        (0..p).map(|k| format!("y{}", k + 1)).collect()
    };
    let units = if opts.output_units.len() == p { opts.output_units.clone() } else { vec![String::new(); p] };
    sys.outputs = OutputMap { names, units, offset, c, d: dd };
    if opts.input_names.len() == m {
        sys.input_names = opts.input_names.clone();
    }
    if opts.input_units.len() == m {
        sys.input_units = opts.input_units.clone();
    }
    sys.name = "interface ROM".into();
    if opts.keep_basis {
        sys.basis = Some(pod);
    }
    Ok(sys)
}

/// Jacobian `∂f/∂x = A + H ∂(x⊗x)/∂x` of the reduced right-hand side at `x`.
pub fn state_jacobian(sys: &ReducedSystem, x: &[f64]) -> DMat {
    let r = sys.r;
    let mut j = sys.a.clone();
    if sys.is_quadratic() {
        let mut p = 0;
        for i in 0..r {
            for k in i..r {
                for row in 0..r {
                    let h = sys.h.at(row, p);
                    if h != 0.0 {
                        j.add_at(row, i, h * x[k]);
                        j.add_at(row, k, h * x[i]);
                    }
                }
                p += 1;
            }
        }
    }
    j
}

/// Substeps of one coupling step: `n` maps of length `h` [s].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepScheme {
    pub n: usize,
    pub h: f64,
}

/// Substeps for a coupling step `dt` [s]: a discrete ROM takes `round(dt / dt_s)` of its own steps
/// (at least one), a continuous ROM `ceil(dt / max_step)` backward-Euler steps (`max_step` ≤ 0: one).
pub fn scheme(sys: &ReducedSystem, dt: f64, max_step: f64) -> StepScheme {
    match sys.mode {
        TimeMode::Discrete { dt: ds } => {
            let n = if ds > 0.0 && dt > 0.0 { ((dt / ds).round() as usize).max(1) } else { 1 };
            StepScheme { n, h: ds }
        }
        TimeMode::Continuous { .. } => {
            let n = if max_step > 0.0 && dt > 0.0 { ((dt / max_step).ceil() as usize).max(1) } else { 1 };
            StepScheme { n, h: dt / n as f64 }
        }
    }
}

/// End state of a coupling step and its sensitivities.
#[derive(Clone, Debug)]
pub struct StepJac {
    pub x1: Vec<f64>,
    /// `∂x₁/∂x₀` (r × r)
    pub phi: DMat,
    /// `∂x₁/∂u` (r × m)
    pub gamma: DMat,
}

/// Solves `M X = R` column by column with an LU of `M`.
fn lu_solve_mat(lu: &Lu, rhs: &DMat) -> DMat {
    let mut out = DMat::zeros(rhs.rows, rhs.cols);
    for j in 0..rhs.cols {
        let x = lu.solve(&rhs.col(j));
        for i in 0..rhs.rows {
            out.set(i, j, x[i]);
        }
    }
    out
}

/// `I − h J`.
fn i_minus_hj(j: &DMat, h: f64) -> DMat {
    let r = j.rows;
    DMat::from_fn(r, r, |a, b| (if a == b { 1.0 } else { 0.0 }) - h * j.at(a, b))
}

/// One coupling step from `x` with the input `u` held over it (the value at the end of the step):
/// backward Euler substeps for a continuous ROM (Newton for a quadratic one), the ROM's own map for
/// a discrete one; with `∂x₁/∂x₀` and `∂x₁/∂u`.
pub fn step_jac(sys: &ReducedSystem, x: &[f64], u: &[f64], sc: StepScheme) -> Result<StepJac, String> {
    let r = sys.r;
    let m = sys.m;
    let mut xk = x.to_vec();
    let mut phi = DMat::identity(r);
    let mut gam = DMat::zeros(r, m);
    for _ in 0..sc.n {
        match sys.mode {
            TimeMode::Discrete { .. } => {
                let jf = state_jacobian(sys, &xk);
                let xn = sys.rhs(&xk, u);
                phi = jf.matmul(&phi);
                gam = jf.matmul(&gam).add(&sys.b);
                xk = xn;
            }
            TimeMode::Continuous { .. } => {
                let h = sc.h;
                let mut y = xk.clone();
                let max_it = if sys.is_quadratic() { 40 } else { 1 };
                let mut converged = false;
                for _ in 0..max_it {
                    let f = sys.rhs(&y, u);
                    let res: Vec<f64> = (0..r).map(|i| y[i] - xk[i] - h * f[i]).collect();
                    let lu = Lu::new(&i_minus_hj(&state_jacobian(sys, &y), h))
                        .map_err(|e| format!("backward-Euler step of the ROM: {e}"))?;
                    let d = lu.solve(&res);
                    let mut nd = 0.0_f64;
                    let mut ny = 0.0_f64;
                    for i in 0..r {
                        y[i] -= d[i];
                        nd = nd.max(d[i].abs());
                        ny = ny.max(y[i].abs());
                    }
                    if !y.iter().all(|v| v.is_finite()) {
                        return Err("backward-Euler step of the ROM: the state is not finite".into());
                    }
                    if nd <= 1e-12 * (1.0 + ny) || !sys.is_quadratic() {
                        converged = true;
                        break;
                    }
                }
                if !converged {
                    return Err("backward-Euler step of the quadratic ROM: Newton did not converge (reduce the step or 'Largest internal step')".into());
                }
                // sensitivities at the end point: M = (I − h J(y))⁻¹
                let lu = Lu::new(&i_minus_hj(&state_jacobian(sys, &y), h))
                    .map_err(|e| format!("backward-Euler step of the ROM: {e}"))?;
                phi = lu_solve_mat(&lu, &phi);
                gam = lu_solve_mat(&lu, &gam.add(&sys.b.scale(h)));
                xk = y;
            }
        }
    }
    Ok(StepJac { x1: xk, phi, gamma: gam })
}

/// `C Γ + D`: sensitivity of the outputs at the end of a step to the inputs over it (p × m).
pub fn output_gain(sys: &ReducedSystem, gamma: &DMat) -> DMat {
    let p = sys.outputs.c.rows;
    let m = sys.m;
    let mut g = sys.outputs.c.matmul(gamma);
    let d = &sys.outputs.d;
    if d.rows == p && d.cols == m {
        g = g.add(d);
    }
    g
}

/// Predicted coupling step: the outputs at the end of the step are `y_pred + G (u − u_pred)`
/// (exact for a linear ROM, the linearization at the prediction for a quadratic one).
#[derive(Clone, Debug)]
pub struct Admittance {
    pub u_pred: Vec<f64>,
    pub x_pred: Vec<f64>,
    pub y_pred: Vec<f64>,
    /// `∂x₁/∂u` (r × m)
    pub gamma: DMat,
    /// step admittance `∂y/∂u` (p × m)
    pub g: DMat,
}

/// Coupling step of `sys` from `x` predicted at the input `u_pred`.
pub fn admittance(sys: &ReducedSystem, x: &[f64], u_pred: &[f64], sc: StepScheme) -> Result<Admittance, String> {
    let sj = step_jac(sys, x, u_pred, sc)?;
    let y_pred = sys.output(&sj.x1, u_pred);
    let g = output_gain(sys, &sj.gamma);
    Ok(Admittance { u_pred: u_pred.to_vec(), x_pred: sj.x1, y_pred, gamma: sj.gamma, g })
}

impl Admittance {
    /// End state for the actual input `u` (exact for a linear ROM).
    pub fn state_at(&self, u: &[f64]) -> Vec<f64> {
        let mut x = self.x_pred.clone();
        for i in 0..x.len() {
            for (j, (uj, pj)) in u.iter().zip(&self.u_pred).enumerate() {
                x[i] += self.gamma.at(i, j) * (uj - pj);
            }
        }
        x
    }
}

/// Steady state of a linear ROM as an affine function of the inputs, `x = x_c + X_u u`
/// (continuous: `c + A x + B u = 0`; discrete: `x = c + A x + B u`).
pub fn steady_affine(sys: &ReducedSystem) -> Result<(Vec<f64>, DMat), String> {
    if sys.is_quadratic() {
        return Err("the steady state of a quadratic ROM is not an affine function of its inputs (use a linear ROM in a Static study)".into());
    }
    let r = sys.r;
    let (mat, sign) = match sys.mode {
        TimeMode::Continuous { .. } => (sys.a.clone(), -1.0),
        TimeMode::Discrete { .. } => {
            (DMat::from_fn(r, r, |i, j| (if i == j { 1.0 } else { 0.0 }) - sys.a.at(i, j)), 1.0)
        }
    };
    let lu = Lu::new(&mat).map_err(|_| {
        "the ROM has no unique steady state (its operator A is singular: a pure integrator)".to_string()
    })?;
    let xc: Vec<f64> = lu.solve(&sys.c).into_iter().map(|v| sign * v).collect();
    let xu = lu_solve_mat(&lu, &sys.b).scale(sign);
    Ok((xc, xu))
}

/// Result of [`passivity`] for the square interface block (first `k` outputs against the `k` inputs).
#[derive(Clone, Debug, Default)]
pub struct Passivity {
    /// continuous ROM: largest real part of the eigenvalues of the linearized operator [1/s]
    pub max_real_eig: Option<f64>,
    /// spectral radius of the step map at the run step
    pub step_radius: f64,
    /// smallest eigenvalue of `(G + Gᴴ)/2` on the imaginary axis (continuous ROMs)
    pub min_continuous: Option<f64>,
    /// smallest eigenvalue of `(G + Gᴴ)/2` of the step map on the unit circle
    pub min_step: f64,
    /// largest |G| entry over the frequencies checked (scale of the tolerances)
    pub scale: f64,
}

impl Passivity {
    /// Stable step map and nonnegative Hermitian part on both contours (relative tolerance 1e-8).
    pub fn passive(&self) -> bool {
        let tol = -1e-8 * self.scale.max(1e-300);
        self.stable() && self.min_step >= tol && self.min_continuous.is_none_or(|v| v >= tol)
    }

    /// Stable step map: spectral radius at most 1 + 1e-9. An unstable step map grows by itself, whatever the
    /// network it is coupled to, so a run with it diverges.
    pub fn stable(&self) -> bool {
        self.step_radius <= 1.0 + 1e-9
    }

    /// One-line summary.
    pub fn summary(&self) -> String {
        let mut s = format!(
            "step map: spectral radius {:.6}, min eig (G+Gᴴ)/2 on the unit circle {:.4e}",
            self.step_radius, self.min_step
        );
        if let (Some(e), Some(c)) = (self.max_real_eig, self.min_continuous) {
            s.push_str(&format!(
                "; continuous: max Re λ(A) {e:.4e} 1/s, min eig (G+Gᴴ)/2 on the imaginary axis {c:.4e}"
            ));
        }
        s.push_str(&format!(" (scale {:.4e})", self.scale));
        s
    }
}

/// Smallest eigenvalue of the Hermitian part of a complex k × k matrix (real 2k × 2k embedding).
fn herm_min_eig(g: &[Vec<C64>]) -> Result<f64, String> {
    let k = g.len();
    let mut e = DMat::zeros(2 * k, 2 * k);
    for i in 0..k {
        for j in 0..k {
            let h = (g[i][j] + g[j][i].conj()) * 0.5;
            e.set(i, j, h.re);
            e.set(i + k, j + k, h.re);
            e.set(i, j + k, -h.im);
            e.set(i + k, j, h.im);
        }
    }
    let (vals, _) = sym_eig(&e)?;
    Ok(vals.first().copied().unwrap_or(0.0))
}

/// `sign · (C (M)⁻¹ R + D)` restricted to the first `k` outputs, with complex `M` (r × r) and `R` (r × k).
fn freq_gain(
    sys: &ReducedSystem,
    mmat: &[Vec<C64>],
    rhs: &[Vec<C64>],
    k: usize,
    sign: f64,
) -> Result<Vec<Vec<C64>>, String> {
    let r = sys.r;
    let mut g = vec![vec![C64::new(0.0, 0.0); k]; k];
    for j in 0..k {
        let b: Vec<C64> = (0..r).map(|i| rhs[i][j]).collect();
        let x = solve_complex(mmat, &b)?;
        for (i, gi) in g.iter_mut().enumerate() {
            let mut s = C64::new(0.0, 0.0);
            for (l, xl) in x.iter().enumerate() {
                s += *xl * sys.outputs.c.at(i, l);
            }
            let d = &sys.outputs.d;
            if d.rows > i && d.cols > j {
                s += C64::new(d.at(i, j), 0.0);
            }
            gi[j] = s * sign;
        }
    }
    Ok(g)
}

/// Passivity of the interface block (outputs `0..k` against inputs `0..k`, `k = m`) linearized at
/// `(x, u)`, with `sign = −1` when the outputs count as flows out of the ROM. Checks the continuous
/// ROM on `s = jω` (ω = 0 and 160 frequencies from a hundredth of the slowest to a hundred times the
/// fastest eigenvalue) and the step map at the run step on `z = e^{jθ}`, θ ∈ [0, π] (161 points).
pub fn passivity(sys: &ReducedSystem, x: &[f64], u: &[f64], sc: StepScheme, sign: f64) -> Result<Passivity, String> {
    let r = sys.r;
    let k = sys.m;
    if sys.outputs.c.rows < k || sys.outputs.c.cols != r {
        return Err(format!(
            "the ROM has {} outputs for {k} inputs: the first {k} outputs must be the interface flows",
            sys.outputs.c.rows
        ));
    }
    let mut out = Passivity::default();
    let mut scale = 0.0_f64;
    let mut track = |g: &[Vec<C64>]| {
        for row in g {
            for v in row {
                scale = scale.max(v.norm());
            }
        }
    };
    if let TimeMode::Continuous { .. } = sys.mode {
        let a = state_jacobian(sys, x);
        let (lam, _) = eig_nonsym(&a)?;
        out.max_real_eig = Some(lam.iter().map(|l| l.re).fold(f64::NEG_INFINITY, f64::max));
        let mags: Vec<f64> = lam.iter().map(|l| l.norm()).filter(|v| *v > 0.0).collect();
        let (lo, hi) = if mags.is_empty() {
            (1e-3, 1e3)
        } else {
            (
                mags.iter().cloned().fold(f64::INFINITY, f64::min) / 100.0,
                mags.iter().cloned().fold(0.0, f64::max) * 100.0,
            )
        };
        let mut ws = vec![0.0];
        for i in 0..160 {
            ws.push(lo * (hi / lo).powf(i as f64 / 159.0));
        }
        let bcols: Vec<Vec<C64>> = (0..r).map(|i| (0..k).map(|j| C64::new(sys.b.at(i, j), 0.0)).collect()).collect();
        let mut min_c = f64::INFINITY;
        for w in ws {
            let mm: Vec<Vec<C64>> =
                (0..r).map(|i| (0..r).map(|j| C64::new(-a.at(i, j), if i == j { w } else { 0.0 })).collect()).collect();
            let Ok(g) = freq_gain(sys, &mm, &bcols, k, sign) else { continue };
            track(&g);
            min_c = min_c.min(herm_min_eig(&g)?);
        }
        out.min_continuous = Some(min_c);
    }
    let sj = step_jac(sys, x, u, sc)?;
    let (mu, _) = eig_nonsym(&sj.phi)?;
    out.step_radius = mu.iter().map(|l| l.norm()).fold(0.0, f64::max);
    let mut min_s = f64::INFINITY;
    for i in 0..=160 {
        let th = std::f64::consts::PI * i as f64 / 160.0;
        let z = C64::from_polar(1.0, th);
        let mm: Vec<Vec<C64>> = (0..r)
            .map(|a| {
                (0..r).map(|b| (if a == b { z } else { C64::new(0.0, 0.0) }) - C64::new(sj.phi.at(a, b), 0.0)).collect()
            })
            .collect();
        let rhs: Vec<Vec<C64>> = (0..r).map(|a| (0..k).map(|j| z * sj.gamma.at(a, j)).collect()).collect();
        let Ok(g) = freq_gain(sys, &mm, &rhs, k, sign) else { continue };
        track(&g);
        min_s = min_s.min(herm_min_eig(&g)?);
    }
    out.min_step = min_s;
    out.scale = scale;
    Ok(out)
}
