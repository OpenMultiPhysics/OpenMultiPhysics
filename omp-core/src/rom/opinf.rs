//! Operator inference (OpInf) and the reduced dynamical system it produces.
//!
//! The reduced state `x̂ = Φᵀ W (x − x̄) ∈ ℝʳ` follows a polynomial model
//!
//! * continuous time: `dx̂/dt = c + A x̂ + H (x̂ ⊗ x̂) + B u`
//! * discrete time:   `x̂_{k+1} = c + A x̂_k + H (x̂_k ⊗ x̂_k) + B u_k`
//!
//! with `(x̂ ⊗ x̂)` the `r(r+1)/2` unique products `x̂_i x̂_j, i ≤ j` ([`kron_sym`]). The operators solve
//! the regularized least-squares problem (Peherstorfer & Willcox 2016, *CMAME* 306, 196–215, eq. 3.5;
//! McQuarrie, Huang & Willcox 2021, *J. R. Soc. N. Z.* 51(2), 194–211, eq. 3.4 for the Tikhonov terms)
//!
//! `min_O ‖D Oᵀ − R‖_F² + λ₁ (‖c‖² + ‖A‖_F² + ‖B‖_F²) + λ₂ ‖H‖_F²`,
//! `D = [1, X̂ᵀ, (X̂ ⊗ X̂)ᵀ, Uᵀ]`, `R = dX̂/dtᵀ` (or `X̂_{k+1}ᵀ`).
//!
//! Time derivatives of continuous-time data are taken with second-order three-point finite differences
//! on the (possibly nonuniform) time grid of every trajectory, or given exactly by the caller. For
//! linear data without noise and with a data matrix of full column rank, the operators are recovered
//! to round-off (discrete time, or continuous time with exact derivatives); with finite-difference
//! derivatives the error is `O(Δt²)`.

use super::linalg::{DMat, roundoff_ridge, tikhonov_lstsq};
use super::pod::Pod;
use super::snapshots::SnapshotSet;
use serde::{Deserialize, Serialize};

/// Time model of a reduced system.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TimeMode {
    /// `dx/dt = f(x, u)`, integrated with RK4 substeps no longer than `max_step` [s]
    Continuous { max_step: f64 },
    /// `x_{k+1} = f(x_k, u_k)` with sample time `dt` [s]
    Discrete { dt: f64 },
}

/// Outputs `y = y₀ + C x̂ + D u` (for example selected degrees of freedom of the full field:
/// `C = rows of Φ`, `y₀ = rows of x̄`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OutputMap {
    pub names: Vec<String>,
    pub units: Vec<String>,
    pub offset: Vec<f64>,
    /// `p × r`
    pub c: DMat,
    /// `p × m` (may be empty: no feedthrough)
    pub d: DMat,
}

/// A reduced dynamical system (from operator inference, or a DMD operator).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReducedSystem {
    pub name: String,
    pub r: usize,
    pub m: usize,
    pub mode: TimeMode,
    /// constant term (`r`, zeros when not inferred)
    pub c: Vec<f64>,
    /// `r × r`
    pub a: DMat,
    /// `r × r(r+1)/2` quadratic operator (0 columns when linear)
    pub h: DMat,
    /// `r × m`
    pub b: DMat,
    /// initial reduced state
    pub x0: Vec<f64>,
    pub input_names: Vec<String>,
    #[serde(default)]
    pub input_units: Vec<String>,
    pub outputs: OutputMap,
    /// basis that maps the reduced state back to the full field (`x = x̄ + Φ x̂`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<Pod>,
}

/// Unique quadratic products `x_i x_j, i ≤ j` (row-major over `i`), length `r(r+1)/2`.
pub fn kron_sym(x: &[f64]) -> Vec<f64> {
    let r = x.len();
    let mut q = Vec::with_capacity(r * (r + 1) / 2);
    for i in 0..r {
        for j in i..r {
            q.push(x[i] * x[j]);
        }
    }
    q
}

fn kron_sym_into(x: &[f64], q: &mut [f64]) {
    let r = x.len();
    let mut k = 0;
    for i in 0..r {
        for j in i..r {
            q[k] = x[i] * x[j];
            k += 1;
        }
    }
}

impl ReducedSystem {
    /// Linear system `c = 0, H = 0` with the given operators.
    pub fn linear(name: &str, a: DMat, b: DMat, mode: TimeMode) -> ReducedSystem {
        let r = a.rows;
        let m = b.cols;
        ReducedSystem {
            name: name.into(),
            r,
            m,
            mode,
            c: vec![0.0; r],
            a,
            h: DMat::zeros(r, 0),
            b,
            x0: vec![0.0; r],
            input_names: (0..m).map(|k| format!("u{}", k + 1)).collect(),
            input_units: vec![String::new(); m],
            outputs: OutputMap {
                names: (0..r).map(|k| format!("x{}", k + 1)).collect(),
                units: vec![String::new(); r],
                offset: vec![0.0; r],
                c: DMat::identity(r),
                d: DMat::zeros(r, 0),
            },
            basis: None,
        }
    }

    pub fn is_quadratic(&self) -> bool {
        self.h.cols > 0
    }

    /// Right-hand side `c + A x + H (x ⊗ x) + B u` into `out` (`scratch` holds `r(r+1)/2` values).
    pub fn rhs_into(&self, x: &[f64], u: &[f64], out: &mut [f64], scratch: &mut Vec<f64>) {
        out[..self.r].copy_from_slice(&self.c);
        self.a.matvec_add(x, out);
        if self.is_quadratic() {
            scratch.resize(self.h.cols, 0.0);
            kron_sym_into(x, scratch);
            self.h.matvec_add(scratch, out);
        }
        if self.m > 0 {
            for i in 0..self.r {
                let row = self.b.row(i);
                let mut s = 0.0;
                for k in 0..self.m.min(u.len()) {
                    s += row[k] * u[k];
                }
                out[i] += s;
            }
        }
    }

    pub fn rhs(&self, x: &[f64], u: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.r];
        let mut s = vec![];
        self.rhs_into(x, u, &mut out, &mut s);
        out
    }

    /// Advances the state over `dt` [s] with the input held: continuous time by RK4 substeps,
    /// discrete time by `round(dt / dt_s)` map applications (at least one).
    pub fn step(&self, x: &mut [f64], u: &[f64], dt: f64) {
        match self.mode {
            TimeMode::Discrete { dt: ds } => {
                let n = if ds > 0.0 { ((dt / ds).round() as usize).max(1) } else { 1 };
                let mut nx = vec![0.0; self.r];
                let mut s = vec![];
                for _ in 0..n {
                    self.rhs_into(x, u, &mut nx, &mut s);
                    x[..self.r].copy_from_slice(&nx);
                }
            }
            TimeMode::Continuous { max_step } => {
                if !(dt > 0.0) {
                    return;
                }
                let ms = if max_step > 0.0 { max_step } else { dt };
                let n = (dt / ms).ceil().max(1.0) as usize;
                let h = dt / n as f64;
                let r = self.r;
                let (mut k1, mut k2, mut k3, mut k4, mut xt) =
                    (vec![0.0; r], vec![0.0; r], vec![0.0; r], vec![0.0; r], vec![0.0; r]);
                let mut s = vec![];
                for _ in 0..n {
                    self.rhs_into(x, u, &mut k1, &mut s);
                    for i in 0..r {
                        xt[i] = x[i] + 0.5 * h * k1[i];
                    }
                    self.rhs_into(&xt, u, &mut k2, &mut s);
                    for i in 0..r {
                        xt[i] = x[i] + 0.5 * h * k2[i];
                    }
                    self.rhs_into(&xt, u, &mut k3, &mut s);
                    for i in 0..r {
                        xt[i] = x[i] + h * k3[i];
                    }
                    self.rhs_into(&xt, u, &mut k4, &mut s);
                    for i in 0..r {
                        x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                    }
                }
            }
        }
    }

    /// Outputs `y₀ + C x + D u`.
    pub fn output(&self, x: &[f64], u: &[f64]) -> Vec<f64> {
        let p = self.outputs.c.rows;
        let mut y: Vec<f64> = (0..p).map(|i| self.outputs.offset.get(i).copied().unwrap_or(0.0)).collect();
        self.outputs.c.matvec_add(x, &mut y);
        if self.outputs.d.rows == p && self.outputs.d.cols > 0 {
            for (i, yi) in y.iter_mut().enumerate() {
                for k in 0..self.outputs.d.cols.min(u.len()) {
                    *yi += self.outputs.d.at(i, k) * u[k];
                }
            }
        }
        y
    }

    /// Full field `x̄ + Φ x̂` (when the system has a basis).
    pub fn reconstruct(&self, x: &[f64]) -> Option<Vec<f64>> {
        self.basis.as_ref().map(|b| b.reconstruct(x))
    }

    /// Simulates from `x0` with inputs `inputs[k]` held over `[t_k, t_k + dt]`: states at `t_0 … t_K`.
    pub fn simulate(&self, x0: &[f64], inputs: &[Vec<f64>], dt: f64) -> Vec<Vec<f64>> {
        let mut x = x0.to_vec();
        let mut out = Vec::with_capacity(inputs.len() + 1);
        out.push(x.clone());
        for u in inputs {
            self.step(&mut x, u, dt);
            out.push(x.clone());
        }
        out
    }

    /// Sets the outputs to degrees of freedom `dofs` of the full field (needs the basis).
    pub fn set_field_outputs(&mut self, dofs: &[usize], names: Vec<String>, unit: &str) -> Result<(), String> {
        let pod = self.basis.as_ref().ok_or("the reduced system has no basis to map outputs to the field")?;
        let r = pod.rank;
        let mut c = DMat::zeros(dofs.len(), r);
        let mut off = vec![0.0; dofs.len()];
        for (row, &i) in dofs.iter().enumerate() {
            if i >= pod.n_dof {
                return Err(format!("output degree of freedom {i} is outside the field ({} values)", pod.n_dof));
            }
            off[row] = pod.mean[i];
            for k in 0..r {
                c.set(row, k, pod.basis[i * r + k]);
            }
        }
        self.outputs = OutputMap {
            names,
            units: vec![unit.to_string(); dofs.len()],
            offset: off,
            c,
            d: DMat::zeros(dofs.len(), 0),
        };
        Ok(())
    }
}

/// One trajectory of reduced data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trajectory {
    /// sample times [s] (strictly increasing; ignored in discrete mode)
    pub times: Vec<f64>,
    /// reduced states `x̂(t_k)`
    pub states: Vec<Vec<f64>>,
    /// inputs `u(t_k)` (empty vectors without inputs)
    pub inputs: Vec<Vec<f64>>,
    /// exact time derivatives (continuous mode); `None`: second-order finite differences
    pub derivs: Option<Vec<Vec<f64>>>,
}

/// Options of [`opinf_fit`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpInfOptions {
    pub mode: TimeMode,
    pub constant: bool,
    pub quadratic: bool,
    /// Tikhonov weight of `c`, `A` and `B`
    pub reg_linear: f64,
    /// Tikhonov weight of `H`
    pub reg_quadratic: f64,
}

impl Default for OpInfOptions {
    fn default() -> Self {
        OpInfOptions {
            mode: TimeMode::Continuous { max_step: 0.0 },
            constant: true,
            quadratic: false,
            reg_linear: 0.0,
            reg_quadratic: 0.0,
        }
    }
}

/// Second-order derivative of samples `x(t_k)` on a nonuniform grid (three-point formulas; two
/// samples: first-order difference).
pub fn fd_derivative(times: &[f64], xs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    let n = xs.len();
    if n < 2 || times.len() != n {
        return Err("a finite-difference derivative needs at least 2 samples with times".into());
    }
    for k in 1..n {
        if !(times[k] > times[k - 1]) {
            return Err(format!("sample times are not increasing at index {k}"));
        }
    }
    let r = xs[0].len();
    let comb = |w: [f64; 3], i: [usize; 3]| -> Vec<f64> {
        (0..r).map(|j| w[0] * xs[i[0]][j] + w[1] * xs[i[1]][j] + w[2] * xs[i[2]][j]).collect()
    };
    if n == 2 {
        let h = times[1] - times[0];
        let d: Vec<f64> = (0..r).map(|j| (xs[1][j] - xs[0][j]) / h).collect();
        return Ok(vec![d.clone(), d]);
    }
    let mut out = Vec::with_capacity(n);
    {
        let (h1, h2) = (times[1] - times[0], times[2] - times[1]);
        out.push(comb([-(2.0 * h1 + h2) / (h1 * (h1 + h2)), (h1 + h2) / (h1 * h2), -h1 / (h2 * (h1 + h2))], [0, 1, 2]));
    }
    for k in 1..n - 1 {
        let (h1, h2) = (times[k] - times[k - 1], times[k + 1] - times[k]);
        out.push(comb([-h2 / (h1 * (h1 + h2)), (h2 - h1) / (h1 * h2), h1 / (h2 * (h1 + h2))], [k - 1, k, k + 1]));
    }
    {
        let (h1, h2) = (times[n - 2] - times[n - 3], times[n - 1] - times[n - 2]);
        out.push(comb(
            [h2 / (h1 * (h1 + h2)), -(h1 + h2) / (h1 * h2), (2.0 * h2 + h1) / (h2 * (h1 + h2))],
            [n - 3, n - 2, n - 1],
        ));
    }
    Ok(out)
}

/// Infers the reduced operators from trajectories of reduced states.
pub fn opinf_fit(trajs: &[Trajectory], opts: &OpInfOptions) -> Result<ReducedSystem, String> {
    let first =
        trajs.iter().find(|t| !t.states.is_empty()).ok_or("operator inference needs at least one trajectory")?;
    let r = first.states[0].len();
    let m = first.inputs.first().map(|u| u.len()).unwrap_or(0);
    if r == 0 {
        return Err("reduced state has dimension 0".into());
    }
    let nq = if opts.quadratic { r * (r + 1) / 2 } else { 0 };
    let nc = usize::from(opts.constant);
    let q = nc + r + nq + m;
    let mut rows_d: Vec<Vec<f64>> = vec![];
    let mut rows_r: Vec<Vec<f64>> = vec![];
    for (ti, tr) in trajs.iter().enumerate() {
        let k = tr.states.len();
        if k == 0 {
            continue;
        }
        if tr.states.iter().any(|s| s.len() != r) {
            return Err(format!("trajectory {ti}: states of different dimension"));
        }
        let has_u = m > 0;
        if has_u && (tr.inputs.len() != k || tr.inputs.iter().any(|u| u.len() != m)) {
            return Err(format!("trajectory {ti}: {} input samples of dimension {m} expected", k));
        }
        let (idx, targets): (Vec<usize>, Vec<Vec<f64>>) = match opts.mode {
            TimeMode::Discrete { .. } => {
                ((0..k.saturating_sub(1)).collect(), (1..k).map(|j| tr.states[j].clone()).collect())
            }
            TimeMode::Continuous { .. } => {
                let d = match &tr.derivs {
                    Some(d) => {
                        if d.len() != k {
                            return Err(format!("trajectory {ti}: {} derivatives for {k} states", d.len()));
                        }
                        d.clone()
                    }
                    None => fd_derivative(&tr.times, &tr.states).map_err(|e| format!("trajectory {ti}: {e}"))?,
                };
                ((0..k).collect(), d)
            }
        };
        for (row, j) in idx.into_iter().enumerate() {
            let x = &tr.states[j];
            let mut drow = Vec::with_capacity(q);
            if opts.constant {
                drow.push(1.0);
            }
            drow.extend_from_slice(x);
            if opts.quadratic {
                drow.extend(kron_sym(x));
            }
            if has_u {
                drow.extend_from_slice(&tr.inputs[j]);
            }
            rows_d.push(drow);
            rows_r.push(targets[row].clone());
        }
    }
    if rows_d.len() < q {
        return Err(format!(
            "operator inference: {} data rows for {q} unknowns per state (add snapshots or regularize)",
            rows_d.len()
        ));
    }
    let d = DMat::from_rows(&rows_d)?;
    let rr = DMat::from_rows(&rows_r)?;
    let mut reg = vec![opts.reg_linear; q];
    for v in reg.iter_mut().skip(nc + r).take(nq) {
        *v = opts.reg_quadratic;
    }
    if opts.reg_linear == 0.0 && opts.reg_quadratic == 0.0 {
        // a tiny relative ridge keeps the normal equations solvable for exactly rank-deficient data
        reg = roundoff_ridge(&d);
    }
    let o = tikhonov_lstsq(&d, &rr, &reg)?; // q × r
    let c = if opts.constant { (0..r).map(|i| o.at(0, i)).collect() } else { vec![0.0; r] };
    let a = DMat::from_fn(r, r, |i, j| o.at(nc + j, i));
    let h = DMat::from_fn(r, nq, |i, j| o.at(nc + r + j, i));
    let b = DMat::from_fn(r, m, |i, j| o.at(nc + r + nq + j, i));
    let mut sys = ReducedSystem::linear("opinf", a, b, opts.mode);
    sys.c = c;
    sys.h = h;
    sys.x0 = first.states[0].clone();
    Ok(sys)
}

/// Operator inference on a snapshot set: projects every snapshot onto `pod`, fits the operators on the
/// trajectories (cases) of the set and attaches the basis. Inputs are the snapshot inputs.
pub fn opinf_from_snapshots(set: &SnapshotSet, pod: Pod, opts: &OpInfOptions) -> Result<ReducedSystem, String> {
    if pod.n_dof != set.n_dof {
        return Err(format!("basis has {} degrees of freedom, snapshots {}", pod.n_dof, set.n_dof));
    }
    let trajs: Vec<Trajectory> = set
        .trajectories()
        .into_iter()
        .map(|ids| Trajectory {
            times: ids.iter().map(|&j| set.times[j]).collect(),
            states: ids.iter().map(|&j| pod.project(&set.snapshots[j])).collect(),
            inputs: ids.iter().map(|&j| set.inputs[j].clone()).collect(),
            derivs: None,
        })
        .collect();
    let mut sys = opinf_fit(&trajs, opts)?;
    sys.name = set.meta.name.clone();
    if !set.input_names.is_empty() {
        sys.input_names = set.input_names.clone();
    }
    sys.basis = Some(pod);
    Ok(sys)
}
