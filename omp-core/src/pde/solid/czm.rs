//! Cohesive zone interface elements (bilinear traction–separation, mixed mode) with two path-following
//! solvers: displacement control (optionally viscously regularized) and a dissipation-based
//! arc-length method that follows snap-back branches.
//!
//! Constitutive law (Camanho & Dávila 2002, NASA/TM-2002-211737; Turon et al. 2006, Mech. Mater. 38,
//! 1072–1089), one penalty stiffness K (Pa/m) for both directions:
//! * separations δn (normal, opening positive), δt (tangential); equivalent λ = √(⟨δn⟩² + δt²);
//!   mode mixity B = δt² / λ².
//! * onset δ0 = √(δn0² + (δt0² − δn0²) B^η), δn0 = σmax/K, δt0 = τmax/K;
//!   final δf = 2 [G_Ic + (G_IIc − G_Ic) B^η] / (K δ0) (Benzeggagh–Kenane, exponent η).
//! * damage d = max over the history of δf (λ − δ0) / (λ (δf − δ0)), clipped to [0, 1];
//!   T = (1 − d) K δ (no damage of the normal component in compression).
//! The dissipated energy per unit area of a fully separated point equals G_c(B), so the global energy
//! balance closes: work of the controlled force = strain energy + G_c · (crack area).
//!
//! Elements are pairs of coincident edges (2 or 3 nodes each, bottom and top face). Integration is
//! Newton–Cotes (nodal: trapezoidal / Simpson) by default, which avoids the traction oscillations of
//! Gauss integration in the elastic range (Schellekens & de Borst 1993, IJNME 36, 43–66).

use super::elem2d::{edge_shape, gauss_1d};
use super::solid2d::{Solid2d, Trips};
use crate::pde::direct::{Csr, DirectSolver, Reduction};

/// Bilinear mixed-mode traction–separation law.
#[derive(Clone, Copy, Debug)]
pub struct BilinearLaw {
    /// penalty stiffness K (Pa/m)
    pub k: f64,
    /// normal and shear strengths (Pa)
    pub sigma_max: f64,
    pub tau_max: f64,
    /// critical energy release rates (J/m²)
    pub g_ic: f64,
    pub g_iic: f64,
    /// Benzeggagh–Kenane exponent η
    pub eta_bk: f64,
}

impl BilinearLaw {
    /// Traction (local [t, n]), damage and tangent ∂T/∂δ for separations δ = [δt, δn] and the
    /// history damage `d_old` (rate independent).
    pub fn eval(&self, delta: [f64; 2], d_old: f64) -> ([f64; 2], f64, [[f64; 2]; 2]) {
        let (t, d, _, tan) = self.eval_visc(delta, d_old, d_old, 1.0);
        (t, d, tan)
    }

    /// Viscously regularized evaluation (Gao & Bower 2004, Modell. Simul. Mater. Sci. Eng. 12,
    /// 453–463): the rate-independent damage d (history `d_old`) drives a viscous damage
    /// d_v = (1 − a) d_v,old + a d, a = Δτ / (η + Δτ), which degrades the traction. Returns the traction,
    /// d, d_v and the tangent.
    pub fn eval_visc(&self, delta: [f64; 2], d_old: f64, dv_old: f64, a: f64) -> ([f64; 2], f64, f64, [[f64; 2]; 2]) {
        self.eval_ext(delta, d_old, dv_old, a, false)
    }

    /// [`Self::eval_visc`] with the choice of tangent at points exactly on the damage surface
    /// (d_trial = d_old > 0): `surface_loading` takes the softening (loading) tangent there, which the
    /// arc-length solver needs in its first iteration from a converged state (the secant tangent would
    /// make the dissipation constraint singular).
    pub fn eval_ext(
        &self,
        delta: [f64; 2],
        d_old: f64,
        dv_old: f64,
        a: f64,
        surface_loading: bool,
    ) -> ([f64; 2], f64, f64, [[f64; 2]; 2]) {
        let k = self.k;
        let (dt, dn) = (delta[0], delta[1]);
        let dnp = dn.max(0.0);
        let lam = (dnp * dnp + dt * dt).sqrt();
        let b = if lam > 0.0 { dt * dt / (lam * lam) } else { 0.0 };
        let bh = b.powf(self.eta_bk);
        let dn0 = self.sigma_max / k;
        let dt0 = self.tau_max / k;
        let d0 = (dn0 * dn0 + (dt0 * dt0 - dn0 * dn0) * bh).max(1e-300).sqrt();
        let df = 2.0 * (self.g_ic + (self.g_iic - self.g_ic) * bh) / (k * d0);
        let df = df.max(d0 * (1.0 + 1e-9));
        let d_trial = if lam > d0 { (df * (lam - d0) / (lam * (df - d0))).min(1.0) } else { 0.0 };
        let loading = if surface_loading {
            d_trial > 0.0 && d_trial >= d_old * (1.0 - 1e-12) && d_trial < 1.0
        } else {
            d_trial > d_old && d_trial < 1.0
        };
        let d = d_old.max(d_trial);
        let dv = ((1.0 - a) * dv_old + a * d).clamp(0.0, 1.0);
        let kn = if dn > 0.0 { (1.0 - dv) * k } else { k };
        let kt = (1.0 - dv) * k;
        let tr = [kt * dt, kn * dn];
        let mut tan = [[kt, 0.0], [0.0, kn]];
        if loading && lam > 0.0 {
            let dd_dlam = df * d0 / (lam * lam * (df - d0));
            let dlam = [dt / lam, dnp / lam];
            let dvec = [dt, if dn > 0.0 { dn } else { 0.0 }];
            for i in 0..2 {
                for j in 0..2 {
                    tan[i][j] -= a * k * dvec[i] * dd_dlam * dlam[j];
                }
            }
        }
        (tr, d, dv, tan)
    }

    /// Critical energy release rate at mode mixity B (J/m²).
    pub fn g_c(&self, b: f64) -> f64 {
        self.g_ic + (self.g_iic - self.g_ic) * b.powf(self.eta_bk)
    }
}

/// One interface element: bottom and top face node lists (2 or 3 nodes: end a, end b, [mid]), with the
/// top face to the left of the direction a → b of the bottom face.
#[derive(Clone, Debug)]
pub struct CohesiveElem {
    pub bottom: Vec<usize>,
    pub top: Vec<usize>,
}

/// A cohesive interface.
#[derive(Clone, Debug)]
pub struct CohesiveInterface {
    pub elems: Vec<CohesiveElem>,
    pub law: BilinearLaw,
    pub thickness: f64,
    /// Newton–Cotes (nodal) integration instead of Gauss
    pub newton_cotes: bool,
    /// viscous regularization η in units of the control parameter Δ (m); 0 = rate independent
    pub viscosity: f64,
    /// initial damage per integration point (empty: undamaged). Fully damaged points (d = 1) model a
    /// pre-crack whose faces still carry the compressive penalty contact (no friction).
    pub d_init: Vec<f64>,
}

struct IPoint {
    n: [f64; 3],
    /// weight · |dx/ds| · thickness (m²)
    w: f64,
    tang: [f64; 2],
    norm: [f64; 2],
}

impl CohesiveInterface {
    /// Builds the interface from matching bottom / top edge chains: `pairs` of (bottom edge nodes,
    /// top edge nodes).
    pub fn new(pairs: Vec<(Vec<usize>, Vec<usize>)>, law: BilinearLaw, thickness: f64) -> CohesiveInterface {
        CohesiveInterface {
            elems: pairs.into_iter().map(|(b, t)| CohesiveElem { bottom: b, top: t }).collect(),
            law,
            thickness,
            newton_cotes: true,
            viscosity: 0.0,
            d_init: Vec::new(),
        }
    }

    fn points(&self, nodes: &[[f64; 2]], el: &CohesiveElem) -> Vec<IPoint> {
        let k = el.bottom.len();
        let (s, w): (Vec<f64>, Vec<f64>) = if self.newton_cotes {
            if k == 2 {
                (vec![-1.0, 1.0], vec![1.0, 1.0])
            } else {
                (vec![-1.0, 0.0, 1.0], vec![1.0 / 3.0, 4.0 / 3.0, 1.0 / 3.0])
            }
        } else {
            gauss_1d(k)
        };
        let xs: Vec<[f64; 2]> = el.bottom.iter().map(|&n| nodes[n]).collect();
        s.iter()
            .zip(&w)
            .map(|(&si, &wi)| {
                let (n, dn) = edge_shape(k, si);
                let mut dx = [0.0f64; 2];
                for a in 0..k {
                    dx[0] += dn[a] * xs[a][0];
                    dx[1] += dn[a] * xs[a][1];
                }
                let l = dx[0].hypot(dx[1]).max(1e-300);
                let tang = [dx[0] / l, dx[1] / l];
                IPoint { n, w: wi * l * self.thickness, tang, norm: [-tang[1], tang[0]] }
            })
            .collect()
    }

    /// Number of integration points (history variables).
    pub fn n_points(&self) -> usize {
        self.elems.iter().map(|e| e.bottom.len()).sum()
    }

    /// Internal force, tangent (triplets) and updated damage (rate-independent d and viscous d_v, one
    /// value per integration point) for the displacement `u`, the committed damage `d_old`, `dv_old`
    /// and the viscous blending factor `a` = Δτ / (η + Δτ) (1 without regularization).
    pub fn assemble(
        &self,
        nodes: &[[f64; 2]],
        u: &[f64],
        d_old: &[f64],
        dv_old: &[f64],
        a: f64,
        ndof: usize,
    ) -> (Vec<f64>, Trips, Vec<f64>, Vec<f64>) {
        self.assemble_ext(nodes, u, d_old, dv_old, a, ndof, false)
    }

    /// [`Self::assemble`] with the tangent choice of [`BilinearLaw::eval_ext`].
    pub fn assemble_ext(
        &self,
        nodes: &[[f64; 2]],
        u: &[f64],
        d_old: &[f64],
        dv_old: &[f64],
        a: f64,
        ndof: usize,
        surface_loading: bool,
    ) -> (Vec<f64>, Trips, Vec<f64>, Vec<f64>) {
        let mut f = vec![0.0f64; ndof];
        let mut t: Trips = Vec::new();
        let mut d_new = Vec::with_capacity(d_old.len());
        let mut dv_new = Vec::with_capacity(d_old.len());
        let mut ip = 0usize;
        for el in &self.elems {
            let k = el.bottom.len();
            let dofs: Vec<usize> = el.bottom.iter().chain(el.top.iter()).flat_map(|&n| [2 * n, 2 * n + 1]).collect();
            let nd = dofs.len();
            let mut ke = vec![0.0f64; nd * nd];
            for p in self.points(nodes, el) {
                // jump Δ = u_top − u_bottom
                let mut jump = [0.0f64; 2];
                for a in 0..k {
                    for c in 0..2 {
                        jump[c] += p.n[a] * (u[2 * el.top[a] + c] - u[2 * el.bottom[a] + c]);
                    }
                }
                let r = [p.tang, p.norm];
                let dl = [r[0][0] * jump[0] + r[0][1] * jump[1], r[1][0] * jump[0] + r[1][1] * jump[1]];
                let (tr, d, dv, tan) = self.law.eval_ext(dl, d_old[ip], dv_old[ip], a, surface_loading);
                d_new.push(d);
                dv_new.push(dv);
                ip += 1;
                let tg = [r[0][0] * tr[0] + r[1][0] * tr[1], r[0][1] * tr[0] + r[1][1] * tr[1]];
                // global tangent Rᵀ D R
                let mut kg = [[0.0f64; 2]; 2];
                for i in 0..2 {
                    for j in 0..2 {
                        for a in 0..2 {
                            for b in 0..2 {
                                kg[i][j] += r[a][i] * tan[a][b] * r[b][j];
                            }
                        }
                    }
                }
                for a in 0..k {
                    for c in 0..2 {
                        f[2 * el.top[a] + c] += p.n[a] * tg[c] * p.w;
                        f[2 * el.bottom[a] + c] -= p.n[a] * tg[c] * p.w;
                    }
                }
                // local dof index: bottom node a → 2a, top node a → 2(k + a)
                for a in 0..k {
                    for b in 0..k {
                        let s = p.n[a] * p.n[b] * p.w;
                        for i in 0..2 {
                            for j in 0..2 {
                                let v = s * kg[i][j];
                                let (bt, bb, tt, tb) = (
                                    (2 * a + i, 2 * b + j),
                                    (2 * a + i, 2 * (k + b) + j),
                                    (2 * (k + a) + i, 2 * (k + b) + j),
                                    (2 * (k + a) + i, 2 * b + j),
                                );
                                ke[bt.0 * nd + bt.1] += v;
                                ke[tt.0 * nd + tt.1] += v;
                                ke[bb.0 * nd + bb.1] -= v;
                                ke[tb.0 * nd + tb.1] -= v;
                            }
                        }
                    }
                }
            }
            super::solid2d::push_elem(&mut t, &dofs, &ke);
        }
        (f, t, d_new, dv_new)
    }

    /// Positions of the integration points (on the bottom face), in history order.
    pub fn point_positions(&self, nodes: &[[f64; 2]]) -> Vec<[f64; 2]> {
        let mut out = Vec::with_capacity(self.n_points());
        for el in &self.elems {
            let xs: Vec<[f64; 2]> = el.bottom.iter().map(|&n| nodes[n]).collect();
            for p in self.points(nodes, el) {
                let mut x = [0.0f64; 2];
                for (a, xa) in xs.iter().enumerate() {
                    x[0] += p.n[a] * xa[0];
                    x[1] += p.n[a] * xa[1];
                }
                out.push(x);
            }
        }
        out
    }

    /// Initial damage history (from `d_init`, else zeros).
    pub fn initial_damage(&self) -> Vec<f64> {
        let n = self.n_points();
        if self.d_init.len() == n { self.d_init.iter().map(|d| d.clamp(0.0, 1.0)).collect() } else { vec![0.0; n] }
    }

    /// Length (m) of the interface whose integration points are fully damaged (d ≥ 1 − 1e−9), from
    /// their integration weights (initially damaged points included).
    pub fn cracked_length(&self, nodes: &[[f64; 2]], d: &[f64]) -> f64 {
        let mut ip = 0usize;
        let mut len = 0.0f64;
        for el in &self.elems {
            for p in self.points(nodes, el) {
                if d[ip] >= 1.0 - 1e-9 {
                    len += p.w / self.thickness;
                }
                ip += 1;
            }
        }
        len
    }
}

/// Solver options.
#[derive(Clone, Copy, Debug)]
pub struct CzmOptions {
    /// relative residual tolerance
    pub tol: f64,
    pub max_iter: usize,
    /// maximum number of step halvings
    pub max_cuts: usize,
}

impl Default for CzmOptions {
    fn default() -> Self {
        CzmOptions { tol: 1e-8, max_iter: 30, max_cuts: 12 }
    }
}

/// Converged load step.
#[derive(Clone, Copy, Debug)]
pub struct CzmStep {
    /// control displacement Δ (m)
    pub delta: f64,
    /// work-conjugate force P = Σ c_i R_i (N), with R the reactions at the controlled DOFs
    pub force: f64,
    /// fully separated interface length (m)
    pub cracked: f64,
    pub iterations: usize,
}

/// Displacement-controlled quasi-static analysis: `fixed` DOFs held at zero, `control` DOFs (dof, c)
/// prescribed as u = c Δ, Δ stepping through `targets` (each target is reached in one step, or in
/// halved sub-steps). Newton–Raphson with the consistent tangent;
/// a backtracking line search on the residual norm; a step that fails to converge is halved (up to
/// `max_cuts` times).
pub fn run_displacement_control(
    solid: &Solid2d,
    iface: &CohesiveInterface,
    fixed: &[usize],
    control: &[(usize, f64)],
    targets: &[f64],
    opt: CzmOptions,
) -> Result<Vec<CzmStep>, String> {
    run_displacement_control_state(solid, iface, fixed, control, targets, opt).map(|r| r.steps)
}

/// Converged steps of [`run_displacement_control_state`] with the final displacement and the final
/// (viscous) damage per integration point.
#[derive(Clone, Debug)]
pub struct CzmRun {
    pub steps: Vec<CzmStep>,
    pub u: Vec<f64>,
    pub damage: Vec<f64>,
}

/// [`run_displacement_control`] returning also the final state.
pub fn run_displacement_control_state(
    solid: &Solid2d,
    iface: &CohesiveInterface,
    fixed: &[usize],
    control: &[(usize, f64)],
    targets: &[f64],
    opt: CzmOptions,
) -> Result<CzmRun, String> {
    let ndof = solid.ndof();
    let nodes = &solid.mesh.nodes;
    let kb = solid.stiffness();
    let kb_csr = Csr::from_triplets(ndof, &kb);
    let mut is_fixed = vec![false; ndof];
    for &d in fixed {
        is_fixed[d] = true;
    }
    for &(d, _) in control {
        is_fixed[d] = true;
    }
    let red = Reduction::new(&is_fixed);
    let kb_red = red.restrict(&kb);
    let mut u = vec![0.0f64; ndof];
    let mut d_hist = iface.initial_damage();
    let mut dv_hist = d_hist.clone();
    let mut out = Vec::new();
    let mut delta_prev = 0.0f64;
    for &target in targets {
        let mut cuts = 0usize;
        let mut h = target - delta_prev;
        while (target - delta_prev).abs() > 1e-12 * target.abs().max(1e-300) {
            let remaining = target - delta_prev;
            if h.abs() > remaining.abs() || h * remaining <= 0.0 {
                h = remaining;
            }
            let delta = delta_prev + h;
            let mut uu = u.clone();
            for &(dof, c) in control {
                uu[dof] = c * delta;
            }
            let mut converged = false;
            let mut iters = 0usize;
            let a = if iface.viscosity > 0.0 { h.abs() / (iface.viscosity + h.abs()) } else { 1.0 };
            let resid = |uu: &[f64]| -> (Vec<f64>, Trips, (Vec<f64>, Vec<f64>), f64, f64) {
                let (fc, kc, dn, dvn) = iface.assemble(nodes, uu, &d_hist, &dv_hist, a, ndof);
                let ku = kb_csr.mul(uu);
                let r: Vec<f64> = ku.iter().zip(&fc).map(|(a, b)| a + b).collect();
                let rnorm = red.free.iter().map(|&g| r[g as usize] * r[g as usize]).sum::<f64>().sqrt();
                let react = control.iter().map(|&(dof, _)| r[dof] * r[dof]).sum::<f64>().sqrt();
                (r, kc, (dn, dvn), rnorm, react)
            };
            let (mut r, mut kc, mut d_new, mut rnorm, mut react) = resid(&uu);
            for it in 1..=opt.max_iter {
                iters = it;
                if it > 1 && rnorm <= opt.tol * react.max(1e-12) {
                    converged = true;
                    break;
                }
                let mut tk = kb_red.clone();
                tk.extend(red.restrict(&kc));
                let solver = DirectSolver::factor(red.n_free(), &tk, false)?;
                let neg: Vec<f64> = red.free.iter().map(|&g| -r[g as usize]).collect();
                let du = solver.solve(&neg);
                if du.iter().any(|v| !v.is_finite()) {
                    break;
                }
                // backtracking line search on the residual norm (breaks the cycling of Newton's method
                // at the kinks of the piecewise-linear softening law)
                let mut sfac = 1.0f64;
                let mut best: Option<(Vec<f64>, (Vec<f64>, Trips, (Vec<f64>, Vec<f64>), f64, f64))> = None;
                for _ in 0..8 {
                    let mut trial = uu.clone();
                    for (k, &g) in red.free.iter().enumerate() {
                        trial[g as usize] += sfac * du[k];
                    }
                    let res = resid(&trial);
                    let better = best.as_ref().is_none_or(|b| res.3 < (b.1).3);
                    if better {
                        best = Some((trial, res));
                    }
                    if best.as_ref().is_some_and(|b| (b.1).3 < rnorm) {
                        break;
                    }
                    sfac *= 0.5;
                }
                let Some((trial, res)) = best else { break };
                uu = trial;
                (r, kc, d_new, rnorm, react) = res;
            }
            if converged {
                u = uu;
                d_hist = d_new.0;
                dv_hist = d_new.1;
                delta_prev = delta;
                let (fc, _, _, _) = iface.assemble(nodes, &u, &d_hist, &dv_hist, 0.0, ndof);
                let ku = kb_csr.mul(&u);
                let force: f64 = control.iter().map(|&(dof, c)| c * (ku[dof] + fc[dof])).sum();
                out.push(CzmStep { delta, force, cracked: iface.cracked_length(nodes, &dv_hist), iterations: iters });
                if cuts > 0 {
                    h *= 2.0; // grow back after a successful reduced step
                    cuts -= 1;
                }
            } else {
                cuts += 1;
                if cuts > opt.max_cuts {
                    return Err(format!("Newton did not converge at Δ = {delta:.6e} after {} step cuts", opt.max_cuts));
                }
                h *= 0.5;
            }
        }
    }
    Ok(CzmRun { steps: out, u, damage: dv_hist })
}

/// Options of the dissipation-based arc-length solver.
#[derive(Clone, Copy, Debug)]
pub struct ArcLengthOptions {
    /// load increment ΔP (N) of the initial force-controlled steps (elastic range)
    pub dlambda0: f64,
    /// initial dissipation increment Δτ (J); force control switches to dissipation control once a
    /// step dissipates more than this, or when force control fails at the peak load
    pub dtau0: f64,
    /// largest dissipation increment (J); ≤ 0: 50 · `dtau0`
    pub dtau_max: f64,
    /// maximum number of converged steps
    pub max_steps: usize,
    /// target Newton iterations per step: Δτ ← Δτ · √(N_target / N), limited to [0.5, 2]
    pub target_iter: usize,
    /// relative residual tolerance
    pub tol: f64,
    pub max_iter: usize,
    /// maximum number of successive step halvings
    pub max_cuts: usize,
    /// stop when the load falls below this fraction of the peak load (after the peak)
    pub stop_load_ratio: f64,
    /// stop when the fully separated length reaches this value (m); ≤ 0: off
    pub stop_crack: f64,
}

impl Default for ArcLengthOptions {
    fn default() -> Self {
        ArcLengthOptions {
            dlambda0: 1.0,
            dtau0: 1.0e-3,
            dtau_max: 0.0,
            max_steps: 400,
            target_iter: 6,
            tol: 1e-8,
            max_iter: 25,
            max_cuts: 12,
            stop_load_ratio: 0.02,
            stop_crack: 0.0,
        }
    }
}

/// Converged step of the arc-length solver.
#[derive(Clone, Copy, Debug)]
pub struct ArcStep {
    /// load P = λ (N): the external force is λ f̂
    pub lambda: f64,
    /// work-conjugate displacement δ = f̂ · u (m)
    pub delta: f64,
    /// cumulative dissipated energy Σ ½ (λ0 Δδ − Δλ δ0) (J)
    pub dissipated: f64,
    /// fully separated interface length (m)
    pub cracked: f64,
    pub iterations: usize,
    /// step taken under dissipation control (false: force control)
    pub dissipation_control: bool,
}

/// Result of [`run_arc_length`]: the converged steps and why the analysis stopped.
#[derive(Clone, Debug)]
pub struct ArcResult {
    pub steps: Vec<ArcStep>,
    pub stop_reason: String,
    /// final displacement and (viscous) damage per integration point
    pub u: Vec<f64>,
    pub damage: Vec<f64>,
}

/// Dissipation-based arc-length path following (Gutiérrez 2004, "Energy release control for numerical
/// simulations of failure in quasi-brittle solids", Commun. Numer. Meth. Engng 20, 19–29; Verhoosel,
/// Remmers & Gutiérrez 2009, "A dissipation-based arc-length method for robust simulation of brittle
/// and ductile failure", IJNME 77, 1290–1321).
///
/// The external load is λ f̂ with f̂ = Σ c_i e_i from `load` = [(dof, c_i)], so that λ is the load P (N)
/// and δ = f̂ · u its work-conjugate displacement; `fixed` DOFs are held at zero. For a material that
/// unloads along the secant (the bilinear damage law here), the energy dissipated in a step from the
/// converged state (u0, λ0) is G = ½ f̂ · (λ0 Δu − Δλ u0) (Verhoosel et al. 2009, Eq. 12), linear in
/// (Δu, Δλ). The analysis starts with force-controlled steps ΔP = `dlambda0` (elastic range, where G
/// vanishes identically) and switches to the constraint G = Δτ once a step dissipates more than `dtau0`
/// or once force control fails at the peak load. The constraint has one root per step, so there is no
/// branch choice: the dissipation grows monotonically, which follows snap-back (δ decreasing) and
/// snap-through (P decreasing) branches that displacement control cannot. Each Newton iteration solves
/// the bordered system with two right-hand sides (K a = −r, K b = f̂):
/// δλ = −(φ + h · a) / (h · b + w), h = ½ λ0 f̂, w = −½ f̂ · u0, δu = a + δλ b, followed by a
/// backtracking line search on the residual (the constraint, being linear, stays satisfied).
/// Step size: Δτ ← Δτ √(N_target / N) after a converged step, halved after a failed one.
///
/// With `iface.viscosity` = η > 0 the damage is also viscously regularized (as in
/// [`run_displacement_control`]) with the pseudo-time increment 2 Δτ / λ0 (the displacement change of
/// a crack advance at constant load that dissipates Δτ), Δλ δ0 / λ0 under force control; the
/// constraint then prescribes the dissipation of the regularized interface.
pub fn run_arc_length(
    solid: &Solid2d,
    iface: &CohesiveInterface,
    fixed: &[usize],
    load: &[(usize, f64)],
    opt: ArcLengthOptions,
) -> Result<ArcResult, String> {
    let ndof = solid.ndof();
    let nodes = &solid.mesh.nodes;
    let kb = solid.stiffness();
    let kb_csr = Csr::from_triplets(ndof, &kb);
    let mut is_fixed = vec![false; ndof];
    for &d in fixed {
        is_fixed[d] = true;
    }
    let red = Reduction::new(&is_fixed);
    let kb_red = red.restrict(&kb);
    let mut fhat = vec![0.0f64; ndof];
    for &(dof, c) in load {
        fhat[dof] += c;
    }
    let fhat_free: Vec<f64> = red.free.iter().map(|&g| fhat[g as usize]).collect();
    let fhat_norm = fhat_free.iter().map(|v| v * v).sum::<f64>().sqrt();
    if fhat_norm == 0.0 {
        return Err("the load vector is zero (loaded DOFs fixed?)".into());
    }
    let dot_f = |u: &[f64]| -> f64 { load.iter().map(|&(dof, c)| c * u[dof]).sum() };
    let dtau_max = if opt.dtau_max > 0.0 { opt.dtau_max } else { 50.0 * opt.dtau0 };
    let mut u = vec![0.0f64; ndof];
    let mut lambda = 0.0f64;
    let mut d_hist = iface.initial_damage();
    let mut dv_hist = d_hist.clone();
    let mut out: Vec<ArcStep> = Vec::new();
    let mut dissipated = 0.0f64;
    let mut diss_mode = false;
    let mut dlam = opt.dlambda0;
    let mut dtau = opt.dtau0;
    let mut peak = 0.0f64;
    let mut cuts = 0usize;
    let all_cracked = |d: &[f64]| d.iter().all(|&x| x >= 1.0 - 1e-9);
    let stop_reason: String;
    loop {
        if out.len() >= opt.max_steps {
            stop_reason = format!("maximum number of steps ({}) reached", opt.max_steps);
            break;
        }
        let delta0 = dot_f(&u);
        // viscous blending a = Δt / (η + Δt), with a pseudo-time increment Δt (m) fixed before the step:
        // under dissipation control the displacement change 2 Δτ / λ0 of a crack advance at constant load
        // that dissipates Δτ (= ½ λ0 Δδ), under force control the secant estimate Δλ δ0 / λ0. A lagged Δt
        // (the previous |Δδ|) lets the damage trail a large step and catch up in the next one (saw-tooth
        // path); an implicit Δt = |Δδ| of the iterate admits spurious far-unloading roots that release
        // the lagging damage.
        let a = if iface.viscosity > 0.0 && lambda.abs() > 0.0 {
            let h = if diss_mode { 2.0 * dtau / lambda.abs() } else { (dlam * delta0 / lambda).abs() };
            h / (iface.viscosity + h)
        } else {
            1.0
        };
        let resid = |uu: &[f64], lam: f64| -> (Vec<f64>, Trips, (Vec<f64>, Vec<f64>), f64) {
            let (fc, kc, dn, dvn) = iface.assemble_ext(nodes, uu, &d_hist, &dv_hist, a, ndof, true);
            let ku = kb_csr.mul(uu);
            let r: Vec<f64> = (0..ndof).map(|i| ku[i] + fc[i] - lam * fhat[i]).collect();
            let rnorm = red.free.iter().map(|&g| r[g as usize] * r[g as usize]).sum::<f64>().sqrt();
            (r, kc, (dn, dvn), rnorm)
        };
        let mut uu = u.clone();
        let mut lam = lambda;
        let (mut r, mut kc, mut d_new, mut rnorm) = resid(&uu, lam);
        let mut converged = false;
        let mut iters = 0usize;
        let mut singular = false;
        for it in 1..=opt.max_iter {
            iters = it;
            let scale = lam.abs().max(1e-3 * peak).max(1e-30) * fhat_norm;
            if it > 1 && rnorm <= opt.tol * scale {
                converged = true;
                break;
            }
            let mut tk = kb_red.clone();
            tk.extend(red.restrict(&kc));
            let solver = DirectSolver::factor(red.n_free(), &tk, false)?;
            let neg: Vec<f64> = red.free.iter().map(|&g| -r[g as usize]).collect();
            let va = solver.solve(&neg);
            let vb = solver.solve(&fhat_free);
            if va.iter().chain(vb.iter()).any(|v| !v.is_finite()) {
                break;
            }
            let dl = if diss_mode {
                // φ = ½ (λ0 f̂·(u − u0) − (λ − λ0) f̂·u0) − Δτ
                let phi = 0.5 * (lambda * (dot_f(&uu) - delta0) - (lam - lambda) * delta0) - dtau;
                let ha: f64 = 0.5 * lambda * va.iter().zip(&fhat_free).map(|(x, f)| x * f).sum::<f64>();
                let hb: f64 = 0.5 * lambda * vb.iter().zip(&fhat_free).map(|(x, f)| x * f).sum::<f64>();
                let w = -0.5 * delta0;
                let den = hb + w;
                if den.abs() <= 1e-12 * (hb.abs() + w.abs()).max(1e-300) {
                    singular = true;
                    break;
                }
                -(phi + ha) / den
            } else if it == 1 {
                lambda + dlam - lam
            } else {
                0.0
            };
            let du: Vec<f64> = va.iter().zip(&vb).map(|(x, y)| x + dl * y).collect();
            let mut sfac = 1.0f64;
            let mut best: Option<(Vec<f64>, f64, (Vec<f64>, Trips, (Vec<f64>, Vec<f64>), f64))> = None;
            for _ in 0..8 {
                let mut trial = uu.clone();
                for (k, &g) in red.free.iter().enumerate() {
                    trial[g as usize] += sfac * du[k];
                }
                let tl = lam + sfac * dl;
                let res = resid(&trial, tl);
                if best.as_ref().is_none_or(|b| res.3 < (b.2).3) {
                    best = Some((trial, tl, res));
                }
                // the first iteration of a step must take the full step (it sets the constraint)
                if it == 1 || best.as_ref().is_some_and(|b| (b.2).3 < rnorm) {
                    break;
                }
                sfac *= 0.5;
            }
            let Some((trial, tl, res)) = best else { break };
            uu = trial;
            lam = tl;
            (r, kc, d_new, rnorm) = res;
        }
        // a step that separates the last intact point at once ends in an unloaded, statically
        // indeterminate state for which ½ (λ0 Δδ − Δλ δ0) no longer measures the dissipation: retry it
        // with a smaller Δτ (the load then decays to the stop ratio)
        if converged && diss_mode && all_cracked(&d_new.1) && !all_cracked(&dv_hist) {
            converged = false;
        }
        if converged {
            let delta = dot_f(&uu);
            let g = 0.5 * (lambda * (delta - delta0) - (lam - lambda) * delta0);
            dissipated += g;
            u = uu;
            lambda = lam;
            d_hist = d_new.0;
            dv_hist = d_new.1;
            peak = peak.max(lambda.abs());
            let cracked = iface.cracked_length(nodes, &dv_hist);
            out.push(ArcStep { lambda, delta, dissipated, cracked, iterations: iters, dissipation_control: diss_mode });
            cuts = 0;
            let fac = ((opt.target_iter.max(1) as f64) / iters.max(1) as f64).sqrt().clamp(0.5, 2.0);
            if diss_mode {
                dtau = (dtau * fac).min(dtau_max);
            } else if g > opt.dtau0 {
                diss_mode = true;
                dtau = opt.dtau0;
            }
            if all_cracked(&dv_hist) {
                stop_reason = "interface fully separated".into();
                break;
            }
            if opt.stop_crack > 0.0 && cracked >= opt.stop_crack {
                stop_reason = format!("separated length {:.4e} m reached", cracked);
                break;
            }
            if diss_mode && lambda.abs() < opt.stop_load_ratio * peak {
                stop_reason = format!("load fell below {} of the peak", opt.stop_load_ratio);
                break;
            }
        } else {
            if singular && !diss_mode {
                return Err("singular dissipation constraint".into());
            }
            if !diss_mode {
                // force control fails at the limit point: continue under dissipation control
                if cuts >= 3 || out.is_empty() && cuts >= opt.max_cuts {
                    diss_mode = true;
                    dtau = opt.dtau0;
                    cuts = 0;
                    continue;
                }
                dlam *= 0.5;
                cuts += 1;
                continue;
            }
            if singular && !out.is_empty() && dissipated > 0.0 && all_cracked(&dv_hist) {
                stop_reason = "no dissipating state left".into();
                break;
            }
            cuts += 1;
            if cuts > opt.max_cuts {
                if out.is_empty() {
                    return Err(format!("arc-length step did not converge after {} cuts", opt.max_cuts));
                }
                stop_reason = format!("step did not converge after {} cuts (Δτ = {dtau:.3e} J)", opt.max_cuts);
                break;
            }
            dtau *= 0.5;
        }
    }
    Ok(ArcResult { steps: out, stop_reason, u, damage: dv_hist })
}

/// LEFM corrected beam theory of a double cantilever beam (Williams 1989, "End corrections for
/// orthotropic DCB specimens", Compos. Sci. Technol. 35, 367–376): arms of thickness h, width b,
/// modulus E11, crack length a, effective length a + χh with
/// χ = √{E11 / (11 G13) · [3 − 2 (Γ / (1 + Γ))²]}, Γ = 1.18 √(E11 E22) / G13 (isotropic, ν = 0.3: χ ≈ 0.66).
/// Returns χ.
pub fn dcb_chi(e11: f64, e22: f64, g13: f64) -> f64 {
    let gam = 1.18 * (e11 * e22).sqrt() / g13;
    (e11 / (11.0 * g13) * (3.0 - 2.0 * (gam / (1.0 + gam)).powi(2))).sqrt()
}

/// Load P (N) of a DCB at total opening δ (m): linear branch P = δ / C(a0) with C(a) = 8(a + χh)³ /
/// (E b h³), limited by the propagation branch where G = 12 P² (a + χh)² / (E b² h³) = G_c.
pub fn dcb_lefm_load(e11: f64, b: f64, h: f64, a0: f64, chi: f64, g_c: f64, delta: f64) -> f64 {
    let ae0 = a0 + chi * h;
    let c0 = 8.0 * ae0.powi(3) / (e11 * b * h.powi(3));
    let p_lin = delta / c0;
    let s = (e11 * h.powi(3) * g_c / 12.0).sqrt();
    let ae = (delta * e11 * h.powi(3) / (8.0 * s)).sqrt();
    let p_prop = b * s / ae;
    if ae <= ae0 { p_lin } else { p_lin.min(p_prop) }
}
