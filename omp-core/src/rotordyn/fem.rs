//! Lateral rotor finite-element model: rotating Timoshenko shaft elements, rigid disks, rigid
//! rotor bodies, linearized bearings and pinned supports, assembled into
//! $M\ddot q + (C + \Omega G)\dot q + K q = f$ with 4 degrees of freedom per station
//! $q_i = (u, v, \theta, \psi)$: translations along x and y, rotations about x and y
//! ($\theta = -\partial v/\partial z$, $\psi = \partial u/\partial z$), z the rotor axis, the spin Ω > 0 about +z.
//!
//! * Shaft element: two-node Timoshenko beam with the interdependent (shear-locking-free) cubic
//!   interpolation of Friedman & Kosmatka (1993), $\Phi = 12EI/(\kappa G A L^2)$, Cowper's (1966) shear
//!   coefficient for solid and hollow circular sections, consistent translational and rotary mass and
//!   the gyroscopic matrix from the polar inertia $\rho I_p$ of the section (Nelson 1980; Friswell et
//!   al. 2010, ch. 5). The matrices are integrated with 4-point Gauss quadrature, which is exact for
//!   the cubic interpolation, so they equal the closed forms of those references.
//! * Rotating (internal) viscous damping of the shaft material, $\beta K_s$ in the rotating frame,
//!   becomes $C \mathrel{+}= \beta K_s$, $K \mathrel{+}= -\Omega\beta K_s R$ in the stationary frame (R the 90° rotation
//!   about z), the circulatory term that destabilizes a rotor above its first critical speed
//!   (Kimball; Genta, *Dynamics of Rotating Systems*, 2005, ch. 6).
//! * Disk: mass m, diametral inertia $I_d$, polar inertia $I_p$; Euler's equations for a small tilt
//!   give $I_d\ddot\theta + I_p\Omega\dot\psi = M_x$, $I_d\ddot\psi - I_p\Omega\dot\theta = M_y$.
//! * Bearings: speed-dependent 4×4 stiffness and damping (translations and tilts) at a station;
//!   hydrodynamic journal bearings are linearized at their static equilibrium for every speed
//!   ([`crate::bearing::journal::JournalBearing::linearize`]).
//! * Rigid links: a station slaved to a master station of a rigid rotor body
//!   ($u_s = u_m + d\,\psi_m$, $v_s = v_m - d\,\theta_m$), and pinned stations, are eliminated by a
//!   transformation $q = T q_r$.

use crate::bearing::journal::JournalBearing;
use crate::bearing::rolling::RollingBearing;
use crate::rom::linalg::{C64, DMat, Lu, eig_nonsym, solve_complex};
use std::f64::consts::PI;

/// Degrees of freedom per station.
pub const NDOF: usize = 4;
/// Modes with a damping ratio above this are left out of the eigen-solution (log decrement > 13).
pub const ZETA_MAX: f64 = 0.9;

/// Cowper's shear coefficient of a circular tube (ratio m = inner / outer diameter; m = 0: solid).
pub fn kappa_cowper(nu: f64, m: f64) -> f64 {
    let m2 = (1.0 + m * m).powi(2);
    6.0 * (1.0 + nu) * m2 / ((7.0 + 6.0 * nu) * m2 + (20.0 + 12.0 * nu) * m * m)
}

/// A shaft element between stations `n1` and `n1 + 1`.
#[derive(Clone, Debug, PartialEq)]
pub struct ShaftElement {
    pub n1: usize,
    /// Young's modulus [Pa], shear modulus [Pa], density [kg/m³]
    pub e: f64,
    pub g: f64,
    pub rho: f64,
    /// outer and inner diameter [m]
    pub d_out: f64,
    pub d_in: f64,
    /// Timoshenko shear deformation (false: Euler–Bernoulli bending with rotary inertia)
    pub shear: bool,
    /// rotating stiffness-proportional damping β [s]
    pub beta: f64,
}

impl ShaftElement {
    /// Element matrices (M, K, G per unit spin) of length `l`, DOF order
    /// (u1, v1, θ1, ψ1, u2, v2, θ2, ψ2).
    pub fn matrices(&self, l: f64) -> ([[f64; 8]; 8], [[f64; 8]; 8], [[f64; 8]; 8]) {
        let a = PI / 4.0 * (self.d_out.powi(2) - self.d_in.powi(2));
        let i = PI / 64.0 * (self.d_out.powi(4) - self.d_in.powi(4));
        let nu = self.e / (2.0 * self.g) - 1.0;
        let kap = kappa_cowper(nu, if self.d_out > 0.0 { self.d_in / self.d_out } else { 0.0 });
        let phi = if self.shear { 12.0 * self.e * i / (kap * self.g * a * l * l) } else { 0.0 };
        let mut m = [[0.0; 8]; 8];
        let mut k = [[0.0; 8]; 8];
        let mut g = [[0.0; 8]; 8];
        // plane x–z: w = u, slope = ψ (DOFs 0, 3, 4, 7); plane y–z: w = v, slope = -θ (DOFs 1, 2, 5, 6)
        const IX: [usize; 4] = [0, 3, 4, 7];
        const IY: [usize; 4] = [1, 2, 5, 6];
        const SY: [f64; 4] = [1.0, -1.0, 1.0, -1.0];
        let gauss = [
            (-0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
            (-0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
            (0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
            (0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
        ];
        for (xg, wg) in gauss {
            let xi = 0.5 * (xg + 1.0);
            let w = 0.5 * wg * l;
            let (nw, ns, dnw, dns) = shape(xi, l, phi);
            let (mut u, mut v, mut th, mut ps) = ([0.0; 8], [0.0; 8], [0.0; 8], [0.0; 8]);
            let (mut du, mut dv, mut dth, mut dps) = ([0.0; 8], [0.0; 8], [0.0; 8], [0.0; 8]);
            for q in 0..4 {
                u[IX[q]] = nw[q];
                ps[IX[q]] = ns[q];
                du[IX[q]] = dnw[q];
                dps[IX[q]] = dns[q];
                v[IY[q]] = nw[q] * SY[q];
                th[IY[q]] = -ns[q] * SY[q];
                dv[IY[q]] = dnw[q] * SY[q];
                dth[IY[q]] = -dns[q] * SY[q];
            }
            let (ra, ri, eii) = (self.rho * a * w, self.rho * i * w, self.e * i * w);
            let ksh = kap * self.g * a * w;
            for r in 0..8 {
                for c in 0..8 {
                    m[r][c] += ra * (u[r] * u[c] + v[r] * v[c]) + ri * (th[r] * th[c] + ps[r] * ps[c]);
                    g[r][c] += 2.0 * ri * (th[r] * ps[c] - ps[r] * th[c]);
                    k[r][c] += eii * (dth[r] * dth[c] + dps[r] * dps[c]);
                    if self.shear {
                        let (gxr, gxc) = (du[r] - ps[r], du[c] - ps[c]);
                        let (gyr, gyc) = (dv[r] + th[r], dv[c] + th[c]);
                        k[r][c] += ksh * (gxr * gxc + gyr * gyc);
                    }
                }
            }
        }
        (m, k, g)
    }
}

/// Interdependent Timoshenko interpolation in one plane at ξ = z / l for the DOFs (w1, s1, w2, s2)
/// (s the section slope): N_w, N_s and their z derivatives.
fn shape(xi: f64, l: f64, phi: f64) -> ([f64; 4], [f64; 4], [f64; 4], [f64; 4]) {
    let a = 1.0 / (1.0 + phi);
    let (x, x2, x3) = (xi, xi * xi, xi * xi * xi);
    let nw = [
        a * (2.0 * x3 - 3.0 * x2 - phi * x + 1.0 + phi),
        a * l * (x3 - (2.0 + 0.5 * phi) * x2 + (1.0 + 0.5 * phi) * x),
        a * (-2.0 * x3 + 3.0 * x2 + phi * x),
        a * l * (x3 - (1.0 - 0.5 * phi) * x2 - 0.5 * phi * x),
    ];
    let dnw = [
        a * (6.0 * x2 - 6.0 * x - phi) / l,
        a * (3.0 * x2 - (4.0 + phi) * x + 1.0 + 0.5 * phi),
        a * (-6.0 * x2 + 6.0 * x + phi) / l,
        a * (3.0 * x2 - (2.0 - phi) * x - 0.5 * phi),
    ];
    let ns = [
        a * 6.0 * (x2 - x) / l,
        a * (3.0 * x2 - (4.0 + phi) * x + 1.0 + phi),
        -a * 6.0 * (x2 - x) / l,
        a * (3.0 * x2 - (2.0 - phi) * x),
    ];
    let dns = [
        a * 6.0 * (2.0 * x - 1.0) / (l * l),
        a * (6.0 * x - (4.0 + phi)) / l,
        -a * 6.0 * (2.0 * x - 1.0) / (l * l),
        a * (6.0 * x - (2.0 - phi)) / l,
    ];
    (nw, ns, dnw, dns)
}

/// A rigid disk (or a lumped rigid body) at a station.
#[derive(Clone, Debug, PartialEq)]
pub struct Disk {
    pub name: String,
    pub node: usize,
    /// mass [kg], diametral and polar moment of inertia [kg m²]
    pub m: f64,
    pub id: f64,
    pub ip: f64,
}

/// Linearized support law of a bearing.
#[derive(Debug)]
pub enum BearingLaw {
    /// constant 4×4 stiffness [N/m, N m/rad] and damping on (u, v, θ, ψ)
    Linear { k: [[f64; 4]; 4], c: [[f64; 4]; 4] },
    /// hydrodynamic journal bearing, linearized at its static equilibrium for every speed; plus a
    /// tilt stiffness [N m/rad]
    Journal { law: Box<JournalBearing>, k_tilt: f64 },
    /// rolling-element bearing: tangent of the Hertz contact model at the static load (averaged over
    /// the element positions), independent of speed
    Rolling { law: Box<RollingBearing> },
}

/// A bearing at a station, between the rotor and a rigid foundation.
#[derive(Debug)]
pub struct Bearing {
    pub name: String,
    pub node: usize,
    pub law: BearingLaw,
    /// static load on the journal / inner ring from the rotor weight [N] (x, y), set by
    /// [`RotorModel::static_loads`]
    pub load: [f64; 2],
}

/// Linearized state of one bearing at one speed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BearingState {
    pub k: [[f64; 4]; 4],
    pub c: [[f64; 4]; 4],
    /// eccentricity ratio of a journal bearing (NaN for the others)
    pub eps: f64,
    /// attitude angle [rad] (journal) or NaN
    pub attitude: f64,
}

impl Bearing {
    /// Stiffness and damping at the spin `omega` [rad/s] under the static load.
    pub fn state(&self, omega: f64) -> Result<BearingState, String> {
        match &self.law {
            BearingLaw::Linear { k, c } => Ok(BearingState { k: *k, c: *c, eps: f64::NAN, attitude: f64::NAN }),
            BearingLaw::Journal { law, k_tilt } => {
                let lin = law.linearize(self.load, omega).map_err(|e| format!("{}: {e}", self.name))?;
                let mut s = BearingState { eps: lin.eps, attitude: lin.attitude, ..Default::default() };
                for i in 0..2 {
                    for j in 0..2 {
                        s.k[i][j] = lin.k[i][j];
                        s.c[i][j] = lin.c[i][j];
                    }
                }
                s.k[2][2] = *k_tilt;
                s.k[3][3] = *k_tilt;
                Ok(s)
            }
            BearingLaw::Rolling { law } => {
                // 5-DOF q = (x, y, z, γx, γy); γx = θ and γy = ψ for small tilts
                let load5 = [self.load[0], self.load[1], 0.0, 0.0, 0.0];
                let map = [0usize, 1, 3, 4];
                let nz = law.z.max(1);
                let n_avg = 4;
                let mut s = BearingState { eps: f64::NAN, attitude: f64::NAN, ..Default::default() };
                for a in 0..n_avg {
                    let cage = 2.0 * PI * a as f64 / (n_avg as f64 * nz as f64);
                    let q = law.solve(&load5, cage).map_err(|e| format!("{}: {e}", self.name))?;
                    let k5 = law.stiffness(&q, cage);
                    // damping of the element contacts by central differences of the velocity
                    let mut c5 = [[0.0f64; 5]; 5];
                    for j in [0usize, 1, 3, 4] {
                        let h = 1e-6;
                        let mut qp = [0.0f64; 5];
                        qp[j] = h;
                        let qm = qp.map(|v| -v);
                        let (wp, wm) = (law.loads(&q, &qp, cage).1, law.loads(&q, &qm, cage).1);
                        for i in 0..5 {
                            c5[i][j] = -(wp[i] - wm[i]) / (2.0 * h);
                        }
                    }
                    for (i, &mi) in map.iter().enumerate() {
                        for (j, &mj) in map.iter().enumerate() {
                            s.k[i][j] += k5[mi][mj] / n_avg as f64;
                            s.c[i][j] += c5[mi][mj] / n_avg as f64;
                        }
                    }
                }
                Ok(s)
            }
        }
    }

    /// Whether the linearization depends on the speed.
    pub fn speed_dependent(&self) -> bool {
        matches!(self.law, BearingLaw::Journal { .. })
    }
}

/// Lateral rotor model.
#[derive(Debug, Default)]
pub struct RotorModel {
    /// axial station coordinates [m], increasing
    pub z: Vec<f64>,
    pub elems: Vec<ShaftElement>,
    pub disks: Vec<Disk>,
    pub bearings: Vec<Bearing>,
    /// pinned stations (u = v = 0)
    pub pinned: Vec<usize>,
    /// clamped stations (u = v = θ = ψ = 0)
    pub clamped: Vec<usize>,
    /// stations rigidly slaved to a master station (slave, master)
    pub slaves: Vec<(usize, usize)>,
    /// unit gravity acceleration in the lateral plane [m/s²] (x, y)
    pub gravity: [f64; 2],
}

/// Assembled matrices of the free degrees of freedom at one speed.
pub struct System {
    pub m: DMat,
    pub c: DMat,
    pub k: DMat,
}

/// One eigenvalue of the rotor at a speed.
#[derive(Clone, Debug)]
pub struct EigenMode {
    /// eigenvalue λ = σ + iω_d [1/s]
    pub lambda: C64,
    /// displacement part of the right eigenvector on all stations (4 per station)
    pub shape: Vec<C64>,
    /// whirl ratio (Σ|F|² − Σ|B|²) / (Σ|F|² + Σ|B|²) of the translational orbits: +1 forward
    /// circular, −1 backward circular
    pub whirl: f64,
}

impl EigenMode {
    /// Damped natural frequency [Hz].
    pub fn freq(&self) -> f64 {
        self.lambda.im / (2.0 * PI)
    }
    /// Logarithmic decrement δ = −2π σ / ω_d.
    pub fn log_dec(&self) -> f64 {
        -2.0 * PI * self.lambda.re / self.lambda.im
    }
}

/// Forward / backward circular parts (U + iV, U − iV) of the translational orbit of every station.
fn whirl_parts(x: &[C64]) -> (Vec<C64>, Vec<C64>) {
    let i = C64::new(0.0, 1.0);
    let n = x.len() / NDOF;
    let f = (0..n).map(|s| x[NDOF * s] + i * x[NDOF * s + 1]).collect();
    let b = (0..n).map(|s| x[NDOF * s] - i * x[NDOF * s + 1]).collect();
    (f, b)
}

/// Whirl ratio of a mode shape (see [`EigenMode::whirl`]).
pub fn whirl_ratio(x: &[C64]) -> f64 {
    let (f, b) = whirl_parts(x);
    let sf: f64 = f.iter().map(|v| v.norm_sqr()).sum();
    let sb: f64 = b.iter().map(|v| v.norm_sqr()).sum();
    if sf + sb > 0.0 { (sf - sb) / (sf + sb) } else { 0.0 }
}

/// Major semi-axis of the elliptical orbit x = Re(U e^{iωt}), y = Re(V e^{iωt}).
pub fn orbit_major(u: C64, v: C64) -> f64 {
    (0.5 * (u.norm_sqr() + v.norm_sqr() + (u * u + v * v).norm())).sqrt()
}

impl RotorModel {
    pub fn n_full(&self) -> usize {
        NDOF * self.z.len()
    }

    /// Transformation q = T q_r eliminating the pinned translations and the slaved stations
    /// (columns: free DOFs).
    pub fn transform(&self) -> DMat {
        let n = self.n_full();
        let ns = self.z.len();
        let mut slave_of = vec![None; ns];
        for &(s, m) in &self.slaves {
            if s < ns && m < ns && s != m {
                slave_of[s] = Some(m);
            }
        }
        let mut col = vec![usize::MAX; n];
        let mut nc = 0;
        for s in 0..ns {
            if slave_of[s].is_some() {
                continue;
            }
            for d in 0..NDOF {
                if (d < 2 && self.pinned.contains(&s)) || self.clamped.contains(&s) {
                    continue;
                }
                col[NDOF * s + d] = nc;
                nc += 1;
            }
        }
        let mut t = DMat::zeros(n, nc);
        for s in 0..ns {
            match slave_of[s] {
                None => {
                    for d in 0..NDOF {
                        if col[NDOF * s + d] != usize::MAX {
                            t.set(NDOF * s + d, col[NDOF * s + d], 1.0);
                        }
                    }
                }
                Some(m) => {
                    let dz = self.z[s] - self.z[m];
                    let cm = |d: usize| col[NDOF * m + d];
                    // u_s = u_m + dz ψ_m, v_s = v_m − dz θ_m, θ_s = θ_m, ψ_s = ψ_m
                    let rows = [(0usize, 0usize, 1.0), (0, 3, dz), (1, 1, 1.0), (1, 2, -dz), (2, 2, 1.0), (3, 3, 1.0)];
                    for (rd, md, v) in rows {
                        if cm(md) != usize::MAX {
                            t.add_at(NDOF * s + rd, cm(md), v);
                        }
                    }
                }
            }
        }
        t
    }

    /// Full speed-independent matrices: mass, stiffness, gyroscopic (per unit spin) and the
    /// stiffness of the rotating damping (β K_s).
    pub fn base_matrices(&self) -> (DMat, DMat, DMat, DMat) {
        let n = self.n_full();
        let (mut m, mut k, mut g, mut kb) =
            (DMat::zeros(n, n), DMat::zeros(n, n), DMat::zeros(n, n), DMat::zeros(n, n));
        for e in &self.elems {
            let l = self.z[e.n1 + 1] - self.z[e.n1];
            if !(l > 0.0) {
                continue;
            }
            let (me, ke, ge) = e.matrices(l);
            let o = NDOF * e.n1;
            for r in 0..8 {
                for c in 0..8 {
                    m.add_at(o + r, o + c, me[r][c]);
                    k.add_at(o + r, o + c, ke[r][c]);
                    g.add_at(o + r, o + c, ge[r][c]);
                    kb.add_at(o + r, o + c, e.beta * ke[r][c]);
                }
            }
        }
        for d in &self.disks {
            let o = NDOF * d.node;
            m.add_at(o, o, d.m);
            m.add_at(o + 1, o + 1, d.m);
            m.add_at(o + 2, o + 2, d.id);
            m.add_at(o + 3, o + 3, d.id);
            g.add_at(o + 2, o + 3, d.ip);
            g.add_at(o + 3, o + 2, -d.ip);
        }
        (m, k, g, kb)
    }

    /// Total mass [kg] (shaft and disks).
    pub fn mass(&self) -> f64 {
        let (m, ..) = self.base_matrices();
        // rigid translation along x: q = (1, 0, 0, 0, ...)
        let n = self.n_full();
        let x: Vec<f64> = (0..n).map(|i| if i % NDOF == 0 { 1.0 } else { 0.0 }).collect();
        let mx = m.matvec(&x);
        x.iter().zip(&mx).map(|(a, b)| a * b).sum()
    }

    /// Static bearing loads [N] from the rotor weight (the bearings taken as rigid supports, so
    /// that more than two bearings share the load as on a continuous beam on rigid supports); sets
    /// [`Bearing::load`] and returns the loads.
    pub fn static_loads(&mut self) -> Result<Vec<[f64; 2]>, String> {
        let gl = self.gravity;
        if gl[0] == 0.0 && gl[1] == 0.0 || self.bearings.is_empty() {
            for b in &mut self.bearings {
                b.load = [0.0; 2];
            }
            return Ok(vec![[0.0; 2]; self.bearings.len()]);
        }
        let (m, k, ..) = self.base_matrices();
        let t = self.transform();
        let n = self.n_full();
        let acc: Vec<f64> = (0..n)
            .map(|i| match i % NDOF {
                0 => gl[0],
                1 => gl[1],
                _ => 0.0,
            })
            .collect();
        let f = m.matvec(&acc);
        let mut kr = t.t_matmul(&k.matmul(&t));
        let mr = t.t_matmul(&m.matmul(&t));
        // stiff isotropic springs at the bearings stand for rigid supports
        let w_ref = 2.0 * PI * 1000.0;
        let k_big = 1e4 * (0..kr.rows).map(|i| kr.at(i, i).max(mr.at(i, i) * w_ref * w_ref)).fold(1.0, f64::max);
        let mut kfull_add = DMat::zeros(n, n);
        for b in &self.bearings {
            let o = NDOF * b.node;
            kfull_add.add_at(o, o, k_big);
            kfull_add.add_at(o + 1, o + 1, k_big);
        }
        kr = kr.add(&t.t_matmul(&kfull_add.matmul(&t)));
        let fr = t.t_matvec(&f);
        let lu = Lu::new(&kr).map_err(|e| format!("static bearing loads: {e} (is the rotor supported laterally?)"))?;
        let xr = lu.solve(&fr);
        let x = t.matvec(&xr);
        let mut out = vec![];
        for b in &mut self.bearings {
            let o = NDOF * b.node;
            // the spring force on the rotor is -k x; the load the rotor puts on the bearing is k x
            b.load = [k_big * x[o], k_big * x[o + 1]];
            out.push(b.load);
        }
        Ok(out)
    }

    /// Bearing states at the spin `omega` [rad/s].
    pub fn bearing_states(&self, omega: f64) -> Result<Vec<BearingState>, String> {
        self.bearings.iter().map(|b| b.state(omega)).collect()
    }

    /// Reduced matrices M, C (+ Ω G), K at the spin `omega` with the bearing states `bs`.
    pub fn system(&self, omega: f64, bs: &[BearingState]) -> System {
        let (m, k0, g, kb) = self.base_matrices();
        let n = self.n_full();
        let mut c = g.scale(omega).add(&kb);
        let mut k = k0;
        // circulatory term of the rotating damping: K += -Ω β K_s R, R: (u, v, θ, ψ) -> (-v, u, -ψ, θ)
        if kb.max_abs() > 0.0 {
            for r in 0..n {
                for s in 0..self.z.len() {
                    let o = NDOF * s;
                    let (ku, kv, kt, kp) = (kb.at(r, o), kb.at(r, o + 1), kb.at(r, o + 2), kb.at(r, o + 3));
                    // (K R)[r][col]: R maps column u -> +v row..., i.e. (K R) e_u = K (R e_u) = K e_v
                    k.add_at(r, o, -omega * kv);
                    k.add_at(r, o + 1, omega * ku);
                    k.add_at(r, o + 2, -omega * kp);
                    k.add_at(r, o + 3, omega * kt);
                }
            }
        }
        for (b, s) in self.bearings.iter().zip(bs) {
            let o = NDOF * b.node;
            for i in 0..4 {
                for j in 0..4 {
                    k.add_at(o + i, o + j, s.k[i][j]);
                    c.add_at(o + i, o + j, s.c[i][j]);
                }
            }
        }
        let t = self.transform();
        System { m: t.t_matmul(&m.matmul(&t)), c: t.t_matmul(&c.matmul(&t)), k: t.t_matmul(&k.matmul(&t)) }
    }

    /// Underdamped eigenmodes (Im λ > 0) at the spin `omega`, sorted by damped natural frequency.
    pub fn eigen(&self, omega: f64, bs: &[BearingState]) -> Result<Vec<EigenMode>, String> {
        let sys = self.system(omega, bs);
        let n = sys.m.rows;
        if n == 0 {
            return Ok(vec![]);
        }
        // Prefer the diagonally scaled flexibility form μ = ω_r / λ,
        // (μ² I + μ ω_r K⁻¹ C + ω_r² K⁻¹ M) y = 0: for supported rotors with stiff bearings or
        // light shafts, the lowest modes sit near |μ| ≈ 1 instead of losing digits to the huge
        // spectral spread ω_max² / ω_1² of [[0, I], [-M⁻¹ K, -M⁻¹ C]].
        let k_max = (0..n).map(|i| sys.k.at(i, i).abs()).fold(0.0_f64, f64::max);
        let diag_k_ok = k_max > 0.0 && (0..n).all(|i| sys.k.at(i, i).abs() > 1e-12 * k_max);
        let flex_pairs = if diag_k_ok {
            let dk: Vec<f64> = (0..n).map(|i| 1.0 / sys.k.at(i, i).abs().sqrt()).collect();
            let ks = DMat::from_fn(n, n, |i, j| dk[i] * sys.k.at(i, j) * dk[j]);
            if let Ok(lu_k) = Lu::new(&ks) {
                let mut z = DMat::zeros(n, n);
                let mut w = DMat::zeros(n, n);
                let mut rhs = vec![0.0; n];
                for j in 0..n {
                    for (i, ri) in rhs.iter_mut().enumerate() {
                        *ri = dk[i] * sys.m.at(i, j) * dk[j];
                    }
                    let col_z = lu_k.solve(&rhs);
                    for (i, &val) in col_z.iter().enumerate() {
                        z.set(i, j, val);
                    }
                    for (i, ri) in rhs.iter_mut().enumerate() {
                        *ri = dk[i] * sys.c.at(i, j) * dk[j];
                    }
                    let col_w = lu_k.solve(&rhs);
                    for (i, &val) in col_w.iter().enumerate() {
                        w.set(i, j, val);
                    }
                }
                let z_norm = z.norm_fro();
                if z_norm.is_finite() && z_norm > 1e-300 {
                    let omega_r = 1.0 / z_norm.sqrt();
                    let om2 = omega_r * omega_r;
                    let mut a = DMat::zeros(2 * n, 2 * n);
                    for i in 0..n {
                        a.set(i, n + i, 1.0);
                        for j in 0..n {
                            a.set(n + i, j, -om2 * z.at(i, j));
                            a.set(n + i, n + j, -omega_r * w.at(i, j));
                        }
                    }
                    eig_nonsym(&a).ok().and_then(|(vals, vecs)| {
                        let pairs: Vec<(C64, Vec<C64>)> = vals
                            .into_iter()
                            .zip(vecs)
                            .filter(|(mu, _)| mu.norm() > 1e-12 && mu.norm().is_finite())
                            .map(|(mu, v)| {
                                let lam = C64::new(omega_r, 0.0) / mu;
                                let qr: Vec<C64> = (0..n).map(|i| v[i] * dk[i]).collect();
                                (lam, qr)
                            })
                            .filter(|(l, _)| l.re.is_finite() && l.im.is_finite())
                            .collect();
                        (!pairs.is_empty()).then_some(pairs)
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let pairs = match flex_pairs {
            Some(p) => p,
            None => {
                // Free-free or singular stiffness fallback: diagonally mass-scaled state matrix
                // with frequency normalization μ = λ / ω_s.
                let dm: Vec<f64> = (0..n).map(|i| 1.0 / sys.m.at(i, i).abs().max(1e-300).sqrt()).collect();
                let ms = DMat::from_fn(n, n, |i, j| dm[i] * sys.m.at(i, j) * dm[j]);
                let lu_m = Lu::new(&ms).map_err(|e| format!("rotor mass matrix: {e}"))?;
                let mut zk = DMat::zeros(n, n);
                let mut zc = DMat::zeros(n, n);
                let mut rhs = vec![0.0; n];
                for j in 0..n {
                    for (i, ri) in rhs.iter_mut().enumerate() {
                        *ri = dm[i] * sys.k.at(i, j) * dm[j];
                    }
                    let col_k = lu_m.solve(&rhs);
                    for (i, &val) in col_k.iter().enumerate() {
                        zk.set(i, j, val);
                    }
                    for (i, ri) in rhs.iter_mut().enumerate() {
                        *ri = dm[i] * sys.c.at(i, j) * dm[j];
                    }
                    let col_c = lu_m.solve(&rhs);
                    for (i, &val) in col_c.iter().enumerate() {
                        zc.set(i, j, val);
                    }
                }
                let omega_s = zk.norm_fro().max(1e-300).sqrt();
                let inv_os = 1.0 / omega_s;
                let inv_os2 = inv_os * inv_os;
                let mut a = DMat::zeros(2 * n, 2 * n);
                for i in 0..n {
                    a.set(i, n + i, 1.0);
                    for j in 0..n {
                        a.set(n + i, j, -inv_os2 * zk.at(i, j));
                        a.set(n + i, n + j, -inv_os * zc.at(i, j));
                    }
                }
                let (vals, vecs) = eig_nonsym(&a)?;
                vals.into_iter()
                    .zip(vecs)
                    .map(|(mu, v)| (mu * omega_s, (0..n).map(|i| v[i] * dm[i]).collect()))
                    .collect()
            }
        };
        let scale = pairs.iter().map(|(l, _)| l.norm()).fold(0.0_f64, f64::max).max(1.0);
        let t = self.transform();
        let mut out: Vec<EigenMode> = pairs
            .into_iter()
            // oscillating modes only; nearly critically damped roots (film-dominated bearing modes, high
            // shaft modes under stiffness-proportional damping) do not resonate and would crowd the low end
            .filter(|(l, _)| l.im > 1e-13 * scale && -l.re < ZETA_MAX * l.norm())
            .map(|(l, v)| {
                let shape: Vec<C64> =
                    (0..t.rows).map(|r| (0..n).fold(C64::new(0.0, 0.0), |s, c| s + v[c] * t.at(r, c))).collect();
                let whirl = whirl_ratio(&shape);
                EigenMode { lambda: l, shape, whirl }
            })
            .collect();
        out.sort_by(|a, b| a.lambda.im.total_cmp(&b.lambda.im));
        split_degenerate(&mut out);
        Ok(out)
    }

    /// Synchronous response Q [m, rad] (complex amplitudes on all stations) to rotating unbalances
    /// (station, m·e [kg m], phase [rad]) at the spin `omega`:
    /// $(K + i\Omega (C + \Omega G) - \Omega^2 M) Q = F$, $F_x = m e \Omega^2 e^{i\varphi}$, $F_y = -i F_x$.
    pub fn unbalance_response(
        &self,
        omega: f64,
        bs: &[BearingState],
        unb: &[(usize, f64, f64)],
    ) -> Result<Vec<C64>, String> {
        let sys = self.system(omega, bs);
        let t = self.transform();
        let n = sys.m.rows;
        let mut f = vec![C64::new(0.0, 0.0); self.n_full()];
        for &(s, me, ph) in unb {
            let fx = C64::from_polar(me * omega * omega, ph);
            f[NDOF * s] += fx;
            f[NDOF * s + 1] += C64::new(0.0, -1.0) * fx;
        }
        let fr: Vec<C64> = (0..n).map(|c| (0..t.rows).fold(C64::new(0.0, 0.0), |s, r| s + f[r] * t.at(r, c))).collect();
        let om2 = omega * omega;
        let dd: Vec<f64> = (0..n)
            .map(|i| {
                let s = sys.k.at(i, i).abs() + om2 * sys.m.at(i, i).abs() + omega.abs() * sys.c.at(i, i).abs();
                1.0 / s.max(1e-300).sqrt()
            })
            .collect();
        let fr_s: Vec<C64> = (0..n).map(|i| fr[i] * dd[i]).collect();
        let d: Vec<Vec<C64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        C64::new(sys.k.at(i, j) - om2 * sys.m.at(i, j), omega * sys.c.at(i, j)) * (dd[i] * dd[j])
                    })
                    .collect()
            })
            .collect();
        let yr = solve_complex(&d, &fr_s)?;
        let qr: Vec<C64> = (0..n).map(|i| yr[i] * dd[i]).collect();
        Ok((0..t.rows).map(|r| (0..n).fold(C64::new(0.0, 0.0), |s, c| s + qr[c] * t.at(r, c))).collect())
    }
}

/// Rotates the bases of (nearly) repeated eigenvalues of an isotropic rotor into a pure forward and
/// a pure backward circular whirl (the eigensolver returns an arbitrary combination of them).
fn split_degenerate(modes: &mut [EigenMode]) {
    let mut i = 0;
    while i + 1 < modes.len() {
        let (a, b) = (modes[i].lambda, modes[i + 1].lambda);
        if (a - b).norm() > 1e-5 * a.norm().max(1e-300) {
            i += 1;
            continue;
        }
        let (_, ba) = whirl_parts(&modes[i].shape);
        let (_, bb) = whirl_parts(&modes[i + 1].shape);
        // Hermitian Gram matrix of the backward parts; its smallest eigenvector is the forward mode
        let g11: f64 = ba.iter().map(|v| v.norm_sqr()).sum();
        let g22: f64 = bb.iter().map(|v| v.norm_sqr()).sum();
        let g12: C64 = ba.iter().zip(&bb).map(|(x, y)| x.conj() * y).sum();
        let tr = 0.5 * (g11 + g22);
        let disc = (0.25 * (g11 - g22).powi(2) + g12.norm_sqr()).sqrt();
        let (lmin, lmax) = (tr - disc, tr + disc);
        let vec_for = |l: f64| -> (C64, C64) {
            // (G − l I) [α, β]ᵀ = 0
            let (al, be) = if g12.norm() > 1e-300 {
                (g12, C64::new(l - g11, 0.0))
            } else if g11 <= g22 {
                if l == lmin {
                    (C64::new(1.0, 0.0), C64::new(0.0, 0.0))
                } else {
                    (C64::new(0.0, 0.0), C64::new(1.0, 0.0))
                }
            } else if l == lmin {
                (C64::new(0.0, 0.0), C64::new(1.0, 0.0))
            } else {
                (C64::new(1.0, 0.0), C64::new(0.0, 0.0))
            };
            let nrm = (al.norm_sqr() + be.norm_sqr()).sqrt().max(1e-300);
            (al / nrm, be / nrm)
        };
        let (fa, fb) = vec_for(lmin);
        let (ba2, bb2) = vec_for(lmax);
        let (xa, xb) = (modes[i].shape.clone(), modes[i + 1].shape.clone());
        let fwd: Vec<C64> = xa.iter().zip(&xb).map(|(p, q)| fa * p + fb * q).collect();
        let bwd: Vec<C64> = xa.iter().zip(&xb).map(|(p, q)| ba2 * p + bb2 * q).collect();
        // keep the eigenvalues; the backward one first (the lower of a gyroscopic split)
        modes[i].shape = bwd;
        modes[i].whirl = whirl_ratio(&modes[i].shape);
        modes[i + 1].shape = fwd;
        modes[i + 1].whirl = whirl_ratio(&modes[i + 1].shape);
        i += 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const E: f64 = 2.11e11;
    const NU: f64 = 0.3;
    const RHO: f64 = 7810.0;

    fn g() -> f64 {
        E / (2.0 * (1.0 + NU))
    }

    fn uniform(l: f64, d: f64, ne: usize, rho: f64, shear: bool) -> RotorModel {
        let mut r = RotorModel { z: (0..=ne).map(|i| l * i as f64 / ne as f64).collect(), ..Default::default() };
        for i in 0..ne {
            r.elems.push(ShaftElement { n1: i, e: E, g: g(), rho, d_out: d, d_in: 0.0, shear, beta: 0.0 });
        }
        r
    }

    #[test]
    fn element_stiffness_equals_closed_form_timoshenko() {
        let (l, d) = (0.3, 0.05);
        let el = ShaftElement { n1: 0, e: E, g: g(), rho: RHO, d_out: d, d_in: 0.0, shear: true, beta: 0.0 };
        let (m, k, gy) = el.matrices(l);
        let (a, i) = (PI / 4.0 * d * d, PI / 64.0 * d.powi(4));
        let phi = 12.0 * E * i / (kappa_cowper(NU, 0.0) * g() * a * l * l);
        let c = E * i / ((1.0 + phi) * l.powi(3));
        let kc = [
            [12.0, 6.0 * l, -12.0, 6.0 * l],
            [6.0 * l, (4.0 + phi) * l * l, -6.0 * l, (2.0 - phi) * l * l],
            [-12.0, -6.0 * l, 12.0, -6.0 * l],
            [6.0 * l, (2.0 - phi) * l * l, -6.0 * l, (4.0 + phi) * l * l],
        ];
        let (ix, iy, sy) = ([0, 3, 4, 7], [1, 2, 5, 6], [1.0, -1.0, 1.0, -1.0]);
        for p in 0..4 {
            for q in 0..4 {
                assert!((k[ix[p]][ix[q]] - c * kc[p][q]).abs() < 1e-10 * c * 12.0);
                assert!((k[iy[p]][iy[q]] - sy[p] * sy[q] * c * kc[p][q]).abs() < 1e-10 * c * 12.0);
                assert!(k[ix[p]][iy[q]].abs() < 1e-6);
            }
        }
        for r in 0..8 {
            for s in 0..8 {
                assert!((m[r][s] - m[s][r]).abs() < 1e-12 && (gy[r][s] + gy[s][r]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn simply_supported_shaft_first_frequency() {
        // L/d = 25: Euler–Bernoulli FE converges at order 4 to π²/L² √(EI/ρA); the Timoshenko rotor
        // (shear + rotary inertia) is 0.193 % lower, equal to the Timoshenko beam frequency equation
        let (l, d) = (1.0, 0.04);
        let (a, i) = (PI / 4.0 * d * d, PI / 64.0 * d.powi(4));
        let w_eb = PI * PI / (l * l) * (E * i / (RHO * a)).sqrt();
        let first = |ne: usize, shear: bool| -> f64 {
            let mut r = uniform(l, d, ne, RHO, shear);
            r.pinned = vec![0, ne];
            r.eigen(0.0, &[]).unwrap()[0].lambda.im
        };
        // Euler bending without rotary inertia is not modelled (rotary inertia is always on): check the
        // Rayleigh rotor against its known offset and the order of convergence of the Euler part
        let e8 = first(8, false) / w_eb - 1.0;
        let e16 = first(16, false) / w_eb - 1.0;
        assert!((e16 - (-4.921e-4)).abs() < 2e-6, "{e16}");
        assert!((e8 - e16).abs() < 2e-5);
        let kap = kappa_cowper(NU, 0.0);
        let (k, r2, s2) = (PI / l, i / a, E / (kap * g()));
        let (qa, qb, qc) = (r2 * s2 * RHO / E, 1.0 + k * k * r2 * (1.0 + s2), E * i / (RHO * a) * k.powi(4));
        let w_t = ((qb - (qb * qb - 4.0 * qa * qc).sqrt()) / (2.0 * qa)).sqrt();
        let t32 = first(32, true);
        assert!((t32 / w_t - 1.0).abs() < 5e-6, "{} vs {w_t}", t32);
        assert!((w_t / w_eb - 1.0 - (-1.934e-3)).abs() < 1e-5);
    }

    #[test]
    fn jeffcott_rotor_on_rigid_supports() {
        // light shaft, midspan disk: ω = √(48 EI / L³ / m) at every speed (no tilt at midspan)
        let (l, d, m) = (0.8, 0.03, 25.0);
        // shaft density 0.01 kg/m³: Rayleigh's 17/35 of the shaft mass adds to the disk
        let rho = 0.01;
        let mut r = uniform(l, d, 4, rho, false);
        r.disks.push(Disk { name: "disk".into(), node: 2, m, id: 0.1, ip: 0.2 });
        r.pinned = vec![0, 4];
        let ms = rho * PI / 4.0 * d * d * l;
        let wc = (48.0 * E * PI / 64.0 * d.powi(4) / l.powi(3) / (m + 17.0 / 35.0 * ms)).sqrt();
        for om in [0.0, 500.0, 1000.0] {
            let modes = r.eigen(om, &[]).unwrap();
            assert!((modes[0].lambda.im / wc - 1.0).abs() < 1e-6 && (modes[1].lambda.im / wc - 1.0).abs() < 1e-6);
            // repeated pair split into a backward and a forward circular whirl
            assert!(modes[0].whirl < -0.99 && modes[1].whirl > 0.99, "{} {}", modes[0].whirl, modes[1].whirl);
        }
    }

    #[test]
    fn overhung_disk_gyroscopic_split() {
        // massless cantilever (L = 0.5 m, d = 40 mm) with a tip disk: forward whirl stiffens,
        // backward softens; exact 2-DOF quartic (k11 − m ω²)(k22 − I_d ω² ± I_p Ω ω) = k12²
        let (l, d) = (0.5, 0.04);
        let mut r = uniform(l, d, 2, 0.01, false);
        r.disks.push(Disk { name: "disk".into(), node: 2, m: 10.0, id: 0.15, ip: 0.3 });
        r.clamped = vec![0];
        let bs = r.bearing_states(0.0).unwrap();
        for (om, fwd, bwd) in [
            (1000.0, [344.2022, 2567.3984], [130.3451, 781.2556]),
            (3000.0, [428.3894, 6228.1793], [56.1772, 600.3914]),
        ] {
            let modes = r.eigen(om, &bs).unwrap();
            let mut f: Vec<f64> = modes.iter().filter(|m| m.whirl > 0.5).map(|m| m.lambda.im).collect();
            let mut b: Vec<f64> = modes.iter().filter(|m| m.whirl < -0.5).map(|m| m.lambda.im).collect();
            f.sort_by(f64::total_cmp);
            b.sort_by(f64::total_cmp);
            for k in 0..2 {
                assert!((f[k] / fwd[k] - 1.0).abs() < 1e-5, "Ω {om}: forward {} vs {}", f[k], fwd[k]);
                assert!((b[k] / bwd[k] - 1.0).abs() < 1e-5, "Ω {om}: backward {} vs {}", b[k], bwd[k]);
            }
        }
    }

    #[test]
    fn rigid_rotor_slaves_and_static_loads() {
        // rigid rotor (one master station at the centre of mass) on two springs: bounce and rock
        // frequencies √(2k/m) and √(2k a² / I_d); weight shared by the lever rule
        let (m, id, a, k) = (100.0, 4.0, 0.3, 1e7);
        let mut r = RotorModel { z: vec![-0.2, 0.0, 0.4], gravity: [0.0, -9.81], ..Default::default() };
        let _ = a;
        r.disks.push(Disk { name: "rotor".into(), node: 1, m, id, ip: 1.0 });
        r.slaves = vec![(0, 1), (2, 1)];
        for (n, name) in [(0, "A"), (2, "B")] {
            let mut kk = [[0.0; 4]; 4];
            kk[0][0] = k;
            kk[1][1] = k;
            r.bearings.push(Bearing {
                name: name.into(),
                node: n,
                law: BearingLaw::Linear { k: kk, c: [[0.0; 4]; 4] },
                load: [0.0; 2],
            });
        }
        let loads = r.static_loads().unwrap();
        // lever rule: A carries 0.4/0.6, B 0.2/0.6 of the weight (load on the bearing points down)
        assert!((loads[0][1] + m * 9.81 * 0.4 / 0.6).abs() < 1e-6 * m * 9.81, "{loads:?}");
        assert!((loads[1][1] + m * 9.81 * 0.2 / 0.6).abs() < 1e-6 * m * 9.81);
        let bs = r.bearing_states(0.0).unwrap();
        let modes = r.eigen(0.0, &bs).unwrap();
        let f: Vec<f64> = modes.iter().map(|m| m.lambda.im).collect();
        // coupled bounce / rock: K = [[2k, k(b - a')], [.., k(a'^2 + b^2)]] with a' = 0.2, b = 0.4
        let kk = [[2.0 * k, k * (0.4 - 0.2)], [k * (0.4 - 0.2), k * (0.04 + 0.16)]];
        let (p, q, s) = (kk[0][0] / m, kk[1][1] / id, kk[0][1] * kk[0][1] / (m * id));
        let disc = ((p - q).powi(2) + 4.0 * s).sqrt();
        let (w1, w2) = ((0.5 * (p + q - disc)).sqrt(), (0.5 * (p + q + disc)).sqrt());
        assert!((f[0] / w1 - 1.0).abs() < 1e-8 && (f[2] / w2 - 1.0).abs() < 1e-8, "{f:?} vs {w1} {w2}");
    }

    #[test]
    fn unbalance_response_of_jeffcott_rotor() {
        // undamped Jeffcott: |Q| = m e Ω² / |k − m Ω²|, forward circular orbit, phase 0 / 180 deg
        let (l, d, m) = (0.8, 0.03, 25.0);
        let mut r = uniform(l, d, 4, 0.01, false);
        r.disks.push(Disk { name: "disk".into(), node: 2, m, id: 0.1, ip: 0.2 });
        r.pinned = vec![0, 4];
        let k = 48.0 * E * PI / 64.0 * d.powi(4) / l.powi(3);
        let me = 1e-4;
        for om in [100.0, 400.0] {
            let q = r.unbalance_response(om, &[], &[(2, me, 0.0)]).unwrap();
            let exp = me * om * om / (k - m * om * om);
            assert!((q[8].re / exp - 1.0).abs() < 1e-4 && q[8].im.abs() < 1e-6 * exp.abs(), "{:?} {exp}", q[8]);
            assert!((orbit_major(q[8], q[9]) / exp.abs() - 1.0).abs() < 1e-4);
            assert!(whirl_ratio(&q) > 0.999);
        }
    }
}
