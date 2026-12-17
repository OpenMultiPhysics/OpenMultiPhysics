//! Electric machine models for the circuit engine, after motulator: a permanent-magnet
//! synchronous machine (dq, flux-linkage states), an induction machine (inverse-Γ, stationary
//! frame) and a permanent-magnet DC machine, all with a rotor mechanics model (inertia, viscous
//! friction, load torque) that can be replaced by a speed supplied from Chrono (co-simulation).
//!
//! The three-phase machines enter the circuit equations as a Norton equivalent over the time
//! step: with the rotor speed held over the step, the integration rule of the circuit engine (the
//! companion coefficients `Coef` of backward Euler, trapezoidal, BDF2 or a TR-BDF2 stage) applied to
//! the linear state equations gives the stator current in stationary coordinates as i = Y·v + i_eq.
//! That is mapped to the three terminals (floating star point), so the circuit solver sees a linear
//! 3×3 admittance with a current source. The rotor mechanics advance with a semi-implicit step.
//!
//! Peak-valued (amplitude invariant) space vectors are used: v_α = 2/3 (v_a − v_b/2 − v_c/2),
//! v_β = (v_b − v_c)/√3; torque T = 3/2 · p · (ψ_d i_q − ψ_q i_d).

use super::engine::Coef;
use super::linalg::Mat;
use super::thermal::Heat;
use crate::model::FnSpec;

const SQ3: f64 = 1.732_050_807_568_877_2;

/// Rotor mechanics: J dω/dt = T_e − B ω − T_load(t) − k_q ω|ω|.
#[derive(Clone, Debug)]
pub struct Mech {
    pub j: f64,
    pub b: f64,
    pub load: FnSpec,
    pub load_quad: f64,
    /// mechanical speed [rad/s] and angle [rad]
    pub omega: f64,
    pub theta: f64,
    pub alpha: f64,
    /// speed supplied from outside (Chrono shaft): speed at `ext_t0` and its slope
    pub ext: bool,
    pub ext_w0: f64,
    pub ext_acc: f64,
    pub ext_t0: f64,
    /// torque integral over the current outer step and its latest value
    pub t_int: f64,
    pub te: f64,
    /// stiffness of a spring to the rest position (translational voice coil suspension) [N·m/rad or N/m]
    pub k_s: f64,
}

impl Mech {
    pub fn new(j: f64, b: f64, load: FnSpec, load_quad: f64, omega0: f64, theta0: f64) -> Mech {
        Mech {
            j: j.max(1e-12),
            b,
            load,
            load_quad,
            omega: omega0,
            theta: theta0,
            alpha: 0.0,
            ext: false,
            ext_w0: 0.0,
            ext_acc: 0.0,
            ext_t0: 0.0,
            t_int: 0.0,
            te: 0.0,
            k_s: 0.0,
        }
    }

    /// Speed assumed over the step from `t` to `t + h` (mid-step prediction).
    pub fn predict(&self, t: f64, h: f64) -> f64 {
        if self.ext {
            self.ext_w0 + self.ext_acc * (t + 0.5 * h - self.ext_t0)
        } else {
            self.omega + 0.5 * h * self.alpha
        }
    }

    /// Advances the rotor over the step ending at `t1` with the electromagnetic torque (mean over the step).
    pub fn advance(&mut self, t1: f64, h: f64, te_mean: f64, theta_end: Option<f64>) {
        let w0 = self.omega;
        if self.ext {
            self.omega = self.ext_w0 + self.ext_acc * (t1 - self.ext_t0);
        } else {
            let tl = self.load.eval(t1) + self.load_quad * w0 * w0.abs();
            // spring with the trapezoidal position θ1 = θ0 + h·(ω0 + ω1)/2 (unconditionally stable)
            let ks = self.k_s;
            self.omega = (self.j * w0 + h * (te_mean - tl - ks * (self.theta + 0.5 * h * w0)))
                / (self.j + h * self.b + 0.5 * ks * h * h);
        }
        self.alpha = (self.omega - w0) / h;
        self.theta = theta_end.unwrap_or(self.theta + 0.5 * h * (w0 + self.omega));
        self.t_int += te_mean * h;
        self.te = te_mean;
    }

    /// Re-synchronizes a machine driven by an external shaft with the shaft state `s` = (angle, speed, acceleration)
    /// at time `t` (relative to the machine's housing and, for rotors, to the initial angle). The angle the machine
    /// integrates over a step is only a prediction from the speed; without this reset it drifts from the Chrono
    /// shaft whenever the shaft does not follow the extrapolation (brakes, contacts, coarse steps).
    pub fn sync(&mut self, s: [f64; 3], t: f64) {
        self.theta = s[0];
        self.omega = s[1];
        self.alpha = s[2];
        self.ext_w0 = s[1];
        self.ext_acc = s[2];
        self.ext_t0 = t;
        self.t_int = 0.0;
    }

    /// Load torque at the present state (for reports).
    pub fn load_torque(&self, t: f64) -> f64 {
        self.load.eval(t) + self.load_quad * self.omega * self.omega.abs() + self.k_s * self.theta
    }
}

/// Clarke transform of terminal voltages (amplitude invariant).
pub fn clarke(v: [f64; 3]) -> [f64; 2] {
    [2.0 / 3.0 * (v[0] - 0.5 * v[1] - 0.5 * v[2]), (v[1] - v[2]) / SQ3]
}

/// Inverse Clarke (zero sequence 0).
pub fn clarke_inv(x: [f64; 2]) -> [f64; 3] {
    [x[0], -0.5 * x[0] + 0.5 * SQ3 * x[1], -0.5 * x[0] - 0.5 * SQ3 * x[1]]
}

/// 3×3 terminal admittance from a 2×2 stationary-frame admittance: Y3 = P·Y·C.
pub fn y3(y: [[f64; 2]; 2]) -> [[f64; 3]; 3] {
    let c = [[2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], [0.0, 1.0 / SQ3, -1.0 / SQ3]];
    let p = [[1.0, 0.0], [-0.5, 0.5 * SQ3], [-0.5, -0.5 * SQ3]];
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..2 {
                for l in 0..2 {
                    s += p[i][k] * y[k][l] * c[l][j];
                }
            }
            out[i][j] = s;
        }
    }
    out
}

/// Rotation of a 2-vector by angle `a`.
fn rot(a: f64, v: [f64; 2]) -> [f64; 2] {
    let (s, c) = a.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

// ----------------------------------------------------------------------------- PMSM

/// Permanent-magnet synchronous machine in rotor (dq) coordinates.
#[derive(Clone, Debug)]
pub struct Pmsm {
    pub nodes: [usize; 3],
    pub pp: f64,
    pub rs: f64,
    /// stator resistance at the reference temperature and the winding thermal model (optional)
    pub rs0: f64,
    pub heat: Option<Heat>,
    pub ld: f64,
    pub lq: f64,
    pub psif: f64,
    pub mech: Mech,
    /// electrical angle offset at t = 0
    pub th_e0: f64,
    // state
    pub psi: [f64; 2],
    /// flux at the point before `psi` (BDF2 history)
    psi_m: [f64; 2],
    pub vdq: [f64; 2],
    pub th_e: f64,
    // step data
    pub y: [[f64; 2]; 2],
    pub ieq: [f64; 2],
    psi1_0: [f64; 2],
    s_h2: Mat,
    th1: f64,
    // outputs
    pub idq: [f64; 2],
    pub iabc: [f64; 3],
    pub vabc: [f64; 3],
    pub te: f64,
    pub p_el: f64,
    pub p_cu: f64,
    /// Cumulative electrical energy absorbed at the stator terminals [J], micro-step integrated.
    pub e_el: f64,
    /// Electrical power at the previous accepted stage [W] (trapezoidal energy integration).
    pub p_el_prev: f64,
}

impl Pmsm {
    pub fn new(nodes: [usize; 3], pp: f64, rs: f64, ld: f64, lq: f64, psif: f64, mech: Mech, th_e0: f64) -> Pmsm {
        let th_e = pp * mech.theta + th_e0;
        Pmsm {
            nodes,
            pp,
            rs,
            rs0: rs,
            heat: None,
            ld,
            lq,
            psif,
            mech,
            th_e0,
            psi: [psif, 0.0],
            psi_m: [psif, 0.0],
            vdq: [0.0; 2],
            th_e,
            y: [[0.0; 2]; 2],
            ieq: [0.0; 2],
            psi1_0: [psif, 0.0],
            s_h2: Mat::zeros(2),
            th1: th_e,
            idq: [0.0; 2],
            iabc: [0.0; 3],
            vabc: [0.0; 3],
            te: 0.0,
            p_el: 0.0,
            p_cu: 0.0,
            e_el: 0.0,
            p_el_prev: 0.0,
        }
    }

    fn current(&self, psi: [f64; 2]) -> [f64; 2] {
        [(psi[0] - self.psif) / self.ld, psi[1] / self.lq]
    }

    pub fn torque(&self, psi: [f64; 2], i: [f64; 2]) -> f64 {
        1.5 * self.pp * (psi[0] * i[1] - psi[1] * i[0])
    }

    /// Prepares the Norton equivalent for the step from `t` of length `h` with the companion
    /// coefficients `cf` (dψ/dt at the end of the step = a0 ψ1 + a1 ψ0 + a2 ψ(−1) + b1 f0).
    pub fn prepare(&mut self, t: f64, h: f64, cf: Coef) {
        let w_m = self.mech.predict(t, h);
        let we = self.pp * w_m;
        self.th1 = self.th_e + h * we;
        // dψ/dt = M ψ + v + c, M = −R L⁻¹ − ωe J, c = R L⁻¹ ψf e_d, J = [[0, −1], [1, 0]]
        let (rd, rq) = (self.rs / self.ld, self.rs / self.lq);
        let m = [[-rd, we], [-we, -rq]];
        let c = [rd * self.psif, 0.0];
        // S = (a0 I − M)⁻¹
        let a = Mat { n: 2, a: vec![cf.a0 - m[0][0], -m[0][1], -m[1][0], cf.a0 - m[1][1]] };
        let s = a.inverse().unwrap_or_else(|| Mat::identity(2));
        // derivative at the start of the step (terminal voltage of the last solution)
        let f0 = [
            m[0][0] * self.psi[0] + m[0][1] * self.psi[1] + self.vdq[0] + c[0],
            m[1][0] * self.psi[0] + m[1][1] * self.psi[1] + self.vdq[1] + c[1],
        ];
        let rhs = [
            -cf.a1 * self.psi[0] - cf.a2 * self.psi_m[0] - cf.b1 * f0[0] + c[0],
            -cf.a1 * self.psi[1] - cf.a2 * self.psi_m[1] - cf.b1 * f0[1] + c[1],
        ];
        let p0 = s.mul_vec(&rhs);
        self.psi1_0 = [p0[0], p0[1]];
        self.s_h2 = s;
        let i0 = self.current(self.psi1_0);
        let sh = &self.s_h2;
        let ad = [[sh.at(0, 0) / self.ld, sh.at(0, 1) / self.ld], [sh.at(1, 0) / self.lq, sh.at(1, 1) / self.lq]];
        // stationary frame: i_ab = R(θ) i_dq, v_dq = R(−θ) v_ab → Y = R Ad R(−θ)
        let (sn, cs) = self.th1.sin_cos();
        let r = [[cs, -sn], [sn, cs]];
        let rt = [[cs, sn], [-sn, cs]];
        let mut y = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    for l in 0..2 {
                        y[i][j] += r[i][k] * ad[k][l] * rt[l][j];
                    }
                }
            }
        }
        self.y = y;
        self.ieq = rot(self.th1, i0);
    }

    /// Re-synchronizes the rotor with the shaft state (see [`Mech::sync`]): the electrical angle follows the mechanical one.
    pub fn sync(&mut self, s: [f64; 3], t: f64) {
        self.mech.sync(s, t);
        self.th_e = self.pp * self.mech.theta + self.th_e0;
    }

    /// Completes the step with the terminal voltages found by the circuit solver.
    pub fn commit(&mut self, t1: f64, h: f64, v: [f64; 3]) {
        let vab = clarke(v);
        let vdq = rot(-self.th1, vab);
        let sv = self.s_h2.mul_vec(&vdq);
        let psi1 = [self.psi1_0[0] + sv[0], self.psi1_0[1] + sv[1]];
        let i1 = self.current(psi1);
        let te1 = self.torque(psi1, i1);
        let te_mean = 0.5 * (self.te + te1);
        self.psi_m = self.psi;
        self.psi = psi1;
        self.vdq = vdq;
        self.idq = i1;
        self.iabc = clarke_inv(rot(self.th1, i1));
        self.vabc = v;
        self.te = te1;
        self.th_e = self.th1;
        self.p_el = v[0] * self.iabc[0] + v[1] * self.iabc[1] + v[2] * self.iabc[2];
        self.p_cu = 1.5 * self.rs * (i1[0] * i1[0] + i1[1] * i1[1]);
        // keep the mechanical angle consistent with the electrical frame used
        let th_m = (self.th1 - self.th_e0) / self.pp;
        self.mech.advance(t1, h, te_mean, Some(th_m));
        self.mech.te = te1;
    }

    /// Terminal voltages of a consistent initialization (after a switching event): the voltage the
    /// state derivative at the start of the next step is evaluated with.
    pub fn set_terminal_voltage(&mut self, v: [f64; 3]) {
        self.vdq = rot(-self.th_e, clarke(v));
    }

    /// Measurement for controllers: (phase currents, electrical angle, mechanical speed).
    pub fn meas(&self) -> ([f64; 3], f64, f64) {
        (self.iabc, self.th_e, self.mech.omega)
    }
}

// ----------------------------------------------------------------------------- induction machine

/// Induction machine, inverse-Γ model in stationary coordinates (stator flux ψs, rotor flux ψR).
#[derive(Clone, Debug)]
pub struct Im {
    pub nodes: [usize; 3],
    pub pp: f64,
    pub rs: f64,
    pub rr: f64,
    /// winding resistances at the reference temperature and the thermal model of the windings (optional)
    pub rs0: f64,
    pub rr0: f64,
    pub heat: Option<Heat>,
    pub lsgm: f64,
    pub lm: f64,
    pub mech: Mech,
    // state: ψs (2), ψR (2)
    pub x: [f64; 4],
    /// state at the point before `x` (BDF2 history)
    x_m: [f64; 4],
    pub vab: [f64; 2],
    pub y: [[f64; 2]; 2],
    pub ieq: [f64; 2],
    x1_0: [f64; 4],
    s_h2: Mat,
    pub iab: [f64; 2],
    pub iabc: [f64; 3],
    pub vabc: [f64; 3],
    pub te: f64,
    pub p_el: f64,
    pub p_cu: f64,
    pub th_e: f64,
    /// Cumulative electrical energy absorbed at the stator terminals [J], micro-step integrated.
    pub e_el: f64,
    /// Electrical power at the previous accepted stage [W] (trapezoidal energy integration).
    pub p_el_prev: f64,
}

impl Im {
    pub fn new(nodes: [usize; 3], pp: f64, rs: f64, rr: f64, lsgm: f64, lm: f64, mech: Mech) -> Im {
        Im {
            nodes,
            pp,
            rs,
            rr,
            rs0: rs,
            rr0: rr,
            heat: None,
            lsgm,
            lm,
            mech,
            x: [0.0; 4],
            x_m: [0.0; 4],
            vab: [0.0; 2],
            y: [[0.0; 2]; 2],
            ieq: [0.0; 2],
            x1_0: [0.0; 4],
            s_h2: Mat::zeros(4),
            iab: [0.0; 2],
            iabc: [0.0; 3],
            vabc: [0.0; 3],
            te: 0.0,
            p_el: 0.0,
            p_cu: 0.0,
            th_e: 0.0,
            e_el: 0.0,
            p_el_prev: 0.0,
        }
    }

    fn current(&self, x: [f64; 4]) -> [f64; 2] {
        [(x[0] - x[2]) / self.lsgm, (x[1] - x[3]) / self.lsgm]
    }

    pub fn torque(&self, x: [f64; 4], i: [f64; 2]) -> f64 {
        1.5 * self.pp * (x[0] * i[1] - x[1] * i[0])
    }

    /// rotor flux magnitude
    pub fn psi_r(&self) -> f64 {
        self.x[2].hypot(self.x[3])
    }

    pub fn prepare(&mut self, t: f64, h: f64, cf: Coef) {
        let we = self.pp * self.mech.predict(t, h);
        let (a, b) = (self.rs / self.lsgm, self.rr / self.lsgm);
        let c = self.rr / self.lm;
        // dψs = v − a(ψs − ψR);  dψR = b(ψs − ψR) − c ψR + ωe J ψR
        let mut m = Mat::zeros(4);
        for k in 0..2 {
            m.set(k, k, -a);
            m.set(k, 2 + k, a);
            m.set(2 + k, k, b);
            m.set(2 + k, 2 + k, -b - c);
        }
        m.set(2, 3, -we);
        m.set(3, 2, we);
        // S = (a0 I − M)⁻¹
        let lhs = Mat::identity(4).scaled(cf.a0).minus(&m);
        let s = lhs.inverse().unwrap_or_else(|| Mat::identity(4));
        let mut f0 = m.mul_vec(&self.x);
        f0[0] += self.vab[0];
        f0[1] += self.vab[1];
        let mut rhs = vec![0.0; 4];
        for k in 0..4 {
            rhs[k] = -cf.a1 * self.x[k] - cf.a2 * self.x_m[k] - cf.b1 * f0[k];
        }
        let x0 = s.mul_vec(&rhs);
        self.x1_0 = [x0[0], x0[1], x0[2], x0[3]];
        self.s_h2 = s;
        let i0 = self.current(self.x1_0);
        self.ieq = i0;
        // v enters rows 0, 1: columns 0, 1 of S
        let sh = &self.s_h2;
        let mut y = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                y[i][j] = (sh.at(i, j) - sh.at(2 + i, j)) / self.lsgm;
            }
        }
        self.y = y;
    }

    /// Terminal voltages of a consistent initialization (after a switching event), see [`Pmsm::set_terminal_voltage`].
    pub fn set_terminal_voltage(&mut self, v: [f64; 3]) {
        self.vab = clarke(v);
    }

    /// Re-synchronizes the rotor with the shaft state (see [`Mech::sync`]).
    pub fn sync(&mut self, s: [f64; 3], t: f64) {
        self.mech.sync(s, t);
        self.th_e = self.pp * self.mech.theta;
    }

    pub fn commit(&mut self, t1: f64, h: f64, v: [f64; 3]) {
        let vab = clarke(v);
        let sv = self.s_h2.mul_vec(&[vab[0], vab[1], 0.0, 0.0]);
        let x1 = [self.x1_0[0] + sv[0], self.x1_0[1] + sv[1], self.x1_0[2] + sv[2], self.x1_0[3] + sv[3]];
        let i1 = self.current(x1);
        let te1 = self.torque(x1, i1);
        let te_mean = 0.5 * (self.te + te1);
        self.x_m = self.x;
        self.x = x1;
        self.vab = vab;
        self.iab = i1;
        self.iabc = clarke_inv(i1);
        self.vabc = v;
        self.te = te1;
        self.p_el = v[0] * self.iabc[0] + v[1] * self.iabc[1] + v[2] * self.iabc[2];
        let ir = [x1[2] / self.lm - i1[0], x1[3] / self.lm - i1[1]];
        self.p_cu = 1.5 * (self.rs * (i1[0] * i1[0] + i1[1] * i1[1]) + self.rr * (ir[0] * ir[0] + ir[1] * ir[1]));
        self.mech.advance(t1, h, te_mean, None);
        self.mech.te = te1;
        self.th_e = self.pp * self.mech.theta;
    }
}

// ----------------------------------------------------------------------------- DC machine

/// Permanent-magnet (or separately excited, constant flux) DC machine: v = R i + L di/dt + k ω, T = k i.
#[derive(Clone, Debug)]
pub struct Dcm {
    pub p: usize,
    pub n: usize,
    pub ra: f64,
    /// armature resistance at the reference temperature and the winding thermal model (optional)
    pub ra0: f64,
    pub heat: Option<Heat>,
    pub la: f64,
    pub k: f64,
    pub mech: Mech,
    pub i: f64,
    /// armature current at the point before `i` (BDF2 history)
    pub i_m: f64,
    pub vl: f64,
    pub te: f64,
    pub v: f64,
    pub p_el: f64,
    pub p_cu: f64,
    /// Cumulative electrical energy absorbed at the armature/coil terminals [J], micro-step integrated.
    pub e_el: f64,
    /// Electrical power at the previous accepted stage [W] (trapezoidal energy integration).
    pub p_el_prev: f64,
    /// moving-coil transducer (voice coil): translational labels, force factor Bl(x) from a table of the position
    pub linear: bool,
    pub bl_fn: Option<FnSpec>,
    /// effective radiating area of a moving coil's diaphragm [m²] (volume velocity S_d·u)
    pub sd: f64,
    /// baffled circular piston radius a [m] (0: no acoustic radiation loading)
    pub piston_r: f64,
    /// acoustic medium density ρ [kg/m³] and sound speed c [m/s]
    pub rho_air: f64,
    pub c_air: f64,
    /// Beranek radiation mass M_r = (8/3)·ρ·a³ [kg] and radiation resistance R_r = 128/(9π²)·ρ·c·(πa²) [N·s/m]
    pub rad_m: f64,
    pub rad_r: f64,
    /// internal velocity state v_L [m/s] of the Beranek shunt radiation mass branch
    pub rad_vl: f64,
    /// step-mean acoustic radiation reaction force [N]
    pub f_rad_mean: f64,
    /// instantaneous acoustic radiated power R_r·(u − v_L)² [W]
    pub p_rad: f64,
}

impl Dcm {
    pub fn new(p: usize, n: usize, ra: f64, la: f64, k: f64, mech: Mech) -> Dcm {
        Dcm {
            p,
            n,
            ra,
            ra0: ra,
            heat: None,
            la,
            k,
            mech,
            i: 0.0,
            i_m: 0.0,
            vl: 0.0,
            te: 0.0,
            v: 0.0,
            p_el: 0.0,
            p_cu: 0.0,
            e_el: 0.0,
            p_el_prev: 0.0,
            linear: false,
            bl_fn: None,
            sd: 0.0,
            piston_r: 0.0,
            rho_air: 1.204,
            c_air: 343.0,
            rad_m: 0.0,
            rad_r: 0.0,
            rad_vl: 0.0,
            f_rad_mean: 0.0,
            p_rad: 0.0,
        }
    }

    /// Initializes Beranek's baffled circular piston radiation analog (parallel radiation mass
    /// `M_r = (8/3) ρ a³` and radiation resistance `R_r = (128 / (9 π²)) ρ c (π a²)`) when
    /// `piston_r > 0`, matching the Rayleigh low-frequency mass/resistive asymptotes and
    /// high-frequency radiation limit.
    pub fn init_baffled_piston(&mut self) {
        if self.piston_r > 0.0 && self.rho_air > 0.0 && self.c_air > 0.0 {
            let a = self.piston_r;
            let pi = std::f64::consts::PI;
            self.rad_m = (8.0 / 3.0) * self.rho_air * a * a * a;
            self.rad_r = (128.0 / (9.0 * pi * pi)) * self.rho_air * self.c_air * (pi * a * a);
            self.rad_vl = self.mech.omega;
            self.f_rad_mean = 0.0;
            self.p_rad = 0.0;
        } else {
            self.rad_m = 0.0;
            self.rad_r = 0.0;
            self.rad_vl = 0.0;
            self.f_rad_mean = 0.0;
            self.p_rad = 0.0;
        }
    }

    /// Re-synchronizes the rotor (or the coil) with the shaft state (see [`Mech::sync`]); the force factor Bl(x) of a
    /// moving coil is evaluated at the position of the shaft.
    pub fn sync(&mut self, s: [f64; 3], t: f64) {
        let was_ext = self.mech.ext;
        self.mech.sync(s, t);
        if let Some(f) = &self.bl_fn {
            self.k = f.eval(self.mech.theta);
        }
        if was_ext {
            // Re-align stored inductor voltage v_L = v - R_a*i - k*omega with the actual Chrono
            // shaft speed so TR-BDF2 Stage 1 does not inject stale extrapolated back-EMF error.
            self.vl = self.v - self.ra * self.i - self.k * self.mech.omega;
        }
    }

    pub fn commit(&mut self, t1: f64, h: f64, v: f64, i1: f64, vl: f64) {
        let te1 = self.k * i1;
        let te_mean = 0.5 * (self.te + te1);
        self.i_m = self.i;
        self.i = i1;
        self.vl = vl;
        self.v = v;
        self.te = te1;
        self.p_el = v * i1;
        self.p_cu = self.ra * i1 * i1;
        if self.linear && self.rad_m > 0.0 && self.rad_r > 0.0 && h > 0.0 {
            let w0 = self.mech.omega;
            let vl0 = self.rad_vl;
            let alpha = self.rad_r / (2.0 * self.rad_m / h + self.rad_r);
            let g_r = 0.5 * self.rad_r * (1.0 - alpha);
            let f_r0 = self.rad_r * (1.0 - alpha) * (0.5 * w0 - vl0);
            if !self.mech.ext {
                let tl = self.mech.load.eval(t1) + self.mech.load_quad * w0 * w0.abs();
                let ks = self.mech.k_s;
                let w1 = (self.mech.j * w0 + h * (te_mean - tl - f_r0 - ks * (self.mech.theta + 0.5 * h * w0)))
                    / (self.mech.j + h * (self.mech.b + g_r) + 0.5 * ks * h * h);
                let vl1 = vl0 + alpha * (w0 + w1 - 2.0 * vl0);
                self.mech.omega = w1;
                self.mech.alpha = (w1 - w0) / h;
                self.mech.theta += 0.5 * h * (w0 + w1);
                self.mech.t_int += te_mean * h;
                self.rad_vl = vl1;
                self.f_rad_mean = g_r * w1 + f_r0;
                self.p_rad = self.rad_r * (w1 - vl1).powi(2);
            } else {
                self.mech.advance(t1, h, te_mean, None);
                let w1 = self.mech.omega;
                let vl1 = vl0 + alpha * (w0 + w1 - 2.0 * vl0);
                self.rad_vl = vl1;
                self.f_rad_mean = g_r * w1 + f_r0;
                self.p_rad = self.rad_r * (w1 - vl1).powi(2);
            }
        } else {
            self.mech.advance(t1, h, te_mean, None);
        }
        self.mech.te = te1;
        if let Some(f) = &self.bl_fn {
            self.k = f.eval(self.mech.theta);
        }
    }
}
