//! Strictly real-time lock-free asynchronous slow-domain background workers.
//!
//! This module is **gated exclusively to interactive real-time execution**
//! (`crate::realtime`) and is never invoked in Regular (`CoSim` / batch `run`),
//! Optimization, or Monte Carlo solvers.
//!
//! # Architecture
//!
//! * **Wait-free SPSC triple buffers (`TripleBuffer`):** decouple the fast
//!   500–1000 Hz Chrono/controls/circuit loop from slow background field solves
//!   (`CfdRt` / `SphRt` on the `omp-rt-slow` worker thread) using a single atomic
//!   byte index exchange (`Ordering::AcqRel`), avoiding mutexes and priority
//!   inversion on the real-time thread.
//! * **Linearized Robin impedance (`SlowImpedanceSlot`):** transmits local
//!   force/torque and thermal Robin linearizations (`F_0`, `K_f`, `C_f`,
//!   `T_0`, `K_theta`, `C_omega`, `(h_conv, T_fluid, Q_0)`) alongside slow step
//!   timestamps and output snapshots (Busch 2019; Schweizer & Lu 2015).
//! * **Passivity-preserving energy tank (`PassivityTank`):** projects incoming
//!   velocity damping matrices onto the negative semi-definite cone
//!   (`C <= 0`) and gates extrapolated stiffness/offset work with a scalar gain
//!   `alpha_pass in [0, 1]` constrained by stored tank energy and staleness
//!   envelope (Sadjina, Kyllingstad, Skjong & Pedersen 2017; Busch 2019).
//! * **Safety eligibility gate (`AsyncSlowEligibility`):** automatically falls
//!   back to synchronous or GPU-overlapped stepping on high added-mass FSI
//!   (`max_applied_r0 >= 0.8`), strong FSI sub-iterations (`fsi_iter > 1`),
//!   tight acoustic coupling, or coupled live Chrono/thermal FFI domains.

use std::cell::UnsafeCell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::assemble::Built;
use crate::cfd::link::CfdRt;
use crate::chrono::Sim;
use crate::model::{Project, Value};
use crate::sph::link::SphRt;

const TRIPLE_IDX_MASK: u8 = 0b11;
const TRIPLE_DIRTY_BIT: u8 = 0b100;

struct TripleBufferInner<T> {
    slots: [UnsafeCell<T>; 3],
    /// Encodes `(middle_idx & 0b11) | (dirty ? TRIPLE_DIRTY_BIT : 0)`.
    shared: AtomicU8,
}

// Safety: Each slot index {0, 1, 2} forms a partition {write_idx, middle_idx, read_idx}.
// At most one producer owns `write_idx` and at most one consumer owns `read_idx`;
// ownership transfers between slots occur strictly through `shared.swap(..., AcqRel)`.
unsafe impl<T: Send> Send for TripleBufferInner<T> {}
unsafe impl<T: Send> Sync for TripleBufferInner<T> {}

/// Single-producer endpoint of a wait-free SPSC [`TripleBuffer`].
pub struct TripleProducer<T> {
    inner: Arc<TripleBufferInner<T>>,
    write_idx: u8,
}

// Safety: Single-producer endpoint is owned by one thread at a time (`&mut self` for writes).
unsafe impl<T: Send> Send for TripleProducer<T> {}

/// Single-consumer endpoint of a wait-free SPSC [`TripleBuffer`].
pub struct TripleConsumer<T> {
    inner: Arc<TripleBufferInner<T>>,
    read_idx: u8,
}

// Safety: Single-consumer endpoint is owned by one thread at a time (`&mut self` for swaps).
unsafe impl<T: Send> Send for TripleConsumer<T> {}

/// Lock-free / wait-free single-producer single-consumer triple-buffer mailbox.
pub struct TripleBuffer<T> {
    _marker: std::marker::PhantomData<T>,
}

impl<T: Clone> TripleBuffer<T> {
    /// Allocates a triple buffer initialized with clones of `initial` and
    /// returns the wait-free `(producer, consumer)` endpoint pair.
    pub fn with_initial(initial: T) -> (TripleProducer<T>, TripleConsumer<T>) {
        let s0 = UnsafeCell::new(initial.clone());
        let s1 = UnsafeCell::new(initial.clone());
        let s2 = UnsafeCell::new(initial);
        let inner = Arc::new(TripleBufferInner {
            slots: [s0, s1, s2],
            // write = 0, read = 1, middle = 2 (clean)
            shared: AtomicU8::new(2),
        });
        (
            TripleProducer {
                inner: Arc::clone(&inner),
                write_idx: 0,
            },
            TripleConsumer { inner, read_idx: 1 },
        )
    }
}

impl<T: Default + Clone> TripleBuffer<T> {
    /// Creates a default-initialized wait-free triple buffer pair.
    pub fn split_default() -> (TripleProducer<T>, TripleConsumer<T>) {
        Self::with_initial(T::default())
    }
}

impl<T> TripleProducer<T> {
    /// Mutable access to the producer's exclusive back buffer for in-place reuse.
    #[inline]
    pub fn write_slot_mut(&mut self) -> &mut T {
        // Safety: `self.write_idx` is exclusively owned by this single producer.
        unsafe { &mut *self.inner.slots[self.write_idx as usize].get() }
    }

    /// Publishes the current write slot atomically in wait-free O(1) time and
    /// swaps in the latest middle slot for the next write.
    #[inline]
    pub fn commit(&mut self) {
        let prev = self
            .inner
            .shared
            .swap(self.write_idx | TRIPLE_DIRTY_BIT, Ordering::AcqRel);
        self.write_idx = prev & TRIPLE_IDX_MASK;
    }

    /// Mutates the back buffer in place via `fill` and publishes it atomically.
    #[inline]
    pub fn publish_with<F: FnOnce(&mut T)>(&mut self, fill: F) {
        fill(self.write_slot_mut());
        self.commit();
    }

    /// Writes `value` into the back buffer and publishes it atomically.
    #[inline]
    pub fn publish(&mut self, value: T) {
        *self.write_slot_mut() = value;
        self.commit();
    }
}

impl<T> TripleConsumer<T> {
    /// Returns `true` if the producer has published a newer snapshot not yet consumed.
    #[inline]
    pub fn has_unread(&self) -> bool {
        (self.inner.shared.load(Ordering::Acquire) & TRIPLE_DIRTY_BIT) != 0
    }

    /// If a newer snapshot is available, atomically claims the latest one in
    /// wait-free O(1) time and returns `true`.
    #[inline]
    pub fn consume_latest(&mut self) -> bool {
        if !self.has_unread() {
            return false;
        }
        let prev = self.inner.shared.swap(self.read_idx, Ordering::AcqRel);
        self.read_idx = prev & TRIPLE_IDX_MASK;
        true
    }

    /// Borrows the consumer's current locally owned snapshot.
    #[inline]
    pub fn read(&self) -> &T {
        // Safety: `self.read_idx` is exclusively owned by this single consumer.
        unsafe { &*self.inner.slots[self.read_idx as usize].get() }
    }
}

/// Coupled rigid-body kinematic snapshot published from the fast loop to the slow worker.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FastBodyState {
    pub body_id: i32,
    /// Center-of-mass position `[m]`.
    pub pos: [f64; 3],
    /// Unit orientation quaternion `[qw, qx, qy, qz]`.
    pub quat: [f64; 4],
    /// Linear velocity `[m/s]`.
    pub vel: [f64; 3],
    /// Angular velocity `[rad/s]`.
    pub omega: [f64; 3],
}

/// Coupled 1D Chrono shaft kinematic snapshot published by the fast loop.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FastShaftState {
    pub shaft_id: i32,
    /// Shaft angle `[rad]`.
    pub theta: f64,
    /// Shaft angular velocity `[rad/s]`.
    pub omega: f64,
}

/// Coupled thermal wall snapshot published by the fast loop.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FastThermalWallState {
    pub ext_index: usize,
    /// Wall temperature `[K]`.
    pub wall_temp: f64,
    /// Instantaneous fast-side thermal power `[W]`.
    pub power_w: f64,
}

/// Live UI control override forwarded asynchronously to slow-domain solvers.
#[derive(Clone, Debug, PartialEq)]
pub enum SlowLiveTarget {
    Cfd,
    Sph,
}

/// Latest live control override state for a slow-domain parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct SlowLiveControlState {
    pub target: SlowLiveTarget,
    pub comp: String,
    pub key: String,
    pub manual_val: Option<f64>,
}

/// Fast -> Slow lock-free mailbox payload (`FastStateSlot`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FastStateSlot {
    pub seq: u64,
    /// Fast-loop simulation time `[s]`.
    pub t_fast: f64,
    /// Fast-loop time step `[s]`.
    pub dt_fast: f64,
    pub bodies: Vec<FastBodyState>,
    pub shafts: Vec<FastShaftState>,
    pub thermal_walls: Vec<FastThermalWallState>,
    pub live_controls: Vec<SlowLiveControlState>,
}

/// Linearized 6-DOF Robin impedance for a fluid-coupled rigid body.
///
/// Evaluated on the fast loop around reference `(pos_0, quat_0, vel_0, omega_0)`:
/// `F_fast(x, v) = force_0 + k_f * (x - pos_0) + c_f_psd * (v - vel_0)`
/// `T_fast(q, w) = torque_0 + k_rot * dphi(q, quat_0) + c_rot_psd * (w - omega_0)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BodyRobinImpedance {
    pub body_id: i32,
    pub pos_0: [f64; 3],
    pub quat_0: [f64; 4],
    pub vel_0: [f64; 3],
    pub omega_0: [f64; 3],
    /// Reference translational force `[N]`.
    pub force_0: [f64; 3],
    /// Linearized stiffness Jacobian `K_f [N/m]`, row-major.
    pub k_f: [[f64; 3]; 3],
    /// Linearized damping Jacobian `C_f [N*s/m]`, row-major.
    pub c_f: [[f64; 3]; 3],
    /// Reference rotational torque `[N*m]`.
    pub torque_0: [f64; 3],
    /// Linearized rotational stiffness `K_rot [N*m/rad]`, row-major.
    pub k_rot: [[f64; 3]; 3],
    /// Linearized rotational damping `C_rot [N*m*s/rad]`, row-major.
    pub c_rot: [[f64; 3]; 3],
}

/// Linearized 1D Robin torsional impedance for a fluid-coupled shaft.
///
/// `T_fast(theta, omega) = torque_0 + k_theta * (theta - theta_0) + min(c_omega, 0) * (omega - omega_0)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShaftRobinImpedance {
    pub shaft_id: i32,
    pub theta_0: f64,
    pub omega_0: f64,
    /// Reference shaft torque `[N*m]`.
    pub torque_0: f64,
    /// Linearized torsional stiffness `[N*m/rad]`.
    pub k_theta: f64,
    /// Linearized torsional damping `[N*m*s/rad]`.
    pub c_omega: f64,
}

/// Linearized thermal Robin conductance model for a fluid/wall boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ThermalRobinImpedance {
    pub ext_index: usize,
    /// Wall temperature `[K]` at which `q_0` was evaluated (`<= 0` selects pure Newton bulk formula).
    pub wall_temp_0: f64,
    /// Effective convective conductance `h_conv * A [W/K]`, clamped `>= 0`.
    pub h_conv: f64,
    /// Reference bulk fluid temperature `[K]`.
    pub t_fluid: f64,
    /// Reference heat rate into the wall `[W]`.
    pub q_0: f64,
}

/// Slow -> Fast lock-free mailbox payload (`SlowImpedanceSlot`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlowImpedanceSlot {
    pub seq: u64,
    /// Slow-domain simulation time `[s]`.
    pub t_slow: f64,
    /// Smoothed slow-domain update cadence `[Hz]`.
    pub slow_hz: f64,
    /// Wall time spent per slow advance `[ms]`.
    pub slow_step_ms: f64,
    pub bodies: Vec<BodyRobinImpedance>,
    pub shafts: Vec<ShaftRobinImpedance>,
    pub thermal: Vec<ThermalRobinImpedance>,
    pub cfd_out: Vec<f64>,
    pub sph_out: Vec<f64>,
    pub cfd_conv_stats: (f64, f64, f64),
    pub last_error: Option<String>,
}

impl SlowImpedanceSlot {
    /// Latency `[s]` of this slow snapshot relative to fast time `t_fast`.
    #[inline]
    pub fn age(&self, t_fast: f64) -> f64 {
        if t_fast.is_finite() && self.t_slow.is_finite() {
            (t_fast - self.t_slow).max(0.0)
        } else {
            0.0
        }
    }
}

#[inline]
fn clean_f64(x: f64) -> f64 {
    if x.is_finite() { x } else { 0.0 }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn mat3_mul_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        clean_f64(m[0][0]) * v[0] + clean_f64(m[0][1]) * v[1] + clean_f64(m[0][2]) * v[2],
        clean_f64(m[1][0]) * v[0] + clean_f64(m[1][1]) * v[1] + clean_f64(m[1][2]) * v[2],
        clean_f64(m[2][0]) * v[0] + clean_f64(m[2][1]) * v[1] + clean_f64(m[2][2]) * v[2],
    ]
}

/// Symmetrizes a 3x3 damping matrix and projects eigenvalues onto `(-inf, 0]`
/// via cyclic 3x3 Jacobi eigendecomposition so `v^T * C_out * v <= 0` for all `v`.
pub fn project_negative_semidefinite_3x3(mat: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut a = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a[i][j] = 0.5 * (clean_f64(mat[i][j]) + clean_f64(mat[j][i]));
        }
    }
    let mut v = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];

    // 15 cyclic Jacobi sweeps on 3x3 symmetric matrix converge well past 1e-15.
    for _ in 0..15 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() <= 1e-18 {
                continue;
            }
            let app = a[p][p];
            let aqq = a[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];

            for row in &mut v {
                let vkp = row[p];
                let vkq = row[q];
                row[p] = c * vkp - s * vkq;
                row[q] = s * vkp + c * vkq;
            }
        }
    }

    let lam = [a[0][0].min(0.0), a[1][1].min(0.0), a[2][2].min(0.0)];
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = v[i][0] * lam[0] * v[j][0]
                + v[i][1] * lam[1] * v[j][1]
                + v[i][2] * lam[2] * v[j][2];
        }
    }
    out
}

/// Small-angle body orientation residual `dphi = 2 * vec(q * q0^*) [rad]`
/// with shortest-arc hemisphere alignment (`q . q0 >= 0`).
pub fn small_angle_rotation_error(q: [f64; 4], q0: [f64; 4]) -> [f64; 3] {
    let norm = |qq: [f64; 4]| -> [f64; 4] {
        let n = (qq[0] * qq[0] + qq[1] * qq[1] + qq[2] * qq[2] + qq[3] * qq[3]).sqrt();
        if n > 1e-12 && n.is_finite() {
            [qq[0] / n, qq[1] / n, qq[2] / n, qq[3] / n]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        }
    };
    let mut qn = norm(q);
    let q0n = norm(q0);
    if qn[0] * q0n[0] + qn[1] * q0n[1] + qn[2] * q0n[2] + qn[3] * q0n[3] < 0.0 {
        qn = [-qn[0], -qn[1], -qn[2], -qn[3]];
    }
    // q_err = q * conj(q0)
    let ex = qn[0] * (-q0n[1]) + qn[1] * q0n[0] + qn[2] * (-q0n[3]) - qn[3] * (-q0n[2]);
    let ey = qn[0] * (-q0n[2]) - qn[1] * (-q0n[3]) + qn[2] * q0n[0] + qn[3] * (-q0n[1]);
    let ez = qn[0] * (-q0n[3]) + qn[1] * (-q0n[2]) - qn[2] * (-q0n[1]) + qn[3] * q0n[0];
    [2.0 * ex, 2.0 * ey, 2.0 * ez]
}

/// Evaluates the linearized Robin body translational force `[N]` with passive
/// negative semi-definite damping (`C_f <= 0`).
#[inline]
pub fn eval_body_robin_force(imp: &BodyRobinImpedance, pos: [f64; 3], vel: [f64; 3]) -> [f64; 3] {
    let c_psd = project_negative_semidefinite_3x3(imp.c_f);
    let dx = sub3(pos, imp.pos_0);
    let dv = sub3(vel, imp.vel_0);
    add3(imp.force_0, add3(mat3_mul_vec(&imp.k_f, dx), mat3_mul_vec(&c_psd, dv)))
}

/// Evaluates the linearized Robin body rotational torque `[N*m]` with passive
/// negative semi-definite damping (`C_rot <= 0`).
#[inline]
pub fn eval_body_robin_torque(imp: &BodyRobinImpedance, quat: [f64; 4], omega: [f64; 3]) -> [f64; 3] {
    let c_psd = project_negative_semidefinite_3x3(imp.c_rot);
    let dphi = small_angle_rotation_error(quat, imp.quat_0);
    let dw = sub3(omega, imp.omega_0);
    add3(imp.torque_0, add3(mat3_mul_vec(&imp.k_rot, dphi), mat3_mul_vec(&c_psd, dw)))
}

/// Evaluates the linearized Robin 1D shaft torque `[N*m]` with dissipative
/// torsional damping `min(c_omega, 0) <= 0`.
#[inline]
pub fn eval_shaft_robin_torque(imp: &ShaftRobinImpedance, theta: f64, omega: f64) -> f64 {
    let c_diss = clean_f64(imp.c_omega).min(0.0);
    clean_f64(imp.torque_0)
        + clean_f64(imp.k_theta) * clean_f64(theta - imp.theta_0)
        + c_diss * clean_f64(omega - imp.omega_0)
}

/// Evaluates the linearized thermal Robin boundary heat rate `[W]` into the wall.
#[inline]
pub fn eval_thermal_robin_heat(imp: &ThermalRobinImpedance, wall_temp: f64) -> f64 {
    let h = clean_f64(imp.h_conv).max(0.0);
    if !wall_temp.is_finite() {
        return clean_f64(imp.q_0);
    }
    if imp.wall_temp_0.is_finite() && imp.wall_temp_0 > 0.0 {
        clean_f64(imp.q_0) - h * (wall_temp - imp.wall_temp_0)
    } else if imp.t_fluid.is_finite() && imp.t_fluid > 0.0 {
        h * (imp.t_fluid - wall_temp)
    } else {
        clean_f64(imp.q_0)
    }
}

/// Stabilized applied wrench for one rigid body after energy-tank passivity filtering.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TankBodyWrench {
    pub body_id: i32,
    pub force: [f64; 3],
    pub torque: [f64; 3],
    pub alpha_pass: f64,
    pub delta_power: f64,
}

/// Stabilized fast-step forces/torques/heat rates produced by [`PassivityTank::eval_slot_and_update`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StabilizedSlowOutputs {
    pub bodies: Vec<TankBodyWrench>,
    /// `(shaft_id, torque [N*m])`
    pub shafts: Vec<(i32, f64)>,
    /// `(ext_index, q_into_wall [W])`
    pub thermal_heat_w: Vec<(usize, f64)>,
    pub alpha_pass: f64,
    pub delta_power_w: f64,
    pub age_s: f64,
    pub e_tank_j: f64,
}

/// Passivity-preserving energy tank for asynchronous co-simulation
/// (Sadjina et al. 2017; Busch 2019).
///
/// Decomposes each degree of freedom's Robin force into a strictly dissipative
/// velocity damping term `C_psd * v` (preserved unconditionally even when stale)
/// and an extrapolated offset/stiffness term `K_f * (x - x_0) - C_psd * v_0`
/// gated by `alpha_pass in [0, 1]`.
#[derive(Clone, Debug)]
pub struct PassivityTank {
    /// Current tank energy `[J]`, bounded in `[0, e_max]`.
    pub e_tank: f64,
    /// Tank capacity `[J]`.
    pub e_max: f64,
    /// Staleness cutoff `[s]` at which extrapolation vanishes cleanly.
    pub max_stale_s: f64,
    pub last_alpha_pass: f64,
    pub last_delta_power: f64,
    pub total_extrap_energy_in: f64,
    pub total_dissipated_energy: f64,
    pub clamp_events: u64,
}

impl Default for PassivityTank {
    fn default() -> Self {
        Self::new(0.25, 2.0, 0.05)
    }
}

impl PassivityTank {
    /// Creates an energy tank with initial energy `e_init [J]`, maximum capacity
    /// `e_max [J]`, and staleness horizon `max_stale_s [s]`.
    pub fn new(e_init: f64, e_max: f64, max_stale_s: f64) -> Self {
        let cap = e_max.max(0.0);
        let stale = max_stale_s.max(1e-6);
        Self {
            e_tank: e_init.clamp(0.0, cap),
            e_max: cap,
            max_stale_s: stale,
            last_alpha_pass: 1.0,
            last_delta_power: 0.0,
            total_extrap_energy_in: 0.0,
            total_dissipated_energy: 0.0,
            clamp_events: 0,
        }
    }

    /// Resets stored energy and cumulative diagnostics cleanly (e.g., on `RtCmd::Reset`).
    pub fn reset(&mut self, e_init: f64) {
        self.e_tank = e_init.clamp(0.0, self.e_max);
        self.last_alpha_pass = 1.0;
        self.last_delta_power = 0.0;
        self.total_extrap_energy_in = 0.0;
        self.total_dissipated_energy = 0.0;
        self.clamp_events = 0;
    }

    /// Smooth C1 taper from `1.0` at `age <= 0.5 * max_stale_s` down to `0.0` at `age >= max_stale_s`.
    #[inline]
    pub fn stale_gain(&self, age: f64) -> f64 {
        if !age.is_finite() || age <= 0.5 * self.max_stale_s {
            return 1.0;
        }
        if age >= self.max_stale_s {
            return 0.0;
        }
        let s = (age - 0.5 * self.max_stale_s) / (0.5 * self.max_stale_s);
        1.0 - (3.0 * s * s - 2.0 * s * s * s)
    }

    #[inline]
    fn compute_alpha(&self, p_extrap: f64, p_diss: f64, age: f64, dt: f64) -> f64 {
        let alpha_stale = self.stale_gain(age);
        let alpha_tank = if p_extrap > 1e-15 && dt > 0.0 && dt.is_finite() {
            let budget_power = self.e_tank / dt - p_diss;
            (budget_power / p_extrap).clamp(0.0, 1.0)
        } else {
            1.0
        };
        alpha_stale.min(alpha_tank)
    }

    #[inline]
    fn commit_energy(&mut self, delta_p: f64, alpha_pass: f64, p_extrap: f64, age: f64, dt: f64) {
        if dt > 0.0 && dt.is_finite() && delta_p.is_finite() {
            self.e_tank = (self.e_tank - delta_p * dt).clamp(0.0, self.e_max);
            if delta_p > 0.0 {
                self.total_extrap_energy_in += delta_p * dt;
            } else {
                self.total_dissipated_energy += -delta_p * dt;
            }
        }
        if alpha_pass < 1.0 - 1e-12 && (p_extrap > 1e-15 || age > 0.5 * self.max_stale_s) {
            self.clamp_events += 1;
        }
        self.last_alpha_pass = alpha_pass;
        self.last_delta_power = delta_p;
    }

    /// Evaluates a single rigid body's stabilized Robin wrench and updates `e_tank`.
    pub fn eval_body_and_update(
        &mut self,
        imp: &BodyRobinImpedance,
        state: &FastBodyState,
        age: f64,
        dt: f64,
    ) -> TankBodyWrench {
        let cf_psd = project_negative_semidefinite_3x3(imp.c_f);
        let cr_psd = project_negative_semidefinite_3x3(imp.c_rot);

        let f_diss = mat3_mul_vec(&cf_psd, state.vel);
        let f_extrap = sub3(
            mat3_mul_vec(&imp.k_f, sub3(state.pos, imp.pos_0)),
            mat3_mul_vec(&cf_psd, imp.vel_0),
        );

        let t_diss = mat3_mul_vec(&cr_psd, state.omega);
        let t_extrap = sub3(
            mat3_mul_vec(&imp.k_rot, small_angle_rotation_error(state.quat, imp.quat_0)),
            mat3_mul_vec(&cr_psd, imp.omega_0),
        );

        let p_diss = dot3(f_diss, state.vel) + dot3(t_diss, state.omega);
        let p_extrap = dot3(f_extrap, state.vel) + dot3(t_extrap, state.omega);

        let alpha_pass = self.compute_alpha(p_extrap, p_diss, age, dt);
        let force = add3(imp.force_0, add3(scale3(f_extrap, alpha_pass), f_diss));
        let torque = add3(imp.torque_0, add3(scale3(t_extrap, alpha_pass), t_diss));
        let delta_p = dot3(sub3(force, imp.force_0), state.vel)
            + dot3(sub3(torque, imp.torque_0), state.omega);

        self.commit_energy(delta_p, alpha_pass, p_extrap, age, dt);
        TankBodyWrench {
            body_id: imp.body_id,
            force,
            torque,
            alpha_pass,
            delta_power: delta_p,
        }
    }

    /// Evaluates all bodies, shafts, and thermal Robin boundaries in `slot` against
    /// `state` with one shared energy tank over fast step `dt`.
    pub fn eval_slot_and_update(
        &mut self,
        slot: &SlowImpedanceSlot,
        state: &FastStateSlot,
        t_fast: f64,
        dt: f64,
    ) -> StabilizedSlowOutputs {
        let age = slot.age(t_fast);

        struct BodyWork {
            id: i32,
            f0: [f64; 3],
            f_extrap: [f64; 3],
            f_diss: [f64; 3],
            t0: [f64; 3],
            t_extrap: [f64; 3],
            t_diss: [f64; 3],
            v: [f64; 3],
            w: [f64; 3],
        }
        struct ShaftWork {
            id: i32,
            t0: f64,
            t_extrap: f64,
            t_diss: f64,
            w: f64,
        }

        let mut p_diss = 0.0f64;
        let mut p_extrap = 0.0f64;
        let mut body_terms = Vec::with_capacity(slot.bodies.len());
        let mut shaft_terms = Vec::with_capacity(slot.shafts.len());

        for imp in &slot.bodies {
            let Some(st) = state.bodies.iter().find(|b| b.body_id == imp.body_id) else {
                continue;
            };
            let cf_psd = project_negative_semidefinite_3x3(imp.c_f);
            let cr_psd = project_negative_semidefinite_3x3(imp.c_rot);
            let f_diss = mat3_mul_vec(&cf_psd, st.vel);
            let f_extrap = sub3(
                mat3_mul_vec(&imp.k_f, sub3(st.pos, imp.pos_0)),
                mat3_mul_vec(&cf_psd, imp.vel_0),
            );
            let t_diss = mat3_mul_vec(&cr_psd, st.omega);
            let t_extrap = sub3(
                mat3_mul_vec(&imp.k_rot, small_angle_rotation_error(st.quat, imp.quat_0)),
                mat3_mul_vec(&cr_psd, imp.omega_0),
            );
            p_diss += dot3(f_diss, st.vel) + dot3(t_diss, st.omega);
            p_extrap += dot3(f_extrap, st.vel) + dot3(t_extrap, st.omega);
            body_terms.push(BodyWork {
                id: imp.body_id,
                f0: imp.force_0,
                f_extrap,
                f_diss,
                t0: imp.torque_0,
                t_extrap,
                t_diss,
                v: st.vel,
                w: st.omega,
            });
        }

        for imp in &slot.shafts {
            let Some(st) = state.shafts.iter().find(|s| s.shaft_id == imp.shaft_id) else {
                continue;
            };
            let c_psd = clean_f64(imp.c_omega).min(0.0);
            let t_diss = c_psd * st.omega;
            let t_extrap = clean_f64(imp.k_theta) * clean_f64(st.theta - imp.theta_0)
                - c_psd * clean_f64(imp.omega_0);
            p_diss += t_diss * st.omega;
            p_extrap += t_extrap * st.omega;
            shaft_terms.push(ShaftWork {
                id: imp.shaft_id,
                t0: clean_f64(imp.torque_0),
                t_extrap,
                t_diss,
                w: st.omega,
            });
        }

        let alpha_pass = self.compute_alpha(p_extrap, p_diss, age, dt);
        let mut delta_p = 0.0f64;

        let bodies = body_terms
            .into_iter()
            .map(|bw| {
                let force = add3(bw.f0, add3(scale3(bw.f_extrap, alpha_pass), bw.f_diss));
                let torque = add3(bw.t0, add3(scale3(bw.t_extrap, alpha_pass), bw.t_diss));
                let dp_b = dot3(sub3(force, bw.f0), bw.v) + dot3(sub3(torque, bw.t0), bw.w);
                delta_p += dp_b;
                TankBodyWrench {
                    body_id: bw.id,
                    force,
                    torque,
                    alpha_pass,
                    delta_power: dp_b,
                }
            })
            .collect();

        let shafts = shaft_terms
            .into_iter()
            .map(|sw| {
                let tq = sw.t0 + alpha_pass * sw.t_extrap + sw.t_diss;
                delta_p += (tq - sw.t0) * sw.w;
                (sw.id, tq)
            })
            .collect();

        let thermal_heat_w = slot
            .thermal
            .iter()
            .map(|th| {
                let tw = state
                    .thermal_walls
                    .iter()
                    .find(|w| w.ext_index == th.ext_index)
                    .map_or(th.wall_temp_0, |w| w.wall_temp);
                (th.ext_index, eval_thermal_robin_heat(th, tw))
            })
            .collect();

        self.commit_energy(delta_p, alpha_pass, p_extrap, age, dt);
        StabilizedSlowOutputs {
            bodies,
            shafts,
            thermal_heat_w,
            alpha_pass,
            delta_power_w: delta_p,
            age_s: age,
            e_tank_j: self.e_tank,
        }
    }
}

/// Specific reason why asynchronous slow-domain background offloading was declined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsyncSlowIneligibilityReason {
    NoSlowDomain,
    HighAddedMassFsi,
    StrongFsiIterations,
    TightAcousticCoupling,
    CoupledGasOrFlexSlow,
    RequiresLiveSimFfi,
}

impl AsyncSlowIneligibilityReason {
    pub fn label(self) -> &'static str {
        match self {
            Self::NoSlowDomain => "no CFD or SPH slow domain present",
            Self::HighAddedMassFsi => "high added-mass FSI (max_applied_r0 >= 0.8)",
            Self::StrongFsiIterations => "strong partitioned FSI coupling (fsi_iter > 1)",
            Self::TightAcousticCoupling => "tight acoustic / WBM coupling present",
            Self::CoupledGasOrFlexSlow => "coupled gas network or deformable FE/MP solid with slow fluid",
            Self::RequiresLiveSimFfi => {
                "slow domain shares live Chrono body/shaft/thermal FFI handles on fast loop"
            }
        }
    }
}

/// Safety eligibility gate for moving slow domains (`CfdRt` / `SphRt`) onto `omp-rt-slow`.
#[derive(Clone, Debug, PartialEq)]
pub struct AsyncSlowEligibility {
    pub eligible: bool,
    pub max_applied_r0: f64,
    pub fsi_iter: usize,
    pub reasons: Vec<AsyncSlowIneligibilityReason>,
    pub summary: String,
}

impl AsyncSlowEligibility {
    /// Added-mass threshold above which staggered/async explicit FSI becomes unstable.
    pub const MAX_SAFE_R0: f64 = 0.8;

    /// Evaluates asynchronous offload eligibility from explicit coupling flags.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_params(
        has_cfd: bool,
        has_sph: bool,
        max_applied_r0: f64,
        fsi_iter: usize,
        has_strong_cfd_coupling: bool,
        has_tight_acoustics: bool,
        has_gas_or_flex_slow: bool,
        requires_live_sim_ffi: bool,
    ) -> Self {
        let mut reasons = Vec::new();
        if !has_cfd && !has_sph {
            reasons.push(AsyncSlowIneligibilityReason::NoSlowDomain);
        }
        if max_applied_r0 >= Self::MAX_SAFE_R0 {
            reasons.push(AsyncSlowIneligibilityReason::HighAddedMassFsi);
        }
        if fsi_iter > 1 || has_strong_cfd_coupling {
            reasons.push(AsyncSlowIneligibilityReason::StrongFsiIterations);
        }
        if has_tight_acoustics {
            reasons.push(AsyncSlowIneligibilityReason::TightAcousticCoupling);
        }
        if has_gas_or_flex_slow {
            reasons.push(AsyncSlowIneligibilityReason::CoupledGasOrFlexSlow);
        }
        if requires_live_sim_ffi {
            reasons.push(AsyncSlowIneligibilityReason::RequiresLiveSimFfi);
        }

        let eligible = reasons.is_empty();
        let summary = if eligible {
            format!(
                "eligible for omp-rt-slow lock-free worker (max_r0={max_applied_r0:.3} < {:.1}, fsi_iter={fsi_iter})",
                Self::MAX_SAFE_R0
            )
        } else {
            let joined: Vec<&str> = reasons.iter().map(|r| r.label()).collect();
            format!(
                "synchronous/pipelined fallback active (max_r0={max_applied_r0:.3}, fsi_iter={fsi_iter}): {}",
                joined.join("; ")
            )
        };

        Self {
            eligible,
            max_applied_r0,
            fsi_iter,
            reasons,
            summary,
        }
    }

    /// Assesses eligibility for an assembled [`Built`] and resolved [`Project`].
    pub fn assess_built(b: &Built, proj: &Project) -> Self {
        let has_cfd = b.cfd.is_some();
        let has_sph = b.sph.is_some();
        let max_applied_r0 = b.cfd.as_ref().map_or(0.0, |c| c.max_added_mass_ratio());
        let has_strong_cfd = b
            .cfd
            .as_ref()
            .is_some_and(|c| c.strong() || c.has_strong_coupling());

        let mut fsi_iter: usize = 1;
        for comp in &proj.components {
            if matches!(comp.kind.as_str(), "cfd_domain" | "sph_domain")
                && let Some(Value::Int(n)) = comp.params.get("fsi_iter")
            {
                fsi_iter = fsi_iter.max((*n).max(1) as usize);
            }
        }

        let has_tight_acoustics = proj.components.iter().any(|c| {
            c.kind.starts_with("wbm")
                || c.kind.starts_with("acoust")
                || c.kind.starts_with("vibroacoustic")
        }) || ((has_cfd || has_sph)
            && proj.connections.iter().any(|conn| {
                conn.a.interface == "acoustic" || conn.b.interface == "acoustic"
            }));

        let has_gas_or_flex_slow = (has_cfd && b.gas.is_some())
            || ((has_cfd || has_sph)
                && (!b.mp_solids.is_empty() || !b.stress_parts.is_empty() || b.vbd.is_some()))
            || b.hydro.is_some();

        let requires_live_sim_ffi = detect_live_sim_or_thermal_ffi(b, proj);

        Self::evaluate_params(
            has_cfd,
            has_sph,
            max_applied_r0,
            fsi_iter,
            has_strong_cfd,
            has_tight_acoustics,
            has_gas_or_flex_slow,
            requires_live_sim_ffi,
        )
    }
}

fn detect_live_sim_or_thermal_ffi(b: &Built, proj: &Project) -> bool {
    if b.cfd.is_none() && b.sph.is_none() {
        return false;
    }
    if b.sensors.is_some() || !b.terrains.is_empty() {
        return true;
    }

    let kind_of = |id: u32| proj.comp(id).map(|c| c.kind.as_str());
    let is_cfd_or_sph = |k: &str| k.starts_with("cfd_") || k.starts_with("sph_");

    for conn in &proj.connections {
        let Some(ka) = kind_of(conn.a.comp) else { continue };
        let Some(kb) = kind_of(conn.b.comp) else { continue };
        if !is_cfd_or_sph(ka) && !is_cfd_or_sph(kb) {
            continue;
        }
        // Particle clouds wired into CFD read/deposit forces directly via Chrono bodies/FFI.
        if ka == "particle_cloud" || kb == "particle_cloud" {
            return true;
        }
        // Any fluid member wired to a Chrono body, FE part, shaft, follow body, or thermal network
        // currently reads `&mut Sim` / `&mut ThermalRt` inside CfdRt::step / SphRt::step.
        let involves_live_iface = |k: &str, iface: &str| {
            is_cfd_or_sph(k)
                && matches!(
                    iface,
                    "body" | "fe" | "shaft" | "mount" | "follow" | "heat" | "gas"
                )
        };
        if involves_live_iface(ka, &conn.a.interface)
            || involves_live_iface(kb, &conn.b.interface)
        {
            return true;
        }
    }

    // `heat_ext` components attached directly to thermal boundaries also expect thermal runtime coupling.
    if b.thermal.is_some()
        && proj
            .components
            .iter()
            .any(|c| matches!(c.kind.as_str(), "cfd_domain" | "sph_domain"))
    {
        for c in &proj.components {
            if c.kind == "cfd_domain"
                && let Some(Value::Bool(true)) = c.params.get("thermal")
                && proj.components.iter().any(|o| matches!(o.kind.as_str(), "cfd_body" | "cfd_inlet"))
            {
                return true;
            }
        }
    }

    false
}

/// Abstract slow-domain execution unit executed on `omp-rt-slow`.
///
/// Primarily implemented by [`CfdSphSlowDriver`] wrapping real `CfdRt` / `SphRt`
/// solvers; custom drivers enable unit-testing closed-loop async impedance exchange.
pub trait SlowDomainDriver: Send {
    fn step_slow(
        &mut self,
        fast_state: &FastStateSlot,
        dt_slow: f64,
        out_slot: &mut SlowImpedanceSlot,
    ) -> Result<(), String>;

    fn on_reset(&mut self, t0: f64);

    fn reclaim(self: Box<Self>, _b: &mut Built) {}
}

/// Real CFD / SPH slow-domain driver executing on `omp-rt-slow`.
pub struct CfdSphSlowDriver {
    pub cfd: Option<CfdRt>,
    pub sph: Option<SphRt>,
    sim: Sim,
    t_slow: f64,
    dt_slow: f64,
    applied_live: BTreeMap<(bool, String, String), Option<f64>>,
}

impl CfdSphSlowDriver {
    pub fn new(cfd: Option<CfdRt>, sph: Option<SphRt>, dt_slow: f64, t0: f64) -> Self {
        let mut sim = Sim::inert();
        if t0 != 0.0 {
            let _ = sim.step(t0);
        }
        Self {
            cfd,
            sph,
            sim,
            t_slow: t0,
            dt_slow: dt_slow.max(1e-6),
            applied_live: BTreeMap::new(),
        }
    }

    fn apply_live_diffs(&mut self, fast_state: &FastStateSlot) {
        for lc in &fast_state.live_controls {
            let is_cfd = lc.target == SlowLiveTarget::Cfd;
            let key = (is_cfd, lc.comp.clone(), lc.key.clone());
            if self.applied_live.get(&key) == Some(&lc.manual_val) {
                continue;
            }
            if is_cfd {
                if let Some(c) = self.cfd.as_mut() {
                    c.set_live(&lc.comp, &lc.key, lc.manual_val);
                }
            } else if let Some(s) = self.sph.as_mut() {
                s.set_live(&lc.comp, &lc.key, lc.manual_val);
            }
            self.applied_live.insert(key, lc.manual_val);
        }
    }
}

impl SlowDomainDriver for CfdSphSlowDriver {
    fn step_slow(
        &mut self,
        fast_state: &FastStateSlot,
        _dt_slow: f64,
        out_slot: &mut SlowImpedanceSlot,
    ) -> Result<(), String> {
        self.apply_live_diffs(fast_state);
        let dt = self.dt_slow.max(fast_state.dt_fast.max(1e-6));
        let t0 = self.t_slow;

        let t_wall = Instant::now();
        if let Some(cfd) = self.cfd.as_mut() {
            cfd.step(&mut self.sim, None, None, t0, dt)?;
        }
        if let Some(sph) = self.sph.as_mut() {
            sph.step(&mut self.sim, None, t0, dt)?;
        }
        let _ = self.sim.step(dt);
        self.t_slow += dt;

        let elapsed_s = t_wall.elapsed().as_secs_f64();
        out_slot.t_slow = self.t_slow;
        out_slot.slow_step_ms = elapsed_s * 1000.0;
        out_slot.slow_hz = if elapsed_s > 1e-6 {
            (1.0 / elapsed_s).clamp(0.1, 10_000.0)
        } else {
            out_slot.slow_hz
        };
        out_slot.bodies.clear();
        out_slot.shafts.clear();
        out_slot.thermal.clear();
        out_slot.cfd_out.clear();
        if let Some(cfd) = self.cfd.as_ref() {
            out_slot.cfd_out.extend_from_slice(&cfd.out);
            out_slot.cfd_conv_stats = cfd.convergence_stats();
        } else {
            out_slot.cfd_conv_stats = (0.0, 0.0, 0.0);
        }
        out_slot.sph_out.clear();
        if let Some(sph) = self.sph.as_ref() {
            out_slot.sph_out.extend_from_slice(&sph.out);
        }
        out_slot.last_error = None;
        Ok(())
    }

    fn on_reset(&mut self, t0: f64) {
        self.t_slow = t0;
        self.applied_live.clear();
    }

    fn reclaim(self: Box<Self>, b: &mut Built) {
        if self.cfd.is_some() {
            b.cfd = self.cfd;
        }
        if self.sph.is_some() {
            b.sph = self.sph;
        }
    }
}

struct WorkerControl {
    stop: AtomicBool,
    paused: AtomicBool,
    reset_epoch: AtomicU64,
    completed_steps: AtomicU64,
}

/// Real-time coordinator managing the `omp-rt-slow` worker thread, wait-free
/// mailboxes, and [`PassivityTank`].
pub struct AsyncSlowCoordinator {
    fast_tx: TripleProducer<FastStateSlot>,
    slow_rx: TripleConsumer<SlowImpedanceSlot>,
    last_fast_state: FastStateSlot,
    ctrl: Arc<WorkerControl>,
    join: Option<JoinHandle<Box<dyn SlowDomainDriver>>>,
    tank: PassivityTank,
    fast_seq: u64,
    dt_slow: f64,
    has_cfd: bool,
    has_sph: bool,
    eligibility: AsyncSlowEligibility,
    last_stabilized: StabilizedSlowOutputs,
}

impl AsyncSlowCoordinator {
    /// Spawns `omp-rt-slow` with a generic [`SlowDomainDriver`].
    pub fn spawn_driver(
        mut driver: Box<dyn SlowDomainDriver>,
        dt_slow: f64,
        initial_slow: SlowImpedanceSlot,
        has_cfd: bool,
        has_sph: bool,
        eligibility: AsyncSlowEligibility,
    ) -> Result<Self, String> {
        let dt_slow = dt_slow.max(1e-6);
        let initial_t_slow = initial_slow.t_slow;
        let (fast_tx, mut fast_rx) = TripleBuffer::<FastStateSlot>::split_default();
        let (mut slow_tx, slow_rx) = TripleBuffer::<SlowImpedanceSlot>::with_initial(initial_slow);

        let ctrl = Arc::new(WorkerControl {
            stop: AtomicBool::new(false),
            paused: AtomicBool::new(false),
            reset_epoch: AtomicU64::new(0),
            completed_steps: AtomicU64::new(0),
        });
        let w_ctrl = Arc::clone(&ctrl);

        let join = thread::Builder::new()
            .name("omp-rt-slow".into())
            .stack_size(16 << 20)
            .spawn(move || {
                let mut local_epoch = 0u64;
                let mut slow_seq = 0u64;
                let mut t_slow_cur = initial_t_slow;
                let mut last_step_instant = Instant::now();
                let target_period = Duration::from_secs_f64(dt_slow.clamp(0.001, 0.25));

                while !w_ctrl.stop.load(Ordering::Acquire) {
                    let cur_epoch = w_ctrl.reset_epoch.load(Ordering::Acquire);
                    if cur_epoch != local_epoch {
                        local_epoch = cur_epoch;
                        t_slow_cur = 0.0;
                        driver.on_reset(0.0);
                    }

                    if w_ctrl.paused.load(Ordering::Acquire) {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }

                    fast_rx.consume_latest();
                    let fast_snap = fast_rx.read().clone();
                    // Do not outrun the fast simulation time when fast loop is steady/idle.
                    if fast_snap.seq == 0 && fast_snap.t_fast == 0.0 && t_slow_cur > dt_slow {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }
                    if t_slow_cur > fast_snap.t_fast + dt_slow {
                        thread::sleep(Duration::from_millis(1));
                        continue;
                    }

                    slow_seq = slow_seq.wrapping_add(1);
                    let elapsed = last_step_instant.elapsed().as_secs_f64();
                    last_step_instant = Instant::now();
                    let step_err = {
                        let slot = slow_tx.write_slot_mut();
                        slot.seq = slow_seq;
                        if elapsed > 1e-6 {
                            slot.slow_hz = (1.0 / elapsed).clamp(0.1, 10_000.0);
                        }
                        let res = driver.step_slow(&fast_snap, dt_slow, slot);
                        if res.is_ok() {
                            t_slow_cur = slot.t_slow;
                        }
                        res
                    };
                    if let Err(err) = step_err {
                        slow_tx.write_slot_mut().last_error = Some(err);
                    }
                    slow_tx.commit();
                    w_ctrl.completed_steps.fetch_add(1, Ordering::Release);

                    let spent = last_step_instant.elapsed();
                    if spent < target_period {
                        thread::sleep((target_period - spent).min(Duration::from_millis(5)));
                    }
                }
                driver
            })
            .map_err(|e| format!("failed to spawn omp-rt-slow worker: {e}"))?;

        Ok(Self {
            fast_tx,
            slow_rx,
            last_fast_state: FastStateSlot::default(),
            ctrl,
            join: Some(join),
            tank: PassivityTank::default(),
            fast_seq: 0,
            dt_slow,
            has_cfd,
            has_sph,
            eligibility,
            last_stabilized: StabilizedSlowOutputs::default(),
        })
    }

    /// Moves qualifying `CfdRt` / `SphRt` out of `b` onto a dedicated `omp-rt-slow` worker.
    pub fn try_attach(b: &mut Built, proj: &Project, dt_fast: f64) -> Result<Option<Self>, String> {
        let elig = AsyncSlowEligibility::assess_built(b, proj);
        if !elig.eligible {
            return Ok(None);
        }

        let has_cfd = b.cfd.is_some();
        let has_sph = b.sph.is_some();
        let initial_slow = SlowImpedanceSlot {
            t_slow: b.sim.time(),
            cfd_out: b.cfd.as_ref().map_or_else(Vec::new, |c| c.out.clone()),
            sph_out: b.sph.as_ref().map_or_else(Vec::new, |s| s.out.clone()),
            cfd_conv_stats: b.cfd.as_ref().map_or((0.0, 0.0, 0.0), |c| c.convergence_stats()),
            ..SlowImpedanceSlot::default()
        };

        let dt_slow = b
            .substeps
            .cfd_dt
            .max(b.substeps.sph_dt)
            .max(dt_fast * 4.0)
            .max(0.01);
        let cfd = b.cfd.take();
        let sph = b.sph.take();
        let driver = Box::new(CfdSphSlowDriver::new(cfd, sph, dt_slow, b.sim.time()));
        let coord = Self::spawn_driver(driver, dt_slow, initial_slow, has_cfd, has_sph, elig)?;
        Ok(Some(coord))
    }

    #[inline]
    pub fn eligibility(&self) -> &AsyncSlowEligibility {
        &self.eligibility
    }

    #[inline]
    pub fn dt_slow(&self) -> f64 {
        self.dt_slow
    }

    #[inline]
    pub fn completed_slow_steps(&self) -> u64 {
        self.ctrl.completed_steps.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_paused(&self, paused: bool) {
        self.ctrl.paused.store(paused, Ordering::Release);
    }

    /// Signals the background worker to reset its slow state epoch and resets tank energy.
    pub fn signal_reset(&mut self, e_init: Option<f64>) {
        self.fast_seq = 0;
        self.ctrl.reset_epoch.fetch_add(1, Ordering::Release);
        if let Some(e) = e_init {
            self.tank.reset(e);
        }
    }

    #[inline]
    pub fn tank(&self) -> &PassivityTank {
        &self.tank
    }

    /// Non-blockingly publishes the latest fast state snapshot.
    pub fn publish_fast_state(&mut self, fill: impl FnOnce(&mut FastStateSlot)) {
        self.fast_seq = self.fast_seq.wrapping_add(1);
        let seq = self.fast_seq;
        let last_fast = &mut self.last_fast_state;
        self.fast_tx.publish_with(|slot| {
            slot.seq = seq;
            fill(slot);
            last_fast.clone_from(slot);
        });
    }

    /// Non-blockingly consumes the newest slow impedance snapshot, evaluates it
    /// through [`PassivityTank`] against the latest published fast state, and updates tank state.
    pub fn pull_and_stabilize(&mut self, t_fast: f64, dt_fast: f64) -> &StabilizedSlowOutputs {
        self.slow_rx.consume_latest();
        let slot = self.slow_rx.read();
        self.last_stabilized = self
            .tank
            .eval_slot_and_update(slot, &self.last_fast_state, t_fast, dt_fast);
        &self.last_stabilized
    }

    /// Publishes fast state via `fill` and immediately pulls & stabilizes slow impedance outputs.
    pub fn exchange_fast_tick(
        &mut self,
        t_fast: f64,
        dt_fast: f64,
        fill: impl FnOnce(&mut FastStateSlot),
    ) -> (&SlowImpedanceSlot, &StabilizedSlowOutputs) {
        self.fast_seq = self.fast_seq.wrapping_add(1);
        let seq = self.fast_seq;
        let last_fast = &mut self.last_fast_state;
        self.fast_tx.publish_with(|slot| {
            slot.seq = seq;
            slot.t_fast = t_fast;
            slot.dt_fast = dt_fast;
            fill(slot);
            last_fast.clone_from(slot);
        });
        self.slow_rx.consume_latest();
        let imp = self.slow_rx.read();
        self.last_stabilized = self
            .tank
            .eval_slot_and_update(imp, &self.last_fast_state, t_fast, dt_fast);
        (imp, &self.last_stabilized)
    }

    /// Evaluates the latest consumed [`SlowImpedanceSlot`] against an explicitly provided `fast_state`.
    pub fn pull_and_stabilize_with(
        &mut self,
        fast_state: &FastStateSlot,
    ) -> (&SlowImpedanceSlot, &StabilizedSlowOutputs) {
        self.slow_rx.consume_latest();
        let imp = self.slow_rx.read();
        self.last_stabilized =
            self.tank
                .eval_slot_and_update(imp, fast_state, fast_state.t_fast, fast_state.dt_fast);
        (imp, &self.last_stabilized)
    }

    /// Latest slow snapshot outputs (`cfd_out`, `sph_out`, `cfd_conv_stats`) for channel sampling & frames.
    #[inline]
    pub fn latest_outputs(&mut self) -> (&[f64], &[f64], (f64, f64, f64)) {
        self.slow_rx.consume_latest();
        let s = self.slow_rx.read();
        (
            if self.has_cfd { &s.cfd_out } else { &[] },
            if self.has_sph { &s.sph_out } else { &[] },
            s.cfd_conv_stats,
        )
    }

    /// Latest slow snapshot metadata.
    #[inline]
    pub fn latest_slow_slot(&mut self) -> &SlowImpedanceSlot {
        self.slow_rx.consume_latest();
        self.slow_rx.read()
    }

    /// Cleanly stops `omp-rt-slow`, joins the worker thread, and returns owned slow domains to `b`.
    pub fn shutdown_and_reclaim(&mut self, b: &mut Built) {
        self.ctrl.stop.store(true, Ordering::Release);
        if let Some(handle) = self.join.take()
            && let Ok(driver) = handle.join()
        {
            driver.reclaim(b);
        }
    }
}

impl Drop for AsyncSlowCoordinator {
    fn drop(&mut self) {
        self.ctrl.stop.store(true, Ordering::Release);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[test]
    fn robin_impedance_damping_is_passive_and_tracks_steady_force() {
        // Construct a non-symmetric matrix with positive eigenvalues; projection
        // must symmetrize and clamp eigenvalues <= 0 so v^T C_psd v <= 0 always.
        let c_bad = [
            [14.0, 5.0, -3.0],
            [-1.0, -6.0, 2.0],
            [4.0, -1.0, 3.0],
        ];
        let c_psd = project_negative_semidefinite_3x3(c_bad);

        // Verify symmetry and negative semi-definiteness across probe directions.
        for i in 0..3 {
            for j in 0..3 {
                assert!((c_psd[i][j] - c_psd[j][i]).abs() < 1e-12);
            }
        }
        for k in 0..200 {
            let a = (k as f64) * 0.37;
            let v = [a.cos(), (1.7 * a).sin(), (2.3 * a).cos() - 0.3];
            let pv = dot(v, mat3_mul_vec(&c_psd, v));
            assert!(pv <= 1e-11, "expected passive damping power <= 0, got {pv}");
        }

        // At reference state (pos_0, vel_0), Robin force must equal force_0 exactly.
        let imp = BodyRobinImpedance {
            body_id: 1,
            pos_0: [1.5, -0.25, 0.4],
            quat_0: [1.0, 0.0, 0.0, 0.0],
            vel_0: [3.0, -1.0, 0.5],
            omega_0: [0.0, 0.2, -0.4],
            force_0: [42.5, -8.25, 3.75],
            k_f: [[-120.0, 0.0, 0.0], [0.0, -90.0, 0.0], [0.0, 0.0, -60.0]],
            c_f: [[-18.0, 0.0, 0.0], [0.0, -14.0, 0.0], [0.0, 0.0, -10.0]],
            torque_0: [1.2, -0.5, 2.4],
            k_rot: [[-5.0, 0.0, 0.0], [0.0, -5.0, 0.0], [0.0, 0.0, -5.0]],
            c_rot: [[-1.5, 0.0, 0.0], [0.0, -1.5, 0.0], [0.0, 0.0, -1.5]],
        };
        let f_steady = eval_body_robin_force(&imp, imp.pos_0, imp.vel_0);
        let t_steady = eval_body_robin_torque(&imp, imp.quat_0, imp.omega_0);
        for ax in 0..3 {
            assert!((f_steady[ax] - imp.force_0[ax]).abs() < 1e-12);
            assert!((t_steady[ax] - imp.torque_0[ax]).abs() < 1e-12);
        }

        // Incremental displacement + velocity response matches F0 + Kf*dx + Cf*dv.
        let f_pert = eval_body_robin_force(&imp, [1.6, -0.25, 0.4], [3.5, -1.0, 0.5]);
        assert!((f_pert[0] - (42.5 - 12.0 - 9.0)).abs() < 1e-11);
    }

    #[test]
    fn passivity_tank_clamps_energy_injection_under_stale_extrapolation() {
        // 1D oscillator m=1 kg, k_m=100 N/m, initial x=0.1 m -> E0 = 0.5 J.
        // Simulate a 400 ms slow stall with adversarial positive-feedback Kf = +160 N/m
        // and stale velocity reference v0 = -2 m/s, comparing unstabilized vs PassivityTank.
        let m = 1.0f64;
        let k_m = 100.0f64;
        let dt = 0.001f64;
        let k_bad = [[160.0, 0.0, 0.0], [0.0; 3], [0.0; 3]];
        let c_phys = [[-6.0, 0.0, 0.0], [0.0; 3], [0.0; 3]];
        let imp_stall = BodyRobinImpedance {
            body_id: 0,
            pos_0: [0.0; 3],
            quat_0: [1.0, 0.0, 0.0, 0.0],
            vel_0: [-2.0, 0.0, 0.0],
            omega_0: [0.0; 3],
            force_0: [0.0; 3],
            k_f: k_bad,
            c_f: c_phys,
            torque_0: [0.0; 3],
            k_rot: [[0.0; 3]; 3],
            c_rot: [[0.0; 3]; 3],
        };

        // Unstabilized run blows up under stall [0.2 s, 0.6 s].
        let mut xu = 0.1f64;
        let mut vu = 0.0f64;
        let mut max_eu = 0.0f64;
        for step in 0..1000 {
            let t = (step as f64) * dt;
            let f_ext = if (0.2..=0.6).contains(&t) {
                eval_body_robin_force(&imp_stall, [xu, 0.0, 0.0], [vu, 0.0, 0.0])[0]
            } else {
                -6.0 * vu
            };
            vu += dt * (-k_m * xu + f_ext) / m;
            xu += dt * vu;
            max_eu = max_eu.max(0.5 * m * vu * vu + 0.5 * k_m * xu * xu);
        }
        assert!(max_eu > 5.0, "expected unstabilized stall blowup, got {max_eu}");

        // PassivityTank bounded run with e_init=0.05 J, e_max=0.20 J, max_stale_s=0.05 s.
        let mut xp = 0.1f64;
        let mut vp = 0.0f64;
        let mut tank = PassivityTank::new(0.05, 0.20, 0.05);
        let mut max_ep = 0.0f64;
        let mut late_stall_alpha = 1.0f64;
        let imp_fresh = BodyRobinImpedance {
            c_f: c_phys,
            ..BodyRobinImpedance::default()
        };

        for step in 0..1000 {
            let t = (step as f64) * dt;
            let state = FastBodyState {
                body_id: 0,
                pos: [xp, 0.0, 0.0],
                quat: [1.0, 0.0, 0.0, 0.0],
                vel: [vp, 0.0, 0.0],
                omega: [0.0; 3],
            };
            let wrench = if (0.2..=0.6).contains(&t) {
                let w = tank.eval_body_and_update(&imp_stall, &state, t - 0.2, dt);
                if (t - 0.45).abs() < 0.5 * dt {
                    late_stall_alpha = w.alpha_pass;
                }
                w
            } else {
                let mut f_ref = imp_fresh;
                f_ref.pos_0 = [xp, 0.0, 0.0];
                f_ref.vel_0 = [vp, 0.0, 0.0];
                tank.eval_body_and_update(&f_ref, &state, 0.0, dt)
            };
            assert!((0.0..=tank.e_max + 1e-12).contains(&tank.e_tank));
            vp += dt * (-k_m * xp + wrench.force[0]) / m;
            xp += dt * vp;
            max_ep = max_ep.max(0.5 * m * vp * vp + 0.5 * k_m * xp * xp);
        }

        assert!(max_ep < 0.57, "PassivityTank energy should stay bounded near E0=0.5 J, got {max_ep}");
        assert_eq!(late_stall_alpha, 0.0, "stale gain must taper smoothly to zero after max_stale_s");
        assert!(tank.total_extrap_energy_in - tank.total_dissipated_energy <= 0.05 + 1e-9);
    }

    #[test]
    fn triple_buffer_mailbox_lock_free_latest_snapshot() {
        let (mut tx, mut rx) = TripleBuffer::<u64>::with_initial(0);
        assert!(!rx.has_unread());
        assert_eq!(*rx.read(), 0);

        // Producer publishes multiple frames before consumer polls; consumer must jump to latest.
        for seq in 1..=5 {
            tx.publish(seq);
        }
        assert!(rx.has_unread());
        assert!(rx.consume_latest());
        assert_eq!(*rx.read(), 5);
        assert!(!rx.has_unread());
        assert!(!rx.consume_latest());

        // Cross-thread wait-free monotonic verification.
        let (mut p_fast, mut c_slow) = TripleBuffer::<FastStateSlot>::split_default();
        let prod_handle = thread::spawn(move || {
            for seq in 1..=20_000u64 {
                p_fast.publish_with(|slot| {
                    slot.seq = seq;
                    slot.t_fast = (seq as f64) * 1e-3;
                    slot.dt_fast = 1e-3;
                    slot.bodies.clear();
                    slot.bodies.push(FastBodyState {
                        body_id: 7,
                        pos: [slot.t_fast, 0.0, 0.0],
                        quat: [1.0, 0.0, 0.0, 0.0],
                        vel: [1.0, 0.0, 0.0],
                        omega: [0.0; 3],
                    });
                });
            }
        });

        let mut prev_seq = 0u64;
        loop {
            if c_slow.consume_latest() {
                let s = c_slow.read();
                assert!(s.seq >= prev_seq, "sequence regressed: {} < {}", s.seq, prev_seq);
                assert_eq!(s.bodies.len(), 1);
                assert!((s.bodies[0].pos[0] - s.t_fast).abs() < 1e-15);
                prev_seq = s.seq;
                if prev_seq == 20_000 {
                    break;
                }
            } else {
                thread::yield_now();
            }
        }
        prod_handle.join().unwrap();
    }

    #[test]
    fn eligibility_rejects_high_added_mass_fsi() {
        let high_r0 = AsyncSlowEligibility::evaluate_params(
            true, false, 0.85, 1, false, false, false, false,
        );
        assert!(!high_r0.eligible);
        assert!(high_r0.reasons.contains(&AsyncSlowIneligibilityReason::HighAddedMassFsi));

        let boundary_r0 = AsyncSlowEligibility::evaluate_params(
            true, false, 0.80, 1, false, false, false, false,
        );
        assert!(!boundary_r0.eligible);
        assert!(boundary_r0.reasons.contains(&AsyncSlowIneligibilityReason::HighAddedMassFsi));

        let acoustic_strong = AsyncSlowEligibility::evaluate_params(
            true, false, 0.25, 3, true, true, false, false,
        );
        assert!(!acoustic_strong.eligible);
        assert!(acoustic_strong.reasons.contains(&AsyncSlowIneligibilityReason::StrongFsiIterations));
        assert!(acoustic_strong.reasons.contains(&AsyncSlowIneligibilityReason::TightAcousticCoupling));

        let ok = AsyncSlowEligibility::evaluate_params(
            true, false, 0.35, 1, false, false, false, false,
        );
        assert!(ok.eligible);
        assert!(ok.reasons.is_empty());
    }

    #[test]
    fn shaft_and_thermal_robin_impedance_tracking() {
        let shaft = ShaftRobinImpedance {
            shaft_id: 3,
            theta_0: 1.0,
            omega_0: 25.0,
            torque_0: -12.0,
            k_theta: -2.0,
            // Positive damping coefficient must be clamped passive <= 0.
            c_omega: 1.5,
        };
        assert!((eval_shaft_robin_torque(&shaft, 1.0, 25.0) - (-12.0)).abs() < 1e-12);
        // Since c_omega > 0 is clamped to 0, perturbation in omega injects zero active torque.
        assert!((eval_shaft_robin_torque(&shaft, 1.2, 30.0) - (-12.4)).abs() < 1e-12);

        let thermal = ThermalRobinImpedance {
            ext_index: 0,
            wall_temp_0: 330.0,
            h_conv: 25.0,
            t_fluid: 310.0,
            q_0: -500.0,
        };
        assert!((eval_thermal_robin_heat(&thermal, 330.0) - (-500.0)).abs() < 1e-12);
        assert!((eval_thermal_robin_heat(&thermal, 335.0) - (-625.0)).abs() < 1e-12);
    }

    struct MockSlowDriver {
        steps: usize,
    }

    impl SlowDomainDriver for MockSlowDriver {
        fn step_slow(
            &mut self,
            fast_state: &FastStateSlot,
            dt_slow: f64,
            out_slot: &mut SlowImpedanceSlot,
        ) -> Result<(), String> {
            self.steps += 1;
            out_slot.t_slow = fast_state.t_fast + dt_slow;
            out_slot.cfd_out = vec![self.steps as f64, fast_state.t_fast];
            out_slot.bodies = vec![BodyRobinImpedance {
                body_id: 1,
                force_0: [-10.0, 0.0, 0.0],
                c_f: [[-2.0, 0.0, 0.0], [0.0; 3], [0.0; 3]],
                ..BodyRobinImpedance::default()
            }];
            out_slot.shafts = vec![ShaftRobinImpedance {
                shaft_id: 2,
                theta_0: 0.0,
                omega_0: 10.0,
                torque_0: -4.0,
                k_theta: -0.5,
                c_omega: -0.2,
            }];
            out_slot.thermal = vec![ThermalRobinImpedance {
                ext_index: 0,
                wall_temp_0: 320.0,
                h_conv: 15.0,
                t_fluid: 300.0,
                q_0: -300.0,
            }];
            Ok(())
        }

        fn on_reset(&mut self, _t0: f64) {
            self.steps = 0;
        }
    }

    #[test]
    fn coordinator_runs_stabilizes_and_joins_cleanly() {
        let elig = AsyncSlowEligibility::evaluate_params(
            true, false, 0.2, 1, false, false, false, false,
        );
        let mut coord = AsyncSlowCoordinator::spawn_driver(
            Box::new(MockSlowDriver { steps: 0 }),
            0.004,
            SlowImpedanceSlot::default(),
            true,
            false,
            elig,
        )
        .expect("worker spawn succeeds");

        for step in 1..=20 {
            let t = (step as f64) * 0.002;
            let (imp, stab) = coord.exchange_fast_tick(t, 0.002, |slot| {
                slot.bodies.clear();
                slot.bodies.push(FastBodyState {
                    body_id: 1,
                    pos: [t, 0.0, 0.0],
                    quat: [1.0, 0.0, 0.0, 0.0],
                    vel: [1.0, 0.0, 0.0],
                    omega: [0.0; 3],
                });
                slot.shafts.clear();
                slot.shafts.push(FastShaftState {
                    shaft_id: 2,
                    theta: 10.0 * t,
                    omega: 10.0,
                });
                slot.thermal_walls.clear();
                slot.thermal_walls.push(FastThermalWallState {
                    ext_index: 0,
                    wall_temp: 322.0,
                    power_w: 0.0,
                });
            });
            assert!(imp.last_error.is_none());
            assert!((0.0..=1.0).contains(&stab.alpha_pass));
            thread::sleep(Duration::from_millis(2));
        }

        let wait_deadline = Instant::now() + Duration::from_millis(250);
        while coord.completed_slow_steps() == 0 && Instant::now() < wait_deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(coord.completed_slow_steps() > 0);
        coord.set_paused(true);
        coord.signal_reset(Some(0.25));
        assert!((coord.tank().e_tank - 0.25).abs() < 1e-12);
        drop(coord);
    }
}
