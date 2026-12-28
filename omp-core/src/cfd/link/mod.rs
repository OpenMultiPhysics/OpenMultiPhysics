//! Glue between the model map and the `omp-lbm` Protocol v3 helper: building the lattice of every CFD Fluid Domain
//! from its wired objects, the staggered co-simulation with Chrono (bodies, rotor shafts, mount bodies)
//! and the thermal network (heat interfaces of immersed bodies), probes, rotor noise, field frames and checks.
//!
//! Units: the helper works in lattice units. A domain of cell size Δx whose reference speed U_ref maps to
//! the lattice velocity u_lat has the LBM time step Δt = u_lat·Δx/U_ref; then
//! ν_lat = ν·Δt/Δx², forces F = F_lat·ρ·Δx⁴/Δt², torques M = M_lat·ρ·Δx⁵/Δt², pressures
//! p = ρ·(Δx/Δt)²·(ρ_lat − 1)/3, temperatures T = T0 + (T_lat − 1)·T_scale. A 2D lattice is one cell
//! deep: its loads are per unit depth times the z size of the box (the span of the 2D model).

mod build;
pub mod cht_field;
mod coupling_math;
mod dom;
mod helpers;
mod refine;
mod runtime;
mod validate;

pub(crate) use build::build;
pub use cht_field::ChtFieldCoupler;
pub use helpers::probe_dp_hydro;
pub(super) use helpers::{InletOpening, asset_to_cfd_geom, domain_bounds, inlet_spec, seed_particle_positions};
pub use validate::{device_info_list, validate};
pub(crate) use validate::lattice_demand;

use super::fsi::{Flex, FlexKind, Markers};
use super::geom::{V3, add, cross, dot, norm, qconj, qmul, qrot, scale, sub};
use super::helper::{self, Helper};
use super::viz::{DomainViz, ExtraMeta};
use super::{acoustic, coupling, post, react};
use crate::chrono::Sim;
use crate::model::FnSpec;
use coupling_math::{body_buoyancy_wrench, rigid_body_local_wrench};
use std::cell::Cell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;
use std::time::Duration;

const T_INIT: Duration = Duration::from_secs(900);
const T_CMD: Duration = Duration::from_secs(120);
const T_STEP: Duration = Duration::from_secs(4 * 3600);
/// Speed of sound of the lattice (1/√3): the LBM is meaningless above it.
const LATTICE_SOUND_SPEED: f64 = 0.577_350_269_189_625_8;

thread_local! {
    static NO_HELPER: Cell<bool> = const { Cell::new(false) };
    /// Compute device that domains leaving the choice to the program (attribute −1) get in the case running on this thread.
    static CASE_DEVICE: Cell<Option<i32>> = const { Cell::new(None) };
    /// Strictly RT-gated fast mode for CFD domains assembled on this thread (`false` in Regular,
    /// Optimization/FD, Monte Carlo, and V&V runs).
    static RT_FAST_BUILD: Cell<bool> = const { Cell::new(false) };
}

/// Sets the compute device (id as listed by `omp-cli cfd-devices`) that the CFD domains of the cases assembled on the
/// calling thread get when they do not name one themselves (parallel cases spread over several devices, see
/// `run::CasePlan`); None: `omp-lbm` chooses (the fastest GPU).
pub fn set_case_device(device: Option<i32>) {
    CASE_DEVICE.with(|c| c.set(device));
}

/// Runs `f` (model assembly for a real-time session) with RT fast mode enabled or disabled for
/// CFD domains assembled on the calling thread.
///
/// When `enabled == true`, domains that did not explicitly lock `FP32` auto-select `FP16S`
/// shifted-population storage at `INIT` time, raise automatic sub-rate `batch_max` to `12` when
/// `fsi_iter <= 1`, and allow async GPU pipelining with explicit 1-step thermal wall-temperature
/// hold (`heat_ext`). Always `false` in Regular, Optimization/FD, Monte Carlo, and V&V runs.
pub fn with_rt_fast_mode<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let prev = RT_FAST_BUILD.with(|c| c.replace(enabled));
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            RT_FAST_BUILD.with(|c| c.set(self.0));
        }
    }
    let _guard = Reset(prev);
    f()
}

/// Runs `f` (an assembly for the 3D preview) without starting CFD helpers: CFD components are skipped.
pub fn without_helper<R>(f: impl FnOnce() -> R) -> R {
    NO_HELPER.with(|c| c.set(true));
    let r = f();
    NO_HELPER.with(|c| c.set(false));
    r
}

#[derive(Clone, Copy, PartialEq)]
enum Src {
    Fixed,
    Body(i32),
}

#[derive(Clone, Copy, PartialEq)]
enum HeatMode {
    None,
    Corr,
    Resolved,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Corr {
    Sphere,
    Cylinder,
    Plate,
}

/// Cached lattice cell geometry for a stationary actuator disk in the domain frame, avoiding
/// repeated O(R³) CPU bounding-box scans when the disk pose in the box frame is unchanged.
struct ActuatorGeomCache {
    cl: V3,
    axis: V3,
    sense: f64,
    cells: Vec<([f32; 3], usize, V3)>,
    count: Vec<usize>,
    pay: Vec<f32>,
}

/// Actuator-disk model of a rotor: annuli with their blade sections, loads from blade element theory.
struct Actuator {
    /// radius, width, chord and blade angle of every annulus
    r: Vec<f64>,
    dr: Vec<f64>,
    chord: Vec<f64>,
    beta: Vec<f64>,
    /// ring samples per annulus and the index of the first ring sample of the last placement
    n_az: usize,
    s0: usize,
    /// loads of every annulus from the last samples: thrust [N] (along the thrust axis) and tangential force on the
    /// blades [N] (along the direction of rotation; negative: it resists the rotation)
    thrust: Vec<f64>,
    ftan: Vec<f64>,
    /// mean axial inflow through the disk [m/s]
    v_in: f64,
    /// cached lattice-frame cell list and reusable payload buffer for stationary disks
    cached_geom: Option<ActuatorGeomCache>,
    /// last `(thrust, ftan)` sent via `VFORCE` (cleared on `RESTORE`) to skip identical uploads
    last_vforce: Option<(Vec<f64>, Vec<f64>)>,
}

/// Section lift and drag coefficients of a NACA 00xx blade at angle of attack `a` [rad]: thin-airfoil slope
/// (0.9·2π), stall at 12°, flat plate beyond.
fn polar(a: f64) -> (f64, f64) {
    let a = (a + PI).rem_euclid(2.0 * PI) - PI;
    let a_s = 12f64.to_radians();
    let w = ((a.abs() - a_s) / 0.15).clamp(0.0, 1.0);
    let cl_lin = 0.9 * 2.0 * PI * a.clamp(-a_s, a_s);
    let cd_lin = 0.018 + 0.9 * a * a;
    let cl_fp = 2.0 * a.sin() * a.cos();
    let cd_fp = 0.018 + 2.0 * a.sin().powi(2);
    ((1.0 - w) * cl_lin + w * cl_fp, (1.0 - w) * cd_lin + w * cd_fp)
}

struct Rotor {
    act: Option<Actuator>,
    blades: usize,
    radius: f64,
    sense: f64,
    shaft: Option<(i32, i32)>,
    rpm: FnSpec,
    angle: f64,
    omega: f64,
    mic_dist: f64,
    mic_theta: f64,
    harmonics: usize,
    c0: f64,
    /// blade thickness ratio, displaced volume of one blade [m³] (compact source of the non-actuator models)
    tc: f64,
    blade_vol: f64,
    /// rigid floor for the ground reflection of the rotor noise
    floor: Option<acoustic::Mirror>,
    thrust: f64,
    torque: f64,
    side: f64,
    /// RMS pressure [Pa] of the blade passing harmonics at the microphone (compact FW-H, near field and floor
    /// included) and of the first harmonic by Gutin's far-field formula (free field, loads at 0.8 R)
    noise: Vec<f64>,
    gutin1: f64,
    p_sig: f64,
    /// tonal source of the last exchange and the loads averaged over the second half of the run (audio, wave based acoustics)
    tonal: acoustic::TonalLog,
}

/// Immersed boundary markers of an object (detailed coupling); the helper's marker set has the object's id.
struct IbmObj {
    m: Markers,
    /// helper mode bits: 1 log-law wall model, 2 two-sided surface, 4 closed surface (the helper measures the enclosed
    /// fluid, `IBMP`)
    mode: u32,
    /// fluid volume enclosed by a closed marker surface (per unit fluid density): volume, centroid and inertia tensor
    /// about the centroid in the object frame (FE parts: reference frame about the reference centroid). The markers
    /// also accelerate the enclosed fluid with the body: its momentum change belongs to the structure's load. Measured
    /// on the lattice (mode bit 4; Kempe & Fröhlich 2012, JCP 231:3663); with an older helper it is estimated from the
    /// rigid motion of the reference point (unstable for light bodies: the warning of the build says so)
    vol: Option<(f64, V3, [[f64; 3]; 3])>,
    /// velocity and angular velocity of the reference point at the previous exchange (the estimate of older helpers)
    prev: Option<(V3, V3)>,
    /// force of the enclosed fluid in the last exchange [N] (included in the object's load)
    f_enc: V3,
    /// torque of the enclosed fluid in the last exchange [N·m] (with `f_enc`: kept by calls without lattice steps)
    t_enc: V3,
    /// reference point and its velocity sent with the last upload (lattice units, box frame)
    up: (V3, V3),
    /// enclosed fluid at the end of the last call that stepped the lattice (lattice units, box frame): momentum and
    /// angular momentum about the lattice origin. The next call's enclosed load is the change from these values, so
    /// the loads telescope and the body + outer fluid momentum holds exactly
    enc_prev: Option<(V3, V3)>,
    /// surface pressure at every marker [Pa] (from the probes; shells: + side minus − side)
    press_m: Vec<f64>,
    /// force of the fluid on every marker over the last exchange [N] (absolute frame, at the middle of the step): the
    /// impulse of the call spread over the study step
    force: Vec<V3>,
    /// surface pressure of the FE nodes [Pa] (NaN: no marker), FE parts only
    press: Vec<f64>,
    p_range: (f64, f64),
    /// index into the surface output of the domain's viz (FE parts)
    viz: Option<usize>,
    /// wall-model / boundary-layer diagnostics: first-cell y+ range [-], area-weighted mean wall shear [Pa],
    /// and decomposition of drag into normal (pressure) and tangential (friction) contributions [N]
    y_plus_min: f64,
    y_plus_max: f64,
    mean_wall_shear: f64,
    pressure_drag: f64,
    friction_drag: f64,
}

/// Rotation of `v` by the rotation vector `a` (Rodrigues).
fn rotv(a: V3, v: V3) -> V3 {
    let th = norm(a);
    if th < 1e-12 {
        return add(v, cross(a, v));
    }
    let k = scale(a, 1.0 / th);
    let (s, c) = th.sin_cos();
    add(add(scale(v, c), scale(cross(k, v), s)), scale(k, dot(k, v) * (1.0 - c)))
}

/// Fluid enclosed by a 2D outline extruded over `span` (per unit density): volume, centroid and the inertia tensor
/// about the centroid (only the z component matters in 2D).
fn poly_props(poly: &[[f64; 2]], span: f64) -> Option<(f64, V3, [[f64; 3]; 3])> {
    let n = poly.len();
    let (mut a, mut sx, mut sy, mut ixx, mut iyy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let (p, q) = (poly[i], poly[(i + 1) % n]);
        let cr = p[0] * q[1] - q[0] * p[1];
        a += 0.5 * cr;
        sx += (p[0] + q[0]) * cr / 6.0;
        sy += (p[1] + q[1]) * cr / 6.0;
        ixx += (p[1] * p[1] + p[1] * q[1] + q[1] * q[1]) * cr / 12.0;
        iyy += (p[0] * p[0] + p[0] * q[0] + q[0] * q[0]) * cr / 12.0;
    }
    if a.abs() < 1e-300 {
        return None;
    }
    // a clockwise outline gives every integral the opposite sign
    let c = [sx / a, sy / a, 0.0];
    let a = a.abs();
    let izz = (ixx + iyy).abs() - a * (c[0] * c[0] + c[1] * c[1]);
    let mut j = [[0.0; 3]; 3];
    j[2][2] = izz * span;
    Some((a * span, c, j))
}

struct Obj {
    comp: String,
    id: u8,
    src: Src,
    /// FE part coupled to the body (its nodes, best-fit motion and nodal loads)
    flex: Option<Flex>,
    /// immersed boundary markers (detailed coupling, immersed-boundary rotors)
    ibm: Option<IbmObj>,
    /// FE solid in a free-surface lattice whose nodal loads come from the wall pressure of the liquid
    vof: Option<post::VofLoads>,
    /// load relaxation and whether the loads act on the structure
    relax: f64,
    apply: bool,
    /// added mass estimate [kg] (equivalent ellipsoid, potential flow) and its ratio to the structure's mass (0: none)
    m_add: f64,
    r_add: f64,
    /// one-exchange impulse of the fluid over the structure's mass (k_imp/m_s, coupling::stability): the slope of the
    /// interface map of the strong coupling
    r_imp: f64,
    /// staggered coupling feedback ratio r₀ = κ · k_imp / m_s (`coupling::stability`)
    r0: f64,
    /// structural mass [kg] of the coupled body (0 if fixed or unknown)
    m_s: f64,
    /// linearized drag impedance d_imp [N·s/m] for Robin substep stabilization (0 when inactive)
    d_imp: f64,
    /// body velocity [m/s] (world frame) at which `f_app` was evaluated (for Robin drag adjustment)
    v_pred: V3,
    /// Sadjina (2017) power-bond port history over the last exchange step:
    /// force/torque applied to Chrono, start-of-step velocity/omega, velocity/omega seen by LBM
    bond_f_ext: V3,
    bond_tq_ext: V3,
    bond_v_prev: V3,
    bond_w_prev: V3,
    bond_v_lbm: V3,
    bond_w_lbm: V3,
    bond_valid: bool,
    /// interface velocities the lattice holds during the coming call (strong coupling sub-iterations): rigid bodies the
    /// body's velocity and angular velocity, FE parts the nodal velocities; None: the Chrono state
    guess: Option<Vec<V3>>,
    /// loads applied in the last exchange (relaxed): force and torque about the reference point (rigid bodies)
    f_app: V3,
    tq_app: V3,
    /// hydrodynamic force actually handed to Chrono in the last exchange or substep (world frame, excl. buoyancy)
    f_sent: V3,
    /// added-mass partitioned coupling of a rigid body (Banks, Henshaw, Schwendeman & Tang 2017, J. Comput. Phys.
    /// 330:432; see `coupling::AMP_R0_MIN`): added mass m̃ [kg] in Chrono's mass matrix (0: off), the body's
    /// acceleration over the last exchange a_n [m/s²] in the explicit correction m̃·a_n of the applied load, and the
    /// body velocity [m/s] and time [s] of the last exchange it is taken from
    amp_m: f64,
    amp_a: V3,
    amp_v: Option<(V3, f64)>,
    /// gravity acting on the fluid around the object (zero: switched off here or in the domain)
    g: V3,
    /// displaced volume [m³] (2D: area × span) and its centroid (object-local) of a rigid body with buoyancy
    disp: Option<(f64, V3)>,
    /// buoyancy of the last exchange: force (world) and its application point (world)
    f_buoy: V3,
    p_buoy: V3,
    off: V3,
    q_off: [f64; 4],
    /// settable functions of the body loads: force x, y, z, torque x, y, z (body frame)
    loads: Option<[i32; 6]>,
    rotor: Option<Rotor>,
    /// reference area (3D) or length × span (2D) for C_d, C_l; heat transfer area; characteristic length
    a_ref: f64,
    area: f64,
    l_char: f64,
    corr: Corr,
    /// bounding radius about the reference point (the object's origin) [m]: the largest surface speed |v| + |ω|·reach and
    /// the displacement of the shape by a turn about the origin
    reach: f64,
    /// centre of the shape in the object frame (middle of its bounding box) and the bounding radius about it [m]: where the
    /// approach flow is sampled and which cells another object's samples keep off (the origin can be far from the shape)
    shape_c: V3,
    reach_c: f64,
    heat: HeatMode,
    heat_ext: Option<usize>,
    t_wall_fn: FnSpec,
    /// approach-speed samples: first index into the domain's sample points, count
    samples: (usize, usize),
    /// direction of the local flow relative to the object (unit; estimated from the ring samples of the last step)
    flow_dir: V3,
    // state of the last step (world frame, SI)
    c: V3,
    q: [f64; 4],
    v: V3,
    w: V3,
    body_pos: V3,
    body_q: [f64; 4],
    f: V3,
    tq: V3,
    q_heat: f64,
    h: f64,
    u_app: f64,
    t_wall: f64,
    drag: f64,
    lift: f64,
    /// lift over the second half of the run (time, lift) and the sum of the far-field speed seen there (Strouhal number)
    lift_hist: Vec<(f64, f64)>,
    u_sum: f64,
    /// heat coupling with the thermal node: energy in transit [J] (Correlation: what
    /// the node gave minus what the fluid got; Resolved: what the fluid got minus what the node gave, paid with the next
    /// step), and the heat given to the fluid in the last step [W] (Correlation)
    heat_pending: f64,
    q_fluid: f64,
    /// what the node got for the last step: Robin conductance g [W/K], fluid temperature t_f [K], lattice heat Q [W]
    /// (Resolved) and the study step [s] it was for
    cpl_g: f64,
    cpl_tf: f64,
    cpl_q: f64,
    cpl_dt: f64,
    /// approach temperature of the fluid [K] (sampled upstream as the approach speed)
    t_app: f64,
    /// Resolved: wall temperature at the previous placement [K] (NaN: none yet), the ramp of the lattice wall over the
    /// coming call [K], cells of the thermal shell (helper reply), heat capacity of the node [J/K] (infinite: fixed
    /// temperature; 0: no node), the warning of a stiff node was given
    t_prev: f64,
    tw_ramp: (f64, f64),
    shell_cells: usize,
    cap: f64,
    stiff_warned: bool,
    /// the pose (lattice units) last sent while the object was at rest: sent again unchanged while it stays there, so the
    /// lattice keeps it voxelized once (a body wired to a fixed or held body moves by the solver's round-off only)
    rest: Option<(V3, [f64; 4])>,
    /// the pose (lattice units) the helper holds for the object, with a refinement level that moves objects on it (any
    /// `POSE` after `START` makes the helper count an object as moving): a still object is not posed again
    pose_sent: Option<(V3, [f64; 4])>,
    /// optional spatially-resolved 3D FE ↔ LBM conjugate heat transfer coupler (`TWALL_FIELD` / `@@OMP QFIELD`)
    cht_field: Option<cht_field::ChtFieldCoupler>,
}

impl Obj {
    /// Loads of a body (not a rotor) on Chrono: the relaxed flow forces plus the buoyancy at the present pose.
    fn apply_loads(&mut self, sim: &mut Sim, rho: f64) -> Result<(), String> {
        if let Some(fx) = &self.flex {
            let b = if norm(self.g) > 0.0 { fx.buoyancy(rho, self.g) } else { vec![[0.0; 3]; fx.nodes.len()] };
            self.f_buoy = fx.resultant(&b).0;
            if self.apply {
                let f: Vec<V3> = fx.f_nodes.iter().zip(&b).map(|(a, b)| add(*a, *b)).collect();
                sim.nodes_ext_force(&fx.nodes, &f)?;
                // moments of the section markers of beams about their axes (twist, rotational nodes)
                if fx.rot && self.ibm.is_some() && fx.kind == FlexKind::Line {
                    sim.nodes_ext_torque(&fx.nodes, &fx.t_nodes)?;
                }
            }
            return Ok(());
        }
        if let Some((v, c)) = self.disp {
            (self.f_buoy, self.p_buoy) = body_buoyancy_wrench(self.c, self.q, v, c, rho, self.g);
        }
        if let Some(fns) = self.loads {
            let (mut fl, tl) = rigid_body_local_wrench(
                self.f_app,
                self.tq_app,
                self.c,
                self.f_buoy,
                self.p_buoy,
                self.body_pos,
                self.body_q,
            );
            if self.amp_m > 0.0 && self.apply {
                // explicit part of the added-mass partitioning: m̃·a_n at the center of mass (the implicit −m̃·a_{n+1}
                // is the added mass in Chrono's mass matrix), so (m + m̃)·a_{n+1} = F + m̃·a_n
                fl = add(fl, qrot(qconj(self.body_q), scale(self.amp_a, self.amp_m)));
            }
            for k in 0..3 {
                sim.function_set_const(fns[k], fl[k]);
                sim.function_set_const(fns[3 + k], tl[k]);
            }
            if self.apply {
                self.f_sent = self.f_app;
            }
        }
        Ok(())
    }

    /// Refreshes Robin-stabilized aerodynamic drag on a light rigid body during a Chrono substep
    /// `dt_sub` using current body velocity `v_cur` vs predicted velocity `v_pred`:
    ///   `F_apply = F_fluid + d_eff · (v_pred − v_cur)`
    /// Preserves buoyancy and transforms loads into the body's current frame.
    fn refresh_robin_load(&mut self, sim: &mut Sim, rho: f64, dt_sub: f64, dim3: bool) {
        if !(self.d_imp > 0.0) || self.flex.is_some() || self.rotor.is_some() || !self.apply {
            return;
        }
        let (Src::Body(b), Some(fns)) = (self.src, self.loads) else {
            return;
        };
        let s = sim.body_get(b);
        let body_pos = [s[0], s[1], s[2]];
        let body_q = [s[3], s[4], s[5], s[6]];
        let vb = [s[7], s[8], s[9]];
        let wb = [s[10], s[11], s[12]];
        let c = add(body_pos, qrot(body_q, self.off));
        let q = qmul(body_q, self.q_off);
        let v_cur = add(vb, cross(wb, sub(c, body_pos)));
        if !v_cur.iter().all(|x| x.is_finite()) {
            return;
        }
        let mut f_flow = coupling::robin_drag_force(self.f_app, self.v_pred, v_cur, self.d_imp, self.m_s, dt_sub);
        if !dim3 {
            f_flow[2] = 0.0;
        }
        self.f_sent = f_flow;
        if let Some((v, com)) = self.disp {
            (self.f_buoy, self.p_buoy) = body_buoyancy_wrench(c, q, v, com, rho, self.g);
        }
        let (fl, tl) = rigid_body_local_wrench(f_flow, self.tq_app, c, self.f_buoy, self.p_buoy, body_pos, body_q);
        for k in 0..3 {
            sim.function_set_const(fns[k], fl[k]);
            sim.function_set_const(fns[3 + k], tl[k]);
        }
    }
}

struct ProbeComp {
    comp: String,
    /// position relative to the box center [m]
    rel: V3,
    idx: usize,
    tau: f64,
    p_mean: Option<f64>,
    /// ux, uy, uz, speed, p, p', T
    vals: [f64; 7],
    /// reference probe (index into the domain's probes) and the hydrostatic pressure difference ρ·g·(x − x_ref)
    reference: Option<usize>,
    dp_hydro: f64,
    /// pressure and temperature difference to the reference probe
    diff: [f64; 2],
}

struct Dom {
    comp: String,
    helper: Helper,
    dim3: bool,
    thermal: bool,
    n: [usize; 3],
    dx: f64,
    dt: f64,
    rho: f64,
    nu: f64,
    k: f64,
    cp: f64,
    beta: f64,
    t0: f64,
    t_span: f64,
    span: f64,
    center: V3,
    follow: Option<(i32, V3)>,
    lo: V3,
    v_frame: V3,
    u_inf: FnSpec,
    dir: V3,
    has_ff: bool,
    /// startup ramp time [s] of the lattice (`STARTUP`), also applied to the prescribed rotor speeds (0: none)
    ramp_t: f64,
    last_ff: V3,
    steps: u64,
    revox: i32,
    objs: Vec<Obj>,
    probes: Vec<ProbeComp>,
    /// sample points of the last step (world) and the samples read back: rho, ux, uy, uz (SI, world frame), T
    samples: Vec<V3>,
    sampled: Vec<[f64; 5]>,
    /// output plane: normal axis, plane axes (horizontal, vertical)
    plane: (usize, usize, usize),
    /// blocks of the volume output (None: the output plane only)
    vol: Option<[usize; 3]>,
    viz: DomainViz,
    umax: f64,
    mlups: f64,
    gpu_busy_secs: f64,
    /// far-field velocity relative to the box (seen by the objects) [m/s]
    u_rel: V3,
    /// run-time warnings for the run log (taken with the console lines) and whether the speed warning was given
    warnings: Vec<String>,
    fast_warned: bool,
    /// the box accelerates with a followed body: baseline gravity in lattice units + the fictitious force −a (GFORCE),
    /// plus wall bounce-back force/torque (`WALL_FORCE 1` -> `FWALL`) applied back to the followed Chrono body
    gforce: bool,
    f_vol_base: V3,
    last_gf: V3,
    /// last step: fluid/wall interaction metrics & live peer links
    wall_force: bool,
    follow_loads: Option<[i32; 6]>,
    follow_f: V3,
    follow_tq: V3,
    follow_mass: f64,
    follow_f_app: V3,
    follow_tq_app: V3,
    follow_has_app: bool,
    /// live magnetic induction **B**(t) from a wired magnetic FE domain (`mag` interface)
    mhd_live: Option<MhdLive>,
    /// live dielectrophoresis $\nabla|\mathbf{E}|^2$ grids from wired electrostatic FE parts
    dep_lives: Vec<DepLive>,
    /// passive temperature field (transported scalar of the helper, no buoyancy)
    passive: bool,
    /// transported species (None: none)
    sp: Option<SpeciesSet>,
    /// scalar plane index for Local Mean Age of fluid (`age_of_air`, `SCALAR_SOURCE`), if enabled
    age_idx: Option<usize>,
    /// moving ground floor on bottom face (`WALL_VEL` at `u_inf`)
    moving_floor: bool,
    /// ABL velocity inlet profile active on `x0` (`ABL_INLET`)
    _abl_active: bool,
    /// hot-gas inlets
    inlets: Vec<Inlet>,
    /// species mass fractions at the sample points (with species)
    sampled_y: Vec<Vec<f64>>,
    /// what left the box through the far-field faces in the last step: every species [kg/s], then the heat of the passive
    /// temperature [W] (relative to T0)
    sc_out: Vec<f64>,
    /// substeps per LBM step of the scalar transport in the last step
    sc_sub: f64,
    /// what entered the box through the far-field faces in the last step (gross inflow, same units as `sc_out`)
    sc_in: Vec<f64>,
    /// reactions of the transported species in the lattice
    react: Option<Reacting>,
    /// the objects were checked for a force once the fluid moved
    zero_checked: bool,
    /// objects that had a force from the fluid so far, and the LBM step at which the fluid first moved (the check above
    /// waits until the motion could have reached every object)
    zero_seen: Vec<u8>,
    zero_from: Option<u64>,
    /// study step of the coming call [s] (set before the placement: the ramp of resolved wall temperatures)
    step_dt: f64,
    /// heat content of the fluid relative to T0 [J] (thermal lattice, at field frames)
    heat_fluid: Option<f64>,
    /// warning given once: the backflow of an inlet clipped
    backflow_warned: bool,
    /// strong coupling (Aitken / IQN-ILS sub-iterations, see `coupling.rs`): most sub-iterations per study step (1: staggered), relative
    /// tolerance of the interface velocities; iterations and residual of the last step; the domain's own state at the
    /// start of the step (the helper keeps the lattice, `SAVE`)
    fsi_iter: usize,
    fsi_tol: f64,
    cpl_iters: f64,
    cpl_res: f64,
    saved: Option<DomSaved>,
    /// free-surface VOF mode (`fs=1`) and last step metrics (`liquid mass` [kg], `liquid volume` [m³], `interface cells` [-], `interface area` [m²])
    free_surface: bool,
    fs_mass: f64,
    fs_vol: f64,
    fs_iface: f64,
    fs_iface_area: f64,
    /// global fluid temperature extrema [K] (thermal lattice TRANGE or passive temperature plane)
    t_fluid_min: f64,
    t_fluid_max: f64,
    /// total fluid mass inside the domain [kg] (tracks density/VOF conservation drift)
    total_mass: f64,
    /// opt-in time-averaged flow statistics (`u_mean`, `u_rms`, `ν_eff`) and vorticity magnitude `|ω|`
    record_stats: bool,
    record_vorticity: bool,
    rheo_cy: bool,
    rheo_params: (f64, f64, f64, f64, f64),
    stats_plane: Option<coupling_math::FlowStatsAccum>,
    stats_vol: Option<coupling_math::FlowStatsAccum>,
    mean_u_rms: f64,
    max_nu_eff: f64,
    max_vort: f64,
    /// time after which momentum LBM freezes (`0`: disabled), and whether `FROZEN_FLOW 1` has been sent
    frozen_flow_after: f64,
    frozen_active: bool,
    /// whether the `omp-lbm` helper supports `FROZEN_FLOW` (`frozen=1` capability)
    can_freeze: bool,
    /// whether the `omp-lbm` helper supports GPU-reduced `PSTATS` + `STEP ... part=stats` (`pstats=1` capability)
    has_pstats: bool,
    /// whether thermal Boussinesq buoyancy is active (couples temperature to momentum; disables auto-freeze)
    buoyancy_active: bool,
    /// whether `FROZEN_FLOW 1` was activated automatically by steady-flow detection
    auto_frozen: bool,
    /// whether the automatic `FROZEN_FLOW 1` transition has been logged
    auto_freeze_logged: bool,
    /// consecutive exchanges with steady-flow relative difference `< 1e-4`
    auto_freeze_streak: u32,
    /// previous exchange snapshot `(umax, obj_forces, probe_vels, inlet_mdots)` for auto-`FROZEN_FLOW`
    auto_freeze_prev: Option<(f64, Vec<V3>, Vec<V3>, Vec<f64>)>,
    /// Lagrangian particle sets attached to this domain
    part_sets: Vec<PartSet>,
    /// FW-H surfaces of the probes in FW-H mode, droplet sets (host-side parcels) of the particle components
    fwh: Vec<post::FwhRt>,
    sprays: Vec<post::SprayRt>,
    /// gravity acting on this domain's fluid [m/s²] (zero when domain gravity is off)
    g_dom: V3,
    /// Chrono DEM particle clouds (`particle_cloud`) coupled to this CFD domain
    clouds: Vec<CfdCloud>,
    /// latest decoded 3D coarse `VOLUME` velocity grid (world frame [m/s]) for zero-IPC cloud gradients
    last_vol_vel: Option<VolVelGrid>,
    /// metadata of an in-flight asynchronous `STEP` command (CPU-Chrono / GPU-LBM pipelining)
    async_flight: Option<AsyncFlight>,
    /// number of `STEP` commands completed on `omp-lbm` (aligned with helper `step_calls` for `umax` freshness)
    step_calls: u64,
    /// study end time [s] (flushes any deferred sub-rate CFD batch on the final study step)
    t_end: f64,
    /// study time [s] accumulated over deferred sub-rate CFD exchange steps since the last `STEP`
    batch_dt_acc: f64,
    /// consecutive deferred study steps since the last `STEP`
    batch_steps_skipped: u32,
    /// actuator rotor angular speeds [rad/s] at the last CFD exchange (flushes batch on rapid transients)
    last_rotor_omega: Vec<f64>,
    /// strictly RT-gated fast mode (`false` in Regular, Opt/FD, MC, and V&V runs)
    rt_fast_mode: bool,
    /// compressible calorically perfect ideal-gas mode (`comp=1`, total energy in `t_buf` as `T/T0`)
    compressible: bool,
    /// reference speed of sound c₀ [m/s]
    c0_phys: f64,
    /// lattice reference temperature θ₀ = c₀,lat²/γ [-] and stagnation temperature ratio / value [K]
    theta0: f64,
    theta_stag: f64,
    t0_stag_k: f64,
    /// reference Mach number Ma_ref = U_ref / c₀ [-] and latest extrema across fluid cells / probes
    ma_ref: f64,
    /// Mach number that selects the solver regime (the reference Mach number without the objects that opt out) [-]
    ma_regime: f64,
    /// precise walls (interpolated bounce-back) are on in the helper, and the curved-wall link count and the links that
    /// fell back to the staircase (`IBB STATS`)
    ibb_on: bool,
    ibb_links: f64,
    ibb_fallbacks: f64,
    /// a refinement box was sent and the helper runs it (`LEVEL STATS`): levels and fine cells
    ref_on: bool,
    ref_levels: f64,
    ref_cells: f64,
    /// the run log has the time and the object of the refinement switching off (the helper's own line is not repeated)
    ref_off_noted: bool,
    /// the object (helper id) whose level follows it, `None` for a fixed box; the run log has the stop of the following
    /// once (`ref_follow_stopped`), and the shifts the box made are read once at the end of the run
    ref_follow: Option<u8>,
    ref_follow_stopped: bool,
    ref_follow_shifts: f64,
    ref_follow_read: bool,
    ma_max: f64,
    rho_min: f64,
    rho_max: f64,
}

/// Decoded coarse 3D velocity grid from `omp-lbm`'s `VOLUME` reply (world frame [m/s]),
/// layout `(k * n[1] + j) * n[0] + i` with block centers `lo + (i + 0.5, j + 0.5, k + 0.5) * bs`.
#[derive(Clone)]
struct VolVelGrid {
    n: [usize; 3],
    lo: V3,
    bs: V3,
    ux: Vec<f32>,
    uy: Vec<f32>,
    uz: Vec<f32>,
}

impl VolVelGrid {
    /// Trilinearly interpolates world-frame fluid velocity [m/s] at position `p` [m].
    fn sample(&self, p: V3) -> Option<V3> {
        let [nx, ny, nz] = self.n;
        let nv = nx * ny * nz;
        if nv == 0 || self.ux.len() < nv || self.uy.len() < nv || self.uz.len() < nv {
            return None;
        }
        if self.bs[0] <= 0.0 || self.bs[1] <= 0.0 || self.bs[2] <= 0.0 {
            return None;
        }
        let fx = ((p[0] - self.lo[0]) / self.bs[0] - 0.5).clamp(0.0, (nx - 1) as f64);
        let fy = ((p[1] - self.lo[1]) / self.bs[1] - 0.5).clamp(0.0, (ny - 1) as f64);
        let fz = ((p[2] - self.lo[2]) / self.bs[2] - 0.5).clamp(0.0, (nz - 1) as f64);
        let i0 = (fx.floor() as usize).min(nx - 1);
        let j0 = (fy.floor() as usize).min(ny - 1);
        let k0 = (fz.floor() as usize).min(nz - 1);
        let i1 = (i0 + 1).min(nx - 1);
        let j1 = (j0 + 1).min(ny - 1);
        let k1 = (k0 + 1).min(nz - 1);
        let tx = fx - i0 as f64;
        let ty = fy - j0 as f64;
        let tz = fz - k0 as f64;
        let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
        let interp = |field: &[f32]| -> f64 {
            let c000 = field[idx(i0, j0, k0)] as f64;
            let c100 = field[idx(i1, j0, k0)] as f64;
            let c010 = field[idx(i0, j1, k0)] as f64;
            let c110 = field[idx(i1, j1, k0)] as f64;
            let c001 = field[idx(i0, j0, k1)] as f64;
            let c101 = field[idx(i1, j0, k1)] as f64;
            let c011 = field[idx(i0, j1, k1)] as f64;
            let c111 = field[idx(i1, j1, k1)] as f64;
            let c00 = c000 * (1.0 - tx) + c100 * tx;
            let c10 = c010 * (1.0 - tx) + c110 * tx;
            let c01 = c001 * (1.0 - tx) + c101 * tx;
            let c11 = c011 * (1.0 - tx) + c111 * tx;
            let c0 = c00 * (1.0 - ty) + c10 * ty;
            let c1 = c01 * (1.0 - ty) + c11 * ty;
            c0 * (1.0 - tz) + c1 * tz
        };
        let u = [interp(&self.ux), interp(&self.uy), interp(&self.uz)];
        u.iter().all(|x| x.is_finite()).then_some(u)
    }

    /// Central finite-difference velocity gradient tensor `G[i][j] = ∂u_i / ∂x_j` [1/s] at `p` [m].
    fn gradient(&self, p: V3) -> [[f64; 3]; 3] {
        let mut g = [[0.0; 3]; 3];
        for a in 0..3 {
            if self.n[a] < 2 || self.bs[a] <= 0.0 {
                continue;
            }
            let h = 0.5 * self.bs[a];
            let lo_a = self.lo[a] + 0.5 * self.bs[a];
            let hi_a = self.lo[a] + (self.n[a] as f64 - 0.5) * self.bs[a];
            let mut pm = p;
            let mut pp = p;
            pm[a] = (p[a] - h).clamp(lo_a, hi_a);
            pp[a] = (p[a] + h).clamp(lo_a, hi_a);
            let span = pp[a] - pm[a];
            if span > 1e-12
                && let (Some(um), Some(up)) = (self.sample(pm), self.sample(pp))
            {
                for i in 0..3 {
                    g[i][a] = (up[i] - um[i]) / span;
                }
            }
        }
        g
    }
}

/// Metadata for an asynchronous `STEP` command currently executing on `omp-lbm`.
struct AsyncFlight {
    t0: f64,
    dt: f64,
    dt_study: f64,
    nsteps: u64,
    field: bool,
    u_world: V3,
    /// Per-object predicted `(v, w)` sent to `omp-lbm` for this step
    pred_vel: Vec<(V3, V3)>,
}

/// Chrono DEM `particle_cloud` coupled to a 3D CFD Fluid Domain (Schiller–Naumann aerodynamic drag,
/// Archimedes buoyancy, and optional two-way fluid momentum reaction via `VFORCE`).
struct CfdCloud {
    comp: String,
    cloud_id: i32,
    n: usize,
    radius: f64,
    mass: f64,
    vol: f64,
    buoyancy: bool,
    two_way: bool,
    /// `VFORCE` set id allocated from `next_id` when `two_way` is enabled
    vforce_id: u8,
    /// start index in `dom.samples` for the current placement
    s0: usize,
    /// particle indices currently inside the domain bounds (in the order pushed into `dom.samples`)
    s_idx: Vec<usize>,
    /// cached fluid velocity [m/s] (world frame) per particle (`None` when outside the domain)
    u_fluid: Vec<Option<V3>>,
    /// particle positions [m] (world frame) where `u_fluid` and `u_grad` were sampled
    x_sample: Vec<V3>,
    /// cached fluid velocity gradient tensor `G[i][j] = ∂u_i / ∂x_j` [1/s] per particle
    u_grad: Vec<[[f64; 3]; 3]>,
    /// whether 3-axis offset probes were appended to `dom.samples` for this exchange
    grad_probes: bool,
    /// finite-difference step [m] used for offset probes
    grad_h: f64,
    /// per-in-domain-particle probe offset signs (+1, -1, or 0) along `[x, y, z]`
    grad_signs: Vec<[f64; 3]>,
    /// whether any particle has a non-zero cached velocity gradient
    has_grad: bool,
    /// cached fluid density [kg/m³] per particle
    rho_fluid: Vec<f64>,
    /// drag force [N] applied to each particle on the last update (negated for two-way `VFORCE`)
    last_drag: Vec<V3>,
    total_drag: V3,
    mean_drag: f64,
    mean_slip: f64,
    in_domain: usize,
}

/// Computes Schiller–Naumann aerodynamic drag and Archimedes buoyancy for a CFD-coupled Chrono
/// `ChParticleCloud`, applies the resulting per-particle forces via `Sim::particles_set_forces`,
/// and updates the cloud's diagnostic totals.
///
/// Governing equations (SI units):
/// - Particle volume and mass: `V_p = (4/3) π r³`, `m_p = ρ_p V_p`, diameter `d_p = 2 r`.
/// - First-order spatial Taylor expansion of local fluid velocity across mechanical substeps:
///   `u_f(x_p(t)) = u_0 + G · clamp(x_p(t) − x_0, −2 Δx .. 2 Δx)` where `G_ij = ∂u_i / ∂x_j` [1/s].
/// - Relative fluid velocity: `u_rel = u_f − v_p`, slip speed `s = ‖u_rel‖` [m/s].
/// - Particle Reynolds number: `Re_p = s d_p / ν_f` [-].
/// - Schiller–Naumann (1933) sphere drag correlation:
///   `C_D = (24 / Re_p)(1 + 0.15 Re_p^0.687)` for `Re_p < 1000`, `C_D = 0.44` for `Re_p ≥ 1000`.
/// - Linearized drag coefficient `k_d = ½ ρ_f C_D (π/4 d_p²) s` [N·s/m] with relaxation time `τ_p = m_p / k_d`.
/// - Exact exponential step-average limiter over `dt_eff` to prevent explicit overshoot on stiff/small
///   particles: `k_eff = (m_p / dt_eff)(1 − exp(−k_d dt_eff / m_p))` when `k_d dt_eff / m_p > 0.05`,
///   else `k_eff = k_d`; drag force `F_d = k_eff u_rel` [N].
/// - Archimedes buoyancy (when enabled): `F_b = −ρ_f V_p g` [N] (Chrono applies `+m_p g` internally).
fn compute_and_apply_cloud_drag(
    cl: &mut CfdCloud,
    sim: &mut Sim,
    nu: f64,
    rho_default: f64,
    g_dom: V3,
    dx: f64,
    dt_eff: f64,
) {
    let vel = sim.particles_get_vel(cl.cloud_id, cl.n);
    let pos = if cl.has_grad && dx > 0.0 { sim.particles_get_f64(cl.cloud_id, cl.n) } else { Vec::new() };
    let n = vel.len().min(cl.n);
    let mut forces = vec![[0.0; 3]; cl.n];
    let d_p = 2.0 * cl.radius;
    let area = 0.25 * PI * d_p * d_p;
    let lim = 2.0 * dx;
    let mut total_drag = [0.0; 3];
    let mut sum_drag_mag = 0.0;
    let mut sum_slip = 0.0;
    let mut in_domain = 0usize;

    for i in 0..n {
        if let Some(u0) = cl.u_fluid[i] {
            in_domain += 1;
            let uf = if cl.has_grad && i < pos.len() && i < cl.x_sample.len() && i < cl.u_grad.len() && lim > 0.0 {
                let dp = [
                    (pos[i][0] - cl.x_sample[i][0]).clamp(-lim, lim),
                    (pos[i][1] - cl.x_sample[i][1]).clamp(-lim, lim),
                    (pos[i][2] - cl.x_sample[i][2]).clamp(-lim, lim),
                ];
                let g = cl.u_grad[i];
                let u_ext = [
                    u0[0] + g[0][0] * dp[0] + g[0][1] * dp[1] + g[0][2] * dp[2],
                    u0[1] + g[1][0] * dp[0] + g[1][1] * dp[1] + g[1][2] * dp[2],
                    u0[2] + g[2][0] * dp[0] + g[2][1] * dp[1] + g[2][2] * dp[2],
                ];
                if u_ext.iter().all(|x| x.is_finite()) { u_ext } else { u0 }
            } else {
                u0
            };
            let rho_f = if cl.rho_fluid[i] > 0.0 { cl.rho_fluid[i] } else { rho_default };
            let u_rel = sub(uf, vel[i]);
            let s = norm(u_rel);
            let f_d = if s > 1e-12 && nu > 0.0 {
                let re = (s * d_p / nu).max(1e-12);
                let cd = if re < 1000.0 { (24.0 / re) * (1.0 + 0.15 * re.powf(0.687)) } else { 0.44 };
                let k_drag = 0.5 * rho_f * cd * area * s;
                let k_eff = if dt_eff > 0.0 && k_drag > 0.0 && cl.mass > 0.0 {
                    let ratio = (k_drag * dt_eff / cl.mass).min(50.0);
                    if ratio > 0.05 { (cl.mass / dt_eff) * (1.0 - (-ratio).exp()) } else { k_drag }
                } else {
                    k_drag
                };
                scale(u_rel, k_eff)
            } else {
                [0.0; 3]
            };
            let f_b = if cl.buoyancy { scale(g_dom, -rho_f * cl.vol) } else { [0.0; 3] };
            forces[i] = add(f_d, f_b);
            cl.last_drag[i] = f_d;
            total_drag = add(total_drag, f_d);
            sum_drag_mag += norm(f_d);
            sum_slip += s;
        } else {
            forces[i] = [0.0; 3];
            cl.last_drag[i] = [0.0; 3];
        }
    }
    for i in n..cl.n {
        cl.last_drag[i] = [0.0; 3];
    }

    sim.particles_set_forces(cl.cloud_id, &forces);
    cl.total_drag = total_drag;
    cl.in_domain = in_domain;
    if in_domain > 0 {
        let inv = 1.0 / in_domain as f64;
        cl.mean_drag = sum_drag_mag * inv;
        cl.mean_slip = sum_slip * inv;
    } else {
        cl.mean_drag = 0.0;
        cl.mean_slip = 0.0;
    }
}

/// One Lagrangian particle set (`PSEED` id `0..=255`) and its last-step statistics.
#[derive(Clone)]
struct PartSet {
    comp: String,
    id: u16,
    coupled: bool,
    m_p: f64,
    active_count: f64,
    mean_pos: [f64; 3],
    mean_vel: [f64; 3],
    mean_speed: f64,
    max_speed: f64,
    kinetic_energy: f64,
}

/// Per-object state mutated during a strong-FSI sub-iteration.
struct ObjSaved {
    f_app: V3,
    tq_app: V3,
    f_sent: V3,
    flex_loads: Option<(Vec<V3>, Vec<V3>)>,
    ibm_state: Option<(Option<(V3, V3)>, Option<(V3, V3)>, V3, V3)>,
    heat_pending: f64,
    cpl_q: f64,
    cpl_g: f64,
    cpl_tf: f64,
    cpl_dt: f64,
    t_prev: f64,
    t_wall: f64,
    tw_ramp: (f64, f64),
    q_heat: f64,
    q_fluid: f64,
    h: f64,
    stiff_warned: bool,
    rest: Option<(V3, [f64; 4])>,
    pose_sent: Option<(V3, [f64; 4])>,
    rotor: Option<(f64, f64)>,
}

/// What a domain changes in a call beyond the lattice, kept at the start of a strongly coupled step.
struct DomSaved {
    steps: u64,
    frames: usize,
    p_mean: Vec<Option<f64>>,
    /// far-field velocity and fictitious force last sent: `RESTORE` returns the lattice (its far-field cells) to the
    /// values of the save, so the resend guards must forget what the iterations sent
    last_ff: V3,
    last_gf: V3,
    /// per-object coupling, thermal, resting-pose and rotor state at the save (in the order of `objs`)
    objs: Vec<ObjSaved>,
    fs_metrics: (f64, f64, f64, f64),
    t_fluid_range: (f64, f64),
    total_mass: f64,
    part_sets: Vec<PartSet>,
    frozen_active: bool,
    auto_frozen: bool,
    auto_freeze_streak: u32,
    auto_freeze_prev: Option<(f64, Vec<V3>, Vec<V3>, Vec<f64>)>,
    follow_wall_app: (bool, V3, V3),
    comp_extrema: (f64, f64, f64),
}

/// Reactions of the transported species in a lattice and what they did in the last step.
struct Reacting {
    tab: react::Table,
    /// per reaction: fuel burned and fuel fed through the far-field faces and the inlets [kg/s]
    burned: Vec<f64>,
    fed: Vec<f64>,
    /// heat release rate [W], most chemistry substeps of a cell per scalar update
    q: f64,
    sub: f64,
    /// an inlet's gas releases enough heat to make the constant-density lattice questionable (warned once)
    warned: bool,
}

/// The species a domain carries (mass fractions), with the mechanism of the Gas Setup for molar masses and enthalpies.
struct SpeciesSet {
    mech: Arc<crate::gas::thermo::Mech>,
    /// transported species: names and mechanism indices; the lumped rest of the mixture: name and molar mass [kg/kmol]
    names: Vec<String>,
    idx: Vec<usize>,
    rest: String,
    w_rest: f64,
    /// ambient composition (all species of the mechanism, mass fractions)
    y_amb: Vec<f64>,
}

impl SpeciesSet {
    /// The transported mass fractions of a full composition.
    fn pick(&self, y: &[f64]) -> Vec<f64> {
        self.idx.iter().map(|k| y.get(*k).copied().unwrap_or(0.0).clamp(0.0, 1.0)).collect()
    }
    fn w(&self, k: usize) -> f64 {
        self.mech.species[self.idx[k]].w
    }
    /// Mole fractions of the transported species and of the rest, and the molar mass of the mixture [kg/kmol], of the
    /// transported mass fractions `y`.
    fn moles(&self, y: &[f32]) -> (Vec<f32>, f32, f32) {
        let rest = (1.0 - y.iter().map(|v| v.clamp(0.0, 1.0)).sum::<f32>()).max(0.0);
        let mut inv = rest as f64 / self.w_rest;
        for (k, v) in y.iter().enumerate() {
            inv += v.clamp(0.0, 1.0) as f64 / self.w(k);
        }
        let m = if inv > 0.0 { 1.0 / inv } else { self.w_rest };
        let x = y.iter().enumerate().map(|(k, v)| (v.clamp(0.0, 1.0) as f64 * m / self.w(k)) as f32).collect();
        (x, (rest as f64 * m / self.w_rest) as f32, m as f32)
    }
    /// Extra fields of the result views: Y of every species and of the rest, X of every species and of the rest, the
    /// molar mass of the mixture.
    fn metas(&self) -> Vec<ExtraMeta> {
        let m =
            |name: String, unit: &str| ExtraMeta { name, unit: unit.into(), group: "Species".into(), signed: false };
        let mut v: Vec<ExtraMeta> = self.names.iter().map(|n| m(format!("Y_{n}"), "-")).collect();
        v.push(m(format!("Y rest ({})", self.rest), "-"));
        v.extend(self.names.iter().map(|n| m(format!("X_{n}"), "-")));
        v.push(m(format!("X rest ({})", self.rest), "-"));
        v.push(m("mixture molar mass".into(), "kg/kmol"));
        v
    }
    /// The extra planes / volumes of `metas` from the species planes (n values each).
    fn extras(&self, planes: &[&[f32]], n: usize) -> Vec<Vec<f32>> {
        let ns = self.names.len();
        let mut out: Vec<Vec<f32>> = (0..2 * ns + 3).map(|_| Vec::with_capacity(n)).collect();
        let mut y = vec![0.0f32; ns];
        for i in 0..n {
            for k in 0..ns {
                y[k] = planes[k].get(i).copied().unwrap_or(0.0);
            }
            let (x, xr, mm) = self.moles(&y);
            for k in 0..ns {
                out[k].push(y[k]);
                out[ns + 1 + k].push(x[k]);
            }
            out[ns].push((1.0 - y.iter().map(|v| v.clamp(0.0, 1.0)).sum::<f32>()).max(0.0));
            out[2 * ns + 1].push(xr);
            out[2 * ns + 2].push(mm);
        }
        out
    }
}

/// Live magnetic induction **B** sampled from a wired `mag_domain_*` FE domain.
#[derive(Clone)]
struct MhdLive {
    mag_comp_id: u32,
    sample_pts: Vec<V3>,
    sigma_lat: f64,
    e_lat: V3,
    wall_c: f64,
    last_b: V3,
    sent_once: bool,
}

/// Live dielectrophoresis $\nabla|\mathbf{E}|^2$ grid coupled from a wired electrostatic `fe_solid` part.
#[derive(Clone)]
struct DepLive {
    part_id: u16,
    electro_comp_id: u32,
    alpha_lat: f64,
    dims: [usize; 3],
    lo: V3,
    size: V3,
    dim3: bool,
    last_sig: Option<u64>,
}

/// A hot-gas or hydraulic liquid inlet: source cells behind an opening of a face, fed by the gas/liquid network or its own attributes.
struct Inlet {
    comp: String,
    comp_id: u32,
    /// SOURCE id of the helper (VFORCE id 1000 + it for the jet momentum)
    src: u32,
    /// source cell centers (lattice coordinates, x y z per cell), cells per layer, area of the opening [m²], inward normal
    points: Vec<f32>,
    per_layer: usize,
    area: f64,
    normal: V3,
    momentum: bool,
    /// the gas network feeds it (its reservoir: resolved at the first step)
    gas: bool,
    /// a liquid hydraulic network feeds it (`liquid` interface wired)
    liquid: bool,
    vi: Option<usize>,
    /// cached species index map from `gas::net::Runtime.mech` (possibly active-species compacted)
    /// into this domain's full `SpeciesSet.mech`
    gas_sp_map: Option<Vec<Option<usize>>>,
    flow: FnSpec,
    /// its own mass flow follows the startup ramp of the domain (own flow that does not start from zero; the flow of
    /// the gas network is not ramped, so that the two domains exchange the same mass)
    ramp: bool,
    t_fn: FnSpec,
    /// composition of the own attributes (full, mass fractions)
    y_own: Vec<f64>,
    /// sample point of the fluid at the opening (lattice coordinates, in front of the source cells) and its index in the
    /// domain's samples
    probe: V3,
    sample: usize,
    /// ambient pressure of the Gas Setup [Pa] (the reservoir pressure is it plus the gauge pressure at the opening)
    p_amb: f64,
    /// mass [kg] and sensible enthalpy [J] not yet given to the lattice (a step without LBM steps)
    pending: (f64, f64),
    /// last step: mass flow [kg/s], sensible enthalpy flow [W], gas temperature, equivalent temperature [K], jet speed [m/s]
    mdot: f64,
    q_sens: f64,
    t_gas: f64,
    t_eq: f64,
    u_jet: f64,
    /// composition of the gas of the last step (full, mass fractions)
    y_now: Vec<f64>,
    /// mass the gas network drew out of the box through the opening since the start [kg]: the lattice keeps it (an inlet
    /// only adds gas), so the two domains' mass balances differ by it
    backflow: f64,
}

/// State and RAII GPU concurrency permits held across an in-flight asynchronous CFD step.
struct AsyncStepPending {
    t0: f64,
    dt: f64,
    _gpu_permits: Vec<helper::GpuStepPermit>,
}

/// Convenience alias for [`CfdRt`].
pub type Runtime = CfdRt;

/// The CFD domains of a model, co-simulated with Chrono and the thermal network.
pub struct CfdRt {
    domains: Vec<Dom>,
    pub out: Vec<f64>,
    /// request a field frame with the next step (set by the study loop before a result frame)
    pub want_field: bool,
    g: V3,
    t_end: f64,
    /// running means over the second half of the run: (component, name, unit, sum, count)
    means: Vec<(String, String, String, f64, f64)>,
    /// the sound of all rotors together at their combined microphone (two rotors or more)
    comb: acoustic::Combined,
    /// strong fluid–structure coupling of the domains (None: staggered)
    strong: Option<Strong>,
    saved_fn: HashMap<(String, String), FnSpec>,
    /// pending asynchronous step and batch GPU permits while `begin_async_step` is in flight
    async_pending: Option<AsyncStepPending>,
    /// strictly RT-gated fast mode (default `false` — never active in Regular, Opt/FD, MC, or V&V runs)
    rt_fast_mode: bool,
    /// ensures the async CFD eligibility diagnostic line is logged at most once per runtime
    async_diag_logged: std::sync::atomic::AtomicBool,
}

/// Floor of the residual scale of the strong coupling, as a fraction of the reference speed per interface component.
const RES_FLOOR: f64 = 0.01;

/// State of the strongly coupled step (see `coupling.rs`): sub-iterations of the lattice calls and the
/// Chrono step on the interface velocities until they agree.
struct Strong {
    max_iter: usize,
    tol: f64,
    update: coupling::Update,
    /// interface velocities at the start of the previous step (predictor ũ₀ = uⁿ + Δt·aⁿ)
    u_prev: Option<Vec<f64>>,
    /// reference speed of the residual [m/s] (the largest reference speed of the domains)
    u_ref: f64,
    /// steps that ended at the iteration limit (warned once, counted in the metrics), steps and sub-iterations so far
    unconverged: usize,
    steps: usize,
    iters: usize,
}
