//! Glue between the model map and the `omp-lbm` Protocol v3 helper: building the lattice of every CFD Fluid Domain
//! from its wired objects, the staggered co-simulation with Chrono (bodies, rotor shafts, mount bodies)
//! and the thermal network (heat interfaces of immersed bodies), probes, rotor noise, field frames and checks.
//!
//! Units: the helper works in lattice units. A domain of cell size Δx whose reference speed U_ref maps to
//! the lattice velocity u_lat has the LBM time step Δt = u_lat·Δx/U_ref; then
//! ν_lat = ν·Δt/Δx², forces F = F_lat·ρ·Δx⁴/Δt², torques M = M_lat·ρ·Δx⁵/Δt², pressures
//! p = ρ·(Δx/Δt)²·(ρ_lat − 1)/3, temperatures T = T0 + (T_lat − 1)·T_scale. A 2D lattice is one cell
//! deep: its loads are per unit depth times the z size of the box (the span of the 2D model).

use super::acoustic;
use super::coupling;
use super::defs::{detailed, fluid_props, is_cfd, is_dim3, BCS, BODY_SOURCES, COUPLINGS, DEP_CM_MODES, DIMS, FACES, FSI_MODES, HEAT_MODES, INLET, INLET_MODES, LIQUID, LIQUID_SOURCES, OPENINGS, PARTICLES, PARTICLE_MODES, PARTICLE_REGIONS, PRECISIONS, RHEOLOGIES, ROTOR_MODELS};
use super::defs::{EROSION_MODES, EVAP_MODES, PROBE_MODES};
use crate::biomed::dep::{EPS0, DepMedium, DepParticle, clausius_mossotti};
use super::fsi::{self, mass_props, Anchor, Flex, FlexKind, Markers};
use super::geom::{self, add, cross, dot, norm, qaxis, qconj, qmul, qrot, scale, sub, unit, Tri, V3};
use super::helper::{self, DeviceInfo, Helper, Reply};
use super::post;
use super::react::{self, REACTIONS};
use super::spray;
use super::viz::{CfdViz, DomainViz, ExtraMeta, ExtraPlane, FieldFrame, ObjKind, ObjViz, PartFrame, PartSetViz, ProbeViz, QField, SubdomainViz, SurfFrame, SurfViz, VolFrame};
use crate::assemble::{euler_quat, Ctx, NodeSet, Probe, P};
use crate::chrono::{FrameRef, Sim};
use crate::model::{FnSpec, Project, StudyKind};
use crate::validate::Issue;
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
    /// bounding radius about the reference point [m]
    reach: f64,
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
            let (fl, tl) = rigid_body_local_wrench(self.f_app, self.tq_app, self.c, self.f_buoy, self.p_buoy, self.body_pos, self.body_q);
            for k in 0..3 {
                sim.function_set_const(fns[k], fl[k]);
                sim.function_set_const(fns[3 + k], tl[k]);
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
    /// the box accelerates with a followed body: the fictitious force −a goes to the fluid (GFORCE), its last value
    gforce: bool,
    last_gf: V3,
    /// passive temperature field (transported scalar of the helper, no buoyancy)
    passive: bool,
    /// transported species (None: none)
    sp: Option<SpeciesSet>,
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
    /// free-surface VOF mode (`fs=1`) and last step metrics (`liquid mass` [kg], `liquid volume` [m³], `interface cells` [-])
    free_surface: bool,
    fs_mass: f64,
    fs_vol: f64,
    fs_iface: f64,
    /// time after which momentum LBM freezes (`0`: disabled), and whether `FROZEN_FLOW 1` has been sent
    frozen_flow_after: f64,
    frozen_active: bool,
    /// whether the `omp-lbm` helper supports `FROZEN_FLOW` (`frozen=1` capability)
    can_freeze: bool,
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
fn compute_and_apply_cloud_drag(cl: &mut CfdCloud, sim: &mut Sim, nu: f64, rho_default: f64, g_dom: V3, dx: f64, dt_eff: f64) {
    let vel = sim.particles_get_vel(cl.cloud_id, cl.n);
    let pos = if cl.has_grad && dx > 0.0 {
        sim.particles_get_f64(cl.cloud_id, cl.n)
    } else {
        Vec::new()
    };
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
                let cd = if re < 1000.0 {
                    (24.0 / re) * (1.0 + 0.15 * re.powf(0.687))
                } else {
                    0.44
                };
                let k_drag = 0.5 * rho_f * cd * area * s;
                let k_eff = if dt_eff > 0.0 && k_drag > 0.0 && cl.mass > 0.0 {
                    let ratio = (k_drag * dt_eff / cl.mass).min(50.0);
                    if ratio > 0.05 {
                        (cl.mass / dt_eff) * (1.0 - (-ratio).exp())
                    } else {
                        k_drag
                    }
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
    fs_metrics: (f64, f64, f64),
    part_sets: Vec<PartSet>,
    frozen_active: bool,
    auto_frozen: bool,
    auto_freeze_streak: u32,
    auto_freeze_prev: Option<(f64, Vec<V3>, Vec<V3>, Vec<f64>)>,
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
        let m = |name: String, unit: &str| ExtraMeta { name, unit: unit.into(), group: "Species".into(), signed: false };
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

/// A hot-gas inlet: source cells behind an opening of a face, fed by the gas network or its own attributes.
struct Inlet {
    comp: String,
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

fn connected_comp_iface(project: &Project, comp: u32, iface: &str) -> Option<(u32, String)> {
    project.connections.iter().find_map(|c| {
        if c.a.comp == comp && c.a.interface == iface {
            Some((c.b.comp, c.b.interface.clone()))
        } else if c.b.comp == comp && c.b.interface == iface {
            Some((c.a.comp, c.a.interface.clone()))
        } else {
            None
        }
    })
}

fn connected_comp_ifaces(project: &Project, comp: u32, iface: &str) -> Vec<(u32, String)> {
    project
        .connections
        .iter()
        .filter_map(|c| {
            if c.a.comp == comp && c.a.interface == iface {
                Some((c.b.comp, c.b.interface.clone()))
            } else if c.b.comp == comp && c.b.interface == iface {
                Some((c.a.comp, c.a.interface.clone()))
            } else {
                None
            }
        })
        .collect()
}

/// All other components sharing the same `(comp, interface)` connection group as `(comp, iface)`
/// (matching `assemble.rs` union-find over interface nodes without crossing between distinct
/// interfaces of the same component), deduplicated in deterministic discovery order.
fn mech_group_comps<'a>(project: &'a Project, comp: u32, iface: &str) -> Vec<&'a crate::model::Component> {
    use std::collections::{HashSet, VecDeque};
    let mut visited: HashSet<(u32, String)> = HashSet::new();
    let mut queue: VecDeque<(u32, String)> = VecDeque::new();
    let start = (comp, iface.to_string());
    visited.insert(start.clone());
    queue.push_back(start);
    let mut seen_comp: HashSet<u32> = HashSet::new();
    seen_comp.insert(comp);
    let mut out = Vec::new();
    while let Some((cur_c, cur_i)) = queue.pop_front() {
        for (nc, ni) in connected_comp_ifaces(project, cur_c, &cur_i) {
            if visited.insert((nc, ni.clone())) {
                queue.push_back((nc, ni));
            }
            if seen_comp.insert(nc)
                && let Some(c) = project.comp(nc)
            {
                out.push(c);
            }
        }
    }
    out
}

/// Deterministic SplitMix64 generator returning uniform values in `[0, 1)`.
fn next_u01(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn point_in_poly_2d(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n.saturating_sub(1);
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        let intersect = ((yi > p[1]) != (yj > p[1]))
            && (p[0] < (xj - xi) * (p[1] - yi) / (yj - yi) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn ray_x_hits_tri(p: V3, t: &Tri) -> bool {
    let (v0, v1, v2) = (t[0], t[1], t[2]);
    let e1 = sub(v1, v0);
    let e2 = sub(v2, v0);
    // ray direction d = (1, 0, 0) => d x e2 = (0, -e2_z, e2_y)
    let h = [0.0, -e2[2], e2[1]];
    let a = dot(e1, h);
    if a.abs() < 1e-14 {
        return false;
    }
    let f = 1.0 / a;
    let s = sub(p, v0);
    let u = f * dot(s, h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = cross(s, e1);
    let v = f * q[0];
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    let dist = f * dot(e2, q);
    dist > 1e-12
}

fn point_in_mesh_3d(p: V3, mesh: &[Tri]) -> bool {
    let mut hits = 0usize;
    for t in mesh {
        if ray_x_hits_tri(p, t) {
            hits += 1;
        }
    }
    hits % 2 == 1
}

/// Generates deterministic world-meter initial positions `[x, y, z]` for a `cfd_particles` component.
/// `limit`: optional cap (used by 3D scene preview for large particle counts).
pub(super) fn seed_particle_positions(
    project: &Project,
    case: usize,
    comp: &crate::model::Component,
    dim3: bool,
    z_plane: f64,
    limit: Option<usize>,
) -> Result<Vec<V3>, String> {
    let mp = P { comp, project, case };
    let total = mp.int("count")?;
    if total <= 0 {
        return Err(format!("{}: particle count must be positive ({total})", comp.name));
    }
    let total = total as usize;
    let n = limit.map_or(total, |cap| total.min(cap));
    let mut rng = (mp.int("seed")? as u64) ^ 0xA076_1D64_78BD_642F;
    let region = mp.choice("region");
    if region == PARTICLE_REGIONS[1] {
        let mut c = mp.vec3("center")?;
        if !dim3 {
            c[2] = z_plane;
        }
        return Ok(vec![c; n]);
    }
    if region == PARTICLE_REGIONS[0] {
        let c = mp.vec3("center")?;
        let sz = mp.vec3("size")?;
        if sz[0] < 0.0 || sz[1] < 0.0 || (dim3 && sz[2] < 0.0) {
            return Err(format!("{}: seed box size must be non-negative", comp.name));
        }
        let mut pts = Vec::with_capacity(n);
        for _ in 0..n {
            let x = c[0] + (next_u01(&mut rng) - 0.5) * sz[0];
            let y = c[1] + (next_u01(&mut rng) - 0.5) * sz[1];
            let z = if dim3 { c[2] + (next_u01(&mut rng) - 0.5) * sz[2] } else { z_plane };
            pts.push([x, y, z]);
        }
        return Ok(pts);
    }
    // Geometry asset
    let Some(gr) = &comp.geom else {
        return Err(format!("{}: bind a Geometry Asset for seed region '{}'", comp.name, PARTICLE_REGIONS[2]));
    };
    let asset = project
        .geometry(gr.asset_id)
        .ok_or_else(|| format!("{}: Geometry Asset #{} not found", comp.name, gr.asset_id))?;
    let (mesh, poly, _) = asset_to_cfd_geom(project, case, asset, dim3, None)?;
    if dim3 {
        if mesh.is_empty() {
            return Err(format!("{}: bound Geometry Asset produced an empty 3D mesh", comp.name));
        }
        let (lo, hi) = geom::bounds(&mesh);
        let mut pts = Vec::with_capacity(n);
        let max_tries = (n * 500).max(10_000);
        let mut tries = 0usize;
        while pts.len() < n && tries < max_tries {
            tries += 1;
            let p = [
                lo[0] + next_u01(&mut rng) * (hi[0] - lo[0]),
                lo[1] + next_u01(&mut rng) * (hi[1] - lo[1]),
                lo[2] + next_u01(&mut rng) * (hi[2] - lo[2]),
            ];
            if point_in_mesh_3d(p, &mesh) {
                pts.push(p);
            }
        }
        if pts.len() < n {
            return Err(format!("{}: bound Geometry Asset has zero or degenerate interior volume for particle seeding", comp.name));
        }
        Ok(pts)
    } else {
        if poly.len() < 3 {
            return Err(format!("{}: bound Geometry Asset produced an empty 2D polygon", comp.name));
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in &poly {
            lo[0] = lo[0].min(p[0]);
            lo[1] = lo[1].min(p[1]);
            hi[0] = hi[0].max(p[0]);
            hi[1] = hi[1].max(p[1]);
        }
        let mut pts = Vec::with_capacity(n);
        let max_tries = (n * 500).max(10_000);
        let mut tries = 0usize;
        while pts.len() < n && tries < max_tries {
            tries += 1;
            let x = lo[0] + next_u01(&mut rng) * (hi[0] - lo[0]);
            let y = lo[1] + next_u01(&mut rng) * (hi[1] - lo[1]);
            if point_in_poly_2d([x, y], &poly) {
                pts.push([x, y, z_plane]);
            }
        }
        if pts.len() < n {
            return Err(format!("{}: bound Geometry Asset has zero or degenerate 2D area for particle seeding", comp.name));
        }
        Ok(pts)
    }
}

/// Parses comma-separated non-negative device ids (empty string -> empty Vec).
fn parse_device_ids(raw: &str) -> Result<Vec<i32>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(vec![]);
    }
    let mut ids = Vec::new();
    for tok in trimmed.split(',') {
        let t = tok.trim();
        let id = t.parse::<i32>().map_err(|_| format!("invalid device id '{t}' in devices list '{raw}' (expected comma-separated non-negative integers)"))?;
        if id < 0 {
            return Err(format!("device id {id} in '{raw}' must be >= 0"));
        }
        ids.push(id);
    }
    Ok(ids)
}

/// Parsed `device_weights` specification for `omp-lbm` `INIT weights=...`.
enum ParsedDeviceWeights {
    Default,
    Auto,
    Uniform,
    Explicit(Vec<f64>),
}

impl ParsedDeviceWeights {
    fn to_init_arg(&self) -> Option<String> {
        match self {
            Self::Default => None,
            Self::Auto => Some("auto".to_string()),
            Self::Uniform => Some("uniform".to_string()),
            Self::Explicit(ws) => Some(ws.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(",")),
        }
    }
}

/// Parses and validates optional `device_weights` (`""`, `"auto"`, `"uniform"`, or comma-separated
/// positive finite numbers matching `expected_count` when `Some`).
fn parse_device_weights(raw: &str, expected_count: Option<usize>) -> Result<ParsedDeviceWeights, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(ParsedDeviceWeights::Default);
    }
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(ParsedDeviceWeights::Auto);
    }
    if trimmed.eq_ignore_ascii_case("uniform") {
        return Ok(ParsedDeviceWeights::Uniform);
    }
    let mut vals = Vec::new();
    for tok in trimmed.split(',') {
        let t = tok.trim();
        let w = t.parse::<f64>().map_err(|_| {
            format!("invalid device weight '{t}' in 'Device weights' '{raw}' (expected 'auto', 'uniform', or comma-separated positive numbers)")
        })?;
        if !(w.is_finite() && w > 0.0) {
            return Err(format!("device weight '{t}' in 'Device weights' '{raw}' must be positive and finite"));
        }
        vals.push(w);
    }
    if let Some(n) = expected_count
        && vals.len() != n
    {
        return Err(format!(
            "'Device weights' has {} entries, which does not match {} selected device(s)",
            vals.len(),
            n
        ));
    }
    Ok(ParsedDeviceWeights::Explicit(vals))
}

/// Computes `(unique_device_id, fraction_of_total_bytes)` for each distinct device in `dev_ids`,
/// using explicit `device_weights` when provided (and matching `dev_ids.len()`) or uniform slot
/// shares otherwise.
fn per_device_weight_shares(dev_ids: &[i32], weights: Option<&ParsedDeviceWeights>) -> Vec<(i32, f64)> {
    if dev_ids.is_empty() {
        return vec![];
    }
    let mut uniq = dev_ids.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    let explicit_ws = match weights {
        Some(ParsedDeviceWeights::Explicit(ws)) if ws.len() == dev_ids.len() => Some(ws.as_slice()),
        _ => None,
    };
    let w_sum: f64 = explicit_ws.map(|ws| ws.iter().sum::<f64>()).unwrap_or(0.0);
    uniq.into_iter()
        .map(|did| {
            let share = if let Some(ws) = explicit_ws
                && w_sum > 0.0
            {
                let dev_w: f64 = dev_ids
                    .iter()
                    .zip(ws.iter())
                    .filter(|&(&id, _)| id == did)
                    .map(|(_, &w)| w)
                    .sum();
                dev_w / w_sum
            } else {
                let cnt = dev_ids.iter().filter(|&&id| id == did).count() as f64;
                cnt / dev_ids.len() as f64
            };
            (did, share)
        })
        .collect()
}

/// Center and extent `[dx, dy, dz]` of a `cfd_domain` from its bound `GeometryAsset`
/// (or legacy `center`/`size` params if unbound).
pub(super) fn domain_bounds(project: &Project, case: usize, d: &crate::model::Component, dim3: bool) -> Result<(V3, V3), String> {
    if let Some(gr) = &d.geom {
        let asset = project
            .geometry(gr.asset_id)
            .ok_or_else(|| format!("{}: Geometry Asset #{} not found", d.name, gr.asset_id))?;
        let env = crate::geom::eval::case_env(&project.cases, case);
        let depth_or = |dz: f64| -> f64 {
            if dim3 {
                dz
            } else if asset.dim == crate::geom::GeomDim::D2 || d.params.contains_key("depth") {
                P { comp: d, project, case }.num("depth").unwrap_or(1.0)
            } else if dz > 0.0 {
                dz
            } else {
                P { comp: d, project, case }.num("depth").unwrap_or(1.0)
            }
        };
        match asset.single_primitive(&env)? {
            Some(crate::geom::eval::EvaluatedPrimitive::Box { center, size, rot_deg })
                if rot_deg.iter().all(|a| a.abs() < 1e-12) =>
            {
                return Ok((center, [size[0], size[1], depth_or(size[2])]));
            }
            Some(crate::geom::eval::EvaluatedPrimitive::Sphere { center, radius }) => {
                let d2 = 2.0 * radius;
                return Ok((center, [d2, d2, depth_or(d2)]));
            }
            Some(crate::geom::eval::EvaluatedPrimitive::Rect { center, size, angle_deg })
                if angle_deg.abs() < 1e-12 && !dim3 && asset.plane == crate::fe::Plane::default() =>
            {
                return Ok(([center[0], center[1], 0.0], [size[0], size[1], depth_or(0.0)]));
            }
            Some(crate::geom::eval::EvaluatedPrimitive::Circle { center, radius })
                if !dim3 && asset.plane == crate::fe::Plane::default() =>
            {
                let d2 = 2.0 * radius;
                return Ok(([center[0], center[1], 0.0], [d2, d2, depth_or(0.0)]));
            }
            _ => {}
        }
        let preview = crate::geom::eval::eval_preview(asset, &env, Some(&project.geometries))?;
        let pts = if !preview.verts.is_empty() { &preview.verts } else { &preview.edge_pts };
        if !pts.is_empty() {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for p in pts {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            let center = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
            let size = [hi[0] - lo[0], hi[1] - lo[1], depth_or(hi[2] - lo[2])];
            return Ok((center, size));
        }
    }
    if d.params.contains_key("size") {
        let dp = P { comp: d, project, case };
        let mut sz = dp.vec3("size")?;
        if !dim3 && d.params.contains_key("depth") {
            sz[2] = dp.num("depth").unwrap_or(sz[2]);
        }
        return Ok((dp.vec3("center").unwrap_or([0.0; 3]), sz));
    }
    Err(format!("{}: bind a Geometry Asset to define the CFD domain box", d.name))
}

/// Converts a `GeometryAsset` into a 3D triangle mesh (when `dim3`) or a 2D closed polygon outline
/// (when `!dim3`), plus an optional `(Corr, l_char)` hint for forced-convection correlations.
pub(super) fn asset_to_cfd_geom(
    project: &Project,
    case: usize,
    asset: &crate::geom::GeometryAsset,
    dim3: bool,
    tilt_q: Option<[f64; 4]>,
) -> Result<(Vec<Tri>, Vec<[f64; 2]>, Option<(Corr, f64)>), String> {
    use crate::geom::GeomDim;
    use crate::geom::eval::EvaluatedPrimitive;
    let env = crate::geom::eval::case_env(&project.cases, case);
    let single = asset.single_primitive(&env)?;
    let corr_hint = match &single {
        Some(EvaluatedPrimitive::Sphere { radius, .. }) => {
            Some((if dim3 { Corr::Sphere } else { Corr::Cylinder }, 2.0 * radius))
        }
        Some(EvaluatedPrimitive::Cylinder { radius, .. } | EvaluatedPrimitive::Circle { radius, .. }) => {
            Some((Corr::Cylinder, 2.0 * radius))
        }
        _ => None,
    };
    if dim3 {
        match single {
            Some(EvaluatedPrimitive::Box { center, size, rot_deg }) => {
                let q = euler_quat(rot_deg);
                let m = geom::box_mesh(size)
                    .into_iter()
                    .map(|t| t.map(|p| add(center, qrot(q, p))))
                    .collect();
                return Ok((m, vec![], corr_hint));
            }
            Some(EvaluatedPrimitive::Sphere { center, radius }) => {
                let m = geom::sphere_mesh(radius, 24)
                    .into_iter()
                    .map(|t| t.map(|p| add(center, p)))
                    .collect();
                return Ok((m, vec![], corr_hint));
            }
            Some(EvaluatedPrimitive::Cylinder { a, b, radius }) => {
                let ax = sub(b, a);
                let len = norm(ax);
                if len > 1e-12 {
                    let ctr = scale(add(a, b), 0.5);
                    let q = geom::q_from_z(ax);
                    let m = geom::cylinder_mesh(radius, len, 48)
                        .into_iter()
                        .map(|t| t.map(|p| add(ctr, qrot(q, p))))
                        .collect();
                    return Ok((m, vec![], corr_hint));
                }
            }
            _ => {}
        }
        let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&project.geometries))?;
        let v = &outcome.preview.verts;
        let mesh: Vec<Tri> = outcome
            .preview
            .tris
            .iter()
            .map(|t| [v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]])
            .collect();
        return Ok((mesh, vec![], corr_hint));
    }

    // 2D domain: exact 2D region rings if 2D asset, else convex hull of projected 3D vertices
    let map_2d = |p: [f64; 2]| -> [f64; 2] {
        let w = if asset.plane == crate::fe::Plane::default() {
            [p[0], p[1], 0.0]
        } else {
            asset.plane.to_world(p)
        };
        let r = match tilt_q {
            Some(qt) => qrot(qt, w),
            None => w,
        };
        [r[0], r[1]]
    };
    // Single union Circle uses 96 segments before region(auto_tol()) (50-gon has 0.26% area deficit).
    if asset.dim == GeomDim::D2
        && let Some(EvaluatedPrimitive::Circle { center, radius }) = single
    {
        let poly: Vec<[f64; 2]> = geom::circle(radius, 96)
            .into_iter()
            .map(|p| map_2d([center[0] + p[0], center[1] + p[1]]))
            .collect();
        return Ok((vec![], poly, corr_hint));
    }
    let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&project.geometries))?;
    if asset.dim == GeomDim::D2
        && let Some(ref g2) = outcome.geom2d
    {
        let tol = g2.auto_tol();
        let rings = g2.region(tol);
        if let Some(ring) = rings.into_iter().find(|r| crate::geom2d::ring_area(r) > 0.0) {
            let poly: Vec<[f64; 2]> = if asset.plane == crate::fe::Plane::default() && tilt_q.is_none() {
                ring
            } else {
                ring.into_iter().map(map_2d).collect()
            };
            return Ok((vec![], poly, corr_hint));
        }
    }
    let pts: Vec<[f64; 2]> = outcome
        .preview
        .verts
        .iter()
        .map(|p| {
            let r = match tilt_q {
                Some(qt) => qrot(qt, *p),
                None => *p,
            };
            [r[0], r[1]]
        })
        .collect();
    let poly = geom::convex_hull(pts);
    Ok((vec![], poly, corr_hint))
}

#[derive(Clone)]
pub(super) enum InletOpening {
    AllFace,
    Rect { u: f64, v: f64, hw: f64, hh: f64 },
    Circle { u: f64, v: f64, r: f64 },
    Polys { rings: Vec<Vec<[f64; 2]>> },
    Selectors { sels: Vec<crate::geom::GeomSelector> },
    Box3D { lo: V3, hi: V3 },
}

pub(super) struct InletSpec {
    pub fi: usize,
    pub label: String,
    pub opening: InletOpening,
}

impl InletSpec {
    pub fn contains_uv(&self, u: f64, v: f64, p3: V3, dim3: bool) -> bool {
        match &self.opening {
            InletOpening::AllFace => true,
            InletOpening::Rect { u: cu, v: cv, hw, hh } => (u - cu).abs() <= *hw && (!dim3 || (v - cv).abs() <= *hh),
            InletOpening::Circle { u: cu, v: cv, r } => {
                if dim3 {
                    (u - cu).hypot(v - cv) <= *r
                } else {
                    (u - cu).abs() <= *r
                }
            }
            InletOpening::Polys { rings } => {
                if dim3 {
                    crate::geom2d::point_in_region([u, v], rings)
                } else {
                    let (mut umin, mut umax) = (f64::INFINITY, f64::NEG_INFINITY);
                    for r in rings {
                        for p in r {
                            umin = umin.min(p[0]);
                            umax = umax.max(p[0]);
                        }
                    }
                    u >= umin && u <= umax
                }
            }
            InletOpening::Selectors { sels } => sels.iter().any(|s| match s {
                crate::geom::GeomSelector::Box { min, max } => (0..3).all(|k| p3[k] >= min[k] && p3[k] <= max[k]),
                crate::geom::GeomSelector::Sphere { center, radius } => {
                    norm(sub(p3, *center)) <= *radius
                }
                _ => false,
            }),
            InletOpening::Box3D { lo, hi } => {
                let (b0, b1) = match self.fi / 2 {
                    0 => (1, 2),
                    1 => (0, 2),
                    _ => (0, 1),
                };
                u >= lo[b0] && u <= hi[b0] && (!dim3 || (v >= lo[b1] && v <= hi[b1]))
            }
        }
    }

    pub fn center_uv(&self, lo: V3, bsize: V3) -> (f64, f64) {
        let (b0, b1) = match self.fi / 2 {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        match &self.opening {
            InletOpening::Rect { u, v, .. } | InletOpening::Circle { u, v, .. } => (*u, *v),
            InletOpening::Polys { rings } => {
                let (mut u0, mut u1, mut v0, mut v1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
                for r in rings {
                    for p in r {
                        u0 = u0.min(p[0]);
                        u1 = u1.max(p[0]);
                        v0 = v0.min(p[1]);
                        v1 = v1.max(p[1]);
                    }
                }
                if u0.is_finite() { (0.5 * (u0 + u1), 0.5 * (v0 + v1)) } else { (lo[b0] + 0.5 * bsize[b0], lo[b1] + 0.5 * bsize[b1]) }
            }
            InletOpening::Box3D { lo: blo, hi: bhi } => (0.5 * (blo[b0] + bhi[b0]), 0.5 * (blo[b1] + bhi[b1])),
            _ => (lo[b0] + 0.5 * bsize[b0], lo[b1] + 0.5 * bsize[b1]),
        }
    }

    pub fn area(&self, bsize: V3, dim3: bool, span: f64) -> f64 {
        let (b0, b1) = match self.fi / 2 {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        match &self.opening {
            InletOpening::AllFace => bsize[b0] * if dim3 { bsize[b1] } else { span },
            InletOpening::Rect { hw, hh, .. } => (2.0 * hw) * if dim3 { 2.0 * hh } else { span },
            InletOpening::Circle { r, .. } => if dim3 { PI * r * r } else { 2.0 * r * span },
            InletOpening::Polys { rings } => {
                if dim3 {
                    rings.iter().map(|r| crate::geom2d::ring_area(r)).sum::<f64>().abs()
                } else {
                    let (mut u0, mut u1) = (f64::INFINITY, f64::NEG_INFINITY);
                    for r in rings {
                        for p in r {
                            u0 = u0.min(p[0]);
                            u1 = u1.max(p[0]);
                        }
                    }
                    (u1 - u0).max(0.0) * span
                }
            }
            InletOpening::Box3D { lo, hi } => (hi[b0] - lo[b0]).abs() * if dim3 { (hi[b1] - lo[b1]).abs() } else { span },
            InletOpening::Selectors { .. } => bsize[b0] * if dim3 { bsize[b1] } else { span },
        }
    }
}

pub(super) fn inlet_spec(
    project: &Project,
    case: usize,
    dom_comp: &crate::model::Component,
    inlet_comp: &crate::model::Component,
    lo: V3,
    bsize: V3,
    dim3: bool,
) -> Result<InletSpec, String> {
    use crate::geom::{GeomDim, GeomSelector};
    use crate::geom::eval::EvaluatedPrimitive;
    let (_, dom_iface) = connected_comp_iface(project, inlet_comp.id, "domain")
        .ok_or_else(|| format!("{}: not wired to a CFD domain", inlet_comp.name))?;
    let dom_asset = dom_comp.geom.as_ref().and_then(|g| project.geometry(g.asset_id));
    let dom_idef = dom_asset.and_then(|a| a.interfaces.iter().find(|i| i.name == dom_iface));
    let mp = P { comp: inlet_comp, project, case };

    let fi: usize = if let Some(idef) = dom_idef {
        if let Some((point, normal)) = idef.selectors.iter().find_map(|s| match s {
            GeomSelector::Plane { point, normal, .. } => Some((*point, *normal)),
            _ => None,
        }) {
            let ax = if normal[0].abs() >= normal[1].abs() && normal[0].abs() >= normal[2].abs() {
                0
            } else if normal[1].abs() >= normal[2].abs() {
                1
            } else {
                2
            };
            let hi_side = (point[ax] - lo[ax]) > 0.5 * bsize[ax];
            2 * ax + usize::from(hi_side)
        } else {
            match idef.name.as_str() {
                "face x0" | "x min" => 0,
                "face x1" | "x max" => 1,
                "face y0" | "y min" => 2,
                "face y1" | "y max" => 3,
                "face z0" | "z min" => 4,
                "face z1" | "z max" => 5,
                _ => {
                    let pt = idef.selectors.iter().find_map(|s| match s {
                        GeomSelector::Box { min, max } => Some(scale(add(*min, *max), 0.5)),
                        GeomSelector::Sphere { center, .. } | GeomSelector::Nearest { point: center } => Some(*center),
                        _ => None,
                    });
                    let Some(pt) = pt else {
                        return Err(format!("{}: cannot determine domain box face for interface '{}'", inlet_comp.name, dom_iface));
                    };
                    let mut best = (0usize, f64::INFINITY);
                    for k in 0..(if dim3 { 3 } else { 2 }) {
                        let d0 = (pt[k] - lo[k]).abs();
                        let d1 = (pt[k] - (lo[k] + bsize[k])).abs();
                        if d0 < best.1 {
                            best = (2 * k, d0);
                        }
                        if d1 < best.1 {
                            best = (2 * k + 1, d1);
                        }
                    }
                    best.0
                }
            }
        }
    } else if inlet_comp.params.contains_key("face") {
        let f = mp.choice("face");
        FACES.iter().position(|x| *x == f).unwrap_or(2)
    } else if dom_iface != "objects" {
        match dom_iface.as_str() {
            "face x0" | "x min" => 0,
            "face x1" | "x max" => 1,
            "face y0" | "y min" => 2,
            "face y1" | "y max" => 3,
            "face z0" | "z min" => 4,
            "face z1" | "z max" => 5,
            _ => return Err(format!("{}: wire 'domain' to a face interface on {}", inlet_comp.name, dom_comp.name)),
        }
    } else {
        return Err(format!("{}: wire 'domain' to a face interface on {} (e.g. 'face y0')", inlet_comp.name, dom_comp.name));
    };

    let (b0, b1) = match fi / 2 {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let label = dom_idef
        .map(|i| i.name.clone())
        .unwrap_or_else(|| FACES.get(fi).copied().unwrap_or("face").to_string());

    let opening = if let Some(gr) = &inlet_comp.geom {
        let asset = project
            .geometry(gr.asset_id)
            .ok_or_else(|| format!("{}: Geometry Asset #{} not found", inlet_comp.name, gr.asset_id))?;
        let env = crate::geom::eval::case_env(&project.cases, case);
        if asset.dim == GeomDim::D2 && asset.plane == crate::fe::Plane::default() {
            match asset.single_primitive(&env)? {
                Some(EvaluatedPrimitive::Circle { center, radius }) => {
                    if dim3 {
                        InletOpening::Circle { u: center[0], v: center[1], r: radius }
                    } else {
                        InletOpening::Circle { u: center[b0], v: 0.0, r: radius }
                    }
                }
                Some(EvaluatedPrimitive::Rect { center, size, angle_deg }) if angle_deg.abs() < 1e-9 => {
                    if dim3 {
                        InletOpening::Rect { u: center[0], v: center[1], hw: 0.5 * size[0], hh: 0.5 * size[1] }
                    } else {
                        InletOpening::Rect { u: center[b0], v: 0.0, hw: 0.5 * size[b0], hh: 0.0 }
                    }
                }
                _ => {
                    let out = crate::geom::eval::eval_asset_cached(asset, &env, Some(&project.geometries))?;
                    let g2 = out.geom2d.as_ref().ok_or_else(|| format!("{}: 2D opening geometry invalid", inlet_comp.name))?;
                    let rings = g2.region(g2.auto_tol());
                    let rings = if dim3 {
                        rings
                    } else {
                        rings.into_iter().map(|ring| ring.into_iter().map(|p| [p[b0], 0.0]).collect()).collect()
                    };
                    InletOpening::Polys { rings }
                }
            }
        } else if asset.dim == GeomDim::D2 {
            let out = crate::geom::eval::eval_asset_cached(asset, &env, Some(&project.geometries))?;
            let g2 = out.geom2d.as_ref().ok_or_else(|| format!("{}: 2D opening geometry invalid", inlet_comp.name))?;
            let rings: Vec<Vec<[f64; 2]>> = if asset.plane == crate::fe::Plane::default() {
                let raw = g2.region(g2.auto_tol());
                if dim3 {
                    raw
                } else {
                    raw.into_iter().map(|ring| ring.into_iter().map(|p| [p[b0], 0.0]).collect()).collect()
                }
            } else {
                g2.region(g2.auto_tol())
                    .into_iter()
                    .map(|ring| {
                        ring.into_iter()
                            .map(|p| {
                                let w = asset.plane.to_world(p);
                                [w[b0], w[b1]]
                            })
                            .collect()
                    })
                    .collect()
            };
            InletOpening::Polys { rings }
        } else {
            let preview = crate::geom::eval::eval_preview(asset, &env, Some(&project.geometries))?;
            let pts = if !preview.verts.is_empty() { &preview.verts } else { &preview.edge_pts };
            let mut blo = [f64::INFINITY; 3];
            let mut bhi = [f64::NEG_INFINITY; 3];
            for p in pts {
                for k in 0..3 {
                    blo[k] = blo[k].min(p[k]);
                    bhi[k] = bhi[k].max(p[k]);
                }
            }
            InletOpening::Box3D { lo: blo, hi: bhi }
        }
    } else if let Some(idef) = dom_idef
        && idef.selectors.iter().any(|s| matches!(s, GeomSelector::Box { .. } | GeomSelector::Sphere { .. }))
    {
        let sels: Vec<_> = idef
            .selectors
            .iter()
            .filter(|s| matches!(s, GeomSelector::Box { .. } | GeomSelector::Sphere { .. }))
            .cloned()
            .collect();
        InletOpening::Selectors { sels }
    } else if inlet_comp.params.contains_key("shape") || inlet_comp.params.contains_key("pos") {
        let pos = mp.vec3("pos").unwrap_or([0.0; 3]);
        if mp.choice("shape") == OPENINGS[1] {
            InletOpening::Circle { u: pos[b0], v: pos[b1], r: 0.5 * mp.num("diameter").unwrap_or(0.02) }
        } else {
            InletOpening::Rect {
                u: pos[b0],
                v: pos[b1],
                hw: 0.5 * mp.num("width").unwrap_or(0.02),
                hh: 0.5 * mp.num("height").unwrap_or(0.02),
            }
        }
    } else {
        InletOpening::AllFace
    };

    Ok(InletSpec { fi, label, opening })
}

fn connected_domain(project: &Project, comp: u32) -> Vec<u32> {
    project
        .connections
        .iter()
        .filter_map(|c| {
            if c.a.comp == comp && c.a.interface == "domain" {
                Some(c.b.comp)
            } else if c.b.comp == comp && c.b.interface == "domain" {
                Some(c.a.comp)
            } else {
                None
            }
        })
        .filter(|id| project.comp(*id).is_some_and(|c| c.kind == "cfd_domain"))
        .collect()
}

/// Factor of the startup ramp at time `t` [s]: the quintic smooth step over `t_ramp` that the lattice applies to its
/// far field and initial flow (`STARTUP`), 1 without a ramp.
fn startup_ramp(t: f64, t_ramp: f64) -> f64 {
    if t_ramp <= 0.0 {
        return 1.0;
    }
    let x = (t / t_ramp).clamp(0.0, 1.0);
    x * x * x * (x * (6.0 * x - 15.0) + 10.0)
}

/// Hydrostatic pressure difference ρ·g·(r_i − r_j) [Pa] that a probe pair adds to the difference of the lattice
/// pressures of probe `i` and its reference `j` (`dr` = r_i − r_j [m], `g` [m/s²], `rho` [kg/m³]). The lattice leaves
/// the weight of the fluid out unless it carries gravity as a volume force without Boussinesq buoyancy
/// (`lattice_weight`: a free surface, or coupled particles in a box closed along gravity); then its pressure field
/// holds the hydrostatic part, c_s²·∇ρ = f, and adding it again would count it twice.
pub fn probe_dp_hydro(rho: f64, g: V3, dr: V3, lattice_weight: bool) -> f64 {
    if lattice_weight {
        0.0
    } else {
        rho * dot(g, dr)
    }
}

fn fmt(v: f64) -> String {
    crate::model::fmt_num(v)
}

/// Two unit vectors perpendicular to the unit vector `a` and to each other (right-handed with `a`).
fn perp(a: V3) -> (V3, V3) {
    let h = if a[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let e1 = unit(cross(a, h));
    (e1, cross(a, e1))
}

/// Yaw angle of a quaternion (rotation about z).
fn yaw(q: [f64; 4]) -> f64 {
    (2.0 * (q[0] * q[3] + q[1] * q[2])).atan2(1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
}

/// Directions of the ring of approach-flow samples around an object: 8 in the x–y plane (2D), the 6 axes and the
/// 8 diagonals (3D).
fn ring_dirs(dim3: bool) -> Vec<V3> {
    if dim3 {
        let mut v: Vec<V3> = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
        let s = 1.0 / 3f64.sqrt();
        for x in [-s, s] {
            for y in [-s, s] {
                for z in [-s, s] {
                    v.push([x, y, z]);
                }
            }
        }
        v
    } else {
        (0..8).map(|k| {
            let a = k as f64 * PI / 4.0;
            [a.cos(), a.sin(), 0.0]
        }).collect()
    }
}

/// Mean Nusselt number of forced convection.
fn nusselt(c: Corr, re: f64, pr: f64) -> f64 {
    let re = re.max(0.0);
    match c {
        // Ranz–Marshall
        Corr::Sphere => 2.0 + 0.6 * re.sqrt() * pr.cbrt(),
        // Churchill–Bernstein
        Corr::Cylinder => 0.3 + 0.62 * re.sqrt() * pr.cbrt() / (1.0 + (0.4 / pr).powf(2.0 / 3.0)).powf(0.25) * (1.0 + (re / 282_000.0).powf(5.0 / 8.0)).powf(0.8),
        // flat plate, laminar / mixed
        Corr::Plate => {
            if re < 5e5 {
                0.664 * re.sqrt() * pr.cbrt()
            } else {
                (0.037 * re.powf(0.8) - 871.0) * pr.cbrt()
            }
        }
    }
}

/// Mean Nusselt number of natural convection at Rayleigh number `ra` (Churchill–Chu: horizontal cylinder, sphere,
/// vertical plate).
fn nusselt_natural(c: Corr, ra: f64, pr: f64) -> f64 {
    let ra = ra.max(0.0);
    match c {
        Corr::Cylinder => (0.6 + 0.387 * ra.powf(1.0 / 6.0) / (1.0 + (0.559 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0)).powi(2),
        Corr::Sphere => 2.0 + 0.589 * ra.powf(0.25) / (1.0 + (0.469 / pr).powf(9.0 / 16.0)).powf(4.0 / 9.0),
        Corr::Plate => (0.825 + 0.387 * ra.powf(1.0 / 6.0) / (1.0 + (0.492 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0)).powi(2),
    }
}

/// The species a domain carries: the transported ones of its 'species' list (names of the Gas Setup's mechanism), the
/// ambient composition ('y_amb', else the oxidizer of the Gas Setup) and the lumped rest (the ambient species that are not
/// transported; N2 when there are none).
fn species_set(project: &Project, case: usize, dp: &P, names: &[String]) -> Result<SpeciesSet, String> {
    let su = crate::gas::link::setup(project, case)?;
    let mech = crate::gas::thermo::load(&su.file, &su.phase)?;
    let amb = dp.text("y_amb");
    let amb = if amb.trim().is_empty() { su.oxidizer.clone() } else { amb };
    let y_amb = mech.y_of_x(&amb).map_err(|e| format!("ambient composition: {e}"))?;
    let mut idx: Vec<usize> = vec![];
    for n in names {
        let k = mech.index(n).ok_or_else(|| format!("species '{n}' is not in the mechanism {} of the Gas Setup", mech.file))?;
        if !idx.contains(&k) {
            idx.push(k);
        }
    }
    let names = idx.iter().map(|k| mech.species[*k].name.clone()).collect();
    let (mut ys, mut inv, mut rn) = (0.0, 0.0, vec![]);
    for (k, y) in y_amb.iter().enumerate() {
        if *y > 1e-12 && !idx.contains(&k) {
            ys += y;
            inv += y / mech.species[k].w;
            rn.push(mech.species[k].name.clone());
        }
    }
    let (rest, w_rest) = if ys > 1e-12 && inv > 0.0 { (rn.join(", "), ys / inv) } else { ("N2".to_string(), 28.0134) };
    Ok(SpeciesSet { mech, names, idx, rest, w_rest, y_amb })
}

/// The largest difference to the fluid temperature T0 [K] the thermal lattice of a domain will see, as far as it is known
/// before the run: the wall temperatures of heated bodies (their function over the run, or the temperature of the thermal
/// node wired to them at the start), the temperatures of inlets with their own flow, the adiabatic temperature rise of
/// the reactions of the ambient mixture. Also what sets it, and whether temperatures not known before the run take part
/// (thermal nodes, gas networks). Heat interfaces of bodies are attached to the thermal network here (`pre_ext`).
#[allow(clippy::too_many_arguments)]
fn temperature_range(
    project: &Project,
    case: usize,
    dp: &P,
    members: &[&crate::model::Component],
    thermal: &mut Option<crate::thermal_net::Runtime>,
    pre_ext: &mut HashMap<u32, Option<usize>>,
    t0: f64,
    cp: f64,
    t_end: f64,
) -> Result<(f64, String, bool), String> {
    let (mut dt_max, mut from, mut unknown) = (0.0f64, "the temperatures known before the run".to_string(), false);
    let mut bump = |v: f64, what: &dyn Fn() -> String| {
        if v.is_finite() && v > dt_max {
            dt_max = v;
            from = what();
        }
    };
    let ns = 400;
    let at = |i: usize| t_end * i as f64 / ns as f64;
    for m in members {
        let mp = P { comp: m, project, case };
        if m.kind == "cfd_body" && mp.choice("source") != BODY_SOURCES[2] && mp.choice("heat") != HEAT_MODES[0] {
            let node = match thermal.as_mut() {
                Some(th) => {
                    let e = th.ext_attach(m.id, "heat").map_err(|e| format!("{}: {e}", m.name))?;
                    pre_ext.insert(m.id, e);
                    e.map(|i| th.ext_temp(i))
                }
                None => None,
            };
            match node {
                Some(tn) => {
                    unknown = true;
                    bump((tn - t0).abs(), &|| format!("the thermal node of {}", m.name));
                }
                None => {
                    let f = mp.func("T_wall");
                    for i in 0..=ns {
                        bump((f.eval(at(i)) - t0).abs(), &|| format!("the wall temperature of {}", m.name));
                    }
                }
            }
        } else if m.kind == INLET && mp.choice("mode") != INLET_MODES[1] {
            if super::defs::inlet_gas_wired(project, m.id) {
                unknown = true;
            } else {
                let f = mp.func("T");
                for i in 0..=ns {
                    bump((f.eval(at(i)) - t0).abs(), &|| format!("the gas of {}", m.name));
                }
            }
        }
    }
    // the ambient mixture (and any fuel-bearing unwired inlet mixed with ambient) burnt completely
    // (a provisional table: its heat release does not depend on the scale)
    if REACTIONS[1..].contains(&dp.choice("reaction").as_str()) {
        let dta = (|| -> Result<(f64, Vec<(String, f64)>), String> {
            let mut names: Vec<String> = dp.text("species").split([',', ';', ' ']).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            let s0 = species_set(project, case, dp, &names)?;
            let fuels = react::fuels(&s0.mech, &dp.text("r_fuels"), &s0.idx)?;
            let added: Vec<String> = react::species_needed(&s0.mech, &fuels)?.into_iter().filter(|n| !s0.names.contains(n)).collect();
            names.extend(added);
            let s = species_set(project, case, dp, &names)?;
            let su = crate::gas::link::setup(project, case)?;
            let tab = react::Table::build(&s.mech, &s.idx, &fuels, &s.y_amb, s.w_rest, react::Rate { mult: 1.0, ea: None }, t0, cp, 1.0, true, su.p_amb, 1.0, 1.0)?;
            let y_amb = s.pick(&s.y_amb);
            let dt_amb = tab.dt_ad(&y_amb);
            let mut dt_inlets = vec![];
            for m in members {
                if m.kind != INLET || (P { comp: m, project, case }).choice("mode") == INLET_MODES[1] || super::defs::inlet_gas_wired(project, m.id) {
                    continue;
                }
                let mp = P { comp: m, project, case };
                let x = mp.text("x_in");
                if x.trim().is_empty() {
                    continue;
                }
                let Ok(y_own) = s.mech.y_of_x(&x) else { continue };
                let y_in = s.pick(&y_own);
                let f_t = mp.func("T");
                let mut t_hi = t0;
                for i in 0..=ns {
                    t_hi = t_hi.max(f_t.eval(at(i)));
                }
                // Check pure inlet (f = 1) and the stoichiometric mixture fraction with ambient for each reaction step
                let mut fracs = vec![1.0];
                for st in &tab.steps {
                    let denom = (y_in[st.i_f] - y_amb[st.i_f]) - (y_in[st.i_o] - y_amb[st.i_o]) / st.s_o;
                    if denom.abs() > 1e-12 {
                        let f_st = (y_amb[st.i_o] / st.s_o - y_amb[st.i_f]) / denom;
                        if f_st > 0.0 && f_st < 1.0 {
                            fracs.push(f_st);
                        }
                    }
                }
                let mut best = 0.0f64;
                for f in fracs {
                    let y_mix: Vec<f64> = y_amb.iter().zip(&y_in).map(|(a, b)| a + f * (b - a)).collect();
                    best = best.max((f * (t_hi - t0) + tab.dt_ad(&y_mix)).abs());
                }
                if best > 0.0 {
                    dt_inlets.push((m.name.clone(), best));
                }
            }
            Ok((dt_amb, dt_inlets))
        })();
        // errors are reported where the reactions are set up
        if let Ok((v, dt_inlets)) = dta {
            bump(v, &|| "the burning ambient mixture".to_string());
            for (iname, dv) in dt_inlets {
                bump(dv, &|| format!("the burning gas of {iname}"));
            }
        }
    }
    Ok((dt_max, from, unknown))
}

/// Builds the CFD domains (Transient study); None without CFD components.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_interfaces: &HashMap<(u32, String), i32>,
    mech_interfaces: &HashMap<(u32, String), FrameRef>,
    set_interfaces: &HashMap<(u32, String), Arc<NodeSet>>,
    thermal: &mut Option<crate::thermal_net::Runtime>,
) -> Result<Option<CfdRt>, String> {
    let doms: Vec<&crate::model::Component> = project.components.iter().filter(|c| c.kind == "cfd_domain").collect();
    if doms.is_empty() || NO_HELPER.with(|c| c.get()) {
        return Ok(None);
    }
    if project.study.kind != StudyKind::Transient {
        cx.log.push("CFD: the fluid domains take part in the Transient study only (ignored)".into());
        return Ok(None);
    }
    // Starting `omp-lbm` (process, shader/kernel compilation, lattice allocation, voxelization) takes seconds and creates no Chrono
    // collision shape: the other cases may assemble meanwhile. The rest of this function only reads and loads bodies, shafts and
    // nodes of this case's own system.
    let _assembly_open = crate::run::assembly_lock::release();
    let st = &project.study;
    let g = st.gravity;
    let gs = cx.ground_shaft_id();
    let rt_fast_build = RT_FAST_BUILD.with(|c| c.get());
    let mut rt = CfdRt { domains: vec![], out: vec![], want_field: false, g, t_end: st.t_end, means: vec![], comb: Default::default(), strong: None, saved_fn: HashMap::new(), async_pending: None, rt_fast_mode: rt_fast_build };
    // strong coupling: one sub-iteration loop runs every domain of the model, so the largest 'Coupling iterations' and
    // the smallest tolerance of the domains that ask for it apply to all of them (and so do its limits)
    let mut fsi_iter = 1usize;
    let mut fsi_tol = f64::INFINITY;
    for d in &doms {
        let dp = P { comp: d, project, case };
        let it = dp.int("fsi_iter")?.clamp(1, 50) as usize;
        if it > 1 {
            fsi_iter = fsi_iter.max(it);
            fsi_tol = fsi_tol.min(dp.num("fsi_tol")?.clamp(1e-8, 0.5));
        }
    }
    let fsi_tol = if fsi_tol.is_finite() { fsi_tol } else { 1e-3 };
    for d in doms {
        let dp = P { comp: d, project, case };
        let name = d.name.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        let dim_choice = dp.choice("dim");
        let dim3 = is_dim3(&dim_choice);
        let (center_in, size) = domain_bounds(project, case, d, dim3).map_err(ctx)?;
        if size[0] <= 0.0 || size[1] <= 0.0 || (dim3 && size[2] <= 0.0) {
            return Err(ctx("the box size must be positive".into()));
        }
        let cells = dp.int("cells")?.max(8) as f64;
        let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
        let dx = longest / cells;
        let n = [(size[0] / dx).round().max(4.0) as usize, (size[1] / dx).round().max(4.0) as usize, if dim3 { (size[2] / dx).round().max(4.0) as usize } else { 1 }];
        let span = if dim3 { 1.0 } else if size[2] > 0.0 { size[2] } else { 1.0 };
        let [rho, nu_phys, k, cp, beta] = match fluid_props(&dp.choice("fluid")) {
            Some(v) => v,
            None => [dp.num("rho")?, dp.num("nu")?, dp.num("k")?, dp.num("cp")?, dp.num("beta")?],
        };
        let rheo_cy = dp.choice("rheology") == RHEOLOGIES[1];
        let (nu_zero, nu_inf, cy_lambda, cy_n, cy_a) = if rheo_cy {
            (
                dp.num("nu_zero")?,
                dp.num("nu_inf")?,
                dp.num("cy_lambda")?,
                dp.num("cy_n")?,
                dp.num("cy_a")?,
            )
        } else {
            (nu_phys, nu_phys, 0.0, 1.0, 2.0)
        };
        if rheo_cy && (nu_zero <= 0.0 || nu_inf <= 0.0 || cy_lambda < 0.0 || cy_n < 0.0 || cy_a <= 0.0) {
            return Err(ctx("Carreau-Yasuda rheology requires ν₀ > 0, ν_∞ > 0, λ >= 0, n >= 0, a > 0".into()));
        }
        let nu = if rheo_cy { nu_zero } else { nu_phys };
        if rho <= 0.0 || nu <= 0.0 {
            return Err(ctx("density and viscosity must be positive".into()));
        }
        let thermal_on = dp.boolean("thermal");
        let free_surface = dp.boolean("free_surface");
        let sigma_phys = if free_surface { dp.num("surface_tension")?.max(0.0) } else { 0.0 };
        let contact_angle_deg = if free_surface { dp.num("contact_angle")?.clamp(0.0, 180.0) } else { 90.0 };
        let frozen_flow_after = dp.num("frozen_flow_after")?;
        if frozen_flow_after < 0.0 {
            return Err(ctx("'Freeze flow after time' must be >= 0".into()));
        }
        if free_surface && frozen_flow_after > 0.0 {
            return Err(ctx("cannot enable frozen-flow mode with 'Free surface (VOF)'".into()));
        }
        let precision_choice = dp.choice("precision");
        let dev_ids = parse_device_ids(&dp.text("devices")).map_err(ctx)?;
        let expected_dev_count = if dev_ids.is_empty() { 1 } else { dev_ids.len() };
        let dev_weights = parse_device_weights(&dp.text("device_weights"), Some(expected_dev_count)).map_err(ctx)?;
        let dev_weights_arg = dev_weights.to_init_arg();
        let lattice_opt = if !dim3 {
            "D2Q9"
        } else if dim_choice == DIMS[2] || dp.choice("lattice") == "D3Q27" {
            "D3Q27"
        } else {
            "D3Q19"
        };
        let fp_opt = resolve_init_fp(&precision_choice, dim3, rt_fast_build);
        // passive temperature (a transported scalar of the helper): lattice temperature 1 + (T − T0) / 1 K
        let passive = !thermal_on && dp.boolean("passive_t");
        let t0 = dp.num("T0")?;
        // gravity acting on this fluid
        let g_dom = if dp.boolean("gravity") { g } else { [0.0; 3] };
        let buoy = thermal_on && dp.boolean("buoyancy") && norm(g_dom) > 0.0;
        let u_inf = dp.func("u_inf");
        let dir = unit(dp.vec3("dir")?);
        let dir = if dim3 { dir } else { unit([dir[0], dir[1], 0.0]) };
        // objects wired to this domain (including Chrono DEM particle clouds)
        let members: Vec<&crate::model::Component> = project.components.iter().filter(|c| (is_cfd(&c.kind) || c.kind == "particle_cloud") && c.kind != "cfd_domain" && connected_domain(project, c.id).contains(&d.id)).collect();
        let any_coupled_particles = members.iter().any(|c| {
            c.kind == PARTICLES && P { comp: c, project, case }.choice("mode") == PARTICLE_MODES[1]
        });
        // temperature scale of the thermal lattice (excess lattice temperature θ = (T − T0)/t_span; omp-lbm stores
        // thermal DDFs in FP32, so the scale only sets the O(1) nondimensionalization and Boussinesq β_lat = β·t_span;
        // heat interfaces wired to the network are re-attached below)
        let mut pre_ext: HashMap<u32, Option<usize>> = HashMap::new();
        let (t_span, dt_buoy) = if thermal_on {
            let given = dp.num("t_span")?;
            let (dt_max, from, unknown) = temperature_range(project, case, &dp, &members, thermal, &mut pre_ext, t0, cp, st.t_end).map_err(ctx)?;
            let floor = if unknown { 50.0 } else { 0.0 };
            if given > 0.0 {
                let ts = given.max(1e-3);
                (ts, dt_max.max(ts))
            } else {
                // automatic: the largest known temperature difference (at least 50 K when unknown sources take part)
                let known = dt_max > 0.0 || unknown;
                let ts = if known { dt_max.max(floor) } else { 50.0 };
                cx.log.push(if dt_max > 0.0 {
                    format!(
                        "{name}: temperature scale {} K (automatic: {from} reaches {} K from T0{})",
                        fmt(ts),
                        fmt(dt_max),
                        if unknown { "; at least 50 K, the temperatures of thermal nodes and gas networks are known at the start only" } else { "" }
                    )
                } else if unknown {
                    format!("{name}: temperature scale {} K (automatic: thermal nodes or gas networks start at T0; using 50 K scale)", fmt(ts))
                } else {
                    format!("{name}: temperature scale 50 K (automatic: no heated body, inlet or reaction sets a temperature before the run)")
                });
                (ts.max(1e-3), if dt_max > 0.0 { dt_max } else { 50.0 })
            }
        } else if passive {
            (1.0, 1.0)
        } else {
            (50.0, 50.0)
        };
        // fluid–structure coupling: the domain's choice for all objects, or each object's own
        let fsi_mode = dp.choice("fsi");
        let rotor_model = |mp: &P| -> String {
            let own = mp.choice("model");
            if fsi_mode == FSI_MODES[2] {
                ROTOR_MODELS[2].to_string()
            } else if fsi_mode == FSI_MODES[1] && own == ROTOR_MODELS[2] {
                ROTOR_MODELS[0].to_string()
            } else {
                own
            }
        };
        let body_detailed = |mp: &P| detailed(&fsi_mode, mp.choice("coupling") == COUPLINGS[1]);
        // reference speed
        let mut u_ref = dp.num("u_ref")?;
        let mut why = "given";
        if u_ref <= 0.0 {
            why = "automatic";
            let ns = 2000;
            let mut u_free = 0.0_f64;
            for i in 0..=ns {
                u_free = u_free.max(u_inf.eval(st.t_end * i as f64 / ns as f64).abs());
            }
            u_ref = u_ref.max(u_free);
            for m in members.iter().filter(|c| c.kind == "cfd_rotor") {
                let mp = P { comp: m, project, case };
                let r = 0.5 * mp.num("diameter")?;
                let shaft_wired = project.connections.iter().any(|k| {
                    (k.a.comp == m.id && k.a.interface == "shaft")
                        || (k.b.comp == m.id && k.b.interface == "shaft")
                });
                let mut rpm = mp.num("rpm_max")?.abs();
                if !shaft_wired {
                    let f = mp.func("rpm");
                    for i in 0..=ns {
                        rpm = rpm.max(f.eval(st.t_end * i as f64 / ns as f64).abs());
                    }
                }
                if rotor_model(&mp) != ROTOR_MODELS[0] {
                    // resolved blades: the tip speed with the axial inflow
                    u_ref = u_ref.max((rpm * PI / 30.0 * r).hypot(u_free));
                } else {
                    // actuator disk: the slipstream (≈ twice the induced velocity of a hovering rotor, C_T ≈ 0.1)
                    u_ref = u_ref.max(u_free + 0.6 * rpm / 60.0 * 2.0 * r);
                }
            }
            for m in members.iter().filter(|c| c.kind == "cfd_body" && P { comp: c, project, case }.choice("source") != BODY_SOURCES[2]) {
                u_ref = u_ref.max(P { comp: m, project, case }.num("u_max")?.abs());
            }
            // the jets of inlets with their own mass flow, ṁ/(ρ·A) at the opening (inlets fed by the gas network: their flow
            // is not known before the run)
            let dom_lo = sub(center_in, scale([n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx], 0.5));
            let dom_bsize = [n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx];
            for m in members.iter().filter(|c| c.kind == INLET && P { comp: c, project, case }.choice("mode") != INLET_MODES[1] && !super::defs::inlet_gas_wired(project, c.id)) {
                let mp = P { comp: m, project, case };
                let area = inlet_spec(project, case, d, m, dom_lo, dom_bsize, dim3)
                    .map(|sp| sp.area(dom_bsize, dim3, span))
                    .unwrap_or(dx * dx);
                // the opening has at least one cell
                let area = area.max(dx * dx * if dim3 { 1.0 } else { span / dx });
                let f = mp.func("flow");
                let mut md: f64 = 0.0;
                for i in 0..=ns {
                    md = md.max(f.eval(st.t_end * i as f64 / ns as f64).abs());
                }
                u_ref = u_ref.max(md / (rho * area));
            }
            for m in members.iter().filter(|c| c.kind == INLET && P { comp: c, project, case }.choice("mode") == INLET_MODES[1]) {
                let mp = P { comp: m, project, case };
                let amp = mp.num("wave_amp")?.abs();
                let period = mp.num("wave_period")?;
                if amp > 0.0 && period > 0.0 {
                    u_ref = u_ref.max(2.0 * PI * amp / period);
                }
            }
            if let Some(m) = members.iter().find(|c| c.kind == INLET && P { comp: c, project, case }.choice("mode") != INLET_MODES[1] && super::defs::inlet_gas_wired(project, c.id)) {
                cx.log.push(format!("{name}: the jet speed of {} (fed by the gas network) is not known before the run and is not in the automatic reference speed: set 'Reference speed' to the fastest jet you expect (the run warns when the lattice velocity exceeds 0.3)", m.name));
            }
            if buoy {
                u_ref = u_ref.max((norm(g_dom) * beta * dt_buoy * longest).sqrt());
            }
            if free_surface && norm(g_dom) > 0.0 {
                u_ref = u_ref.max((norm(g_dom) * longest).sqrt());
            }
            if u_ref <= 0.0 {
                u_ref = 1.0;
                cx.log.push(format!("{name}: no free stream, rotor, inlet or buoyancy sets the flow speed: reference speed 1 m/s (set 'Reference speed' for the flow you expect)"));
            }
        }
        let u_lat = dp.num("u_lat")?.clamp(1e-4, 0.3);
        let dt = u_lat * dx / u_ref;
        let nu_lat = nu * dt / (dx * dx);
        let tau = 3.0 * nu_lat + 0.5;
        let alpha = k / (rho * cp);
        let (alpha_lat, beta_lat) = if thermal_on { (alpha * dt / (dx * dx), beta * t_span) } else { (0.0, 0.0) };
        // `omp-lbm` relaxes its D2Q5/D3Q7 temperature DDFs with τ_T = 2·α + 1/2, where c_s² = 1/4 gives
        // diffusivity c_s²·(τ_T − 1/2) = α/2: pass twice the diffusivity (τ_T = 4·α_lat + 1/2)
        let alpha_fx = 2.0 * alpha_lat;
        let g_confined = gravity_confined(&dp, dim3, g_dom);
        let need_vol_g = buoy
            || (free_surface && norm(g_dom) > 0.0)
            || (!free_surface && !thermal_on && g_confined && any_coupled_particles && norm(g_dom) > 0.0);
        if !free_surface && !thermal_on && any_coupled_particles && norm(g_dom) > 0.0 && !g_confined {
            cx.log.push(format!(
                "{name}: warning: coupled particles have gravity along an open/periodic axis: fluid body gravity is suppressed so the open domain does not drain (particle settling weight omitted unless bounded by 'No-slip walls' along gravity)"
            ));
        }
        let f_lat = if need_vol_g { scale(g_dom, dt * dt / dx) } else { [0.0; 3] };
        let f_lat = if dim3 { f_lat } else { [f_lat[0], f_lat[1], 0.0] };
        // stability of the single-relaxation-time lattice: the 2D lattice has no subgrid model, so τ or τ_T close to 0.5
        // (high cell Reynolds / Péclet number) can oscillate or diverge; in 3D, Smagorinsky–Lilly LES adds both eddy
        // viscosity ν_sgs and subgrid thermal diffusivity α_sgs = ν_sgs / Pr_t (plus a local DMP limiter for high Pe).
        // the bounce-back walls of the single-relaxation-time lattice sit half-way between the nodes only near τ ≈ 0.93;
        // with a larger τ (slow, viscous flows) the effective wall moves into the fluid (Stokes drag of a sphere with 8
        // cells across: +1 % at τ = 0.7, −4 % at 0.93, −13 % at 1.5)
        if tau > 1.2 {
            cx.log.push(format!("{name}: warning: relaxation time τ = {} is large: the walls of the single-relaxation-time lattice lose accuracy (wall shear and drag too low, about −13 % at τ = 1.5); use a smaller lattice velocity (τ ≈ 0.93 is best)", fmt(tau)));
        }
        if !dim3 && tau - 0.5 < 0.01 {
            cx.log.push(format!("{name}: warning: relaxation time τ = {} is close to 0.5 (cell Reynolds number {}): the 2D lattice (no subgrid model) may become unstable; use more cells or a smaller reference speed", fmt(tau), fmt(u_lat / nu_lat)));
        }
        if !dim3 && thermal_on && 4.0 * alpha_lat < 0.005 {
            cx.log.push(format!(
                "{name}: warning: thermal relaxation time τ_T = {} is close to 0.5 (thermal diffusivity {} in lattice units, no subgrid model in 2D): the temperature field may oscillate or diverge; use more cells or a smaller reference speed",
                fmt(4.0 * alpha_lat + 0.5),
                fmt(alpha_lat)
            ));
        }
        let follow = mech_interfaces.get(&(d.id, "follow".to_string())).and_then(|f| f.body_id()).filter(|b| *b >= 0);
        let (center, follow) = match follow {
            Some(b) => {
                let s = cx.sim.body_get(b);
                (add([s[0], s[1], s[2]], center_in), Some((b, center_in)))
            }
            None => (center_in, None),
        };
        let lo = sub(center, scale([n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx], 0.5));
        // ---- helper and lattice
        let (mut h, ver) = Helper::spawn_lbm().map_err(ctx)?;
        if lattice_opt == "D3Q27" && !ver.contains("D3Q27") {
            return Err(ctx(format!("omp-lbm does not support D3Q27 ({ver})")));
        }
        if free_surface && !ver.contains("fs=1") {
            return Err(ctx(format!("omp-lbm does not support free-surface VOF (fs=1) ({ver})")));
        }
        if free_surface && (contact_angle_deg - 90.0).abs() > 1e-6 && !ver.contains("contact=1") {
            return Err(ctx(format!("omp-lbm does not support VOF contact angle (contact=1) ({ver})")));
        }
        if rheo_cy && !ver.contains("rheo=1") {
            return Err(ctx(format!("omp-lbm does not support Carreau-Yasuda rheology (rheo=1) ({ver})")));
        }
        if frozen_flow_after > 0.0 && !ver.contains("frozen=1") {
            return Err(ctx(format!("omp-lbm does not support frozen-flow mode (frozen=1) ({ver})")));
        }
        if members.iter().any(|c| c.kind == PARTICLES) && !ver.contains("part=1") {
            return Err(ctx(format!("omp-lbm does not support Lagrangian particles (part=1) ({ver})")));
        }
        if dev_ids.len() > 1 && !ver.contains("mgpu=1") {
            return Err(ctx(format!("omp-lbm does not support multi-GPU / sub-domain splitting (mgpu=1) ({ver})")));
        }
        if dev_weights_arg.is_some() && !ver.contains("wdecomp=1") {
            return Err(ctx(format!("omp-lbm does not support weighted multi-GPU domain decomposition (wdecomp=1) ({ver})")));
        }
        // a device named in the domain wins; otherwise the one assigned to this case (parallel cases), else omp-lbm's choice
        let device = match dp.int("device")? {
            d if d >= 0 => d,
            d => CASE_DEVICE.with(|c| c.get()).unwrap_or(d),
        };
        let mut init_cmd = format!(
            "INIT {} {} {} {:e} {:e} {:e} {:e} {:e} {:e} {} lattice={lattice_opt} fp={fp_opt} thermal={}",
            n[0],
            n[1],
            n[2],
            nu_lat,
            f_lat[0],
            f_lat[1],
            f_lat[2],
            alpha_fx,
            beta_lat,
            device,
            usize::from(thermal_on)
        );
        if free_surface {
            init_cmd.push_str(" fs=1");
        }
        if !dev_ids.is_empty() {
            let s = dev_ids.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(",");
            init_cmd.push_str(&format!(" devices={s}"));
        }
        if let Some(ref w_arg) = dev_weights_arg {
            init_cmd.push_str(&format!(" weights={w_arg}"));
        }
        let init = h.call(&init_cmd, None, T_INIT).map_err(ctx)?;
        let ok = init.first("OK").map(|f| f.join(" ")).unwrap_or_default();
        let init_dev_id = init
            .first("OK")
            .and_then(|f| f.get(3).and_then(|x| x.parse::<usize>().ok()))
            .unwrap_or(0);
        h.set_gpu_slot(init_dev_id, n[0].saturating_mul(n[1]).saturating_mul(n[2]));
        let any_ibm = members.iter().any(|m| {
            let mp = P { comp: m, project, case };
            match m.kind.as_str() {
                "cfd_body" => body_detailed(&mp),
                "cfd_rotor" => rotor_model(&mp) == ROTOR_MODELS[2],
                _ => false,
            }
        });
        // omp-lbm measures the fluid enclosed by closed marker surfaces (IBMP) and saves / restores its lattice
        // (strong coupling)
        let ibmp = ver.contains("ibmp=1");
        let can_save = ver.contains("save=1");
        // strong coupling: sub-iterations of the fluid and the structure per study step (1: staggered)
        if fsi_iter > 1 && !can_save {
            return Err(ctx("'Coupling iterations' > 1 requires omp-lbm with lattice SAVE/RESTORE support (save=1)".into()));
        }
        if any_ibm && !ver.contains("ibm=2") {
            return Err(ctx("omp-lbm does not report immersed boundary support (ibm=2)".into()));
        }
        // resolved heat transfer: the heat of the thermal shells summed over every LBM step, the ramp of the wall temperature
        let any_resolved = members.iter().any(|m| m.kind == "cfd_body" && P { comp: m, project, case }.choice("heat") == HEAT_MODES[2]);
        if any_resolved && thermal_on && !ver.contains("heat=2") {
            return Err(ctx("omp-lbm does not report resolved thermal boundary support (heat=2)".into()));
        }
        if any_ibm {
            let iters = dp.int("ibm_iters")?.clamp(1, 8);
            let hp = dp.num("ibm_probe")?.clamp(0.5, 8.0);
            h.call(&format!("IBMCFG {iters} {hp:e}"), None, T_CMD).map_err(ctx)?;
            cx.log.push(format!("{name}: immersed boundary: {iters} forcing pass(es) per LBM step, pressure / wall-model probes {} cells from the surfaces", fmt(hp)));
        }
        let okf: Vec<&str> = ok.split_whitespace().collect();
        let dev_name = if okf.len() > 7 { okf[7..].join(" ") } else { "?".into() };
        cx.log.push(format!(
            "{name}: omp-lbm {lattice_opt} ({fp_opt}) lattice {}×{}×{} = {} cells, Δx = {} m, LBM Δt = {} s (reference speed {} m/s {why}, lattice velocity {}), τ = {}, Re per cell = {}, device {} ({})",
            n[0],
            n[1],
            n[2],
            n[0] * n[1] * n[2],
            fmt(dx),
            fmt(dt),
            fmt(u_ref),
            fmt(u_lat),
            fmt(tau),
            fmt(u_ref * dx / nu),
            dev_name,
            ver
        ));
        let mut v_frame = [0.0; 3];
        if let Some((b, _)) = follow {
            let s = cx.sim.body_get(b);
            v_frame = [s[7], s[8], s[9]];
        }
        let ff0 = scale(sub(scale(dir, u_inf.eval(0.0)), v_frame), dt / dx);
        let ff0 = if dim3 { ff0 } else { [ff0[0], ff0[1], 0.0] };
        let mut has_ff = false;
        let axes: &[(&str, &str, usize)] = if dim3 { &[("x", "bc_x", 0), ("y", "bc_y", 1), ("z", "bc_z", 2)] } else { &[("x", "bc_x", 0), ("y", "bc_y", 1)] };
        for (ax, key, _) in axes {
            let bc = dp.choice(key);
            for side in ["0", "1"] {
                let face = format!("{ax}{side}");
                let line = if bc == BCS[0] {
                    has_ff = true;
                    format!("BOUNDARY {face} farfield {:e} {:e} {:e} 1 1", ff0[0], ff0[1], ff0[2])
                } else if bc == BCS[2] {
                    format!("BOUNDARY {face} wall 0 0 0 1 1")
                } else {
                    continue;
                };
                h.call(&line, None, T_CMD).map_err(ctx)?;
            }
        }
        if dp.boolean("init_flow") {
            h.call(&format!("INITFLOW {:e} {:e} {:e} 1", ff0[0], ff0[1], ff0[2]), None, T_CMD).map_err(ctx)?;
        }
        // ---- startup: the far field, the initial flow and the speeds of rotors with a
        // prescribed speed rise smoothly from rest over the ramp instead of at once (an impulsive start sends a pressure wave
        // of about ρ·c·U through the box, which the far-field faces reflect), and a fluid that carries its weight on the
        // lattice starts in hydrostatic equilibrium
        let t_ramp_in = dp.num("t_ramp")?;
        let ramp_steps: u64 = if t_ramp_in < 0.0 {
            // automatic: one acoustic transit of the longest side, L/c = √3·N·Δt, at most a tenth of the run
            let n_long = n[0].max(n[1]).max(n[2]) as f64;
            let cap = (0.1 * st.t_end / dt).floor().max(0.0);
            (3.0_f64.sqrt() * n_long).round().min(cap) as u64
        } else {
            (t_ramp_in / dt).round().max(0.0) as u64
        };
        let hydro = !thermal_on && norm(f_lat) > 0.0;
        // drops and bubbles start at their Young–Laplace pressure σ·κ
        let laplace = free_surface && sigma_phys > 0.0;
        // what the ramp acts on: the far field and initial flow (unless U∞(0) is zero: a free stream that starts from
        // rest is the user's own ramp), fan zones (both in the lattice), rotors with a prescribed speed and gas inlets
        // with their own flow that does not start from zero (both here)
        let ff_ramp = norm(ff0) > 0.0;
        let rotors = members.iter().any(|c| c.kind == "cfd_rotor");
        let fans = members.iter().any(|c| {
            let cp = P { comp: c, project, case };
            c.kind == "cfd_body" && cp.choice("source") == BODY_SOURCES[2] && cp.num("fan_dp0").is_ok_and(|v| v != 0.0)
        });
        let own_inlets = members.iter().any(|c| {
            let cp = P { comp: c, project, case };
            c.kind == INLET && cp.choice("mode") != INLET_MODES[1] && !super::defs::inlet_gas_wired(project, c.id) && cp.func("flow").eval(0.0) > 0.0
        });
        // nothing to ramp in the lattice: ramp=0, so STEP is not split into the ramp's update intervals
        let lattice_ramp = if ff_ramp || fans { ramp_steps } else { 0 };
        let ramp_t = if ramp_steps > 0 && (ff_ramp || rotors || fans || own_inlets) { ramp_steps as f64 * dt } else { 0.0 };
        if ramp_t > 0.0 {
            cx.log.push(format!(
                "{name}: startup ramp {} s ({ramp_steps} LBM steps{}): {} rise smoothly from rest",
                fmt(ramp_t),
                if t_ramp_in < 0.0 { ", one acoustic transit of the box, automatic" } else { "" },
                [
                    (ff_ramp, "the far field and the initial flow"),
                    (rotors, "the speeds of rotors with a prescribed speed"),
                    (fans, "the fan pressure rise of fan zones"),
                    (own_inlets, "the own mass flow of gas inlets"),
                ]
                .iter()
                .filter(|(on, _)| *on)
                .map(|(_, what)| *what)
                .collect::<Vec<_>>()
                .join(", ")
            ));
            if rotors && st.dt > 0.0 && ramp_t < 16.0 * st.dt {
                cx.log.push(format!(
                    "{name}: note: the rotor speeds follow the startup ramp once per Run Setup step ({} s), which resolves the {} s ramp coarsely; a smaller step or a longer 'Startup ramp time' spins them up more smoothly",
                    fmt(st.dt),
                    fmt(ramp_t)
                ));
            }
        }
        if lattice_ramp > 0 || hydro || laplace {
            if ver.contains("startup=1") {
                h.call(
                    &format!("STARTUP ramp={lattice_ramp} farfield={} hydro={} laplace={}", u8::from(ff_ramp), u8::from(hydro), u8::from(laplace)),
                    None,
                    T_CMD,
                )
                .map_err(ctx)?;
                if hydro {
                    cx.log.push(format!("{name}: the fluid starts in hydrostatic equilibrium under its weight"));
                }
                if laplace {
                    cx.log.push(format!("{name}: drops and bubbles start at the Young–Laplace pressure σ·κ of their surface"));
                }
            } else {
                cx.log.push(format!("{name}: warning: omp-lbm has no STARTUP command (startup=1): the far field, the initial flow and fan zones start at once, without the hydrostatic or capillary initial pressure ({ver})"));
            }
        }
        // ---- transported scalars: species mass fractions (mechanism of the Gas Setup) and the passive temperature
        let mut sp_names: Vec<String> = dp.text("species").split([',', ';', ' ']).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        let has_inlets = members.iter().any(|c| c.kind == INLET && P { comp: c, project, case }.choice("mode") != INLET_MODES[1]);
        // reactions in the flow: their fuels, O2 and products are transported too
        let reaction = dp.choice("reaction");
        let react_on = REACTIONS[1..].contains(&reaction.as_str());
        let react_fuels: Vec<usize> = if react_on {
            let s0 = species_set(project, case, &dp, &sp_names).map_err(ctx)?;
            let fuels = react::fuels(&s0.mech, &dp.text("r_fuels"), &s0.idx).map_err(ctx)?;
            let added: Vec<String> = react::species_needed(&s0.mech, &fuels).map_err(ctx)?.into_iter().filter(|n| !s0.names.contains(n)).collect();
            if !added.is_empty() {
                cx.log.push(format!("{name}: the reactions in the flow transport {} as well", added.join(", ")));
                sp_names.extend(added);
            }
            fuels
        } else {
            vec![]
        };
        let sp = if sp_names.is_empty() && !has_inlets { None } else { Some(species_set(project, case, &dp, &sp_names).map_err(ctx)?) };
        let n_sp = sp.as_ref().map_or(0, |s| s.names.len());
        if n_sp > 16 {
            return Err(ctx(format!("at most 16 transported species ({n_sp} given)")));
        }
        if (n_sp > 0 || passive || has_inlets) && !ver.contains("species=1") {
            return Err(ctx("omp-lbm does not report transported species support (species=1)".into()));
        }
        if n_sp > 0 || passive {
            // diffusivities: the species ν/Sc, the temperature k/(ρ·c_p) (lattice units)
            let d_y = nu_lat / dp.num("sc")?.max(1e-3);
            let d_t = if passive { alpha * dt / (dx * dx) } else { 0.0 };
            let r = h.call(&format!("SCALARS {n_sp} {} {:e} {:e}", passive as i32, d_y, d_t), None, T_CMD).map_err(ctx)?;
            let bpc = r.first("SCALARS").and_then(|f| f.get(2).and_then(|x| x.parse::<f64>().ok())).unwrap_or(0.0);
            if let Some(s) = sp.as_ref().filter(|s| !s.names.is_empty()) {
                let y = s.pick(&s.y_amb);
                h.call(&format!("SPINIT {}", y.iter().map(|v| format!("{v:e}")).collect::<Vec<_>>().join(" ")), None, T_CMD).map_err(ctx)?;
            }
            cx.log.push(format!(
                "{name}: transported scalars on the lattice flow (bounded finite volumes, {} bytes per cell): {}{}{}",
                fmt(bpc),
                match sp.as_ref() {
                    Some(s) if !s.names.is_empty() => format!("species {} (rest: {}), D = ν/Sc = {} m²/s", s.names.join(", "), s.rest, fmt(nu / dp.num("sc")?.max(1e-3))),
                    _ => String::new(),
                },
                if n_sp > 0 && passive { "; " } else { "" },
                if passive { format!("passive temperature, α = {} m²/s (no buoyancy)", fmt(alpha)) } else { String::new() }
            ));
        }
        // ---- reactions of the transported species (global one-step per fuel, per cell after every transport update)
        let mut reacting: Option<Reacting> = None;
        if react_on {
            if !ver.contains("react=1") {
                return Err(ctx("omp-lbm does not report reaction chemistry support (react=1)".into()));
            }
            let s = sp.as_ref().ok_or_else(|| ctx("reactions in the flow need transported species".into()))?;
            let su = crate::gas::link::setup(project, case).map_err(ctx)?;
            let mut rate = react::Rate { mult: dp.num("r_scale")?.max(0.0), ea: Some(dp.num("r_ea")? * 1e3).filter(|e| *e > 0.0) };
            let mut how = format!("Westbrook–Dryer rates{}", if rate.mult != 1.0 || rate.ea.is_some() { format!(" (× {}{})", fmt(rate.mult), rate.ea.map(|e| format!(", Ea = {} kJ/mol", fmt(e / 1e6))).unwrap_or_default()) } else { String::new() });
            if reaction == REACTIONS[2] {
                // the multiplier and activation energy that give Cantera's constant-volume ignition delays of the fuels at
                // the calibration equivalence ratio in the oxidizer of the Gas Setup
                let fuel_spec = react_fuels.iter().map(|k| format!("{}:1", s.mech.species[*k].name)).collect::<Vec<_>>().join(", ");
                let (t1, t2, pc, phi) = (dp.num("cal_T1")?, dp.num("cal_T2")?, dp.num("cal_p")?, dp.num("cal_phi")?);
                let cal = s.mech.fuel_air(&fuel_spec, &su.oxidizer, phi.max(1e-3)).and_then(|y| crate::gas::chem::Chem::new(s.mech.clone(), true).and_then(|mut c| c.calibrate(&y, pc, t1, t2)));
                match cal {
                    Ok((mult, ea, tau1, tau2)) => {
                        rate = react::Rate { mult, ea: Some(ea) };
                        how = format!("one-step rates calibrated to Cantera ignition delays {} s at {t1} K and {} s at {t2} K ({} Pa, φ = {}): rate × {}, Ea = {} kJ/mol", fmt(tau1), fmt(tau2), fmt(pc), fmt(phi), fmt(mult), fmt(ea / 1e6));
                    }
                    Err(e) => cx.log.push(format!("{name}: warning: calibration of the reactions not possible ({e}): Westbrook–Dryer rates used")),
                }
            }
            let heat = thermal_on || passive;
            let tab = react::Table::build(&s.mech, &s.idx, &react_fuels, &s.y_amb, s.w_rest, rate, t0, cp, t_span, heat, su.p_amb, dt, dp.num("r_dtmax")?.max(0.1)).map_err(ctx)?;
            let (line, pay) = tab.command();
            h.call(&line, Some(&pay), T_CMD).map_err(ctx)?;
            let y_amb = s.pick(&s.y_amb);
            let rates: Vec<String> = tab.steps.iter().enumerate().map(|(q, st)| format!("{} (q = {} MJ/kg, k(T0) = {} 1/s)", st.fuel, fmt(st.q / 1e6), fmt(tab.rate_constant(q, &y_amb, t0)))).collect();
            cx.log.push(format!(
                "{name}: reactions in the flow: {} + O2 → products (CO2, H2O, N2), {how}, at {} Pa; {}",
                rates.join(", "),
                fmt(su.p_amb),
                if heat { "the heat of reaction goes into the fluid temperature".to_string() } else { "no temperature field: isothermal kinetics at the fluid temperature (the heat release is reported only)".to_string() }
            ));
            // the lattice has a constant density: the burning gas does not expand
            let dta = tab.dt_ad(&y_amb);
            if dta > 0.3 * t0 {
                cx.log.push(format!("{name}: warning: the ambient mixture releases heat for a temperature rise of {} K ({} % of T0): the constant-density lattice does not expand the burning gas (velocities too low by up to the density ratio {}); the model is meant for low heat release (dilute fuel) or volumetric reaction zones", fmt(dta), fmt((100.0 * dta / t0).round()), fmt(1.0 + dta / t0)));
            }
            let nr = tab.steps.len();
            reacting = Some(Reacting { tab, burned: vec![0.0; nr], fed: vec![0.0; nr], q: 0.0, sub: 0.0, warned: dta > 0.3 * t0 });
        }
        let mut dom = Dom {
            comp: name.clone(),
            helper: h,
            dim3,
            thermal: thermal_on,
            n,
            dx,
            dt,
            rho,
            nu,
            k,
            cp,
            beta,
            t0,
            t_span,
            span,
            center,
            follow,
            lo,
            v_frame,
            u_inf: u_inf.clone(),
            dir,
            has_ff,
            ramp_t,
            last_ff: ff0,
            steps: 0,
            revox: dp.int("revox")?.max(1),
            objs: vec![],
            probes: vec![],
            samples: vec![],
            sampled: vec![],
            plane: (2, 0, 1),
            vol: None,
            viz: DomainViz::default(),
            umax: 0.0,
            mlups: 0.0,
            gpu_busy_secs: 0.0,
            u_rel: sub(scale(dir, u_inf.eval(0.0)), v_frame),
            warnings: vec![],
            fast_warned: false,
            gforce: false,
            last_gf: [0.0; 3],
            passive,
            sp,
            inlets: vec![],
            sampled_y: vec![],
            sc_out: vec![],
            sc_sub: 0.0,
            sc_in: vec![],
            react: reacting,
            zero_checked: false,
            zero_seen: vec![],
            zero_from: None,
            step_dt: 0.0,
            heat_fluid: None,
            backflow_warned: false,
            fsi_iter,
            fsi_tol,
            cpl_iters: 0.0,
            cpl_res: 0.0,
            saved: None,
            free_surface,
            fs_mass: 0.0,
            fs_vol: 0.0,
            fs_iface: 0.0,
            frozen_flow_after,
            frozen_active: false,
            can_freeze: ver.contains("frozen=1"),
            buoyancy_active: buoy,
            auto_frozen: false,
            auto_freeze_logged: false,
            auto_freeze_streak: 0,
            auto_freeze_prev: None,
            part_sets: vec![],
            fwh: vec![],
            sprays: vec![],
            g_dom,
            clouds: vec![],
            last_vol_vel: None,
            async_flight: None,
            step_calls: 0,
            t_end: st.t_end,
            batch_dt_acc: 0.0,
            batch_steps_skipped: 0,
            last_rotor_omega: vec![],
            rt_fast_mode: rt_fast_build,
        };
        if follow.is_some() {
            if thermal_on {
                cx.log.push(format!("{name}: warning: with heat transfer on, the fluid does not get the fictitious force of the box's acceleration (the volume force of the thermal lattice is the gravity of its buoyancy): forces on bodies are approximate while the followed body accelerates"));
            } else if ver.contains("gforce=1") {
                dom.gforce = true;
            } else {
                cx.log.push(format!("{name}: warning: omp-lbm has no GFORCE command: the fluid does not get the fictitious force of the box's acceleration"));
            }
        }
        // ---- objects (and their geometry for the 3D view of the results, in the order of `dom.objs`)
        let mut next_id: u8 = 0;
        let mut next_part_id: u16 = 0;
        let mut next_porous_id: u16 = 0;
        let mut shapes: Vec<ObjViz> = vec![];
        let mut probes3: Vec<ProbeViz> = vec![];
        let mut surfs: Vec<SurfViz> = vec![];
        let mut part_set_viz: Vec<PartSetViz> = vec![];
        if rheo_cy {
            // Convert physical Carreau-Yasuda parameters to lattice units:
            // ν_lat = ν · Δt / Δx², γ̇_lat = γ̇ · Δt => λ_lat = λ / Δt (λ·γ̇ is dimensionless).
            let nu0_lat = nu_zero * dt / (dx * dx);
            let nu_inf_lat = nu_inf * dt / (dx * dx);
            let lambda_lat = cy_lambda / dt;
            dom.helper
                .call(
                    &format!("RHEOLOGY {:e} {:e} {:e} {:e} {:e}", nu0_lat, nu_inf_lat, lambda_lat, cy_n, cy_a),
                    None,
                    T_CMD,
                )
                .map_err(ctx)?;
            cx.log.push(format!(
                "{name}: Carreau-Yasuda rheology (ν₀ = {} m²/s, ν_∞ = {} m²/s, λ = {} s, n = {}, a = {})",
                fmt(nu_zero),
                fmt(nu_inf),
                fmt(cy_lambda),
                fmt(cy_n),
                fmt(cy_a),
            ));
        }
        if frozen_flow_after > 0.0 {
            cx.log.push(format!(
                "{name}: frozen-flow CHT acceleration armed after t = {} s",
                fmt(frozen_flow_after),
            ));
        }
        if free_surface {
            let sigma_lat = sigma_phys * dt * dt / (rho * dx * dx * dx);
            dom.helper
                .call(&format!("SURFTENS {:e}", sigma_lat), None, T_CMD)
                .map_err(ctx)?;
            if ver.contains("contact=1") {
                dom.helper
                    .call(&format!("CONTACT_ANGLE {:e}", contact_angle_deg), None, T_CMD)
                    .map_err(ctx)?;
            }
            cx.log.push(format!(
                "{name}: free-surface VOF enabled (σ = {} N/m, lattice σ_lat = {:e}, θ_w = {}°{})",
                fmt(sigma_phys),
                sigma_lat,
                fmt(contact_angle_deg),
                if norm(g_dom) > 0.0 { format!(", g_lat = {:e}", norm(f_lat)) } else { String::new() }
            ));
        }
        let mhd_b = dp.vec3("mhd_b_vec")?;
        let mhd_sigma = dp.num("mhd_sigma")?;
        let mhd_e = dp.vec3("mhd_e_vec")?;
        let mhd_wall_c = dp.num("mhd_wall_c")?;
        if mhd_sigma < 0.0 {
            return Err(ctx("MHD electrical conductivity σ must be >= 0".into()));
        }
        if mhd_wall_c < 0.0 && (mhd_wall_c + 1.0).abs() > 1e-5 {
            return Err(ctx("MHD wall conductance ratio c_w must be >= 0 (or −1 for fixed E)".into()));
        }
        if mhd_sigma > 0.0 && norm(mhd_b) > 0.0 {
            if !ver.contains("mhd=1") {
                return Err(ctx("omp-lbm does not report MHD support (mhd=1)".into()));
            }
            if free_surface {
                return Err(ctx("MHD is not supported with 'Free surface (VOF)'".into()));
            }
            let sigma_lat = mhd_sigma * dt / rho;
            let e_lat = scale(mhd_e, dt / dx);
            dom.helper
                .call(
                    &format!(
                        "MHD {:e} {:e} {:e} {:e} Ex={:e} Ey={:e} Ez={:e} wc={:e}",
                        mhd_b[0], mhd_b[1], mhd_b[2], sigma_lat, e_lat[0], e_lat[1], e_lat[2], mhd_wall_c
                    ),
                    None,
                    T_CMD,
                )
                .map_err(ctx)?;
            let ha_per_m = norm(mhd_b) * (mhd_sigma / (rho * nu)).sqrt();
            let cw_desc = if mhd_wall_c >= 0.0 {
                format!("induced E, c_w = {}", fmt(mhd_wall_c))
            } else {
                format!("fixed E = ({}, {}, {}) V/m", fmt(mhd_e[0]), fmt(mhd_e[1]), fmt(mhd_e[2]))
            };
            cx.log.push(format!(
                "{name}: MHD Lorentz J×B active (B = ({}, {}, {}) T, σ = {} S/m, Ha/L = {:.2} m⁻¹, σ_lat = {:e}, {cw_desc})",
                fmt(mhd_b[0]), fmt(mhd_b[1]), fmt(mhd_b[2]), fmt(mhd_sigma), ha_per_m, sigma_lat
            ));
        }
        for m in &members {
            let mp = P { comp: m, project, case };
            let mname = m.name.clone();
            let mctx = |e: String| if e.starts_with(&mname) { e } else { format!("{mname}: {e}") };
            match m.kind.as_str() {
                k if k == LIQUID => {
                    if !free_surface {
                        return Err(mctx(format!("'{}' requires 'Free surface (VOF)' enabled on {name}", mname)));
                    }
                    let src = mp.choice("source");
                    if src == LIQUID_SOURCES[0] {
                        let c = mp.vec3("center")?;
                        let sz = mp.vec3("size")?;
                        if sz[0] <= 0.0 || sz[1] <= 0.0 || (dim3 && sz[2] <= 0.0) {
                            return Err(mctx("liquid box size must be positive".into()));
                        }
                        let lo_w = sub(c, scale(sz, 0.5));
                        let hi_w = add(c, scale(sz, 0.5));
                        let x0 = (lo_w[0] - dom.lo[0]) / dx;
                        let y0 = (lo_w[1] - dom.lo[1]) / dx;
                        let z0 = if dim3 { (lo_w[2] - dom.lo[2]) / dx } else { 0.0 };
                        let x1 = (hi_w[0] - dom.lo[0]) / dx;
                        let y1 = (hi_w[1] - dom.lo[1]) / dx;
                        let z1 = if dim3 { (hi_w[2] - dom.lo[2]) / dx } else { 1.0 };
                        dom.helper
                            .call(&format!("FILL box {x0:e} {y0:e} {z0:e} {x1:e} {y1:e} {z1:e}"), None, T_CMD)
                            .map_err(mctx)?;
                        cx.log.push(format!("{mname}: VOF liquid box [{:.3}..{:.3}]×[{:.3}..{:.3}]×[{:.3}..{:.3}] m", lo_w[0], hi_w[0], lo_w[1], hi_w[1], lo_w[2], hi_w[2]));
                    } else if src == LIQUID_SOURCES[1] {
                        let c = mp.vec3("center")?;
                        let rad = mp.num("radius")?;
                        if rad <= 0.0 {
                            return Err(mctx("liquid sphere/circle radius must be positive".into()));
                        }
                        if dim3 {
                            let mesh = geom::sphere_mesh(rad, 24);
                            let flat: Vec<f32> = mesh
                                .iter()
                                .flat_map(|t| {
                                    t.iter().flat_map(|p| {
                                        let w = add(c, *p);
                                        let cl = scale(sub(w, dom.lo), 1.0 / dx);
                                        [cl[0] as f32, cl[1] as f32, cl[2] as f32]
                                    })
                                })
                                .collect();
                            dom.helper.send("FILL mesh", None).map_err(mctx)?;
                            dom.helper.call(&format!("MESH {}", mesh.len()), Some(&flat), T_CMD).map_err(mctx)?;
                        } else {
                            let poly = geom::circle(rad, 96);
                            let flat: Vec<f32> = poly
                                .iter()
                                .flat_map(|p| {
                                    [((c[0] + p[0] - dom.lo[0]) / dx) as f32, ((c[1] + p[1] - dom.lo[1]) / dx) as f32]
                                })
                                .collect();
                            dom.helper.send("FILL poly", None).map_err(mctx)?;
                            dom.helper.call(&format!("POLY {}", poly.len()), Some(&flat), T_CMD).map_err(mctx)?;
                        }
                        cx.log.push(format!("{mname}: VOF liquid {} at ({}, {}, {}) m, R = {} m", if dim3 { "sphere" } else { "circle" }, fmt(c[0]), fmt(c[1]), fmt(c[2]), fmt(rad)));
                    } else {
                        let Some(gr) = &m.geom else {
                            return Err(mctx("bind a Geometry Asset to define the liquid region".into()));
                        };
                        let asset = project
                            .geometry(gr.asset_id)
                            .ok_or_else(|| mctx(format!("Geometry Asset #{} not found", gr.asset_id)))?;
                        let (mesh, poly, _) = asset_to_cfd_geom(project, case, asset, dim3, None).map_err(mctx)?;
                        if dim3 {
                            if mesh.is_empty() {
                                return Err(mctx("liquid Geometry Asset produced an empty mesh".into()));
                            }
                            let flat: Vec<f32> = mesh
                                .iter()
                                .flat_map(|t| {
                                    t.iter().flat_map(|p| {
                                        let cl = scale(sub(*p, dom.lo), 1.0 / dx);
                                        [cl[0] as f32, cl[1] as f32, cl[2] as f32]
                                    })
                                })
                                .collect();
                            dom.helper.send("FILL mesh", None).map_err(mctx)?;
                            dom.helper.call(&format!("MESH {}", mesh.len()), Some(&flat), T_CMD).map_err(mctx)?;
                            cx.log.push(format!("{mname}: VOF liquid mesh ({} triangles)", mesh.len()));
                        } else {
                            if poly.len() < 3 {
                                return Err(mctx("liquid Geometry Asset produced an empty 2D polygon".into()));
                            }
                            let flat: Vec<f32> = poly
                                .iter()
                                .flat_map(|p| [((p[0] - dom.lo[0]) / dx) as f32, ((p[1] - dom.lo[1]) / dx) as f32])
                                .collect();
                            dom.helper.send("FILL poly", None).map_err(mctx)?;
                            dom.helper.call(&format!("POLY {}", poly.len()), Some(&flat), T_CMD).map_err(mctx)?;
                            cx.log.push(format!("{mname}: VOF liquid polygon ({} vertices)", poly.len()));
                        }
                    }
                }
                k if k == PARTICLES && mp.choice("mode") == PARTICLE_MODES[2] => {
                    // droplet parcels advanced on the host (cfd/spray.rs) with the gas velocity of the lattice
                    if dom.follow.is_some() {
                        return Err(mctx(format!("droplets need a fixed box: {name} follows a body")));
                    }
                    let rho_l = mp.num("rho_p")?;
                    let d0 = mp.num("diameter")?;
                    if !(rho_l > 0.0 && d0 > 0.0) {
                        return Err(mctx("droplet density and diameter must be positive".into()));
                    }
                    let mut v0 = mp.vec3("v0")?;
                    if !dim3 {
                        v0[2] = 0.0;
                    }
                    let pts_w = seed_particle_positions(project, case, m, dim3, center[2], None).map_err(mctx)?;
                    let evap = match mp.choice("evaporation") {
                        e if e == EVAP_MODES[1] => spray::Evaporation::Isothermal(mp.num("t_drop")?),
                        e if e == EVAP_MODES[2] => spray::Evaporation::Lumped,
                        _ => spray::Evaporation::Off,
                    };
                    let t_drop = mp.num("t_drop")?;
                    let liquid = spray::Liquid { rho: rho_l, cp: mp.num("cp_l")?, l_v: mp.num("h_lv")?, m_v: mp.num("m_vap")?, t_boil: mp.num("t_boil")?, p_ref: 101_325.0, d_v: mp.num("d_vap")? };
                    let p_gas = mp.num("p_gas")?;
                    if !(liquid.cp > 0.0 && liquid.l_v > 0.0 && liquid.m_v > 0.0 && liquid.t_boil > 0.0 && liquid.d_v > 0.0 && p_gas > 0.0 && t_drop > 0.0) {
                        return Err(mctx("the liquid properties (c_p, latent heat, molar mass, boiling temperature, diffusivity), the gas pressure and the droplet temperature must be positive".into()));
                    }
                    let gas = spray::Gas { rho: dom.rho, mu: dom.rho * nu_phys, k: dom.k, cp: dom.cp, t: dom.t0, p: p_gas, m_g: 0.028_96, y_inf: mp.num("y_inf")?.clamp(0.0, 0.999) };
                    let erosion = if mp.choice("erosion") == EROSION_MODES[1] {
                        let face = FACES.iter().position(|f| *f == mp.choice("erosion_wall")).unwrap_or(2);
                        if !dim3 && face >= 4 {
                            return Err(mctx("a 2D domain has no z faces: choose an x or y face as the eroding wall".into()));
                        }
                        let (fs_, psi, kf) = (mp.num("flow_stress")?, mp.num("fin_psi")?, mp.num("fin_k")?);
                        if !(fs_ > 0.0 && psi > 0.0 && kf > 0.0) {
                            return Err(mctx("the Finnie flow stress, ψ and K must be positive".into()));
                        }
                        Some((face, fs_, psi, kf))
                    } else {
                        None
                    };
                    let noslip = ["bc_x", "bc_y", "bc_z"].map(|a| dp.choice(a) == BCS[2]);
                    let size_b = [n[0] as f64 * dx, n[1] as f64 * dx, if dim3 { n[2] as f64 * dx } else { span }];
                    let sp = post::SprayParams {
                        liquid,
                        gas,
                        evaporation: evap,
                        gravity: if dim3 { g_dom } else { [g_dom[0], g_dom[1], 0.0] },
                        lo: dom.lo,
                        size: size_b,
                        dim3,
                        weight: mp.num("weight")?.max(0.0),
                        noslip,
                        erosion,
                        rest: mp.num("restitution")?.clamp(0.0, 1.0),
                        d_min: 0.01 * d0,
                    };
                    let rt = post::SprayRt::new(&mname, &pts_w, v0, d0, t_drop, sp);
                    cx.log.push(format!(
                        "{mname}: {} droplet parcels (d = {} m, ρ_l = {} kg/m³, evaporation: {}, erosion: {}), one-way with the gas of {name}",
                        pts_w.len(), fmt(d0), fmt(rho_l), mp.choice("evaporation"), mp.choice("erosion")
                    ));
                    dom.sprays.push(rt);
                }
                k if k == PARTICLES => {
                    if next_part_id > 255 {
                        return Err(mctx("too many particle sets in one CFD domain (256)".into()));
                    }
                    let id = next_part_id;
                    next_part_id += 1;
                    let coupled = mp.choice("mode") == PARTICLE_MODES[1];
                    if coupled && free_surface {
                        return Err(mctx(format!("two-way coupled particles are not supported with 'Free surface (VOF)' on {name}; use '{}'", PARTICLE_MODES[0])));
                    }
                    let rho_p_phys = mp.num("rho_p")?;
                    let d_phys = mp.num("diameter")?;
                    if rho_p_phys <= 0.0 || d_phys <= 0.0 {
                        return Err(mctx("particle density and diameter must be positive".into()));
                    }
                    let rest = mp.num("restitution")?.clamp(0.0, 1.0);
                    let stride = mp.int("stride")?.max(1) as usize;
                    let mut v0 = mp.vec3("v0")?;
                    if !dim3 {
                        v0[2] = 0.0;
                    }
                    let pts_w = seed_particle_positions(project, case, m, dim3, center[2], None).map_err(mctx)?;
                    let count = pts_w.len();
                    let mut pay = Vec::with_capacity(3 * count);
                    for p in &pts_w {
                        let cl = dom.to_lat(*p);
                        pay.extend_from_slice(&[cl[0] as f32, cl[1] as f32, cl[2] as f32]);
                    }
                    let rho_p_lat = rho_p_phys / rho;
                    let d_lat = d_phys / dx;
                    let mut u0 = scale(sub(v0, v_frame), dt / dx);
                    if !dim3 {
                        u0[2] = 0.0;
                    }
                    let mode_tok = if coupled { "coupled" } else { "passive" };
                    let cmd = format!(
                        "PSEED {id} {count} {mode_tok} {:e} d={:e} vx={:e} vy={:e} vz={:e} e={:e} stride={stride}",
                        rho_p_lat, d_lat, u0[0], u0[1], u0[2], rest
                    );
                    dom.helper.call(&cmd, Some(&pay), T_CMD).map_err(mctx)?;
                    if coupled && d_lat > 0.5 {
                        cx.log.push(format!("{mname}: warning: particle diameter d = {} m ({} cells > 0.5 cells): point-particle drag accuracy degrades above ~0.5 cells; consider CFD Immersed Body for large particles", fmt(d_phys), fmt(d_lat)));
                    }
                    let m_p = rho_p_phys * (PI / 6.0) * d_phys.powi(3);
                    let mut sum_pos = [0.0; 3];
                    for pt in &pts_w {
                        for a in 0..3 {
                            sum_pos[a] += pt[a];
                        }
                    }
                    let mean_pos = scale(sum_pos, 1.0 / count as f64);
                    let v2_0 = dot(v0, v0);
                    let spd0 = v2_0.sqrt();
                    cx.log.push(format!(
                        "{mname}: seeded {count} {mode_tok} particles (id {id}, ρ_p = {} kg/m³, d = {} m = {} cells, e = {}, stride = {stride})",
                        fmt(rho_p_phys), fmt(d_phys), fmt(d_lat), fmt(rest)
                    ));
                    if mp.boolean("dep") {
                        if !ver.contains("dep=1") {
                            return Err(mctx("omp-lbm does not report DEP support (dep=1)".into()));
                        }
                        let eps_r_m = mp.num("dep_eps_r_m")?;
                        if eps_r_m <= 0.0 {
                            return Err(mctx("DEP medium relative permittivity ε_r,m must be positive".into()));
                        }
                        let r_p = 0.5 * d_phys;
                        let re_cm = if mp.choice("dep_cm_mode") == DEP_CM_MODES[0] {
                            mp.num("dep_cm_re")?
                        } else {
                            let sigma_m = mp.num("dep_sigma_m")?;
                            let eps_r_p = mp.num("dep_eps_r_p")?;
                            let sigma_p = mp.num("dep_sigma_p")?;
                            let freq = mp.num("dep_freq")?;
                            if sigma_m < 0.0 || eps_r_p <= 0.0 || sigma_p < 0.0 || freq <= 0.0 {
                                return Err(mctx("DEP dielectric parameters require ε_r > 0, σ >= 0, f > 0".into()));
                            }
                            let med = DepMedium {
                                rel_perm: eps_r_m,
                                sigma_s_m: sigma_m,
                                viscosity_pa_s: rho * nu,
                                density_kg_m3: rho,
                            };
                            let part = DepParticle::Homogeneous {
                                radius_m: r_p,
                                rel_perm: eps_r_p,
                                sigma_s_m: sigma_p,
                                density_kg_m3: rho_p_phys,
                            };
                            clausius_mossotti(&part, &med, freq).re
                        };
                        let grad = mp.vec3("dep_grad_e2")?;
                        let gz = if dim3 { grad[2] } else { 0.0 };
                        let eps_m = eps_r_m * EPS0;
                        let alpha_phys = 2.0 * PI * r_p.powi(3) * eps_m * re_cm;
                        let alpha_lat = alpha_phys * dt * dt / (rho * dx.powi(4));
                        dom.helper
                            .call(
                                &format!(
                                    "DEP_FIELD {id} {alpha_lat:e} uniform {:e} {:e} {gz:e}",
                                    grad[0], grad[1]
                                ),
                                None,
                                T_CMD,
                            )
                            .map_err(mctx)?;
                        let f_dep_mag = (alpha_phys * (grad[0] * grad[0] + grad[1] * grad[1] + gz * gz).sqrt()).abs();
                        let v_dep = f_dep_mag / (6.0 * PI * (rho * nu) * r_p);
                        cx.log.push(format!(
                            "{mname}: DEP enabled (Re[f_CM] = {}, ε_r,m = {}, α = {:e} N·m³/V², Stokes drift v_DEP = {:e} m/s)",
                            fmt(re_cm), fmt(eps_r_m), alpha_phys, v_dep
                        ));
                    }
                    dom.part_sets.push(PartSet {
                        comp: mname.clone(),
                        id,
                        coupled,
                        m_p,
                        active_count: count as f64,
                        mean_pos,
                        mean_vel: v0,
                        mean_speed: spd0,
                        max_speed: spd0,
                        kinetic_energy: 0.5 * m_p * v2_0 * (count as f64),
                    });
                    part_set_viz.push(PartSetViz { comp: mname, id, coupled, diameter: d_phys, density: rho_p_phys, is_liquid: false });
                }
                k if k == INLET => {
                    if mp.choice("mode") == INLET_MODES[1] {
                        if !free_surface {
                            return Err(mctx(format!("wave-maker mode requires 'Free surface (VOF)' enabled on {name}")));
                        }
                        if super::defs::inlet_gas_wired(project, m.id) {
                            return Err(mctx("wave-maker inlet cannot connect its 'gas' interface".into()));
                        }
                        if !ver.contains("wave=1") {
                            return Err(mctx("omp-lbm does not report wave-maker support (wave=1)".into()));
                        }
                        let bsize = [n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx];
                        let lo_asset = sub(center_in, scale(bsize, 0.5));
                        let spec = inlet_spec(project, case, d, m, lo_asset, bsize, dim3).map_err(mctx)?;
                        let fi = spec.fi;
                        if !dim3 && fi >= 4 {
                            return Err(mctx("a 2D domain has no z faces: put the wave maker on an x or y face".into()));
                        }
                        let amp = mp.num("wave_amp")?;
                        let period = mp.num("wave_period")?;
                        let depth_m = mp.num("wave_depth")?;
                        let gamma = mp.num("jonswap_gamma")?.max(0.0);
                        let n_comp = mp.int("wave_components")?.clamp(1, 256);
                        if amp <= 0.0 || period <= 0.0 || depth_m < 0.0 {
                            return Err(mctx("wave maker requires wave_amp > 0, wave_period > 0, and wave_depth >= 0".into()));
                        }
                        let v_ax = if !dim3 {
                            if g_dom[0].abs() > g_dom[1].abs() { 0 } else { 1 }
                        } else if g_dom[0].abs() >= g_dom[1].abs() && g_dom[0].abs() >= g_dom[2].abs() {
                            0
                        } else if g_dom[1].abs() >= g_dom[2].abs() {
                            1
                        } else {
                            2
                        };
                        let depth_lat = if depth_m > 0.0 { depth_m / dx } else { 0.5 * (n[v_ax] as f64) };
                        let face_str = ["x0", "x1", "y0", "y1", "z0", "z1"][fi];
                        dom.helper
                            .call(
                                &format!(
                                    "WAVE {face_str} {:e} {:e} {:e} {:e} {n_comp}",
                                    amp / dx,
                                    period / dt,
                                    depth_lat,
                                    gamma,
                                ),
                                None,
                                T_CMD,
                            )
                            .map_err(mctx)?;
                        cx.log.push(format!(
                            "{mname}: VOF wave maker on {face_str} ({}): a = {} m, T = {} s{}",
                            if gamma > 0.0 && n_comp > 1 {
                                format!("JONSWAP γ = {}, {n_comp} components", fmt(gamma))
                            } else {
                                "regular Airy".into()
                            },
                            fmt(amp),
                            fmt(period),
                            if depth_m > 0.0 { format!(", d = {} m", fmt(depth_m)) } else { ", d from initial fill".into() },
                        ));
                        continue;
                    }
                    // the opening: cells of the face inside the shape, `depth` layers of source cells behind it
                    // evaluate in unshifted domain-asset coordinates (undoing `follow` body shift)
                    let bsize = [n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx];
                    let lo_asset = sub(center_in, scale(bsize, 0.5));
                    let spec = inlet_spec(project, case, d, m, lo_asset, bsize, dim3).map_err(mctx)?;
                    let fi = spec.fi;
                    let a = fi / 2;
                    if !dim3 && a == 2 {
                        return Err(mctx("a 2D domain has no z faces: put the inlet on an x or y face".into()));
                    }
                    let hi_side = fi % 2 == 1;
                    let (b0, b1) = match a {
                        0 => (1, 2),
                        1 => (0, 2),
                        _ => (0, 1),
                    };
                    let depth = mp.int("depth")?.clamp(1, 4) as usize;
                    if depth + 2 > n[a] {
                        return Err(mctx("the box is too thin for the source layers behind the opening".into()));
                    }
                    let face_coord = if hi_side { lo_asset[a] + bsize[a] } else { lo_asset[a] };
                    let n1 = if dim3 { n[b1] } else { 1 };
                    let mut cells_f: Vec<(usize, usize)> = vec![];
                    for j1 in 0..n1 {
                        for j0 in 0..n[b0] {
                            let u = lo_asset[b0] + (j0 as f64 + 0.5) * dx;
                            let v = lo_asset[b1] + (j1 as f64 + 0.5) * dx;
                            let mut p3 = [0.0; 3];
                            p3[a] = face_coord;
                            p3[b0] = u;
                            p3[b1] = v;
                            if spec.contains_uv(u, v, p3, dim3) {
                                cells_f.push((j0, j1));
                            }
                        }
                    }
                    if cells_f.is_empty() {
                        let (cu, cv) = spec.center_uv(lo_asset, bsize);
                        let j0 = (((cu - lo_asset[b0]) / dx).floor().max(0.0) as usize).min(n[b0] - 1);
                        let j1 = if dim3 { (((cv - lo_asset[b1]) / dx).floor().max(0.0) as usize).min(n[b1] - 1) } else { 0 };
                        cells_f.push((j0, j1));
                        cx.log.push(format!("{mname}: warning: the opening is smaller than a cell ({} m): one cell is used", fmt(dx)));
                    }
                    let face = &spec.label;
                    let at = |l: usize| if hi_side { (n[a] - 1 - l) as f64 + 0.5 } else { l as f64 + 0.5 };
                    let mut points: Vec<f32> = Vec::with_capacity(3 * depth * cells_f.len());
                    let mut mid = [0.0; 3];
                    for l in 1..=depth {
                        for (j0, j1) in &cells_f {
                            let mut p = [0.0; 3];
                            p[a] = at(l);
                            p[b0] = *j0 as f64 + 0.5;
                            p[b1] = if dim3 { *j1 as f64 + 0.5 } else { 0.5 };
                            points.extend([p[0] as f32, p[1] as f32, p[2] as f32]);
                            if l == depth {
                                mid = add(mid, scale(p, 1.0 / cells_f.len() as f64));
                            }
                        }
                    }
                    let mut normal = [0.0; 3];
                    normal[a] = if hi_side { -1.0 } else { 1.0 };
                    let per_layer = cells_f.len();
                    let area = per_layer as f64 * dx * dx * if dim3 { 1.0 } else { span / dx };
                    let gas = super::defs::inlet_gas_wired(project, m.id);
                    let y_own = match dom.sp.as_ref() {
                        Some(s) => {
                            let x = mp.text("x_in");
                            if x.trim().is_empty() { s.y_amb.clone() } else { s.mech.y_of_x(&x).map_err(mctx)? }
                        }
                        None => vec![],
                    };
                    let src = dom.inlets.len() as u32;
                    let flow = mp.func("flow");
                    let ramp = !gas && flow.eval(0.0) > 0.0;
                    dom.inlets.push(Inlet {
                        comp: mname.clone(),
                        src,
                        points,
                        per_layer,
                        area,
                        normal,
                        momentum: mp.boolean("momentum"),
                        gas,
                        vi: None,
                        gas_sp_map: None,
                        flow,
                        ramp,
                        t_fn: mp.func("T"),
                        y_own,
                        probe: add(mid, scale(normal, 1.5)),
                        sample: 0,
                        p_amb: crate::gas::link::setup(project, case).map(|s| s.p_amb).unwrap_or(101325.0),
                        pending: (0.0, 0.0),
                        mdot: 0.0,
                        q_sens: 0.0,
                        t_gas: t0,
                        t_eq: t0,
                        u_jet: 0.0,
                        y_now: vec![],
                        backflow: 0.0,
                    });
                    cx.log.push(format!(
                        "{mname}: opening of {per_layer} cells ({} m²) in the {face}, {depth} layer(s) of source cells{}",
                        fmt(area),
                        if gas { ", fed by the gas network" } else { "" }
                    ));
                    if !thermal_on && !passive {
                        cx.log.push(format!("{mname}: warning: {name} carries no temperature field ('Heat transfer and buoyancy' or 'Passive temperature field'): the enthalpy of the gas is not carried"));
                    }
                }
                "cfd_probe" => {
                    let pos = mp.vec3("pos")?;
                    probes3.push(ProbeViz { comp: mname.clone(), id: m.id, rel: sub(pos, lo) });
                    if mp.choice("mode") == PROBE_MODES[1] {
                        // FW-H surface: a sphere of panels around `pos`, observers outside
                        if !dim3 {
                            return Err(mctx("the FW-H surface needs a 3D domain".into()));
                        }
                        if dom.follow.is_some() {
                            return Err(mctx(format!("the FW-H surface needs a fixed box: {name} follows a body")));
                        }
                        let radius = mp.num("fwh_radius")?;
                        if !(radius > 0.0) {
                            return Err(mctx("the surface radius must be positive".into()));
                        }
                        let hi = [dom.lo[0] + n[0] as f64 * dx, dom.lo[1] + n[1] as f64 * dx, dom.lo[2] + n[2] as f64 * dx];
                        for a in 0..3 {
                            if pos[a] - radius < dom.lo[a] + 3.0 * dx || pos[a] + radius > hi[a] - 3.0 * dx {
                                return Err(mctx(format!("the FW-H surface (radius {} m about the position) must lie inside the box of {name}, at least 3 cells from its faces", fmt(radius))));
                            }
                        }
                        let nth = mp.int("fwh_panels")?.clamp(4, 32) as usize;
                        let obs = post::parse_observers(&mp.text("fwh_observers")).map_err(mctx)?;
                        for (i, x) in obs.iter().enumerate() {
                            if norm(sub(*x, pos)) <= 1.05 * radius {
                                return Err(mctx(format!("observer {} lies inside the FW-H surface (radius {} m about the position)", i + 1, fmt(radius))));
                            }
                        }
                        let c_lat = LATTICE_SOUND_SPEED * dx / dt;
                        let c0_in = mp.num("fwh_c0")?;
                        let c0 = if c0_in > 0.0 { c0_in } else { c_lat };
                        let tau = mp.num("tau")?.max(0.0);
                        let panels = super::fwh::sphere_panels(pos, radius, nth, 2 * nth);
                        cx.log.push(format!(
                            "{mname}: FW-H surface of {} panels, radius {} m, {} observer(s), c0 = {} m/s ({}), running mean of the data over {} s; the observers hear nothing before the largest travel time {} s",
                            panels.len(), fmt(radius), obs.len(), fmt(c0), if c0_in > 0.0 { "given".to_string() } else { format!("lattice, physical sound speed would be {} m/s", fmt(c_lat)) }, fmt(tau),
                            fmt(obs.iter().map(|x| panels.iter().map(|p| norm(sub(*x, p.pos))).fold(0.0, f64::max)).fold(0.0, f64::max) / c0)
                        ));
                        if c0_in > 0.0 && c0_in < 2.0 * c_lat {
                            cx.log.push(format!("{mname}: warning: the given c0 = {} m/s is close to the lattice sound speed {} m/s: with the lattice near field the acoustics the lattice resolves travels at the lattice speed", fmt(c0_in), fmt(c_lat)));
                        }
                        dom.fwh.push(post::FwhRt::new(&mname, panels, obs, rho, c0, tau));
                    } else {
                    dom.probes.push(ProbeComp { comp: mname.clone(), rel: sub(pos, center), idx: 0, tau: mp.num("tau")?.max(1e-6), p_mean: None, vals: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, dom.t0], reference: None, dp_hydro: 0.0, diff: [0.0; 2] });
                    }
                }
                "cfd_body" | "cfd_rotor" => {
                    let rotor_kind = m.kind == "cfd_rotor";
                    if !rotor_kind && mp.choice("source") == BODY_SOURCES[2] {
                        if next_porous_id >= 255 {
                            return Err(mctx("at most 255 porous / fan blockage boxes per CFD domain".into()));
                        }
                        if !ver.contains("porous=1") {
                            return Err(mctx("omp-lbm does not report porous / fan blockage support (porous=1)".into()));
                        }
                        let pid = next_porous_id;
                        next_porous_id += 1;
                        let c = mp.vec3("porous_center")?;
                        let sz = mp.vec3("porous_size")?;
                        if sz[0] <= 0.0 || sz[1] <= 0.0 || (dim3 && sz[2] <= 0.0) {
                            return Err(mctx("porous box size must be positive along every active axis".into()));
                        }
                        let k_perm = mp.num("porous_k")?;
                        let c2_phys = mp.num("forchheimer_c2")?;
                        let dp0 = mp.num("fan_dp0")?;
                        let fdir = mp.vec3("fan_dir")?;
                        let k_fan = mp.num("fan_slope")?;
                        if k_perm < 0.0 || c2_phys < 0.0 || k_fan < 0.0 {
                            return Err(mctx("porous K, forchheimer_c2, and fan_slope must be >= 0".into()));
                        }
                        let f3 = if dim3 { fdir } else { [fdir[0], fdir[1], 0.0] };
                        let f_hat = if norm(f3) > 1e-12 { unit(f3) } else { [1.0, 0.0, 0.0] };
                        // Exact ray traverse length through the box along fan direction:
                        // L_fan = min_{k: |f_k| > 1e-9} (size_k / |f_k|) so ∫ Δp/L_fan ds = Δp0.
                        let nd = if dim3 { 3 } else { 2 };
                        let mut l_fan = f64::INFINITY;
                        for ax in 0..nd {
                            if f_hat[ax].abs() > 1e-9 {
                                l_fan = l_fan.min(sz[ax] / f_hat[ax].abs());
                            }
                        }
                        let l_fan = l_fan.max(dx);
                        // Lattice unit conversions:
                        // - Darcy:      a_D,lat = (dt^2/dx)*(nu/K)*(dx/dt)*u_lat = (nu*dt/K)*u_lat => c1 = nu*dt/K
                        // - Forchheimer: a_F,lat = (dt^2/dx)*C2*(dx/dt)^2*|u_lat|*u_lat => c2 = C2*dx
                        // - Fan curve:  f_fan_lat = (dp0/(rho*L_fan))*(dt^2/dx)*f_hat, kf = (k_fan/(rho*L_fan))*dx
                        let c1_lat = if k_perm > 0.0 { nu * dt / k_perm } else { 0.0 };
                        let c2_lat = c2_phys * dx;
                        let f_fan_lat = scale(f_hat, (dp0 / (rho * l_fan)) * dt * dt / dx);
                        let kf_lat = k_fan * dx / (rho * l_fan);
                        let x0 = (c[0] - 0.5 * sz[0] - dom.lo[0]) / dx;
                        let x1 = (c[0] + 0.5 * sz[0] - dom.lo[0]) / dx;
                        let y0 = (c[1] - 0.5 * sz[1] - dom.lo[1]) / dx;
                        let y1 = (c[1] + 0.5 * sz[1] - dom.lo[1]) / dx;
                        let (z0, z1) = if dim3 {
                            ((c[2] - 0.5 * sz[2] - dom.lo[2]) / dx, (c[2] + 0.5 * sz[2] - dom.lo[2]) / dx)
                        } else {
                            (0.0, 1.0)
                        };
                        dom.helper
                            .call(
                                &format!(
                                    "POROUS {pid} {x0:e} {y0:e} {z0:e} {x1:e} {y1:e} {z1:e} {c1_lat:e} {c2_lat:e} {:e} {:e} {:e} {kf_lat:e}",
                                    f_fan_lat[0], f_fan_lat[1], f_fan_lat[2],
                                ),
                                None,
                                T_CMD,
                            )
                            .map_err(mctx)?;
                        cx.log.push(format!(
                            "{mname}: porous / fan zone #{pid} (K = {} m², C₂ = {} 1/m, Δp₀ = {} Pa, k_fan = {} Pa·s²/m², L_fan = {} m, c1 = {:e})",
                            fmt(k_perm),
                            fmt(c2_phys),
                            fmt(dp0),
                            fmt(k_fan),
                            fmt(l_fan),
                            c1_lat,
                        ));
                        continue;
                    }
                    if next_id == 255 {
                        return Err(mctx("too many objects in one CFD domain (255)".into()));
                    }
                    let id = next_id;
                    next_id += 1;
                    let interface = if rotor_kind { "mount" } else { "body" };
                    let src = match mech_interfaces.get(&(m.id, interface.to_string())).and_then(|f| f.body_id()).filter(|b| *b >= 0) {
                        Some(b) => Src::Body(b),
                        None => Src::Fixed,
                    };
                    let off = if rotor_kind { mp.vec3("pos")? } else { [0.0; 3] };
                    let (body_pos, body_q) = match src {
                        Src::Body(b) => {
                            let s = cx.sim.body_get(b);
                            ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]])
                        }
                        Src::Fixed => ([0.0; 3], [1.0, 0.0, 0.0, 0.0]),
                    };
                    // an FE part's connection area wired to the body interface: a flexible body
                    let flex_set = if rotor_kind { None } else { set_interfaces.get(&(m.id, "body".to_string())).cloned() };
                    let mut obj = Obj {
                        comp: mname.clone(),
                        id,
                        src,
                        flex: None,
                        ibm: None,
                        vof: None,
                        relax: if rotor_kind { 1.0 } else { mp.num("relax")?.clamp(0.01, 1.0) },
                        apply: rotor_kind || mp.boolean("loads"),
                        m_add: 0.0,
                        r_add: 0.0,
                        r_imp: 0.0,
                        r0: 0.0,
                        m_s: 0.0,
                        d_imp: 0.0,
                        v_pred: [0.0; 3],
                        bond_f_ext: [0.0; 3],
                        bond_tq_ext: [0.0; 3],
                        bond_v_prev: [0.0; 3],
                        bond_w_prev: [0.0; 3],
                        bond_v_lbm: [0.0; 3],
                        bond_w_lbm: [0.0; 3],
                        bond_valid: false,
                        guess: None,
                        f_app: [0.0; 3],
                        tq_app: [0.0; 3],
                        g: [0.0; 3],
                        disp: None,
                        f_buoy: [0.0; 3],
                        p_buoy: [0.0; 3],
                        off,
                        q_off: [1.0, 0.0, 0.0, 0.0],
                        loads: None,
                        rotor: None,
                        a_ref: 0.0,
                        area: 0.0,
                        l_char: 0.0,
                        corr: Corr::Plate,
                        reach: 0.0,
                        heat: HeatMode::None,
                        heat_ext: None,
                        t_wall_fn: FnSpec::Const { v: t0 },
                        samples: (0, 0),
                        flow_dir: {
                            let u0 = dom.u_rel;
                            if norm(u0) > 1e-9 { unit(u0) } else { dir }
                        },
                        c: [0.0; 3],
                        q: [1.0, 0.0, 0.0, 0.0],
                        v: [0.0; 3],
                        w: [0.0; 3],
                        body_pos,
                        body_q,
                        f: [0.0; 3],
                        tq: [0.0; 3],
                        q_heat: 0.0,
                        h: 0.0,
                        u_app: 0.0,
                        t_wall: t0,
                        drag: 0.0,
                        lift: 0.0,
                        lift_hist: vec![],
                        u_sum: 0.0,
                        heat_pending: 0.0,
                        q_fluid: 0.0,
                        cpl_g: 0.0,
                        cpl_tf: t0,
                        cpl_q: 0.0,
                        cpl_dt: 0.0,
                        t_app: t0,
                        t_prev: f64::NAN,
                        tw_ramp: (t0, t0),
                        shell_cells: 0,
                        cap: 0.0,
                        stiff_warned: false,
                        rest: None,
                    };
                    // geometry in object-local coordinates [m]
                    let mut mesh: Vec<Tri> = vec![];
                    let mut rotor_vis_mesh: Vec<Tri> = vec![];
                    let mut poly: Vec<[f64; 2]> = vec![];
                    if rotor_kind {
                        if !dim3 {
                            return Err(mctx("a rotor needs a 3D CFD domain".into()));
                        }
                        let dia = mp.num("diameter")?;
                        if dia <= 0.0 {
                            return Err(mctx("the diameter must be positive".into()));
                        }
                        let ccw = mp.choice("sense") == super::defs::SENSES[0];
                        let blades = mp.int("blades")?.clamp(1, 12) as usize;
                        let tc = mp.num("tc")?.clamp(0.04, 0.3);
                        let (c_root, c_tip) = (mp.num("chord_root")?, mp.num("chord_tip")?);
                        let hubd = mp.num("hub")?;
                        let model = rotor_model(&mp);
                        let actuator = model == ROTOR_MODELS[0];
                        let ibm_rotor = model == ROTOR_MODELS[2];
                        let pitch = mp.num("pitch")?;
                        // blades thinner than ~1.6 cells would fall between the cell centers of the voxelizer
                        let t_min = 1.6 * dx;
                        let act = if actuator {
                            let rt = 0.5 * dia;
                            let rh = (0.5 * hubd).clamp(0.02 * rt, 0.6 * rt);
                            let nb = 12;
                            let w = (rt - rh) / nb as f64;
                            let r: Vec<f64> = (0..nb).map(|i| rh + (i as f64 + 0.5) * w).collect();
                            let chord = r.iter().map(|ri| {
                                let s = ((ri - rh) / (rt - rh)).clamp(0.0, 1.0);
                                (c_root + (c_tip - c_root) * s) * (1.0 - 0.7 * s.powi(8)).max(0.3)
                            }).collect();
                            let beta = r.iter().map(|ri| (pitch / (2.0 * PI * ri)).atan()).collect();
                            if dia / dx < 8.0 {
                                cx.log.push(format!("{mname}: warning: only {} cells across the rotor diameter (≥ 10 recommended for the actuator disk)", fmt(dia / dx)));
                            }
                            cx.log.push(format!("{mname}: actuator disk (blade element theory), {} cells across the diameter, 12 annuli", fmt(dia / dx)));
                            Some(Actuator {
                                r,
                                dr: vec![w; nb],
                                chord,
                                beta,
                                n_az: 16,
                                s0: 0,
                                thrust: vec![0.0; nb],
                                ftan: vec![0.0; nb],
                                v_in: 0.0,
                                cached_geom: None,
                                last_vforce: None,
                            })
                        } else {
                            None
                        };
                        if !actuator && !ibm_rotor && tc * c_root.min(c_tip) < t_min {
                            cx.log.push(format!(
                                "{mname}: the blade sections are thickened to at least {} m (1.6 cells) so that the lattice resolves them (given thickness {}–{} m); thrust and torque are approximate at this resolution",
                                fmt(t_min),
                                fmt(tc * c_tip.min(c_root)),
                                fmt(tc * c_root.max(c_tip))
                            ));
                        }
                        if ibm_rotor {
                            // thin blades need no thickening: the markers force the fluid on both faces
                            if let Some(gr) = &m.geom {
                                let asset = project
                                    .geometry(gr.asset_id)
                                    .ok_or_else(|| mctx(format!("Geometry Asset #{} not found", gr.asset_id)))?;
                                mesh = asset_to_cfd_geom(project, case, asset, true, None).map_err(mctx)?.0;
                            } else {
                                mesh = geom::propeller(blades, dia, hubd, c_root, c_tip, pitch, tc, ccw, 0.0);
                            }
                            rotor_vis_mesh = mesh.clone();
                            let h = mp.num("spacing")?.clamp(0.2, 2.0) * dx;
                            let mk = fsi::rigid_mesh(&mesh, h);
                            if c_tip.min(c_root) / dx < 4.0 {
                                cx.log.push(format!("{mname}: warning: the blade chord spans only {} cells: immersed-boundary blades need ≥ 4 (better ≥ 8) cells across the chord", fmt(c_tip.min(c_root) / dx)));
                            }
                            cx.log.push(format!("{mname}: immersed-boundary blades, {} markers (spacing {} m), {} cells across the diameter", mk.len(), fmt(h), fmt(dia / dx)));
                            let (v, c, j) = mass_props(&mesh);
                            // closed blades: the helper measures the fluid they carry along (mode bit 4)
                            let mode = (if mp.boolean("wall_model") { 1 } else { 0 }) | if v > 0.0 && ibmp { 4 } else { 0 };
                            obj.ibm = Some(IbmObj { force: vec![[0.0; 3]; mk.len()], press_m: vec![0.0; mk.len()], m: mk, mode, vol: (v > 0.0).then_some((v, c, j)), prev: None, f_enc: [0.0; 3], t_enc: [0.0; 3], up: ([0.0; 3], [0.0; 3]), enc_prev: None, press: vec![], p_range: (0.0, 0.0), viz: None });
                        } else if !actuator {
                            if let Some(gr) = &m.geom {
                                let asset = project
                                    .geometry(gr.asset_id)
                                    .ok_or_else(|| mctx(format!("Geometry Asset #{} not found", gr.asset_id)))?;
                                mesh = asset_to_cfd_geom(project, case, asset, true, None).map_err(mctx)?.0;
                                rotor_vis_mesh = mesh.clone();
                            } else {
                                mesh = geom::propeller(blades, dia, hubd, c_root, c_tip, pitch, tc, ccw, t_min);
                                // keep true geometric blade thickness (t_min = 0) for 3D visualization while solver uses thickened voxel mesh
                                rotor_vis_mesh = geom::propeller(blades, dia, hubd, c_root, c_tip, pitch, tc, ccw, 0.0);
                            }
                            if dia / dx < 100.0 {
                                cx.log.push(format!("{mname}: warning: only {} cells across the rotor diameter: resolved blades need ≥ 100 for meaningful loads (use the actuator disk on coarser lattices)", fmt(dia / dx)));
                            }
                        } else {
                            // actuator disk: solver uses blade-element body forces only (`mesh` stays empty);
                            // build the accurate 3D blade mesh strictly for 3D visualization
                            rotor_vis_mesh = if let Some(gr) = &m.geom
                                && let Some(asset) = project.geometry(gr.asset_id)
                                && let Ok((m3, _, _)) = asset_to_cfd_geom(project, case, asset, true, None)
                                && !m3.is_empty()
                            {
                                m3
                            } else {
                                geom::propeller(blades, dia, hubd, c_root, c_tip, pitch, tc, ccw, 0.0)
                            };
                        }
                        obj.q_off = geom::q_from_z(mp.vec3("axis")?);
                        let shaft = match shaft_interfaces.get(&(m.id, "shaft".to_string())) {
                            Some(&sid) if Some(sid) != gs => {
                                let g0 = cx.ground_shaft()?;
                                let item = cx.sim.shaft_couple_add(12, sid, g0, -1, &[], -1, -1)?;
                                Some((sid, item))
                            }
                            _ => None,
                        };
                        obj.a_ref = 0.25 * PI * dia * dia;
                        obj.reach = 0.5 * dia;
                        obj.rotor = Some(Rotor {
                            act,
                            blades,
                            radius: 0.5 * dia,
                            sense: if ccw { 1.0 } else { -1.0 },
                            shaft,
                            rpm: mp.func("rpm"),
                            angle: 0.0,
                            omega: 0.0,
                            mic_dist: mp.num("mic_dist")?,
                            mic_theta: mp.num("mic_angle")?.to_radians(),
                            harmonics: mp.int("harmonics")?.clamp(1, 20) as usize,
                            c0: mp.num("c0")?.max(1.0),
                            tc,
                            // NACA 00xx sections (area 0.685·t·c) with the linear chord taper from the hub to the tip
                            blade_vol: {
                                let span = (0.5 * dia - 0.5 * mp.num("hub")?).max(0.0);
                                0.685 * tc * span * (c_root * c_root + c_root * c_tip + c_tip * c_tip) / 3.0
                            },
                            floor: if mp.boolean("floor") { Some(acoustic::Mirror { point: [0.0, 0.0, mp.num("floor_z")?], normal: [0.0, 0.0, 1.0], refl: 1.0 }) } else { None },
                            thrust: 0.0,
                            torque: 0.0,
                            side: 0.0,
                            noise: vec![0.0; mp.int("harmonics")?.clamp(1, 20) as usize],
                            gutin1: 0.0,
                            p_sig: 0.0,
                            tonal: Default::default(),
                        });
                    } else {
                        let wired_body = match src {
                            Src::Body(b) => Some(b),
                            Src::Fixed => None,
                        };
                        let det = body_detailed(&mp);
                        let h_mk = mp.num("spacing")?.clamp(0.2, 2.0) * dx;
                        let use_own_geom = mp.choice("source") == BODY_SOURCES[1]
                            || (!m.params.contains_key("source") && m.geom.is_some());
                        if let Some(set) = flex_set.as_ref() {
                            let states = cx.sim.nodes_state(&set.nodes);
                            let fx = Flex::new(set, &states).map_err(mctx)?;
                            if mp.choice("source") == BODY_SOURCES[1] {
                                cx.log.push(format!("{mname}: the geometry is the surface of the wired FE part ('Geometry asset' is ignored)"));
                            }
                            obj.q_off = [1.0, 0.0, 0.0, 0.0];
                            obj.off = [0.0; 3];
                            // closed shape in the reference configuration: voxelized (simplified) and for the reference quantities
                            if dim3 {
                                mesh = fx.closed_mesh(2.0 * dx);
                            } else {
                                poly = fx.outline(2.0 * dx, center[2]).map_err(mctx)?;
                                if fx.kind != FlexKind::Line {
                                    cx.log.push(format!("{mname}: 2D: the cross-section of '{}' with the plane z = {} m", fx.label, fmt(center[2])));
                                }
                            }
                            let kind = match fx.kind {
                                FlexKind::Solid => "solid",
                                FlexKind::Shell => "shell",
                                FlexKind::Line => "line",
                            };
                            cx.log.push(format!("{mname}: flexible FE {kind} surface '{}' ({} nodes, {} {}), {} coupling", fx.label, fx.nodes.len(), if fx.kind == FlexKind::Line { fx.segs.len() } else { fx.tris.len() }, if fx.kind == FlexKind::Line { "line elements" } else { "surface triangles" }, if det { "detailed (element-wise)" } else { "simplified (rigid voxelized shape, resultant spread over the nodes)" }));
                            if mp.boolean("vof_loads") {
                                if !free_surface {
                                    return Err(mctx(format!("'VOF wall pressure → FE loads' needs 'Free surface (VOF)' on {name}")));
                                }
                                if !dim3 || fx.kind != FlexKind::Solid {
                                    return Err(mctx("'VOF wall pressure → FE loads' needs an FE solid in a 3D domain (the outward normal of the surface faces points into the liquid)".into()));
                                }
                                if det {
                                    return Err(mctx("'VOF wall pressure → FE loads' replaces the loads of the simplified coupling: set the coupling to 'Simplified' (the immersed boundary cannot run in a free-surface lattice)".into()));
                                }
                                let ps = rho * (dx / dt) * (dx / dt) / 3.0;
                                let p_eps = (0.25 * rho * norm(g_dom) * dx).max(1e-4 * ps);
                                obj.vof = Some(post::VofLoads::new(&fx, 1.5 * dx, rho, g_dom, p_eps));
                                cx.log.push(format!("{mname}: nodal loads of '{}' from the wall pressure of the liquid (probes {} m off the {} surface faces, dry below {} Pa)", fx.label, fmt(1.5 * dx), fx.tris.len(), fmt(p_eps)));
                            }
                            obj.flex = Some(fx);
                        } else if use_own_geom {
                            let gr = m
                                .geom
                                .as_ref()
                                .ok_or_else(|| mctx("'Geometry asset' selected: bind a Geometry Asset to this component".into()))?;
                            let asset = project
                                .geometry(gr.asset_id)
                                .ok_or_else(|| mctx(format!("Geometry Asset #{} not found", gr.asset_id)))?;
                            let (m3, p2, corr_hint) = asset_to_cfd_geom(project, case, asset, dim3, None).map_err(mctx)?;
                            mesh = m3;
                            poly = p2;
                            if let Some((corr, lc)) = corr_hint {
                                obj.corr = corr;
                                obj.l_char = lc;
                            }
                        } else {
                            let Some(b) = wired_body else {
                                return Err(mctx("'Wired body' needs a rigid body or FE part wired to the 'body' interface".into()));
                            };
                            let wired_bodies: Vec<&crate::model::Component> = mech_group_comps(project, m.id, "body")
                                .into_iter()
                                .filter(|bc| bc.kind == "body")
                                .collect();
                            let geom_bodies: Vec<&crate::model::Component> = wired_bodies
                                .iter()
                                .copied()
                                .filter(|bc| bc.geom.is_some())
                                .collect();
                            if !geom_bodies.is_empty() {
                                let single_body = wired_bodies.len() == 1;
                                let body_q_conj = qconj(body_q);
                                let body_yaw = yaw(body_q);
                                let (sy_neg, cy_neg) = (-body_yaw).sin_cos();
                                let mut poly_pts: Vec<[f64; 2]> = vec![];
                                let mut used_names: Vec<&str> = vec![];
                                for bc in &geom_bodies {
                                    let Some(gr) = &bc.geom else { continue };
                                    let Some(asset) = project.geometry(gr.asset_id) else {
                                        return Err(mctx(format!("{}: Geometry Asset #{} not found", bc.name, gr.asset_id)));
                                    };
                                    let bp = P { comp: bc, project, case };
                                    let bc_pos = bp.vec3("pos")?;
                                    let bc_q = euler_quat(bp.vec3("rot")?);
                                    let qt = (!dim3).then(|| qmul(qaxis([0.0, 0.0, 1.0], -body_yaw), bc_q));
                                    let (m3, p2, corr_hint) = asset_to_cfd_geom(project, case, asset, dim3, qt).map_err(mctx)?;
                                    if dim3 {
                                        // Transform every vertex from bc's local frame into primary body b's local frame:
                                        //   p_world   = bc_pos + qrot(bc_q, p)
                                        //   p_primary = qrot(qconj(body_q), p_world - body_pos)
                                        for tri in m3 {
                                            let t = tri.map(|p| {
                                                let p_world = add(bc_pos, qrot(bc_q, p));
                                                qrot(body_q_conj, sub(p_world, body_pos))
                                            });
                                            mesh.push(t);
                                        }
                                    } else {
                                        // asset_to_cfd_geom already applied qt = Rz(-yaw(body_q)) * bc_q;
                                        // shift by Rz(-yaw(body_q)) * (bc_pos - body_pos) into primary body's 2D frame.
                                        let d = sub(bc_pos, body_pos);
                                        let shift = [d[0] * cy_neg - d[1] * sy_neg, d[0] * sy_neg + d[1] * cy_neg];
                                        let shifted: Vec<[f64; 2]> = p2.into_iter().map(|p| [p[0] + shift[0], p[1] + shift[1]]).collect();
                                        if geom_bodies.len() == 1 {
                                            poly = shifted;
                                        } else {
                                            poly_pts.extend(shifted);
                                        }
                                    }
                                    if single_body
                                        && let Some((corr, lc)) = corr_hint
                                    {
                                        obj.corr = corr;
                                        obj.l_char = lc;
                                    }
                                    used_names.push(bc.name.as_str());
                                }
                                if !dim3 && geom_bodies.len() > 1 {
                                    poly = geom::convex_hull(poly_pts);
                                }
                                if used_names.len() > 1 {
                                    cx.log.push(format!(
                                        "{mname}: combined geometry of {} wired rigid bodies ({})",
                                        used_names.len(),
                                        used_names.join(", ")
                                    ));
                                }
                            } else {
                                let (v, t, _) = cx.sim.body_visual(b);
                                if t.is_empty() {
                                    return Err(mctx("the wired body has no visualization shape to take the geometry from".into()));
                                }
                                let vv: Vec<V3> = v.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
                                if dim3 {
                                    mesh = t.iter().map(|tr| [vv[tr[0] as usize], vv[tr[1] as usize], vv[tr[2] as usize]]).collect();
                                } else {
                                    let qt = qmul(qaxis([0.0, 0.0, 1.0], -yaw(body_q)), body_q);
                                    poly = geom::convex_hull(vv.iter().map(|p| {
                                        let r = qrot(qt, *p);
                                        [r[0], r[1]]
                                    }).collect());
                                }
                            }
                        }
                        // reference quantities at the initial orientation
                        let q0 = if obj.flex.is_some() { [1.0, 0.0, 0.0, 0.0] } else { qmul(body_q, obj.q_off) };
                        if dim3 {
                            let world: Vec<Tri> = mesh.iter().map(|t| [qrot(q0, t[0]), qrot(q0, t[1]), qrot(q0, t[2])]).collect();
                            obj.a_ref = geom::frontal_area(&world, dir);
                            obj.area = geom::area(&mesh);
                            let (lo3, hi3) = geom::bounds(&world);
                            if obj.l_char <= 0.0 {
                                obj.l_char = (0..3).map(|k| (hi3[k] - lo3[k]) * dir[k].abs()).sum::<f64>().max(1e-6);
                            }
                            obj.reach = mesh.iter().flat_map(|t| t.iter().map(|p| norm(*p))).fold(0.0, f64::max);
                        } else {
                            if poly.len() < 3 {
                                return Err(mctx("the 2D outline has fewer than three points".into()));
                            }
                            let qz = yaw(q0);
                            let wp: Vec<[f64; 2]> = poly.iter().map(|p| [p[0] * qz.cos() - p[1] * qz.sin(), p[0] * qz.sin() + p[1] * qz.cos()]).collect();
                            obj.a_ref = geom::poly_width(&wp, [dir[0], dir[1]]) * span;
                            obj.area = geom::poly_area_perimeter(&poly).1 * span;
                            if obj.l_char <= 0.0 {
                                obj.l_char = geom::poly_width(&wp, [-dir[1], dir[0]]).max(1e-6);
                            }
                            obj.reach = poly.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f64::max);
                        }
                        let a_given = mp.num("a_ref")?;
                        if a_given > 0.0 {
                            obj.a_ref = if dim3 { a_given } else { a_given * span };
                        }
                        // gravity: buoyancy of the displaced fluid and natural convection.
                        // Under Free surface (VOF), gravity acts directly inside the liquid lattice, so
                        // wetted boundary momentum exchange already yields exact partial-submersion Archimedes
                        // buoyancy without adding a separate analytical displaced-volume force.
                        if mp.boolean("gravity") && !free_surface {
                            obj.g = g_dom;
                        }
                        if norm(obj.g) > 0.0 {
                            match &obj.flex {
                                Some(fx) => {
                                    if fx.kind == FlexKind::Solid && !fx.closed_surface() {
                                        cx.log.push(format!("{mname}: warning: the faces of '{}' do not enclose a volume, so its buoyancy is wrong: select the whole surface (or switch 'Gravity' off on this body)", fx.label));
                                    }
                                }
                                None => {
                                    let (v, c) = if !dim3 {
                                        let (a, c) = geom::poly_area_centroid(&poly);
                                        (a * span, [c[0], c[1], 0.0])
                                    } else {
                                        geom::volume_centroid(&mesh)
                                    };
                                    obj.disp = Some((v, c));
                                    cx.log.push(format!("{mname}: buoyancy of {} m³ displaced fluid: {} N", fmt(v), fmt(rho * v * norm(obj.g))));
                                }
                            }
                        }
                        let mut m_struct: Option<f64> = None;
                        // added-mass stability of the staggered coupling (see `coupling.rs`): the
                        // fluid the structure moves (equivalent ellipsoid / ellipse / plate, potential flow) against its
                        // mass, and the impulse the lattice gives within one exchange (forcing band, pressure wave,
                        // viscous layer: coupling::stability); the scheme holds while ω·(1 + 0.7·k_imp/m_s) < 2 (a rigid body
                        // re-voxelized in a free-surface tank needs 0.7·k_imp/m_s < coupling::R0_VOF_BODY at any relaxation)
                        if obj.apply {
                            // mass of an FE part from its density and the coupled geometry (shells: thickness, lines: section)
                            let fe_mass = obj.flex.as_ref().and_then(|fx| {
                                let fe = project.connections.iter().find_map(|x| {
                                    if x.a.comp == m.id && x.a.interface == "body" {
                                        Some(x.b.comp)
                                    } else if x.b.comp == m.id && x.b.interface == "body" {
                                        Some(x.a.comp)
                                    } else {
                                        None
                                    }
                                })?;
                                let fc = project.comp(fe)?;
                                let fp = P { comp: fc, project, case };
                                let rs = fp.num("rho").ok()?;
                                match fx.kind {
                                    FlexKind::Solid => Some(rs * mass_props(&fx.closed_mesh(0.0)).0.abs()),
                                    FlexKind::Shell => Some(rs * fp.num("t").ok()? * fx.tris.iter().map(|t| norm(t.1)).sum::<f64>()),
                                    FlexKind::Line => {
                                        let (circ, wy, wz, _) = fx.section;
                                        let a = if circ { 0.25 * PI * wy * wy } else { wy * wz };
                                        Some(rs * a * fx.segs.iter().map(|s| norm(sub(fx.ref_pos[s[1] as usize], fx.ref_pos[s[0] as usize]))).sum::<f64>())
                                    }
                                }
                            });
                            let m_s = match (&obj.flex, src) {
                                (Some(_), _) => fe_mass,
                                (None, Src::Body(b)) => Some(cx.sim.body_get_ext(b)[10]),
                                (None, Src::Fixed) => None,
                            };
                            if let Some(ms) = m_s.filter(|x| *x > 0.0) {
                                obj.m_s = ms;
                            }
                            let tri_elems = |m: &[Tri]| -> Vec<V3> { m.iter().map(|t| scale(cross(sub(t[1], t[0]), sub(t[2], t[0])), 0.5)).collect() };
                            let poly_elems = |p: &[[f64; 2]]| -> Vec<V3> {
                                let sa: f64 = (0..p.len()).map(|i| p[i][0] * p[(i + 1) % p.len()][1] - p[(i + 1) % p.len()][0] * p[i][1]).sum();
                                let sg = if sa >= 0.0 { 1.0 } else { -1.0 };
                                (0..p.len()).map(|i| {
                                    let (a, b) = (p[i], p[(i + 1) % p.len()]);
                                    // outward normal of a counter-clockwise outline × length × span
                                    [sg * (b[1] - a[1]) * span, -sg * (b[0] - a[0]) * span, 0.0]
                                }).collect()
                            };
                            let est: Option<coupling::AddedMass> = match &obj.flex {
                                None if dim3 => {
                                    let (v, _, j) = mass_props(&mesh);
                                    (v > 0.0).then(|| coupling::estimate(&coupling::Shape::Solid { v, m2: coupling::second_moments_from_inertia(j) }, rho, &tri_elems(&mesh)))
                                }
                                None => {
                                    let (a, m2) = coupling::poly_moments(&poly);
                                    (a > 0.0).then(|| coupling::estimate(&coupling::Shape::Section { a, m2, span }, rho, &poly_elems(&poly)))
                                }
                                Some(fx) => {
                                    let p = |k: u32| sub(fx.ref_pos[k as usize], fx.ref_c);
                                    let len: f64 = fx.segs.iter().map(|s| norm(sub(fx.ref_pos[s[1] as usize], fx.ref_pos[s[0] as usize]))).sum();
                                    let chord = |pts: Vec<V3>| -> V3 {
                                        // longest extent of the points (the direction of a line or strip)
                                        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                                        for q in &pts {
                                            for k in 0..3 {
                                                lo[k] = lo[k].min(q[k]);
                                                hi[k] = hi[k].max(q[k]);
                                            }
                                        }
                                        let d = sub(hi, lo);
                                        let k = if dim3 { (0..3).max_by(|a, b| d[*a].total_cmp(&d[*b])).unwrap_or(0) } else if d[0] >= d[1] { 0 } else { 1 };
                                        let mut e = [0.0; 3];
                                        e[k] = 1.0;
                                        e
                                    };
                                    match fx.kind {
                                        FlexKind::Solid => {
                                            let cm = fx.closed_mesh(0.0);
                                            let (v, _, j) = mass_props(&cm);
                                            (v.abs() > 0.0).then(|| coupling::estimate(&coupling::Shape::Solid { v: v.abs(), m2: coupling::second_moments_from_inertia(j) }, rho, &tri_elems(&cm)))
                                        }
                                        FlexKind::Shell if dim3 => {
                                            let tris: Vec<Tri> = fx.tris.iter().map(|(t, _)| [p(t[0]), p(t[1]), p(t[2])]).collect();
                                            let (a, m2) = coupling::sheet_moments(&tris);
                                            let el: Vec<V3> = fx.tris.iter().map(|t| t.1).collect();
                                            (a > 0.0).then(|| coupling::estimate(&coupling::Shape::Sheet { a, m2 }, rho, &el))
                                        }
                                        FlexKind::Shell => {
                                            // a shell across the 2D lattice: a strip of its area per span in the plane
                                            let a: f64 = fx.tris.iter().map(|t| norm(t.1)).sum();
                                            let dir = chord(fx.ref_pos.clone());
                                            Some(coupling::estimate(&coupling::Shape::Line2 { l: a / span, dir, span }, rho, &[]))
                                        }
                                        FlexKind::Line if dim3 => {
                                            let r = if fx.section.0 { 0.5 * fx.section.1 } else { (fx.section.1 * fx.section.2 / PI).sqrt() };
                                            Some(coupling::estimate(&coupling::Shape::Line3 { l: len, r, dir: chord(fx.ref_pos.clone()) }, rho, &[]))
                                        }
                                        FlexKind::Line => Some(coupling::estimate(&coupling::Shape::Line2 { l: len, dir: chord(fx.ref_pos.clone()), span }, rho, &[])),
                                    }
                                }
                            };
                            if let (Some(am), Some(ms)) = (est, m_s.filter(|x| *x > 0.0)) {
                                let stab = coupling::stability(&am, ms, obj.flex.is_some(), det, dim3, rho, nu, dx, dt, st.dt, obj.relax);
                                obj.m_add = stab.m_a;
                                obj.r_add = stab.r;
                                obj.r_imp = stab.r_imp;
                                obj.r0 = stab.r0;
                                obj.m_s = ms;
                                m_struct = Some(ms);
                                // a rigid body re-voxelized at every exchange in a free-surface tank: the walls and the surface
                                // return the pressure waves, a lagged load feeds them, so ω·(1 + r₀) < 2 does not hold
                                // (coupling::R0_VOF_BODY); the strong coupling refuses re-voxelized solids
                                let vof_body = free_surface && !det && obj.flex.is_none() && matches!(src, Src::Body(_));
                                let steps = (st.dt / dt).round().max(1.0);
                                if fsi_iter > 1 {
                                    if stab.r0 > 0.3 {
                                        cx.log.push(format!(
                                            "{mname}: added mass {} kg = {} × its mass ({} kg), fluid impulse within one exchange {} × its mass: strongly coupled ({} coupling iterations at most per step)",
                                            fmt(stab.m_a),
                                            fmt(stab.r),
                                            fmt(ms),
                                            fmt(stab.r_imp),
                                            fsi_iter
                                        ));
                                    }
                                } else if vof_body && stab.r0 > coupling::R0_VOF_BODY {
                                    let remedy = match coupling::max_step(&am, ms, false, det, dim3, rho, nu, dx, dt, st.dt, coupling::R0_VOF_BODY) {
                                        Some(t) => format!("use a Run Setup step of {} s or less ({} LBM steps per exchange; the load relaxation does not cure it, it lags the loads and keeps the waves going)", fmt(t), fmt((t / dt).round())),
                                        None => "even one LBM step per exchange exceeds it: make the body denser or the cells coarser".to_string(),
                                    };
                                    cx.log.push(format!(
                                        "{mname}: warning: the fluid it moves ({} kg, equivalent ellipse) is {} times its mass ({} kg), and the lattice's feedback within one exchange of {} s ({} LBM steps) is {} times its mass: this body is re-voxelized at every exchange in a free-surface tank, where the walls and the surface return the pressure waves, and the staggered fluid–structure coupling is unstable (added mass) when that feedback exceeds {} (the loads grow as a sawtooth at any load relaxation); {remedy}",
                                        fmt(stab.m_a),
                                        fmt(stab.r),
                                        fmt(ms),
                                        fmt(st.dt),
                                        fmt(steps),
                                        fmt(stab.r0),
                                        fmt(coupling::R0_VOF_BODY)
                                    ));
                                } else if stab.warn {
                                    // strong coupling needs the detailed coupling for a body or FE part
                                    let strong = if det {
                                        "set 'Coupling iterations' of {name} to 4–8 (strong coupling, stable for any mass ratio)"
                                    } else {
                                        "use the detailed coupling (the domain's 'Fluid–structure coupling') with 'Coupling iterations' of {name} 4–8 (strong coupling, stable for any mass ratio; a re-voxelized solid cannot be iterated)"
                                    };
                                    let strong = strong.replace("{name}", &name);
                                    cx.log.push(format!(
                                        "{mname}: warning: the fluid it moves ({} kg, equivalent ellipsoid) is {} times its mass ({} kg), and the lattice's feedback within one exchange of {} s ({} LBM steps) is {} times its mass: the staggered fluid–structure coupling is unstable (added mass) at the load relaxation {} (it needs ω < 2/(1 + {}) = {}, a slow and lattice-noisy remedy); {strong}, or use a smaller Run Setup step (fewer LBM steps per exchange lower the feedback, down to the forcing band's share at one LBM step)",
                                        fmt(stab.m_a),
                                        fmt(stab.r),
                                        fmt(ms),
                                        fmt(st.dt),
                                        fmt(steps),
                                        fmt(stab.r0),
                                        fmt(obj.relax),
                                        fmt(stab.r0),
                                        fmt(2.0 / (1.0 + stab.r0))
                                    ));
                                }
                            }
                        }
                        // heat transfer
                        obj.heat = match mp.choice("heat").as_str() {
                            s if s == HEAT_MODES[1] => HeatMode::Corr,
                            s if s == HEAT_MODES[2] => HeatMode::Resolved,
                            _ => HeatMode::None,
                        };
                        if obj.heat == HeatMode::Resolved && !thermal_on {
                            return Err(mctx(format!("resolved heat transfer needs 'Heat transfer and buoyancy' on in {name}")));
                        }
                        if obj.heat == HeatMode::Resolved && det {
                            return Err(mctx("resolved heat transfer needs the simplified coupling (a voxelized wall): use the convection correlation with the detailed coupling".into()));
                        }
                        // immersed boundary markers of the detailed coupling
                        if det {
                            let mk = match &obj.flex {
                                Some(fx) => fx.markers(h_mk, dim3, dx, center[2]),
                                None if dim3 => fsi::rigid_mesh(&mesh, h_mk),
                                None => fsi::rigid_poly(&poly, h_mk),
                            };
                            if mk.is_empty() {
                                return Err(mctx("the surface gave no immersed boundary markers (2D: the part does not cross the lattice plane)".into()));
                            }
                            // enclosed fluid of closed surfaces (not shells, not lines of markers on beam axes)
                            let closed = match &obj.flex {
                                Some(fx) => match fx.kind {
                                    FlexKind::Solid => true,
                                    FlexKind::Shell => false,
                                    FlexKind::Line => dim3 && mk.normal.iter().any(|n| norm(*n) > 0.0),
                                },
                                None => true,
                            };
                            let vol = if !closed {
                                None
                            } else if dim3 {
                                let m3 = match &obj.flex {
                                    Some(fx) => fx.closed_mesh(0.0),
                                    None => mesh.clone(),
                                };
                                let (v, c, j) = mass_props(&m3);
                                (v > 0.0).then_some((v, c, j))
                            } else {
                                poly_props(&poly, span)
                            };
                            let wall = mp.boolean("wall_model");
                            if wall && mk.two_sided {
                                cx.log.push(format!("{mname}: the wall model needs a closed surface: not applied to the shell"));
                            }
                            // closed surfaces: the helper measures the momentum of the fluid inside (mode bit 4); an older
                            // helper leaves the estimate from the rigid motion of the reference point, which feeds the
                            // high-frequency response of the enclosed fluid back as a negative mass
                            let measured = vol.is_some() && ibmp;
                            let mode = (if wall && !mk.two_sided { 1 } else { 0 }) | (if mk.two_sided { 2 } else { 0 }) | if measured { 4 } else { 0 };
                            if let (Some((v, _, _)), false, Some(ms)) = (vol, measured, m_struct)
                                && rho * v > 0.8 * ms
                            {
                                cx.log.push(format!(
                                    "{mname}: warning: the fluid it encloses ({} kg) is {} times its mass, and omp-lbm reported no measured enclosed fluid (ibmp=1): its momentum is estimated from the body's acceleration",
                                    fmt(rho * v),
                                    fmt(rho * v / ms)
                                ));
                            }
                            cx.log.push(format!(
                                "{mname}: detailed coupling: {} immersed boundary markers (spacing {} m = {} cells){}{}",
                                mk.len(),
                                fmt(h_mk),
                                fmt(h_mk / dx),
                                if mode & 1 != 0 { ", log-law wall model" } else { "" },
                                match vol {
                                    Some((v, _, _)) => format!(", enclosed fluid {} m³", fmt(v)),
                                    None => String::new(),
                                }
                            ));
                            obj.ibm = Some(IbmObj { force: vec![[0.0; 3]; mk.len()], press_m: vec![0.0; mk.len()], m: mk, mode, vol, prev: None, f_enc: [0.0; 3], t_enc: [0.0; 3], up: ([0.0; 3], [0.0; 3]), enc_prev: None, press: vec![], p_range: (0.0, 0.0), viz: None });
                        }
                        if obj.heat != HeatMode::None {
                            obj.t_wall_fn = mp.func("T_wall");
                            let lc = mp.num("l_char")?;
                            if lc > 0.0 {
                                obj.l_char = lc;
                            }
                            let ah = mp.num("area")?;
                            if ah > 0.0 {
                                obj.area = ah;
                            }
                            if let Some(th) = thermal.as_mut() {
                                obj.heat_ext = match pre_ext.get(&m.id) {
                                    Some(e) => *e,
                                    None => th.ext_attach(m.id, "heat").map_err(mctx)?,
                                };
                                if let Some(i) = obj.heat_ext {
                                    obj.cap = th.ext_capacity(i);
                                }
                            }
                        }
                        if mp.boolean("loads")
                            && obj.flex.is_none()
                            && let Src::Body(b) = src {
                                let mut f = [0i32; 6];
                                for (k, slot) in f.iter_mut().enumerate() {
                                    let fid = cx.sim.function(0, &[0.0])?;
                                    let mut e = [0.0; 3];
                                    e[k % 3] = 1.0;
                                    cx.sim.body_load(b, k >= 3, [0.0; 3], e, true, fid)?;
                                    *slot = fid;
                                }
                                obj.loads = Some(f);
                            }
                    }
                    // rotor mount loads
                    if rotor_kind
                        && let Src::Body(b) = src {
                            let mut f = [0i32; 6];
                            for (k, slot) in f.iter_mut().enumerate() {
                                let fid = cx.sim.function(0, &[0.0])?;
                                let mut e = [0.0; 3];
                                e[k % 3] = 1.0;
                                cx.sim.body_load(b, k >= 3, [0.0; 3], e, true, fid)?;
                                *slot = fid;
                            }
                            obj.loads = Some(f);
                        }
                    // geometry for the 3D view: a 2D outline extruded across the plane, none for the shape of the
                    // wired body (the Chrono body is drawn), a large STL as its bounding box
                    let shape_v = match &obj.rotor {
                        Some(r) => {
                            let m3: Vec<Tri> = if rotor_vis_mesh.len() > 40_000 {
                                let (a, b) = geom::bounds(&rotor_vis_mesh);
                                let c = scale(add(a, b), 0.5);
                                geom::box_mesh(sub(b, a)).into_iter().map(|t| t.map(|p| add(p, c))).collect()
                            } else {
                                rotor_vis_mesh
                            };
                            ObjViz {
                                comp: mname.clone(),
                                id: m.id,
                                kind: if r.act.is_some() { ObjKind::Disk } else { ObjKind::Rotor },
                                surf: if m3.is_empty() { None } else { Some(super::viz::weld(&m3)) },
                                radius: r.radius,
                                hub: (0.5 * mp.num("hub")?).clamp(0.02 * r.radius, 0.6 * r.radius),
                                blades: r.blades,
                                ..Default::default()
                            }
                        }
                        None => {
                            let wired_shape = !(mp.choice("source") == BODY_SOURCES[1]
                                || (!m.params.contains_key("source") && m.geom.is_some()))
                                || obj.flex.is_some();
                            let m3: Vec<Tri> = if wired_shape {
                                vec![]
                            } else if dim3 {
                                if mesh.len() > 40_000 {
                                    let (a, b) = geom::bounds(&mesh);
                                    let c = scale(add(a, b), 0.5);
                                    geom::box_mesh(sub(b, a)).into_iter().map(|t| t.map(|p| add(p, c))).collect()
                                } else {
                                    mesh.clone()
                                }
                            } else {
                                geom::extrude(&poly, 0.08 * size[0].min(size[1]))
                            };
                            // the shape of the wired rigid body: its own visual is colored by the flow on it
                            let body = match src {
                                Src::Body(b) if m3.is_empty() && obj.flex.is_none() => Some(b),
                                _ => None,
                            };
                            ObjViz { comp: mname.clone(), id: m.id, kind: ObjKind::Body, surf: if m3.is_empty() { None } else { Some(super::viz::weld(&m3)) }, body, nodes: obj.flex.as_ref().map(|fx| fx.nodes.clone()).unwrap_or_default(), ..Default::default() }
                        }
                    };
                    shapes.push(shape_v);
                    // FE surface output of the detailed coupling (surface pressure on the nodes)
                    if let (Some(fx), Some(ib)) = (&obj.flex, obj.ibm.as_mut()) {
                        ib.viz = Some(surfs.len());
                        surfs.push(SurfViz { comp: mname.clone(), nodes: fx.nodes.clone() });
                    }
                    // send the geometry (lattice units); an actuator disk acts through volume forces only, the markers of
                    // the detailed coupling are sent with every placement
                    let marker = id % 4;
                    if obj.rotor.as_ref().is_some_and(|r| r.act.is_some()) || obj.ibm.is_some() {
                        dom.objs.push(obj);
                        continue;
                    }
                    if dim3 {
                        let flat: Vec<f32> = mesh.iter().flat_map(|t| t.iter().flat_map(|p| p.iter().map(|x| (*x / dx) as f32))).collect();
                        dom.helper.send(&format!("OBJECT {id} mesh {marker}"), None).map_err(mctx)?;
                        dom.helper.call(&format!("MESH {}", mesh.len()), Some(&flat), T_CMD).map_err(mctx)?;
                        cx.log.push(format!("{mname}: {} triangles, reach {} m ({} cells)", mesh.len(), fmt(obj.reach), fmt(obj.reach / dx)));
                    } else {
                        let flat: Vec<f32> = poly.iter().flat_map(|p| [(p[0] / dx) as f32, (p[1] / dx) as f32]).collect();
                        dom.helper.send(&format!("OBJECT {id} poly {marker}"), None).map_err(mctx)?;
                        dom.helper.call(&format!("POLY {}", poly.len()), Some(&flat), T_CMD).map_err(mctx)?;
                        cx.log.push(format!("{mname}: outline of {} points, reach {} m ({} cells)", poly.len(), fmt(obj.reach), fmt(obj.reach / dx)));
                    }
                    // a shape that reaches out of the box at its initial pose: cut off at the faces (a far-field face keeps
                    // the body's cells solid, a wall stays a wall; the cells in the face layers do not count in its force)
                    if obj.flex.is_none() {
                        let (c0, q0) = (add(body_pos, qrot(body_q, obj.off)), qmul(body_q, obj.q_off));
                        let hi = add(dom.lo, [dom.n[0] as f64 * dx, dom.n[1] as f64 * dx, dom.n[2] as f64 * dx]);
                        let pts: Vec<V3> = if dim3 { mesh.iter().flat_map(|t| t.iter().copied()).collect() } else { poly.iter().map(|q| [q[0], q[1], 0.0]).collect() };
                        let mut over = [0.0f64; 3];
                        let nd = if dim3 { 3 } else { 2 };
                        for q in pts {
                            let w = add(c0, qrot(q0, q));
                            for k in 0..nd {
                                over[k] = over[k].max(dom.lo[k] - w[k]).max(w[k] - hi[k]);
                            }
                        }
                        let worst = over[0].max(over[1]).max(over[2]);
                        if worst > 0.5 * dx {
                            let axes: Vec<&str> = ["x", "y", "z"].iter().enumerate().filter(|(k, _)| over[*k] > 0.5 * dx).map(|(_, a)| *a).collect();
                            cx.log.push(format!(
                                "{mname}: warning: the shape reaches {} m out of the box (along {}): the part outside is cut off; on a far-field face the body stays solid up to the face, a wall stays a wall, and the force counts the cells inside the box only (not those in the face layers)",
                                fmt(worst),
                                axes.join(", ")
                            ));
                        }
                    }
                    if obj.reach / dx < 3.0 {
                        cx.log.push(format!("{mname}: warning: the object spans only {} cells: refine the lattice", fmt(2.0 * obj.reach / dx)));
                    }
                    dom.objs.push(obj);
                }
                "particle_cloud" => {
                    if !dim3 {
                        return Err(mctx("Particle Cloud is 3D and requires a 3D CFD Fluid Domain".into()));
                    }
                    // Resolve the Chrono ChParticleCloud index assembled earlier in assemble.rs.
                    // Each `particle_cloud` calls `sim.particles_add` / `particles_add_positions`
                    // once (0-based sequential cloud_id) and pushes a matching `Visual::Particles`.
                    let mut seq = 0i32;
                    let mut found_cloud_id = None;
                    for vis in &cx.visuals {
                        if let crate::assemble::Visual::Particles { comp, .. } = vis
                            && project.comp(*comp).is_some_and(|c| c.kind == "particle_cloud")
                        {
                            if *comp == m.id {
                                found_cloud_id = Some(seq);
                                break;
                            }
                            seq += 1;
                        }
                    }
                    let cloud_id = found_cloud_id.ok_or_else(|| mctx("particle cloud was not assembled in Chrono".into()))?;
                    let n_req = mp.int("n")?.clamp(1, 100_000) as usize;
                    let n = cx.sim.particles_get_f64(cloud_id, n_req).len();
                    let radius = mp.num("radius")?;
                    let density = mp.num("density")?;
                    if !(radius > 0.0 && density > 0.0) {
                        return Err(mctx("particle radius and density must be positive".into()));
                    }
                    let vol = (4.0 / 3.0) * PI * radius.powi(3);
                    let mass = density * vol;
                    let buoyancy = mp.boolean("cfd_buoyancy");
                    let two_way = mp.boolean("cfd_two_way");
                    let vforce_id = if two_way {
                        if next_id == 255 {
                            return Err(mctx("too many objects in one CFD domain (255)".into()));
                        }
                        let id = next_id;
                        next_id += 1;
                        id
                    } else {
                        0
                    };
                    cx.log.push(format!(
                        "{mname}: CFD-DEM coupled particle cloud ({n} spheres, r = {} m, ρ = {} kg/m³, {})",
                        fmt(radius),
                        fmt(density),
                        if two_way { "two-way" } else { "one-way" }
                    ));
                    dom.clouds.push(CfdCloud {
                        comp: mname.clone(),
                        cloud_id,
                        n,
                        radius,
                        mass,
                        vol,
                        buoyancy,
                        two_way,
                        vforce_id,
                        s0: 0,
                        s_idx: Vec::with_capacity(n),
                        u_fluid: vec![None; n],
                        x_sample: vec![[0.0; 3]; n],
                        u_grad: vec![[[0.0; 3]; 3]; n],
                        grad_probes: false,
                        grad_h: dx,
                        grad_signs: Vec::new(),
                        has_grad: false,
                        rho_fluid: vec![dom.rho; n],
                        last_drag: vec![[0.0; 3]; n],
                        total_drag: [0.0; 3],
                        mean_drag: 0.0,
                        mean_slip: 0.0,
                        in_domain: 0,
                    });
                }
                _ => {}
            }
        }
        // ---- probe pairs: pressure (with the hydrostatic part, where the lattice leaves it out) and temperature differences
        for m in members.iter().filter(|c| c.kind == "cfd_probe") {
            let name_ref = P { comp: m, project, case }.text("ref_probe");
            let name_ref = name_ref.trim();
            if name_ref.is_empty() {
                continue;
            }
            let (Some(i), Some(j)) = (dom.probes.iter().position(|p| p.comp == m.name), dom.probes.iter().position(|p| p.comp == name_ref)) else {
                return Err(format!("{}: '{name_ref}' is not a CFD Flow Probe of {name}", m.name));
            };
            dom.probes[i].reference = Some(j);
            let lattice_weight = !thermal_on && norm(f_lat) > 0.0;
            dom.probes[i].dp_hydro = probe_dp_hydro(rho, g_dom, sub(dom.probes[i].rel, dom.probes[j].rel), lattice_weight);
        }
        // ---- output plane: the full-resolution plane every result frame stores. It is chosen here, normal to the
        // thinnest side of the box (a slab) and through its center (the middle y plane of a cube, as before); any
        // other plane is cut from the volume output in the result views.
        let (normal, ha, va) = if dim3 {
            if n[1] <= n[0] && n[1] <= n[2] {
                (1, 0, 2)
            } else if n[2] <= n[0] {
                (2, 0, 1)
            } else {
                (0, 1, 2)
            }
        } else {
            (2, 0, 1)
        };
        dom.plane = (normal, ha, va);
        let index = if dim3 { n[normal] / 2 } else { 0 };
        let px = dp.int("frame_px")?.clamp(16, 2048) as f64;
        let big = n[ha].max(n[va]) as f64;
        let fw = ((n[ha] as f64 * px / big).round() as usize).clamp(2, n[ha]);
        let fh = ((n[va] as f64 * px / big).round() as usize).clamp(2, n[va]);
        let axis_name = ["x", "y", "z"];
        dom.helper.call(&format!("SLICE {} {index} {fw} {fh}", axis_name[normal]), None, T_CMD).map_err(ctx)?;
        // volume output: the box box-filtered to about vol_cells blocks of (nearly) cubic shape
        let vol_cells = if dim3 { dp.int("vol_cells")?.max(0) as f64 } else { 0.0 };
        if vol_cells > 0.0 {
            if ver.contains("volume=1") {
                let s = (vol_cells / (n[0] * n[1] * n[2]) as f64).cbrt().min(1.0);
                let vn = [0, 1, 2].map(|k| ((n[k] as f64 * s).round() as usize).clamp(2.min(n[k]), n[k]));
                dom.helper.call(&format!("VOLUME {} {} {}", vn[0], vn[1], vn[2]), None, T_CMD).map_err(ctx)?;
                dom.vol = Some(vn);
                cx.log.push(format!("{name}: volume output {}×{}×{} blocks ({} cells each) per result frame", vn[0], vn[1], vn[2], fmt((n[0] * n[1] * n[2]) as f64 / (vn[0] * vn[1] * vn[2]) as f64)));
            } else {
                cx.log.push(format!("{name}: omp-lbm reported no volume output support (volume=1): output plane only"));
            }
        }
        let plane_desc = if dim3 {
            format!("{}–{} plane at {} = {} m", axis_name[ha], axis_name[va], axis_name[normal], fmt(lo[normal] + (index as f64 + 0.5) * dx))
        } else {
            "x–y plane (2D)".to_string()
        };
        // ---- strong coupling: what the first version iterates (immersed boundaries and resting solids; the helper refuses
        // re-voxelized moving solids at run time)
        if fsi_iter > 1 {
            let why = if dom.follow.is_some() {
                Some("the box follows a body".to_string())
            } else if !dom.inlets.is_empty() || dom.sp.as_ref().is_some_and(|s| !s.names.is_empty()) || dom.passive || dom.react.is_some() {
                Some("the domain has inlets, transported species or a passive temperature".to_string())
            } else if !dom.fwh.is_empty() || !dom.sprays.is_empty() || !dom.clouds.is_empty() || dom.objs.iter().any(|o| o.vof.is_some()) {
                Some("the domain has an FW-H surface, droplets, CFD-coupled particle clouds or VOF wall-pressure loads (their state does not follow the sub-iterations)".to_string())
            } else if let Some(o) = dom.objs.iter().find(|o| o.rotor.is_some()) {
                Some(format!("{} is a rotor", o.comp))
            } else if let Some(o) = dom.objs.iter().find(|o| o.ibm.is_none() && (o.flex.is_some() || matches!(o.src, Src::Body(_)))) {
                Some(format!("{} has the simplified coupling on a body or FE part (a re-voxelized solid; use the detailed coupling, the domain's 'Fluid–structure coupling' can switch all objects)", o.comp))
            } else {
                dom.objs.iter().find(|o| o.heat != HeatMode::None).map(|o| format!("{} has heat transfer", o.comp))
            };
            if let Some(w) = why {
                return Err(ctx(format!("the strong fluid–structure coupling ('Coupling iterations' > 1 in a CFD domain; it iterates every CFD domain of the model) does not support this yet: {w}; set 'Coupling iterations' to 1 in every CFD domain")));
            }
            for o in dom.objs.iter_mut().filter(|o| o.relax < 1.0) {
                cx.log.push(format!("{}: 'Load relaxation' {} is not used with the strong coupling (the sub-iterations converge the loads)", o.comp, fmt(o.relax)));
                o.relax = 1.0;
            }
            cx.log.push(format!(
                "{name}: strong fluid–structure coupling (the largest 'Coupling iterations' of the CFD domains): up to {fsi_iter} sub-iterations per step to a relative interface residual of {} (Aitken relaxation for rigid bodies, IQN-ILS for FE parts); the lattice is saved on the device at every step (one more copy of it)",
                fmt(fsi_tol)
            ));
        }
        // ---- initial placement, sample points, start
        dom.place(&mut cx.sim, thermal.as_ref(), 0.0).map_err(ctx)?;
        let mem = dom.helper.call("START", None, T_INIT).map_err(ctx)?;
        let mem_mb = mem.first("STARTED").and_then(|f| f.first().and_then(|x| x.parse::<f64>().ok())).unwrap_or(0.0);
        let subdomains: Vec<SubdomainViz> = mem
            .all("DOMAIN")
            .into_iter()
            .filter_map(|f| {
                if f.len() < 10 {
                    return None;
                }
                let sid = f[0].parse().ok()?;
                let device_id = f[1].parse().ok()?;
                let runtime = f[2].to_string();
                let (ox, oy, oz): (f64, f64, f64) = (f[3].parse().ok()?, f[4].parse().ok()?, f[5].parse().ok()?);
                let (snx, sny, snz): (f64, f64, f64) = (f[6].parse().ok()?, f[7].parse().ok()?, f[8].parse().ok()?);
                Some(SubdomainViz {
                    sid,
                    device_id,
                    runtime,
                    lo: [dom.lo[0] + ox * dx, dom.lo[1] + oy * dx, dom.lo[2] + oz * dx],
                    hi: [dom.lo[0] + (ox + snx) * dx, dom.lo[1] + (oy + sny) * dx, dom.lo[2] + (oz + snz) * dx],
                })
            })
            .collect();
        if let Some(df) = mem.first("DOMAINS")
            && subdomains.len() > 1
        {
            cx.log.push(format!(
                "{name}: domain decomposed into {} sub-domains ({}×{}×{})",
                subdomains.len(),
                df.get(1).copied().unwrap_or("?"),
                df.get(2).copied().unwrap_or("?"),
                df.get(3).copied().unwrap_or("?")
            ));
        }
        for l in dom.helper.take_console().into_iter().filter(|l| l.contains("Device") || l.contains("Memory") || l.contains("|") && l.contains("MB")).take(8) {
            cx.log.push(format!("{name}: {l}"));
        }
        cx.log.push(format!("{name}: lattice initialized ({} MB on the device), {} object(s), {} probe(s)", fmt(mem_mb), dom.objs.len(), dom.probes.len()));
        let mut extras = dom.sp.as_ref().filter(|s| !s.names.is_empty()).map(|s| s.metas()).unwrap_or_default();
        if free_surface {
            extras.push(ExtraMeta {
                name: "fill fraction φ".into(),
                unit: "-".into(),
                group: "Free surface".into(),
                signed: false,
            });
        }
        dom.viz = DomainViz {
            comp: name.clone(),
            dim3,
            thermal: thermal_on || dom.passive,
            plane: plane_desc,
            axes: [ha, va, normal],
            extent: [n[ha] as f64 * dx, n[va] as f64 * dx],
            cells: n,
            dx,
            dt,
            u_ref,
            objects: members.iter().map(|c| c.name.clone()).collect(),
            probes: dom.probes.iter().map(|p| {
                let w = add(dom.center, p.rel);
                (p.comp.clone(), [w[ha] - dom.lo[ha], w[va] - dom.lo[va]])
            }).collect(),
            frames: vec![],
            size: [n[0] as f64 * dx, n[1] as f64 * dx, n[2] as f64 * dx],
            plane_at: if dim3 { (index as f64 + 0.5) * dx } else { 0.5 * dx },
            probes3,
            shapes,
            surfs,
            extras,
            free_surface,
            liquid_style: Default::default(),
            is_sph: false,
            subdomains,
            part_sets: part_set_viz,
        };
        rt.domains.push(dom);
    }
    // strong coupling: one interface over all domains (Aitken for rigid bodies, IQN-ILS once an FE part takes part)
    if let Some(it) = rt.domains.iter().map(|d| d.fsi_iter).max().filter(|i| *i > 1) {
        let objs = || rt.domains.iter().flat_map(|d| d.objs.iter()).filter(|o| o.apply && (o.flex.is_some() || matches!(o.src, Src::Body(_))));
        let fe = objs().any(|o| o.flex.is_some());
        // first relaxation 1/(1 + k_imp/m_s): the fixed point of the one-degree-of-freedom model in one update
        let r = objs().map(|o| o.r_imp).fold(0.0, f64::max);
        rt.strong = Some(Strong {
            max_iter: it,
            tol: rt.domains.iter().filter(|d| d.fsi_iter > 1).map(|d| d.fsi_tol).fold(f64::INFINITY, f64::min),
            update: coupling::Update::new(fe, 1.0 / (1.0 + r)),
            u_prev: None,
            u_ref: rt.domains.iter().map(|d| d.viz.u_ref).fold(0.0, f64::max),
            unconverged: 0,
            steps: 0,
            iters: 0,
        });
    }
    // channels
    let labels = rt.values();
    for (i, (c, n, u, _)) in labels.iter().enumerate() {
        cx.ch(c, n, u, Probe::Cfd(i));
    }
    rt.out = labels.iter().map(|x| x.3).collect();
    rt.means = rt
        .domains
        .iter()
        .flat_map(|d| d.objs.iter())
        .flat_map(|o| {
            let names: &[(&str, &str)] = if o.rotor.is_some() { &[("thrust", "N"), ("torque", "N·m"), ("power", "W"), ("figure of merit", "-"), ("tonal OASPL", "dB")] } else { &[("drag", "N"), ("lift", "N"), ("drag coefficient C_d", "-"), ("lift coefficient C_l", "-"), ("heat flow", "W")] };
            names.iter().map(|(n, u)| (o.comp.clone(), n.to_string(), u.to_string(), 0.0, 0.0)).collect::<Vec<_>>()
        })
        .collect();
    Ok(Some(rt))
}

impl Dom {
    fn to_lat(&self, p: V3) -> V3 {
        let c = scale(sub(p, self.lo), 1.0 / self.dx);
        if self.dim3 { c } else { [c[0], c[1], 0.5] }
    }

    /// Moves the box with a followed body and places all objects at the poses of time `t`
    /// (`initial`: before START).
    /// Keeps the lattice (helper `SAVE`) and the domain's own call state at the start of a strongly coupled step.
    fn save(&mut self) -> Result<(), String> {
        self.helper
            .call("SAVE", None, T_STEP)
            .map_err(|e| format!("{}: strong fluid–structure coupling: the lattice cannot be saved ({e}); set 'Coupling iterations' to 1", self.comp))?;
        self.saved = Some(DomSaved {
            steps: self.steps,
            frames: self.viz.frames.len(),
            p_mean: self.probes.iter().map(|p| p.p_mean).collect(),
            last_ff: self.last_ff,
            last_gf: self.last_gf,
            objs: self
                .objs
                .iter()
                .map(|o| ObjSaved {
                    f_app: o.f_app,
                    tq_app: o.tq_app,
                    flex_loads: o.flex.as_ref().map(|fx| (fx.f_nodes.clone(), fx.t_nodes.clone())),
                    ibm_state: o.ibm.as_ref().map(|ib| (ib.enc_prev, ib.prev, ib.f_enc, ib.t_enc)),
                    heat_pending: o.heat_pending,
                    cpl_q: o.cpl_q,
                    cpl_g: o.cpl_g,
                    cpl_tf: o.cpl_tf,
                    cpl_dt: o.cpl_dt,
                    t_prev: o.t_prev,
                    t_wall: o.t_wall,
                    tw_ramp: o.tw_ramp,
                    q_heat: o.q_heat,
                    q_fluid: o.q_fluid,
                    h: o.h,
                    stiff_warned: o.stiff_warned,
                    rest: o.rest,
                    rotor: o.rotor.as_ref().map(|r| (r.angle, r.omega)),
                })
                .collect(),
            fs_metrics: (self.fs_mass, self.fs_vol, self.fs_iface),
            part_sets: self.part_sets.clone(),
            frozen_active: self.frozen_active,
            auto_frozen: self.auto_frozen,
            auto_freeze_streak: self.auto_freeze_streak,
            auto_freeze_prev: self.auto_freeze_prev.clone(),
        });
        Ok(())
    }

    /// Returns the lattice and the domain's call state to the last `save`.
    fn restore(&mut self) -> Result<(), String> {
        self.helper.call("RESTORE", None, T_STEP).map_err(|e| format!("{}: strong fluid–structure coupling: the lattice cannot be restored ({e})", self.comp))?;
        self.batch_dt_acc = 0.0;
        self.batch_steps_skipped = 0;
        self.last_rotor_omega.clear();
        if let Some(s) = self.saved.as_ref() {
            self.steps = s.steps;
            self.viz.frames.truncate(s.frames);
            self.last_ff = s.last_ff;
            self.last_gf = s.last_gf;
            (self.fs_mass, self.fs_vol, self.fs_iface) = s.fs_metrics;
            self.part_sets.clone_from(&s.part_sets);
            self.frozen_active = s.frozen_active;
            self.auto_frozen = s.auto_frozen;
            self.auto_freeze_streak = s.auto_freeze_streak;
            self.auto_freeze_prev.clone_from(&s.auto_freeze_prev);
            for (p, m) in self.probes.iter_mut().zip(&s.p_mean) {
                p.p_mean = *m;
            }
            for (o, os) in self.objs.iter_mut().zip(&s.objs) {
                o.f_app = os.f_app;
                o.tq_app = os.tq_app;
                if let (Some(fx), Some((fnodes, tnodes))) = (o.flex.as_mut(), &os.flex_loads) {
                    fx.f_nodes.clone_from(fnodes);
                    fx.t_nodes.clone_from(tnodes);
                }
                if let (Some(ib), Some((enc_prev, prev, f_enc, t_enc))) = (o.ibm.as_mut(), os.ibm_state) {
                    ib.enc_prev = enc_prev;
                    ib.prev = prev;
                    ib.f_enc = f_enc;
                    ib.t_enc = t_enc;
                }
                o.heat_pending = os.heat_pending;
                o.cpl_q = os.cpl_q;
                o.cpl_g = os.cpl_g;
                o.cpl_tf = os.cpl_tf;
                o.cpl_dt = os.cpl_dt;
                o.t_prev = os.t_prev;
                o.t_wall = os.t_wall;
                o.tw_ramp = os.tw_ramp;
                o.q_heat = os.q_heat;
                o.q_fluid = os.q_fluid;
                o.h = os.h;
                o.stiff_warned = os.stiff_warned;
                o.rest = os.rest;
                if let (Some(r), Some((angle, omega))) = (o.rotor.as_mut(), os.rotor) {
                    r.angle = angle;
                    r.omega = omega;
                    if let Some(a) = r.act.as_mut() {
                        a.last_vforce = None;
                    }
                }
            }
        }
        Ok(())
    }

    /// Computes dynamic re-voxelization stride for moving voxelized bodies:
    /// - Single-phase: `clamp(floor(0.25 * dx / (v_max * dt_lbm)), 1, 16)`
    /// - Free-surface VOF: `clamp(floor(0.15 * dx / (v_max * dt_lbm)), 1, 8)` so moving bodies
    ///   (e.g. floating buoys) avoid redundant per-LBM-step CPU halo readbacks while conserving
    ///   pumped liquid mass and momentum accurately whenever cells switch.
    fn effective_revox(&self) -> usize {
        let base = self.revox.max(1) as usize;
        let mut any_moving = false;
        let mut v_max = 0.0_f64;
        for o in &self.objs {
            if o.ibm.is_some() || o.rotor.as_ref().is_some_and(|r| r.act.is_some()) {
                continue;
            }
            if o.rest.is_some() {
                continue;
            }
            let mut vb = sub(o.v, self.v_frame);
            let mut wb = o.w;
            if !self.dim3 {
                vb[2] = 0.0;
                wb = [0.0, 0.0, wb[2]];
            }
            let v_surf = norm(vb) + norm(wb) * o.reach;
            if v_surf > 0.0 {
                any_moving = true;
                v_max = v_max.max(v_surf);
            }
        }
        if !any_moving {
            return if self.free_surface { 1 } else { base };
        }
        let disp_per_step = v_max * self.dt;
        let (frac, cap) = if self.free_surface { (0.15, 8.0) } else { (0.25, 16.0) };
        if disp_per_step >= frac * self.dx {
            return 1;
        }
        let dyn_revox = ((frac * self.dx) / disp_per_step.max(1e-12)).floor().clamp(1.0, cap) as usize;
        if !self.free_surface && base > 1 {
            dyn_revox.max(base)
        } else {
            dyn_revox
        }
    }

    /// Whether this domain is eligible for automatic `FROZEN_FLOW 1` steady-flow acceleration.
    /// Allows strictly 1-way coupled Lagrangian particle sets (`!p.coupled`) and 1-way clouds
    /// (`!c.two_way`) so steady carrier flows can freeze momentum LBM while advancing thermal,
    /// scalar, reaction, and passive-particle fields.
    fn auto_freeze_eligible(&self) -> bool {
        self.can_freeze
            && !self.free_surface
            && !self.buoyancy_active
            && self.frozen_flow_after == 0.0
            && (self.thermal || self.passive || self.sp.is_some() || self.react.is_some() || !self.part_sets.is_empty())
            && self.follow.is_none()
            && !self.part_sets.iter().any(|p| p.coupled)
            && !self.clouds.iter().any(|c| c.two_way)
    }

    /// Whether any coupled object in this domain is currently moving (or flexible / spinning).
    fn has_moving_body(&self) -> bool {
        self.objs.iter().any(|o| {
            if o.flex.is_some() {
                return true;
            }
            if let Some(r) = &o.rotor
                && r.omega.abs() > 1e-9
            {
                return true;
            }
            let mut vb = sub(o.v, self.v_frame);
            let mut wb = o.w;
            if !self.dim3 {
                vb[2] = 0.0;
                wb = [0.0, 0.0, wb[2]];
            }
            norm(vb) + norm(wb) * o.reach > 1e-7
        })
    }

    fn apply_pipelined_replies(&mut self, replies: &[Reply]) {
        for r in replies {
            // the size of a thermal shell (the coupling conductance of its wall layer)
            if let Some(f) = r.first("TWALL") {
                let id = f.first().and_then(|x| x.parse::<u8>().ok());
                let nc = f.get(1).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
                if let Some(o) = self.objs.iter_mut().find(|o| Some(o.id) == id) {
                    o.shell_cells = nc;
                }
            }
        }
    }

    fn queue_cmd(&mut self, line: &str, payload: Option<&[f32]>, timeout: Duration) -> Result<(), String> {
        let drained = self.helper.send_pipelined(line, payload, timeout)?;
        self.apply_pipelined_replies(&drained);
        Ok(())
    }

    fn drain_pipelined_replies(&mut self, timeout: Duration) -> Result<(), String> {
        let drained = self.helper.drain_pipelined(timeout)?;
        self.apply_pipelined_replies(&drained);
        Ok(())
    }

    fn place(&mut self, sim: &mut Sim, thermal: Option<&crate::thermal_net::Runtime>, t: f64) -> Result<(), String> {
        let _ = self.place_inner(sim, thermal, t, None, false)?;
        self.drain_pipelined_replies(T_CMD)?;
        Ok(())
    }

    /// Places objects, updates probes / volume forces, and records power-bond port history.
    ///
    /// When `predict_dt = Some(dt_pred)` (pipelined async overlap), predicts rigid-body motion over
    /// `[t, t + dt_pred]` using clamped 2nd-order kinematic Taylor expansion
    /// `x_pred = x + v·dt + 0.5·a·dt²` (sent to LBM as starting pose `x` with secant velocity
    /// `v_avg = (x_pred − x)/dt`) and predicts cloud particle probe coordinates at `t + dt_pred`.
    /// Returns per-object `(v_sent, w_sent)` used by `omp-lbm`.
    fn place_inner(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&crate::thermal_net::Runtime>,
        t: f64,
        predict_dt: Option<f64>,
        want_vol: bool,
    ) -> Result<Vec<(V3, V3)>, String> {
        let half = scale([self.n[0] as f64 * self.dx, self.n[1] as f64 * self.dx, self.n[2] as f64 * self.dx], 0.5);
        let (dx, dt) = (self.dx, self.dt);
        let clamp_taylor_vel = |v0: V3, a_raw: V3, dt_p: f64| -> V3 {
            let a_ok = a_raw.iter().all(|x| x.is_finite());
            let mut disp_acc = if a_ok { scale(a_raw, 0.5 * dt_p * dt_p) } else { [0.0; 3] };
            let max_acc_disp = (0.5 * norm(v0) * dt_p + 0.5 * dx).min(2.0 * dx);
            let d_acc_mag = norm(disp_acc);
            if d_acc_mag > max_acc_disp && d_acc_mag > 1e-30 {
                disp_acc = scale(disp_acc, max_acc_disp / d_acc_mag);
            }
            let mut v_avg = if dt_p > 1e-12 { add(v0, scale(disp_acc, 1.0 / dt_p)) } else { v0 };
            let v_cap = 0.4 * dx / dt;
            let v_mag = norm(v_avg);
            if v_mag > v_cap && v_mag > 1e-30 {
                v_avg = scale(v_avg, v_cap / v_mag);
            }
            v_avg
        };
        if let Some((b, off)) = self.follow {
            let s = sim.body_get(b);
            self.center = add([s[0], s[1], s[2]], off);
            self.v_frame = match predict_dt {
                Some(dt_p) => clamp_taylor_vel([s[7], s[8], s[9]], [s[13], s[14], s[15]], dt_p),
                None => [s[7], s[8], s[9]],
            };
            if !self.dim3 {
                self.v_frame[2] = 0.0;
            }
        }
        self.lo = sub(self.center, half);
        let mut lines = vec![];
        // wall temperatures sent (highest, lowest of the ramp, object) for the range check of the lattice temperature
        let mut t_sent: Vec<(f64, f64, String)> = vec![];
        let mut vforces: Vec<(u8, usize, Vec<f32>)> = vec![];
        let mut samples: Vec<V3> = vec![];
        let fs = self.rho * dx.powi(4) / (dt * dt);
        let (n_lat, lo_box) = (self.n, self.lo);
        // the lattice is at a whole number of LBM steps, up to half a step off `t`
        let lag_steps = (self.steps as f64 * dt - t) / dt;
        let (vf, dim3) = (self.v_frame, self.dim3);
        let ramp_t = self.ramp_t;
        let mut ibm_cmds: Vec<(String, Vec<f32>)> = vec![];
        let mut pred_vel: Vec<(V3, V3)> = Vec::with_capacity(self.objs.len());
        for o in self.objs.iter_mut() {
            // Save start-of-step power-bond history before updating `o.v`/`o.w`
            o.bond_f_ext = o.f_app;
            o.bond_tq_ext = o.tq_app;
            let (pb, qb, vb, wb, vb_cur, wb_cur) = match (&mut o.flex, o.src) {
                (Some(fx), _) => {
                    // FE part: its nodes now, the best-fit rigid motion is the pose of the object (strong coupling: the
                    // nodal velocities of the sub-iteration's guess)
                    let mut st = sim.nodes_state(&fx.nodes);
                    if let Some(g) = o.guess.as_ref() {
                        for (s, v) in st.iter_mut().zip(g) {
                            s[3..6].copy_from_slice(v);
                        }
                    }
                    fx.update(&st);
                    (fx.c, fx.q, fx.v, fx.w, fx.v, fx.w)
                }
                (None, Src::Body(b)) => {
                    let s = sim.body_get(b);
                    let v_cur = [s[7], s[8], s[9]];
                    let w_cur = [s[10], s[11], s[12]];
                    let (vb, wb) = match (o.guess.as_deref(), predict_dt) {
                        (Some([v, w, ..]), _) => (*v, *w),
                        (_, Some(dt_p)) => (clamp_taylor_vel(v_cur, [s[13], s[14], s[15]], dt_p), w_cur),
                        (_, None) => (v_cur, w_cur),
                    };
                    ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]], vb, wb, v_cur, w_cur)
                }
                (None, Src::Fixed) => ([0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]),
            };
            let prev_v_sync = o.v;
            let prev_w_sync = o.w;
            o.body_pos = pb;
            o.body_q = qb;
            let c = add(pb, qrot(qb, o.off));
            let mut q = qmul(qb, o.q_off);
            let v = add(vb, cross(wb, sub(c, pb)));
            let v_actual_t0 = add(vb_cur, cross(wb_cur, sub(c, pb)));
            let mut w = wb;
            let mut w_actual_t0 = wb_cur;
            if let Some(r) = o.rotor.as_mut() {
                match r.shaft {
                    Some((sid, _)) => {
                        let s = sim.shaft_get(sid);
                        r.angle = s[0];
                        r.omega = match predict_dt {
                            Some(dt_p) if s[2].is_finite() => s[1] + (0.5 * s[2] * dt_p).clamp(-0.5 * s[1].abs().max(1.0), 0.5 * s[1].abs().max(1.0)),
                            _ => s[1],
                        };
                    }
                    // prescribed speed: the angle is integrated by `step`
                    None => {
                        let t_eval = match predict_dt {
                            Some(dt_p) => t + 0.5 * dt_p,
                            None => t,
                        };
                        r.omega = r.rpm.eval(t_eval) * PI / 30.0 * startup_ramp(t_eval, ramp_t);
                    }
                }
                let axis = qrot(q, [0.0, 0.0, 1.0]);
                q = qmul(q, qaxis([0.0, 0.0, 1.0], r.sense * r.angle));
                // a Chrono shaft turns in the inertial frame (its speed already holds the mount's rotation about the
                // axis); a prescribed speed is relative to the mount
                if r.shaft.is_some() {
                    w = sub(w, scale(axis, dot(w, axis)));
                    w_actual_t0 = sub(w_actual_t0, scale(axis, dot(w_actual_t0, axis)));
                }
                w = add(w, scale(axis, r.sense * r.omega));
                w_actual_t0 = add(w_actual_t0, scale(axis, r.sense * r.omega));
            }
            if !c.iter().chain(&q).chain(&v).chain(&w).all(|x| x.is_finite()) {
                return Err(format!(
                    "{}: its pose or velocity is not finite at t = {} s (the body or structure diverged): use the strong coupling ('Coupling iterations' 4–8 on the domain; a light body in a dense fluid: see the added-mass note of the run log), a smaller Run Setup step or a lower flow speed",
                    o.comp,
                    fmt(t)
                ));
            }
            if predict_dt.is_some() {
                o.bond_v_prev = v_actual_t0;
                o.bond_w_prev = w_actual_t0;
            } else {
                o.bond_v_prev = prev_v_sync;
                o.bond_w_prev = prev_w_sync;
            }
            o.bond_v_lbm = v;
            o.bond_w_lbm = w;
            pred_vel.push((v, w));
            o.c = c;
            o.q = q;
            o.v = v;
            o.w = w;
            if let Some(r) = o.rotor.as_mut()
                && let Some(a) = r.act.as_mut() {
                // actuator disk: ring samples of the inflow and the volume forces of the last loads
                let axis = qrot(qmul(qb, o.q_off), [0.0, 0.0, 1.0]);
                let spin = scale(axis, r.sense);
                let (e1, e2) = perp(axis);
                a.s0 = samples.len();
                for ri in &a.r {
                    for k in 0..a.n_az {
                        let th = 2.0 * PI * k as f64 / a.n_az as f64;
                        samples.push(add(c, add(scale(e1, ri * th.cos()), scale(e2, ri * th.sin()))));
                    }
                }
                let nb = a.r.len();
                let cl = scale(sub(c, lo_box), 1.0 / dx);
                let geom_hit = a.cached_geom.as_ref().is_some_and(|cg| {
                    norm(sub(cl, cg.cl)) < 1e-5
                        && dot(axis, cg.axis) > 1.0 - 1e-9
                        && (r.sense - cg.sense).abs() < 1e-12
                });
                if !geom_hit {
                    let (rh, rt) = (a.r[0] - 0.5 * a.dr[0], a.r[nb - 1] + 0.5 * a.dr[nb - 1]);
                    let reach = rt / dx + 2.0;
                    let rng = |k: usize| ((cl[k] - reach).floor().max(0.0) as usize, ((cl[k] + reach).ceil().max(0.0) as usize).min(n_lat[k].saturating_sub(1)));
                    let ((x0, x1), (y0, y1), (z0, z1)) = (rng(0), rng(1), rng(2));
                    let mut cells: Vec<([f32; 3], usize, V3)> = vec![];
                    let mut count = vec![0usize; nb];
                    for z in z0..=z1 {
                        for y in y0..=y1 {
                            for x in x0..=x1 {
                                let p = [x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5];
                                let rel = sub(p, cl);
                                let ax = dot(rel, axis);
                                // a disk two cells thick
                                if ax.abs() > 1.0 {
                                    continue;
                                }
                                let rad = sub(rel, scale(axis, ax));
                                let rr = norm(rad) * dx;
                                if rr < rh || rr >= rt {
                                    continue;
                                }
                                let bin = (((rr - rh) / (rt - rh) * nb as f64) as usize).min(nb - 1);
                                count[bin] += 1;
                                cells.push(([p[0] as f32, p[1] as f32, p[2] as f32], bin, unit(cross(spin, rad))));
                            }
                        }
                    }
                    let pay = Vec::with_capacity(6 * cells.len());
                    a.cached_geom = Some(ActuatorGeomCache { cl, axis, sense: r.sense, cells, count, pay });
                    a.last_vforce = None;
                }
                let loads_same = geom_hit
                    && a.last_vforce.as_ref().is_some_and(|(lt, lf)| {
                        lt.len() == nb
                            && lf.len() == nb
                            && lt.iter().zip(&a.thrust).all(|(x, y)| (x - y).abs() <= 1e-12 + 1e-9 * x.abs().max(y.abs()))
                            && lf.iter().zip(&a.ftan).all(|(x, y)| (x - y).abs() <= 1e-12 + 1e-9 * x.abs().max(y.abs()))
                    });
                if !loads_same {
                    let cg = a.cached_geom.as_mut().expect("actuator geom cached");
                    cg.pay.clear();
                    cg.pay.reserve(6 * cg.cells.len());
                    for &(p, bin, eth) in &cg.cells {
                        let k = 1.0 / (cg.count[bin].max(1) as f64 * fs);
                        let f = scale(add(scale(axis, a.thrust[bin]), scale(eth, a.ftan[bin])), -k);
                        cg.pay.extend_from_slice(&[p[0], p[1], p[2], f[0] as f32, f[1] as f32, f[2] as f32]);
                    }
                    vforces.push((o.id, cg.cells.len(), cg.pay.clone()));
                    a.last_vforce = Some((a.thrust.clone(), a.ftan.clone()));
                }
                continue;
            }
            let mut cl = scale(sub(c, lo_box), 1.0 / dx);
            let mut vl = scale(sub(v, vf), dt / dx);
            let mut wl = scale(w, dt);
            let mut ql = q;
            if !dim3 {
                cl[2] = 0.5;
                vl[2] = 0.0;
                wl = [0.0, 0.0, wl[2]];
                ql = qaxis([0.0, 0.0, 1.0], yaw(q));
            }
            // at rest (fixed, or wired to a body that holds still up to the solver's round-off: below 10⁻⁷ cells per LBM
            // step): zero velocities and the same pose as before while it stays within 0.05 cells, so the lattice
            // voxelizes it once and sums its force over every step (a moving pose is re-voxelized every 'revox' steps)
            if o.ibm.is_none() && o.rotor.is_none() {
                let reach_l = (o.reach / dx).max(1.0);
                if norm(vl) < 1e-7 && norm(wl) * reach_l < 1e-7 {
                    vl = [0.0; 3];
                    wl = [0.0; 3];
                    match o.rest {
                        Some((c_r, q_r)) if norm(sub(cl, c_r)) < 0.05 && 2.0 * (q_r[0] * ql[0] + q_r[1] * ql[1] + q_r[2] * ql[2] + q_r[3] * ql[3]).abs().min(1.0).acos() * reach_l < 0.05 => {
                            cl = c_r;
                            ql = q_r;
                        }
                        _ => o.rest = Some((cl, ql)),
                    }
                } else {
                    o.rest = None;
                }
            }
            if o.ibm.is_none() && lag_steps != 0.0 {
                // the pose at the lattice's time: the helper advances a moving object from its last pose by whole LBM
                // steps, so a pose of time `t` would move a body in uniform motion back and forth by a fraction of its
                // step between two placements (cells covered and released again at every exchange)
                cl = add(cl, scale(vl, lag_steps));
                let wn = norm(wl);
                if wn > 0.0 {
                    ql = qmul(qaxis(wl, wn * lag_steps), ql);
                }
            }
            if let Some(ib) = o.ibm.as_mut() {
                // detailed coupling: every marker where the structure is now, with its velocity (lattice units)
                let n = ib.m.len();
                let mut pay: Vec<f32> = Vec::with_capacity(10 * n);
                let a_s = if dim3 { 1.0 / (dx * dx) } else { 1.0 / dx };
                for k in 0..n {
                    let (x, u, nr) = match (ib.m.at[k], &o.flex) {
                        (Anchor::Rigid(p), _) => {
                            let r = qrot(q, p);
                            (add(c, r), add(v, cross(w, r)), qrot(q, ib.m.normal[k]))
                        }
                        (a, Some(fx)) => {
                            let (x, u) = fx.marker_state(&a);
                            (x, u, fx.marker_normal(&a, ib.m.normal[k], dim3))
                        }
                        _ => (c, v, [0.0; 3]),
                    };
                    let xl = scale(sub(x, lo_box), 1.0 / dx);
                    let ul = scale(sub(u, vf), dt / dx);
                    let nr = if dim3 { nr } else { [nr[0], nr[1], 0.0] };
                    pay.extend_from_slice(&[
                        xl[0] as f32,
                        xl[1] as f32,
                        if dim3 { xl[2] as f32 } else { 0.5 },
                        ul[0] as f32,
                        ul[1] as f32,
                        if dim3 { ul[2] as f32 } else { 0.0 },
                        (ib.m.area[k] * a_s) as f32,
                        nr[0] as f32,
                        nr[1] as f32,
                        nr[2] as f32,
                    ]);
                }
                if pay.iter().any(|x| !x.is_finite()) {
                    return Err(format!(
                        "{}: a marker of the immersed boundary has a non-finite position or velocity at t = {} s (the structure diverged; the payload is not sent to the lattice): use the strong coupling ('Coupling iterations' 4–8 on the domain), a smaller Run Setup step, a stiffer or heavier structure or a lower flow speed",
                        o.comp,
                        fmt(t)
                    ));
                }
                ibm_cmds.push((format!("IBM {} {n} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {}", o.id, cl[0], cl[1], cl[2], vl[0], vl[1], vl[2], wl[0], wl[1], wl[2], ib.mode), pay));
                ib.up = (cl, vl);
            } else {
                lines.push(format!(
                    "POSE {} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e} {:e}",
                    o.id, cl[0], cl[1], cl[2], ql[0], ql[1], ql[2], ql[3], vl[0], vl[1], vl[2], wl[0], wl[1], wl[2]
                ));
            }
            if o.heat == HeatMode::Resolved && o.ibm.is_none() {
                // the lattice wall ramps over the coming call from the present temperature to the one predicted for its end
                // (linear in time over the call): the function of an unwired body, else the last change of the node
                // damped by 1/(1 + g·Δt/C), so that a node that relaxes within a step against the fluid is not
                // over-extrapolated
                let (tw0, tw1) = match (o.heat_ext, thermal) {
                    (Some(i), Some(th)) => {
                        let tw = th.ext_temp(i);
                        resolved_wall_ramp(tw, o.t_prev, o.cpl_g, o.cap, self.step_dt, o.cpl_dt, predict_dt.is_some() && self.rt_fast_mode)
                    }
                    (Some(_), None) => {
                        let tw = if o.t_wall.is_finite() && o.t_wall > 0.0 { o.t_wall } else { self.t0 };
                        (tw, tw)
                    }
                    (None, _) => (o.t_wall_fn.eval(t), o.t_wall_fn.eval(t + self.step_dt)),
                };
                o.t_prev = tw0;
                o.t_wall = tw0;
                o.tw_ramp = (tw0, tw1);
                t_sent.push((tw0.max(tw1), tw0.min(tw1), o.comp.clone()));
                lines.push(format!("TWALL {} {:e} {:e}", o.id, 1.0 + (tw0 - self.t0) / self.t_span, 1.0 + (tw1 - self.t0) / self.t_span));
            }
            // approach-flow samples (the correlation, and the coupling conductance of resolved walls)
            if o.heat != HeatMode::None {
                // approach-flow samples: a ring around the object (local flow direction), then two points upstream
                // along the flow direction of the last step, one characteristic length and two cells off the object
                let r = o.reach + 2.0 * dx;
                let r_up = o.reach + (2.0 * dx).max(o.l_char);
                let first = samples.len();
                for d in ring_dirs(self.dim3) {
                    samples.push(add(c, scale(d, r)));
                }
                // far upstream: a cross of points over the object's frontal extent (the mean speed of the flow it meets, also the
                // flow that passes it at the sides)
                let up = sub(c, scale(o.flow_dir, r_up));
                let lat: Vec<V3> = if self.dim3 {
                    let (e1, e2) = perp(o.flow_dir);
                    vec![e1, scale(e1, -1.0), e2, scale(e2, -1.0)]
                } else {
                    let e = [-o.flow_dir[1], o.flow_dir[0], 0.0];
                    vec![e, scale(e, -1.0)]
                };
                samples.push(up);
                for e in lat {
                    samples.push(add(up, scale(e, 0.75 * o.reach)));
                }
                samples.push(sub(c, scale(o.flow_dir, r)));
                o.samples = (first, samples.len() - first);
            }
        }
        for p in self.probes.iter_mut() {
            p.idx = samples.len();
            samples.push(add(self.center, p.rel));
        }
        // wall-pressure probes of FE solids, the FW-H panels and the droplet parcels
        for o in self.objs.iter_mut() {
            if let (Some(v), Some(fx)) = (o.vof.as_mut(), o.flex.as_ref()) {
                v.first = samples.len();
                samples.extend(v.points(fx));
            }
        }
        for f in self.fwh.iter_mut() {
            f.first = samples.len();
            samples.extend(f.positions());
        }
        for sp in self.sprays.iter_mut() {
            sp.first = samples.len();
            samples.extend(sp.positions());
        }
        // the fluid in front of every inlet opening (back-pressure and temperature for the gas network)
        for i in self.inlets.iter_mut() {
            i.sample = samples.len();
            samples.push(add(self.lo, scale(i.probe, dx)));
        }
        // CFD-DEM coupled Chrono particle clouds: sample fluid velocity (and 3-axis finite-difference
        // gradient probes when coarse VOLUME is absent and n <= 512) at in-domain particles, and
        // deposit equal-and-opposite drag reaction onto the lattice via VFORCE when two-way is enabled
        if !self.clouds.is_empty() {
            let box_hi = add(lo_box, [n_lat[0] as f64 * dx, n_lat[1] as f64 * dx, n_lat[2] as f64 * dx]);
            let margin = 0.25 * dx;
            let u_init = scale(self.dir, self.u_inf.eval(t) * startup_ramp(t, ramp_t));
            let first_step = self.steps == 0;
            let have_vol_grid = self.last_vol_vel.is_some() || want_vol;
            for cl in self.clouds.iter_mut() {
                let pos = sim.particles_get_f64(cl.cloud_id, cl.n);
                let vel_p = if predict_dt.is_some() {
                    sim.particles_get_vel(cl.cloud_id, cl.n)
                } else {
                    Vec::new()
                };
                cl.s0 = samples.len();
                cl.s_idx.clear();
                cl.grad_signs.clear();
                let use_offset_probes = !have_vol_grid && cl.n <= 512;
                cl.grad_probes = use_offset_probes;
                cl.grad_h = dx;
                let mut cell_f: std::collections::BTreeMap<(usize, usize, usize), V3> = std::collections::BTreeMap::new();
                let mut in_now = vec![false; cl.n];
                for (i, &p) in pos.iter().enumerate() {
                    if !p.iter().all(|x| x.is_finite()) {
                        continue;
                    }
                    let inside = p[0] >= lo_box[0] + margin
                        && p[0] <= box_hi[0] - margin
                        && p[1] >= lo_box[1] + margin
                        && p[1] <= box_hi[1] - margin
                        && p[2] >= lo_box[2] + margin
                        && p[2] <= box_hi[2] - margin;
                    if inside {
                        in_now[i] = true;
                        // In pipelined async mode, probe at predicted end-of-step particle location
                        // (clamped within the box) so probes evaluated at t1 align with Chrono at t1.
                        let p_probe = if let Some(dt_p) = predict_dt
                            && i < vel_p.len()
                            && vel_p[i].iter().all(|x| x.is_finite())
                        {
                            let mut pp = add(p, scale(vel_p[i], dt_p));
                            for a in 0..3 {
                                pp[a] = pp[a].clamp(lo_box[a] + margin, box_hi[a] - margin);
                            }
                            pp
                        } else {
                            p
                        };
                        cl.x_sample[i] = p_probe;
                        samples.push(p_probe);
                        if use_offset_probes {
                            let mut sgns = [0.0; 3];
                            for j in 0..3 {
                                let mut pj = p_probe;
                                if p_probe[j] + dx <= box_hi[j] - margin {
                                    pj[j] += dx;
                                    sgns[j] = 1.0;
                                } else if p_probe[j] - dx >= lo_box[j] + margin {
                                    pj[j] -= dx;
                                    sgns[j] = -1.0;
                                }
                                samples.push(pj);
                            }
                            cl.grad_signs.push(sgns);
                        }
                        cl.s_idx.push(i);
                        if cl.two_way && i < cl.last_drag.len() {
                            let f_reac = scale(cl.last_drag[i], -1.0 / fs);
                            if f_reac.iter().all(|x| x.is_finite()) && norm(f_reac) > 0.0 {
                                let pl = scale(sub(p, lo_box), 1.0 / dx);
                                let ix = (pl[0].floor() as isize).clamp(0, n_lat[0].saturating_sub(1) as isize) as usize;
                                let iy = (pl[1].floor() as isize).clamp(0, n_lat[1].saturating_sub(1) as isize) as usize;
                                let iz = (pl[2].floor() as isize).clamp(0, n_lat[2].saturating_sub(1) as isize) as usize;
                                let e = cell_f.entry((ix, iy, iz)).or_insert([0.0; 3]);
                                e[0] += f_reac[0];
                                e[1] += f_reac[1];
                                e[2] += f_reac[2];
                            }
                        }
                    }
                }
                if first_step {
                    cl.u_fluid.fill(None);
                    cl.u_grad.fill([[0.0; 3]; 3]);
                    cl.has_grad = false;
                    for &pi in &cl.s_idx {
                        cl.u_fluid[pi] = Some(u_init);
                        cl.rho_fluid[pi] = self.rho;
                    }
                } else {
                    for (i, &inside) in in_now.iter().enumerate() {
                        if !inside {
                            cl.u_fluid[i] = None;
                            cl.u_grad[i] = [[0.0; 3]; 3];
                        }
                    }
                }
                if cl.two_way {
                    // Clamp per-cell lattice force magnitude to <= 0.05 for LBM stability
                    const MAX_CELL_FORCE_LAT: f64 = 0.05;
                    let mut pay: Vec<f32> = Vec::with_capacity(6 * cell_f.len());
                    for ((ix, iy, iz), mut f) in cell_f {
                        let fm = norm(f);
                        if fm > MAX_CELL_FORCE_LAT {
                            f = scale(f, MAX_CELL_FORCE_LAT / fm);
                        }
                        pay.extend_from_slice(&[
                            ix as f32 + 0.5,
                            iy as f32 + 0.5,
                            iz as f32 + 0.5,
                            f[0] as f32,
                            f[1] as f32,
                            f[2] as f32,
                        ]);
                    }
                    vforces.push((cl.vforce_id, pay.len() / 6, pay));
                }
            }
        }
        for l in lines {
            self.queue_cmd(&l, None, T_CMD)?;
        }
        for (hi, lo, what) in t_sent {
            self.t_guard(hi, &format!("the wall temperature of {what}"))?;
            self.t_guard(lo, &format!("the wall temperature of {what}"))?;
        }
        for (l, pay) in ibm_cmds {
            self.queue_cmd(&l, Some(&pay), T_CMD)?;
        }
        for (id, n, pay) in vforces {
            self.queue_cmd(&format!("VFORCE {id} {n}"), Some(&pay), T_CMD)?;
        }
        if !samples.is_empty() {
            let flat: Vec<f32> = samples.iter().flat_map(|p| {
                let l = self.to_lat(*p);
                [l[0] as f32, l[1] as f32, l[2] as f32]
            }).collect();
            self.queue_cmd(&format!("PROBES {}", samples.len()), Some(&flat), T_CMD)?;
        }
        self.samples = samples;
        Ok(pred_vel)
    }

    /// Lattice units of mass [kg] and of heat (temperature × cell volume) [J] (a 2D lattice stands for the span of the box).
    fn units(&self) -> (f64, f64) {
        let depth = if self.dim3 { 1.0 } else { self.span / self.dx };
        let m = self.rho * self.dx.powi(3) * depth;
        (m, m * self.cp * self.t_span)
    }

    /// Sanity / divergence guard for temperatures [K] exchanged with or read from the thermal lattice (`omp-lbm`
    /// stores thermal DDFs in FP32, so there is no FP16 dynamic-range overflow; this catches non-finite values,
    /// unphysical negative Kelvin temperatures, or runaway numerical blow-up).
    fn t_guard(&mut self, t: f64, what: &str) -> Result<(), String> {
        if !self.thermal {
            return Ok(());
        }
        if !t.is_finite() {
            return Err(format!("{what} became non-finite: the thermal lattice of {} diverged", self.comp));
        }
        if self.t0 > 0.0 && t < 0.0 {
            return Err(format!(
                "{what} fell below absolute zero ({} K): the thermal lattice of {} became numerically unstable; check the reference speed and lattice resolution",
                fmt(t),
                self.comp
            ));
        }
        let max_dev = 1e4 * self.t_span.max(50.0);
        if (t - self.t0).abs() > max_dev {
            return Err(format!(
                "{what} reached {} K ({} K from T0): the thermal lattice of {} diverged; check the reference speed, heat sources and lattice resolution",
                fmt(t),
                fmt((t - self.t0).abs()),
                self.comp
            ));
        }
        Ok(())
    }

    /// Whether the fluid carries a temperature (the thermal lattice or the passive temperature).
    fn has_t(&self) -> bool {
        self.thermal || self.passive
    }

    /// The sources of the coming `nsteps` LBM steps (sent before STEP): the gas of every inlet (what the gas network
    /// delivered into its reservoir over this study step, or its own flow), and the correlation heat that left the thermal
    /// node of every body in the last thermal step into the fluid cells next to it. Amounts of a step without LBM steps
    /// wait for the next one, so the lattice gets exactly what the networks give.
    fn sources(
        &mut self,
        thermal: Option<&crate::thermal_net::Runtime>,
        mut gas: Option<&mut crate::gas::link::GasRt>,
        t0: f64,
        dt: f64,
        dt_study: f64,
        nsteps: u64,
    ) -> Result<(), String> {
        let (m_unit, e_unit) = self.units();
        let (dx, t0d, cp) = (self.dx, self.t0, self.cp);
        let carry_t = self.has_t();
        let ramp_t = self.ramp_t;
        let mut cmds: Vec<(String, Vec<f32>)> = vec![];
        // equivalent temperatures of the inlet gas [K] (range check of the lattice temperature)
        let mut t_in: Vec<(f64, String)> = vec![];
        for inl in self.inlets.iter_mut() {
            // what enters over this step: mass flow, total enthalpy per kg (absolute, with formation), composition
            let (mdot, h0, y): (f64, f64, Vec<f64>) = match (inl.gas, gas.as_deref_mut(), self.sp.as_ref()) {
                (true, Some(g), Some(sp)) => {
                    let vi = match inl.vi {
                        Some(v) => v,
                        None => {
                            let v = g.net.vols.iter().position(|v| v.comp == inl.comp && v.fixed.is_some()).ok_or_else(|| format!("{}: its reservoir is not in the gas network", inl.comp))?;
                            inl.vi = Some(v);
                            v
                        }
                    };
                    let v = &g.net.vols[vi];
                    // the network may draw gas out of the box through the opening (backflow): the source cells only add gas
                    let (md, h, bf) = gas_inlet_flow_and_enthalpy(v.mdot_mean, v.hdot_mean, || sp.mech.mix(&inl.y_own).h(t0d), dt);
                    inl.backflow += bf;
                    if v.mdot_mean < -1e-12 && !self.backflow_warned {
                        self.backflow_warned = true;
                        self.warnings.push(format!(
                            "{}: Warning: at t = {} s the gas network draws {} kg/s out of the box through {} (backflow): an inlet only adds gas, so the reverse flow is set to zero (the network's mass and enthalpy of it are not taken from the fluid; the channel 'backflow not taken from the box' of the inlet sums the mass); the pressure behind the inlet must stay above the pressure in the box",
                            self.comp,
                            fmt(t0),
                            fmt(-v.mdot_mean),
                            inl.comp
                        ));
                    }
                    let y = if md > 0.0 {
                        let y_gas = g.net.inflow_y(vi);
                        if Arc::ptr_eq(&g.net.mech, &sp.mech) {
                            y_gas
                        } else {
                            if inl.gas_sp_map.as_ref().map_or(true, |m| m.len() != g.net.mech.n()) {
                                inl.gas_sp_map = Some(
                                    g.net
                                        .mech
                                        .species
                                        .iter()
                                        .map(|s| sp.mech.index(&s.name))
                                        .collect(),
                                );
                            }
                            let map = inl.gas_sp_map.as_ref().unwrap();
                            remap_gas_species(&y_gas, map, sp.mech.n())
                        }
                    } else {
                        inl.y_own.clone()
                    };
                    (md, h, y)
                }
                (_, _, Some(sp)) => {
                    let tm = t0 + 0.5 * dt;
                    let t_in = inl.t_fn.eval(tm);
                    // own flow: the startup ramp of the domain, like the far field (an injected mass that starts at once
                    // sends a pressure wave of its own)
                    let s_ramp = if inl.ramp { startup_ramp(tm, ramp_t) } else { 1.0 };
                    (inl.flow.eval(tm).max(0.0) * s_ramp, sp.mech.mix(&inl.y_own).h(t_in), inl.y_own.clone())
                }
                _ => (0.0, 0.0, vec![]),
            };
            let Some(sp) = self.sp.as_ref() else { continue };
            // sensible enthalpy above the fluid temperature T0 at the gas's composition; the rest (formation) stays with the species
            let mix = sp.mech.mix(&y);
            let (q, q_sens, t_eq, u_jet) = inlet_sensible_state(mdot, h0, mix.h(t0d), t0d, cp, self.rho, inl.area, carry_t);
            inl.mdot = mdot;
            inl.q_sens = q_sens;
            inl.t_gas = if mdot > 0.0 { mix.t_from_h(h0, inl.t_gas.max(200.0)) } else { t0d };
            inl.t_eq = t_eq;
            inl.u_jet = u_jet;
            inl.y_now = y.clone();
            let npts = inl.points.len() / 3;
            let inj = inlet_step_injection(inl.pending, mdot, q, dt, self.dt, nsteps, m_unit, cp, t0d, self.t_span, carry_t, inl.per_layer, npts, inl.momentum);
            inl.pending = inj.pending_after;
            if nsteps == 0 {
                continue;
            }
            if let Some(t_k) = inj.t_inj_k {
                t_in.push((t_k, inl.comp.clone()));
            }
            let ys = sp.pick(&y);
            let mut line = format!("SOURCE {} {npts} {:e} 0 {:e}", inl.src, inj.m_lat, inj.t_lat);
            for v in &ys {
                line += &format!(" {v:e}");
            }
            cmds.push((line, inl.points.clone()));
            let f = inj.f_jet_per_cell;
            let mut pay: Vec<f32> = Vec::with_capacity(6 * npts);
            for p in inl.points.chunks_exact(3) {
                pay.extend_from_slice(&[p[0], p[1], p[2], (f * inl.normal[0]) as f32, (f * inl.normal[1]) as f32, (f * inl.normal[2]) as f32]);
            }
            cmds.push((format!("VFORCE {} {npts}", 1000 + inl.src), pay));
        }
        // a fuel-rich inlet gas that burns in the lattice: the constant-density lattice does not expand it
        if let (Some(rc), Some(sp)) = (self.react.as_mut(), self.sp.as_ref())
            && !rc.warned
        {
            for inl in self.inlets.iter().filter(|i| i.mdot > 0.0) {
                let dta = rc.tab.dt_ad(&sp.pick(&inl.y_now));
                if dta > 0.3 * inl.t_eq.max(t0d) {
                    rc.warned = true;
                    self.warnings.push(format!(
                        "{}: Warning: the gas of {} can release heat for a temperature rise of {} K in the lattice (from {} K): the constant-density lattice does not expand the burning gas (velocities too low by up to the density ratio {}); the reactions are meant for low heat release (dilute fuel, afterburning) or volumetric reaction zones",
                        self.comp,
                        inl.comp,
                        fmt(dta),
                        fmt(inl.t_eq.max(t0d)),
                        fmt(1.0 + dta / inl.t_eq.max(t0d))
                    ));
                }
            }
        }
        // back-pressure and temperature of the fluid at the openings for the next gas step
        if let Some(g) = gas.as_deref_mut() {
            for inl in &self.inlets {
                let (Some(vi), Some(s)) = (inl.vi, self.sampled.get(inl.sample)) else { continue };
                let (p_abs, tf) = gas_inlet_boundary_state(inl.p_amb, s[0], s[4], t0d, carry_t);
                g.net.vols[vi].fixed = Some((FnSpec::Const { v: p_abs }, FnSpec::Const { v: tf }));
            }
        }
        for (t, what) in t_in {
            self.t_guard(t, &format!("the gas of {what}"))?;
        }
        // correlation heat into the fluid cells next to the bodies (needs a temperature field): the node's heat over this step predicted with the conductance and fluid temperature
        // of the last step and the node temperature now, plus what the node gave beyond the earlier predictions
        // (`heat_pending`, booked at the start of the step); unwired bodies: their wall temperature at mid-step
        if carry_t {
            for o in self.objs.iter_mut().filter(|o| o.heat == HeatMode::Corr) {
                o.q_fluid = 0.0;
                if nsteps == 0 {
                    // nothing given: what the node gives waits in `heat_pending`
                    continue;
                }
                let (has_ext, t_wall) = match (o.heat_ext, thermal) {
                    (Some(i), Some(th)) => (true, th.ext_temp(i)),
                    (Some(_), None) => (true, if o.t_wall.is_finite() && o.t_wall > 0.0 { o.t_wall } else { self.t0 }),
                    (None, _) => (false, o.t_wall_fn.eval(t0 + 0.5 * dt)),
                };
                let (e, pending_after) = correlation_heat_injection(has_ext, o.cpl_g, o.cpl_tf, t_wall, dt_study, dt, o.heat_pending);
                o.heat_pending = pending_after;
                o.q_fluid = e / dt.max(1e-300);
                let h_lat = e / (nsteps as f64 * e_unit);
                if o.ibm.is_some() {
                    // no voxelized wall: the cells at the markers, one cell out along their normals
                    let ib = o.ibm.as_ref().unwrap();
                    let mut pts: Vec<f32> = Vec::with_capacity(3 * ib.m.len());
                    for k in 0..ib.m.len() {
                        let (x, nr) = match (ib.m.at[k], &o.flex) {
                            (Anchor::Rigid(p), _) => (add(o.c, qrot(o.q, p)), qrot(o.q, ib.m.normal[k])),
                            (a, Some(fx)) => (fx.marker_state(&a).0, fx.marker_normal(&a, ib.m.normal[k], self.dim3)),
                            _ => (o.c, [0.0; 3]),
                        };
                        let l = scale(add(sub(x, self.lo), scale(nr, 1.5 * dx)), 1.0 / dx);
                        pts.extend([l[0] as f32, l[1] as f32, if self.dim3 { l[2] as f32 } else { 0.5 }]);
                    }
                    let npts = pts.len() / 3;
                    let mut line = format!("SOURCE {} {npts} 0 {:e} 1", 30000 + o.id as u32, h_lat);
                    for _ in 0..self.sp.as_ref().map_or(0, |s| s.names.len()) {
                        line += " 0";
                    }
                    cmds.push((line, pts));
                } else {
                    cmds.push((format!("QWALL {} {:e}", o.id, h_lat), vec![]));
                }
            }
        }
        for (l, pay) in cmds {
            let pay_opt = if pay.is_empty() && !l.starts_with("SOURCE") && !l.starts_with("VFORCE") {
                None
            } else {
                Some(pay.as_slice())
            };
            self.queue_cmd(&l, pay_opt, T_CMD)?;
        }
        Ok(())
    }

    /// Optional environment override for automatic sub-rate CFD exchange batch size
    /// (`OMP_CFD_BATCH_MAX`, `1` disables sub-rate batching; `None` uses the mode default:
    /// `6` in Regular/Opt/MC/V&V, `12` in RT fast mode when `fsi_iter <= 1`).
    fn env_batch_max() -> Option<u64> {
        static VAL: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        *VAL.get_or_init(|| {
            std::env::var("OMP_CFD_BATCH_MAX")
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|v| v.max(1))
        })
    }

    #[inline]
    fn effective_batch_max(&self) -> u64 {
        effective_batch_max_for(Self::env_batch_max(), self.rt_fast_mode, self.fsi_iter)
    }

    /// Evaluates whether the current study step `(t0, dt)` should be deferred into a batched
    /// multi-step CFD IPC exchange to avoid per-step IPC/GPU sync overhead when study `dt` is
    /// much smaller than the aerodynamic timescale (e.g., 100 us PMSM/FOC steps with actuator-disk
    /// rotors). Returns `false` whenever accuracy-critical coupling, rapid rotor RPM transients,
    /// moving-body displacement `> 0.15 dx`, or visualization frames require immediate exchange.
    fn should_defer_batch(&self, sim: &mut Sim, t0: f64, dt: f64, nsteps: u64, field: bool) -> bool {
        let batch_max = self.effective_batch_max();
        if batch_max <= 1
            || field
            || self.steps == 0
            || nsteps == 0
            || nsteps >= batch_max
            || (self.t_end > 0.0 && t0 + dt >= self.t_end - 1e-12 * self.t_end.abs().max(1.0))
            || self.fsi_iter > 1
            || self.free_surface
            || !self.inlets.is_empty()
            || !self.fwh.is_empty()
            || !self.sprays.is_empty()
            || !self.clouds.is_empty()
            || !self.part_sets.is_empty()
            || !(self.dt > 0.0 && dt > 0.0)
        {
            return false;
        }
        // Keep flexible FE parts, resolved thermal shells, added-mass-sensitive bodies, and
        // geometry-resolved (non-actuator) spinning rotors at full exchange rate.
        if self.objs.iter().any(|o| {
            o.flex.is_some()
                || o.heat == HeatMode::Resolved
                || o.r0 >= 0.3
                || o.rotor.as_ref().is_some_and(|r| r.act.is_none())
        }) {
            return false;
        }

        let dt_next = self.batch_dt_acc + dt;
        // Aerodynamic half-cell convective transit time cap (hard cap 1 ms).
        let u_char = self.umax.max(self.viz.u_ref).max(1.0);
        let mut max_dt = (0.5 * self.dx / u_char).min(0.001);
        if self.ramp_t > 0.0 && t0 < self.ramp_t {
            max_dt = max_dt.min(0.05 * self.ramp_t);
        }

        let v_frame_cur = if let Some((b, _)) = self.follow {
            let s = sim.body_get(b);
            let mut vf = [s[7], s[8], s[9]];
            if !self.dim3 {
                vf[2] = 0.0;
            }
            vf
        } else {
            self.v_frame
        };

        let mut act_idx = 0usize;
        for o in &self.objs {
            if let Some(r) = &o.rotor {
                // Flush immediately if rotor angular speed changed by > 2% since last exchange.
                let om_now = match r.shaft {
                    Some((sid, _)) => sim.shaft_get(sid)[1],
                    None => r.rpm.eval(t0 + dt) * PI / 30.0 * startup_ramp(t0 + dt, self.ramp_t),
                };
                if let Some(&om_prev) = self.last_rotor_omega.get(act_idx) {
                    let denom = om_now.abs().max(om_prev.abs()).max(50.0);
                    if (om_now - om_prev).abs() > 0.02 * denom {
                        return false;
                    }
                } else {
                    return false;
                }
                act_idx += 1;
                // Keep >= 8 samples per blade-passing period when acoustic harmonics are active.
                if r.harmonics > 0 && om_now.abs() > 1.0 && r.blades > 0 {
                    let bpf1 = (r.blades as f64) * om_now.abs() / (2.0 * PI);
                    max_dt = max_dt.min(1.0 / (8.0 * bpf1));
                }
                continue;
            }
            if let Src::Body(b) = o.src {
                let s = sim.body_get(b);
                let mut vb = sub([s[7], s[8], s[9]], v_frame_cur);
                let mut wb = [s[10], s[11], s[12]];
                if !self.dim3 {
                    vb[2] = 0.0;
                    wb = [0.0, 0.0, wb[2]];
                }
                let v_surf = norm(vb) + norm(wb) * o.reach;
                if v_surf > 1e-9 {
                    max_dt = max_dt.min(0.15 * self.dx / v_surf);
                }
            }
        }

        let target_steps = (max_dt / self.dt).floor().clamp(1.0, batch_max as f64) as u64;
        nsteps < target_steps && dt_next <= max_dt
    }

    fn record_rotor_omegas(&mut self) {
        self.last_rotor_omega.clear();
        for o in &self.objs {
            if let Some(r) = &o.rotor
                && r.act.is_some()
            {
                self.last_rotor_omega.push(r.omega);
            }
        }
    }

    /// Prepares all pre-`STEP` commands (pipelined without per-command roundtrips) and dispatches
    /// a non-blocking `STEP` command. Returns `Ok(None)` when `nsteps == 0 && !field` (or when
    /// sub-rate batching defers the exchange), or `Ok(Some((nsteps, u_world, t0_exch, dt_exch, dt_study)))`
    /// when a `STEP` reply is in flight for [`Dom::finish_sync_step`].
    #[allow(clippy::too_many_arguments)]
    fn begin_sync_step(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        gas: Option<&mut crate::gas::link::GasRt>,
        t0: f64,
        dt: f64,
        field: bool,
        external_permit: bool,
    ) -> Result<Option<(u64, V3, f64, f64, f64)>, String> {
        let name = self.comp.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        // rotor angles of prescribed-speed rotors: integrate over the previous step
        let ramp_t = self.ramp_t;
        for o in self.objs.iter_mut() {
            if let Some(r) = o.rotor.as_mut()
                && r.shaft.is_none() {
                    let om1 = r.rpm.eval(t0) * PI / 30.0 * startup_ramp(t0, ramp_t);
                    r.angle += 0.5 * (r.omega + om1) * dt;
                }
        }
        // heat coupling, what the thermal node gave in the last step (Robin condition of the node against the lattice wall): Resolved
        // walls keep the running total of the lattice heat the node has not paid yet, correlation bodies what the node gave
        // and the fluid has not got yet
        if let Some(th) = thermal.as_deref() {
            let carry_t = self.has_t();
            for o in self.objs.iter_mut() {
                let Some(i) = o.heat_ext else { continue };
                o.heat_pending = heat_pending_after_thermal_step(o.heat, carry_t, o.heat_pending, o.cpl_q, th.ext_heat(i), o.cpl_dt);
            }
        }
        let target = ((t0 + dt) / self.dt).round().max(0.0) as u64;
        let nsteps = target.saturating_sub(self.steps);
        if self.should_defer_batch(sim, t0, dt, nsteps, field) {
            self.batch_dt_acc += dt;
            self.batch_steps_skipped += 1;
            let rho = self.rho;
            for o in self.objs.iter_mut() {
                if let Some(r) = o.rotor.as_mut() {
                    if let Some((sid, _)) = r.shaft {
                        let s = sim.shaft_get(sid);
                        r.angle = s[0];
                        r.omega = s[1];
                    }
                } else if norm(o.g) > 0.0 {
                    o.apply_loads(sim, rho).map_err(ctx)?;
                }
                if o.heat != HeatMode::None {
                    o.cpl_dt = dt;
                }
            }
            return Ok(None);
        }
        let dt_exch = self.batch_dt_acc + dt;
        let t0_exch = t0 - self.batch_dt_acc;
        self.batch_dt_acc = 0.0;
        self.batch_steps_skipped = 0;

        self.step_dt = dt_exch;
        let _ = self.place_inner(sim, thermal.as_deref(), t0, None, self.vol.is_some() && field).map_err(ctx)?;
        self.record_rotor_omegas();
        // a box that follows an accelerating body is not an inertial frame: the fluid gets the fictitious force −ρ·a
        if self.gforce
            && let Some((b, _)) = self.follow
        {
            let s = sim.body_get(b);
            let mut gf = scale([s[13], s[14], s[15]], -self.dt * self.dt / self.dx);
            if !self.dim3 {
                gf[2] = 0.0;
            }
            if gf.iter().all(|x| x.is_finite()) && norm(sub(gf, self.last_gf)) > 1e-9 {
                self.queue_cmd(&format!("GFORCE {:e} {:e} {:e}", gf[0], gf[1], gf[2]), None, T_CMD).map_err(ctx)?;
                self.last_gf = gf;
            }
        }
        // far field seen in the box frame
        let u_world = scale(self.dir, self.u_inf.eval(t0 + dt));
        let mut ff = scale(sub(u_world, self.v_frame), self.dt / self.dx);
        if !self.dim3 {
            ff[2] = 0.0;
        }
        let mut ff_changed = false;
        if self.has_ff && norm(sub(ff, self.last_ff)) > 1e-7 {
            self.queue_cmd(&format!("FARFIELD {:e} {:e} {:e}", ff[0], ff[1], ff[2]), None, T_CMD).map_err(ctx)?;
            self.last_ff = ff;
            ff_changed = true;
        }
        if self.frozen_flow_after > 0.0 && !self.frozen_active && t0 + 1e-12 >= self.frozen_flow_after {
            self.queue_cmd("FROZEN_FLOW 1", None, T_CMD).map_err(ctx)?;
            self.frozen_active = true;
            self.warnings.push(format!(
                "{}: froze momentum LBM at t = {} s (FROZEN_FLOW 1); advancing thermal, scalar, and reaction fields on steady velocity field",
                self.comp,
                fmt(t0),
            ));
        }
        self.sources(thermal.as_deref(), gas, t0_exch, dt_exch, dt, nsteps).map_err(ctx)?;
        // Auto-unfreeze: if an inlet/boundary changed or a body started moving while
        // auto-frozen, immediately issue `FROZEN_FLOW 0` to resume full momentum LBM.
        let inlet_changed = self.auto_freeze_prev.as_ref().is_some_and(|(_, _, _, prev_mdot)| {
            self.inlets.iter().enumerate().any(|(i, inl)| {
                inl.momentum
                    && prev_mdot.get(i).is_some_and(|&pm| {
                        (inl.mdot - pm).abs() > 1e-4 * inl.mdot.abs().max(pm.abs()).max(1e-12)
                    })
            })
        });
        let moving_now = self.has_moving_body();
        if self.auto_frozen && (ff_changed || inlet_changed || moving_now) {
            self.queue_cmd("FROZEN_FLOW 0", None, T_CMD).map_err(ctx)?;
            self.frozen_active = false;
            self.auto_frozen = false;
            self.auto_freeze_streak = 0;
            self.auto_freeze_prev = None;
            self.warnings.push(format!(
                "{}: resumed momentum LBM at t = {} s (FROZEN_FLOW 0) after boundary/inlet or moving-body change",
                self.comp,
                fmt(t0),
            ));
        } else if ff_changed || inlet_changed || moving_now {
            self.auto_freeze_streak = 0;
        }
        if nsteps == 0 && !field {
            self.drain_pipelined_replies(T_CMD).map_err(ctx)?;
            // buoyancy acts from the start, also before the first lattice step
            let rho = self.rho;
            for o in self.objs.iter_mut().filter(|o| o.rotor.is_none() && norm(o.g) > 0.0) {
                o.apply_loads(sim, rho).map_err(ctx)?;
            }
            let (nu, g_dom, dx) = (self.nu, self.g_dom, self.dx);
            for cl in self.clouds.iter_mut() {
                compute_and_apply_cloud_drag(cl, sim, nu, rho, g_dom, dx, dt);
            }
            // no lattice heat in this step: a resolved wall's node pays only its debt, a correlation body keeps its
            // coupling (what it gives waits for the next call)
            for o in self.objs.iter_mut().filter(|o| o.heat != HeatMode::None) {
                if o.heat == HeatMode::Resolved {
                    if let (Some(i), Some(th)) = (o.heat_ext, thermal.as_deref_mut()) {
                        th.ext_set(i, 0.0, o.t_wall, o.heat_pending / dt);
                    }
                    o.cpl_q = 0.0;
                }
                o.cpl_dt = dt;
            }
            return Ok(None);
        }
        let revox_eff = self.effective_revox();
        let step_cmd = format!("STEP {nsteps} {revox_eff} {}", field as i32);
        if external_permit {
            self.helper.send_async_with_external_permit(&step_cmd).map_err(ctx)?;
        } else {
            self.helper.send_async(&step_cmd).map_err(ctx)?;
        }
        Ok(Some((nsteps, u_world, t0_exch, dt_exch, dt)))
    }

    /// Monitors steady-flow convergence on eligible thermal/species/reaction/1-way-particle domains
    /// and issues `FROZEN_FLOW 1` once velocity and forces remain stationary within `1e-4` for 5
    /// exchanges where `umax` was freshly evaluated (or objects/probes were updated).
    fn update_auto_freeze(&mut self, t0: f64, dt: f64, nsteps: u64, umax_fresh: bool) -> Result<(), String> {
        if nsteps > 0 && !self.frozen_active && self.auto_freeze_eligible() && !self.has_moving_body() {
            if !umax_fresh && self.objs.is_empty() && self.probes.is_empty() {
                return Ok(());
            }
            let name = self.comp.clone();
            let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
            let driven = (self.has_ff && norm(self.u_rel) > 1e-9) || self.inlets.iter().any(|i| i.momentum && i.mdot > 1e-12);
            let cur_obj_f: Vec<V3> = self.objs.iter().map(|o| o.f).collect();
            let cur_probe_u: Vec<V3> = self.probes.iter().map(|p| [p.vals[0], p.vals[1], p.vals[2]]).collect();
            let cur_inlet_m: Vec<f64> = self.inlets.iter().map(|i| i.mdot).collect();
            let flow_ready = !driven || (self.steps >= 10 && self.umax >= 1e-6 * self.viz.u_ref.max(1e-3));
            let past_ramp = t0 + 1e-12 >= self.ramp_t;
            if flow_ready
                && past_ramp
                && let Some((prev_umax, prev_f, prev_u, _)) = self.auto_freeze_prev.as_ref()
                && prev_f.len() == cur_obj_f.len()
                && prev_u.len() == cur_probe_u.len()
            {
                let u_ref_scale = self.viz.u_ref.max(1e-3);
                let mut rel_diff = (self.umax - *prev_umax).abs() / self.umax.max(*prev_umax).max(1e-6 * u_ref_scale);
                for (o, pf) in self.objs.iter().zip(prev_f) {
                    let f_floor = 1e-9 * self.rho * u_ref_scale * u_ref_scale * o.a_ref.max(self.dx * self.dx);
                    let f_den = norm(o.f).max(norm(*pf)).max(f_floor).max(1e-15);
                    rel_diff = rel_diff.max(norm(sub(o.f, *pf)) / f_den);
                }
                for (p, pu) in self.probes.iter().zip(prev_u) {
                    let u_now = [p.vals[0], p.vals[1], p.vals[2]];
                    let p_den = norm(u_now).max(norm(*pu)).max(1e-6 * u_ref_scale);
                    rel_diff = rel_diff.max(norm(sub(u_now, *pu)) / p_den);
                }
                if rel_diff.is_finite() && rel_diff < 1e-4 {
                    self.auto_freeze_streak += 1;
                } else {
                    self.auto_freeze_streak = 0;
                }
                if self.auto_freeze_streak >= 5 {
                    self.helper.call("FROZEN_FLOW 1", None, T_CMD).map_err(ctx)?;
                    self.frozen_active = true;
                    self.auto_frozen = true;
                    if !self.auto_freeze_logged {
                        self.auto_freeze_logged = true;
                        self.warnings.push(format!(
                            "{}: auto-froze momentum LBM at t = {} s (FROZEN_FLOW 1, steady flow residual < 1e-4 for 5 exchanges); advancing thermal/scalar/reaction/particle fields on steady velocity field",
                            self.comp,
                            fmt(t0 + dt),
                        ));
                    }
                }
            } else {
                self.auto_freeze_streak = 0;
            }
            self.auto_freeze_prev = Some((self.umax, cur_obj_f, cur_probe_u, cur_inlet_m));
        }
        Ok(())
    }

    /// Collects pipelined pre-`STEP` replies and the in-flight `STEP` reply, updates loads/fields,
    /// and updates the steady-flow auto-freeze monitor.
    #[allow(clippy::too_many_arguments)]
    fn finish_sync_step(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&mut crate::thermal_net::Runtime>,
        t0_exch: f64,
        dt_exch: f64,
        dt_study: f64,
        nsteps: u64,
        field: bool,
        u_world: V3,
        g: V3,
    ) -> Result<(), String> {
        let name = self.comp.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        let (pre, r) = self.helper.recv_async_draining(T_STEP).map_err(ctx)?;
        self.apply_pipelined_replies(&pre);
        let umax_fresh = !self.frozen_active && (field || self.step_calls < 4 || (self.step_calls % 8 == 0));
        self.process_step_reply(sim, thermal, r, t0_exch, dt_exch, dt_study, nsteps, field, u_world, g, false, None)?;
        self.update_auto_freeze(t0_exch, dt_exch, nsteps, umax_fresh)?;
        Ok(())
    }

    /// One study step from `t0` over `dt`: poses at t0, the lattice over the step, loads and heat flows.
    fn step(&mut self, sim: &mut Sim, mut thermal: Option<&mut crate::thermal_net::Runtime>, gas: Option<&mut crate::gas::link::GasRt>, t0: f64, dt: f64, field: bool, g: V3) -> Result<(), String> {
        if let Some((nsteps, u_world, t0_exch, dt_exch, dt_study)) = self.begin_sync_step(sim, thermal.as_deref_mut(), gas, t0, dt, field, false)? {
            self.finish_sync_step(sim, thermal, t0_exch, dt_exch, dt_study, nsteps, field, u_world, g)?;
        }
        Ok(())
    }

    /// Snapshot of domain flags determining staggered async CPU-Chrono / GPU-LBM eligibility.
    fn async_eligibility(&self) -> DomainAsyncEligibility {
        let max_applied_r0 = self
            .objs
            .iter()
            .filter(|o| o.apply)
            .map(|o| o.r0)
            .fold(0.0_f64, f64::max);
        DomainAsyncEligibility {
            free_surface: self.free_surface,
            thermal: self.thermal,
            passive: self.passive,
            has_species: self.sp.is_some(),
            has_reactions: self.react.is_some(),
            has_inlets: !self.inlets.is_empty(),
            has_gas_inlets: self.inlets.iter().any(|i| i.gas),
            has_flex: self.objs.iter().any(|o| o.flex.is_some()),
            has_ext_thermal: self.objs.iter().any(|o| o.heat_ext.is_some()),
            max_applied_r0,
        }
    }

    /// Prepares predicted poses, boundary updates, thermal/heat sources, frozen-flow transitions,
    /// and probes for an asynchronous `STEP` command (CPU-Chrono / GPU-LBM pipelining), returning
    /// `(nsteps, revox_eff, u_world, pred_vel, t0_exch, dt_exch)`.
    ///
    /// When `thermal` is supplied (RT fast mode with explicit 1-step thermal wall-temperature hold),
    /// reconciles `heat_pending` flux debt from the prior step and holds `ext_temp(i)` constant
    /// over the overlapped macro step so total energy across the fluid-thermal port is conserved.
    fn prepare_async_step(
        &mut self,
        sim: &mut Sim,
        thermal: Option<&crate::thermal_net::Runtime>,
        t0: f64,
        dt: f64,
        field: bool,
    ) -> Result<(u64, usize, V3, Vec<(V3, V3)>, f64, f64), String> {
        let name = self.comp.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        let ramp_t = self.ramp_t;
        for o in self.objs.iter_mut() {
            if let Some(r) = o.rotor.as_mut()
                && r.shaft.is_none()
            {
                let om1 = r.rpm.eval(t0) * PI / 30.0 * startup_ramp(t0, ramp_t);
                r.angle += 0.5 * (r.omega + om1) * dt;
            }
        }
        if let Some(th) = thermal {
            let carry_t = self.has_t();
            for o in self.objs.iter_mut() {
                let Some(i) = o.heat_ext else { continue };
                o.heat_pending = heat_pending_after_thermal_step(o.heat, carry_t, o.heat_pending, o.cpl_q, th.ext_heat(i), o.cpl_dt);
            }
        }
        let dt_exch = self.batch_dt_acc + dt;
        let t0_exch = t0 - self.batch_dt_acc;
        self.batch_dt_acc = 0.0;
        self.batch_steps_skipped = 0;

        self.step_dt = dt_exch;
        let pred_vel = self.place_inner(sim, thermal, t0, Some(dt_exch), self.vol.is_some() && field).map_err(ctx)?;
        self.record_rotor_omegas();
        if self.gforce
            && let Some((b, _)) = self.follow
        {
            let s = sim.body_get(b);
            let mut gf = scale([s[13], s[14], s[15]], -self.dt * self.dt / self.dx);
            if !self.dim3 {
                gf[2] = 0.0;
            }
            if gf.iter().all(|x| x.is_finite()) && norm(sub(gf, self.last_gf)) > 1e-9 {
                self.queue_cmd(&format!("GFORCE {:e} {:e} {:e}", gf[0], gf[1], gf[2]), None, T_CMD).map_err(ctx)?;
                self.last_gf = gf;
            }
        }
        let u_world = scale(self.dir, self.u_inf.eval(t0 + dt));
        let mut ff = scale(sub(u_world, self.v_frame), self.dt / self.dx);
        if !self.dim3 {
            ff[2] = 0.0;
        }
        let mut ff_changed = false;
        if self.has_ff && norm(sub(ff, self.last_ff)) > 1e-7 {
            self.queue_cmd(&format!("FARFIELD {:e} {:e} {:e}", ff[0], ff[1], ff[2]), None, T_CMD).map_err(ctx)?;
            self.last_ff = ff;
            ff_changed = true;
        }
        let target = ((t0 + dt) / self.dt).round().max(0.0) as u64;
        let nsteps = target.saturating_sub(self.steps);
        if self.frozen_flow_after > 0.0 && !self.frozen_active && t0 + 1e-12 >= self.frozen_flow_after {
            self.queue_cmd("FROZEN_FLOW 1", None, T_CMD).map_err(ctx)?;
            self.frozen_active = true;
            self.warnings.push(format!(
                "{}: froze momentum LBM at t = {} s (FROZEN_FLOW 1); advancing thermal, scalar, and reaction fields on steady velocity field",
                self.comp,
                fmt(t0),
            ));
        }
        // Deposit prescribed-inlet and correlation heat (`QWALL` / `SOURCE`) for unwired bodies
        // (and 1-step ZOH external-thermal correlation bodies when `thermal` is supplied in RT mode).
        self.sources(thermal, None, t0_exch, dt_exch, dt, nsteps).map_err(ctx)?;
        let inlet_changed = self.auto_freeze_prev.as_ref().is_some_and(|(_, _, _, prev_mdot)| {
            self.inlets.iter().enumerate().any(|(i, inl)| {
                inl.momentum
                    && prev_mdot.get(i).is_some_and(|&pm| {
                        (inl.mdot - pm).abs() > 1e-4 * inl.mdot.abs().max(pm.abs()).max(1e-12)
                    })
            })
        });
        let moving_now = self.has_moving_body();
        if self.auto_frozen && (ff_changed || inlet_changed || moving_now) {
            self.queue_cmd("FROZEN_FLOW 0", None, T_CMD).map_err(ctx)?;
            self.frozen_active = false;
            self.auto_frozen = false;
            self.auto_freeze_streak = 0;
            self.auto_freeze_prev = None;
            self.warnings.push(format!(
                "{}: resumed momentum LBM at t = {} s (FROZEN_FLOW 0) after boundary/inlet or moving-body change",
                self.comp,
                fmt(t0),
            ));
        } else if ff_changed || inlet_changed || moving_now {
            self.auto_freeze_streak = 0;
        }
        let revox_eff = self.effective_revox();
        Ok((nsteps, revox_eff, u_world, pred_vel, t0_exch, dt_exch))
    }

    /// Processes a completed `STEP` reply block for both synchronous `step` and asynchronous
    /// `finish_async_step`: validates finiteness, updates forces/torques, Robin drag impedance,
    /// Chrono loads, probes, particle clouds (with spatial-gradient Taylor tensors), and fields.
    #[allow(clippy::too_many_arguments)]
    fn process_step_reply(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        r: Reply,
        t0: f64,
        dt: f64,
        dt_study: f64,
        nsteps: u64,
        field: bool,
        u_world: V3,
        g: V3,
        is_async: bool,
        pred_vel: Option<&[(V3, V3)]>,
    ) -> Result<(), String> {
        let name = self.comp.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        let had_prev_steps = self.steps > 0;
        self.steps += nsteps;
        self.step_calls += 1;
        if let Some(f) = r.first("STEP") {
            let ul = f.get(1).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            if !ul.is_finite() {
                return Err(ctx(format!("the lattice diverged at t = {} s (non-finite flow velocity): use more cells, a smaller lattice velocity or a larger 'Reference speed' (the flow was faster than expected), or a smaller Run Setup step for moving bodies", fmt(t0 + dt))));
            }
            // beyond the lattice speed of sound the distribution functions are garbage and its loads would blow up the
            // coupled structures a few steps later (non-finite poses): stop at the cause
            if ul > LATTICE_SOUND_SPEED {
                return Err(ctx(format!(
                    "the lattice diverged at t = {} s (flow speed {} m/s = {} lattice units, above the lattice speed of sound 0.577): the flow is much faster than the 'Reference speed' of {} m/s (a time-varying free stream, a body that left the box or folded onto a solid), or the relaxation time is too close to 1/2: use more cells, a larger 'Reference speed', a smaller lattice velocity or a smaller Run Setup step",
                    fmt(t0 + dt),
                    fmt(ul * self.dx / self.dt),
                    fmt(ul),
                    fmt(self.viz.u_ref)
                )));
            }
            if ul > 0.3 && !self.fast_warned {
                self.fast_warned = true;
                self.warnings.push(format!(
                    "{}: Warning: the flow reached {} m/s at t = {} s, lattice velocity {} (> 0.3, Mach {} on the lattice): compressibility errors grow and the lattice may diverge; raise 'Reference speed' to at least {} m/s",
                    self.comp,
                    fmt(ul * self.dx / self.dt),
                    fmt(t0 + dt),
                    fmt(ul),
                    fmt(ul * 3f64.sqrt()),
                    fmt(ul * self.dx / self.dt)
                ));
            }
            self.umax = ul * self.dx / self.dt;
            self.mlups = f.get(2).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            if self.mlups > 0.0 && nsteps > 0 {
                let cells = (self.n[0] as f64) * (self.n[1] as f64) * (self.n[2] as f64);
                self.gpu_busy_secs += (cells * (nsteps as f64)) / (self.mlups * 1e6);
            }
        }
        // nothing non-finite may reach Chrono or the thermal network
        let bad = |tag: &str| r.all(tag).iter().any(|f| f.iter().skip(1).any(|x| x.parse::<f64>().map(|v| !v.is_finite()).unwrap_or(false)));
        let bad_trange = r.all("TRANGE").iter().any(|f| f.iter().any(|x| x.parse::<f64>().map(|v| !v.is_finite()).unwrap_or(false)));
        let bad_fs = r.all("FS").iter().any(|f| f.iter().any(|x| x.parse::<f64>().map(|v| !v.is_finite()).unwrap_or(false)));
        if bad("F") || bad("IBMT") || bad("IBMP") || bad("P") || bad_trange || bad_fs {
            return Err(ctx(format!("the lattice diverged at t = {} s (non-finite loads or probe values): use more cells, a smaller lattice velocity, a smaller Run Setup step or the strong coupling ('Coupling iterations' > 1 on the domain) for light bodies", fmt(t0 + dt))));
        }
        // scales
        let (dx, dtl, rho) = (self.dx, self.dt, self.rho);
        let depth = if self.dim3 { 1.0 } else { self.span / dx };
        let (fs, ts) = lattice_load_scales(rho, dx, dtl, self.span, self.dim3);
        // heat: the energy the fixed-temperature cells give the fluid per LBM step (temperature × cell volume; the helper's
        // mean over every LBM step of the call), as a power over the lattice time of the call. The thermal node gets the
        // energy of the call over the study step instead (× nsteps·Δt_LBM/Δt, the heat block below): the lattice time of a
        // call differs from the study step by the rounding of the step count, and the energy is what must match
        let qs = self.units().1 / dtl;
        // heat content of the fluid relative to T0 (thermal lattice, field frames)
        if let Some(v) = r.first("HEAT").and_then(|f| f.first().and_then(|x| x.parse::<f64>().ok())) {
            self.heat_fluid = Some(v * self.units().1);
        }
        if self.free_surface
            && let Some(f) = r.first("FS")
        {
            let vol_lat = f.first().and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            let mass_lat = f.get(1).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            let area_lat = f.get(2).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
            let m_unit = self.units().0;
            self.fs_vol = vol_lat * (m_unit / self.rho);
            self.fs_mass = mass_lat * m_unit;
            self.fs_iface = area_lat;
        }
        let us = dx / dtl;
        let ps = rho * us * us / 3.0;
        // samples
        let mut sampled = vec![[rho, 0.0, 0.0, 0.0, self.t0]; self.samples.len()];
        let n_sp = self.sp.as_ref().map_or(0, |s| s.names.len());
        let mut sampled_y = vec![vec![0.0; n_sp]; self.samples.len()];
        for f in r.all("P") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect();
            if v.len() >= 6 && (v[0] as usize) < sampled.len() {
                let u = add(scale([v[2], v[3], v[4]], us), self.v_frame);
                sampled[v[0] as usize] = [ps * (v[1] - 1.0), u[0], u[1], u[2], self.t0 + (v[5] - 1.0) * self.t_span];
                // species mass fractions follow (with transported species)
                if v.len() >= 6 + n_sp {
                    sampled_y[v[0] as usize] = v[6..6 + n_sp].to_vec();
                }
            }
        }
        self.sampled = sampled;
        self.sampled_y = sampled_y;
        // what the transported scalars gave through the far-field faces over the call: species [kg/s], heat [W]
        if let Some(f) = r.first("SCAL") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(0.0)).collect();
            let (m_unit, e_unit) = self.units();
            let span_t = (nsteps as f64 * dtl).max(1e-30);
            self.sc_sub = v.first().copied().unwrap_or(0.0);
            self.sc_out = v.iter().skip(1).enumerate().map(|(k, x)| x * if k < n_sp { m_unit } else { e_unit } / span_t).collect();
        }
        if let Some(f) = r.first("SCALIN") {
            let (m_unit, e_unit) = self.units();
            let span_t = (nsteps as f64 * dtl).max(1e-30);
            self.sc_in = f.iter().map(|x| x.parse::<f64>().unwrap_or(0.0)).enumerate().map(|(k, x)| x * if k < n_sp { m_unit } else { e_unit } / span_t).collect();
        }
        // what the reactions burned over the call: fuel [kg/s] and the heat of reaction [W]; the fuel fed through the
        // far-field faces and the inlets
        if let (Some(rc), Some(f)) = (self.react.as_mut(), r.first("CHEM")) {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(0.0)).collect();
            let m_unit = self.rho * dx.powi(3) * depth;
            let span_t = (nsteps as f64 * dtl).max(1e-30);
            rc.sub = v.first().copied().unwrap_or(0.0);
            rc.q = 0.0;
            for (q, st) in rc.tab.steps.iter().enumerate() {
                let b = v.get(1 + q).copied().unwrap_or(0.0) * m_unit / span_t;
                rc.burned[q] = b;
                rc.q += st.q * b;
                let inlets: f64 = self.inlets.iter().map(|i| i.mdot * self.sp.as_ref().and_then(|s| i.y_now.get(s.idx[st.i_f]).copied()).unwrap_or(0.0)).sum();
                rc.fed[q] = self.sc_in.get(st.i_f).copied().unwrap_or(0.0) + inlets;
            }
        }
        // forces
        let mut fmap: HashMap<u8, [f64; 7]> = HashMap::new();
        for f in r.all("F") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(0.0)).collect();
            if v.len() >= 8 {
                fmap.insert(v[0] as u8, [v[1], v[2], v[3], v[4], v[5], v[6], v[7]]);
            }
        }
        // a voxelized object without a cell of its own inside the box (a slab in a wall layer, or thinner than a cell) has
        // exactly no force. An object in fluid that is still at rest around it has none either (no flow, uniform
        // temperature: e.g. a body heated by the correlation, whose heat reaches the fluid one step later, while the plume
        // of another body already moves the fluid): the check waits until the fluid has moved for as many LBM steps as a
        // disturbance at the lattice velocity takes to cross the box, and warns about the objects that never had a force
        if nsteps > 0 && !self.zero_checked {
            for (id, v) in fmap.iter() {
                if v[..6].iter().any(|x| *x != 0.0) && !self.zero_seen.contains(id) {
                    self.zero_seen.push(*id);
                }
            }
            if self.zero_from.is_none() && self.umax > 0.01 * self.viz.u_ref {
                self.zero_from = Some(self.steps);
            }
        }
        let n_cross = (self.n[0].max(self.n[1]).max(self.n[2]) as f64 / (self.viz.u_ref * self.dt / self.dx).max(1e-3)) as u64;
        if nsteps > 0 && !self.zero_checked && self.zero_from.is_some_and(|s0| self.steps >= s0 + n_cross) {
            self.zero_checked = true;
            for o in self.objs.iter().filter(|o| o.ibm.is_none() && o.rotor.as_ref().is_none_or(|r| r.act.is_none())) {
                if fmap.contains_key(&o.id) && !self.zero_seen.contains(&o.id) {
                    self.warnings.push(format!(
                        "{}: Warning: {} has no lattice cell of its own inside the box (it lies within a face layer of the box, or is thinner than a cell): the fluid exerts no force on it; move it into the box or refine the lattice",
                        self.comp, o.comp
                    ));
                }
            }
        }
        // immersed boundary marker sets: totals (force, torque about the moving reference point) and marker forces
        let mut ibmt: HashMap<u8, [f64; 6]> = HashMap::new();
        for f in r.all("IBMT") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(0.0)).collect();
            if v.len() >= 7 {
                ibmt.insert(v[0] as u8, [v[1], v[2], v[3], v[4], v[5], v[6]]);
            }
        }
        // enclosed fluid of closed marker sets: volume, momentum and angular momentum at the start and the end of the call
        let mut ibmp: HashMap<u8, [f64; 13]> = HashMap::new();
        for f in r.all("IBMP") {
            let v: Vec<f64> = f.iter().map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect();
            if v.len() >= 14 && v.iter().all(|x| x.is_finite()) {
                ibmp.insert(v[0] as u8, std::array::from_fn(|k| v[k + 1]));
            }
        }
        let ibmf: HashMap<u8, Vec<f32>> = r.ibm.iter().filter_map(|(f, b)| Some((f.first()?.parse::<u8>().ok()?, helper::f32s(b)))).collect();
        if ibmf.values().any(|v| v.iter().any(|x| !x.is_finite())) {
            return Err(ctx(format!("the lattice diverged at t = {} s (non-finite immersed boundary loads): use the strong coupling ('Coupling iterations' 4–8 on the domain), a smaller Run Setup step or more cells", fmt(t0 + dt))));
        }
        // the target far field: the lattice reaches it at the end of the startup ramp (coefficients stay normalized by
        // the free stream asked for, so they rise smoothly from zero during the ramp)
        let u_rel = sub(u_world, self.v_frame);
        self.u_rel = u_rel;
        let u_mag = norm(u_rel);
        let flow_dir = if u_mag > 1e-9 { scale(u_rel, 1.0 / u_mag) } else { self.dir };
        let up = if norm(g) > 0.0 { unit(scale(g, -1.0)) } else { [0.0, 0.0, 1.0] };
        let lift_dir = if self.dim3 { unit(sub(up, scale(flow_dir, dot(up, flow_dir)))) } else { [-flow_dir[1], flow_dir[0], 0.0] };
        let pr = self.nu * self.rho * self.cp / self.k;
        let alpha = self.k / (self.rho * self.cp);
        // bounding spheres of the objects (approach-flow samples inside them may be solid)
        // (actuator disks are not solid)
        let others: Vec<(u8, V3, f64)> = self.objs.iter().map(|o| (o.id, o.c, if o.rotor.as_ref().is_some_and(|r| r.act.is_some()) { 0.0 } else { o.reach })).collect();
        // the helper reports the mean force over the LBM steps of the call, which span nsteps·Δt_LBM, not the study step:
        // a re-voxelized moving object gets impulses at its re-placements, so its mean force differs strongly between calls
        // of 4 and 5 steps, and holding it over the study step would bias the momentum it receives (by +6 % for a cylinder
        // re-voxelized every 4 steps at 4.8 LBM steps per study step). Its load is the lattice impulse of the call spread
        // over the study step instead. The markers of the immersed boundary objects take the same form, so that the
        // structure gets exactly the momentum the lattice lost (momentum telescopes across calls). (Steps shorter than an
        // LBM step keep the held mean.)
        let k_mom = impulse_scale_factor(nsteps, dtl, dt);
        let vf = self.v_frame;
        // reference temperature and thermal flag, read before the objects are borrowed (`t0` stays the step start time)
        let (has_t, temp_ref) = (self.has_t(), self.t0);
        // the temperatures the fluid can reach: between T0, the walls of the heated objects and the inlet gas. The approach
        // temperature of a body is clamped to them: the one-cell layer that takes the correlation heat of a body on a coarse
        // lattice can be hotter than its wall (and a cooling body's layer colder than the fluid), which a body downstream
        // must not take as its approach flow
        let (t_lo, t_hi) = self
            .objs
            .iter()
            .filter(|o| o.heat != HeatMode::None)
            .map(|o| o.t_wall)
            .chain(self.inlets.iter().filter(|i| i.mdot > 0.0).map(|i| i.t_eq))
            .fold((self.t0, self.t0), |(lo, hi), t| (lo.min(t), hi.max(t)));
        let u_ff_world = add(self.u_rel, self.v_frame);
        let dim3 = self.dim3;
        for (oi, o) in self.objs.iter_mut().enumerate() {
            if let Some(r) = o.rotor.as_mut()
                && let Some(a) = r.act.as_mut() {
                // blade element theory with the inflow the lattice has at the disk
                let axis = qrot(qmul(o.body_q, o.q_off), [0.0, 0.0, 1.0]);
                let spin = scale(axis, r.sense);
                let (e1, e2) = perp(axis);
                let nb = a.r.len();
                let rt = a.r[nb - 1] + 0.5 * a.dr[nb - 1];
                let (mut t_sum, mut tau, mut vin, mut a_sum) = (0.0, 0.0, 0.0, 0.0);
                for i in 0..nb {
                    let ri = a.r[i];
                    let (mut ua, mut ut, mut cnt) = (0.0, 0.0, 0.0);
                    for k in 0..a.n_az {
                        let Some(sm) = self.sampled.get(a.s0 + i * a.n_az + k) else { continue };
                        let th = 2.0 * PI * k as f64 / a.n_az as f64;
                        let eth = cross(spin, add(scale(e1, th.cos()), scale(e2, th.sin())));
                        let u = sub([sm[1], sm[2], sm[3]], o.v);
                        ua += dot(u, axis);
                        ut += dot(u, eth);
                        cnt += 1.0;
                    }
                    if cnt > 0.0 {
                        ua /= cnt;
                        ut /= cnt;
                    }
                    // inflow through the disk (against the thrust) and the blade speed relative to the swirl
                    let v_a = -ua;
                    let (thr, ft) = actuator_annulus_loads(ri, a.dr[i], rt, a.chord[i], a.beta[i], r.blades, self.rho, r.omega, ua, ut);
                    // under-relaxed: the lattice answers the loads one exchange later
                    a.thrust[i] = 0.5 * (a.thrust[i] + thr);
                    a.ftan[i] = 0.5 * (a.ftan[i] + ft);
                    t_sum += a.thrust[i];
                    tau += a.ftan[i] * ri;
                    // area-weighted mean inflow
                    vin += v_a * ri * a.dr[i];
                    a_sum += ri * a.dr[i];
                }
                a.v_in = vin / a_sum.max(1e-30);
                o.f = scale(axis, t_sum);
                o.tq = scale(spin, tau);
            }
            if let Some(v) = fmap.get(&o.id) {
                let km = if o.ibm.is_none() && (norm(sub(o.v, vf)) > 0.0 || norm(o.w) > 0.0) { k_mom } else { 1.0 };
                (o.f, o.tq) = scale_lattice_wrench([v[0], v[1], v[2], v[3], v[4], v[5]], fs, ts, km, self.dim3);
                o.q_heat = v[6] * qs;
            }
            let mut ib_corr = ([0.0; 3], [0.0; 3]);
            if let Some(ib) = o.ibm.as_mut() {
                // impulse form as for re-voxelized objects (k_mom): the structure gets exactly the momentum the markers
                // gave the lattice in the call, which a mean force held over the study step does not when the calls
                // alternate between n and n + 1 LBM steps
                if let Some(v) = ibmt.get(&o.id) {
                    (o.f, o.tq) = scale_lattice_wrench(*v, fs, ts, k_mom, self.dim3);
                }
                if let Some(mf) = ibmf.get(&o.id)
                    && mf.len() == 5 * ib.m.len() {
                    // marker forces come in the frame of the upload (material directions): turned on by half the
                    // study step, the mean orientation of the structure during the coming Chrono step
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for k in 0..ib.m.len() {
                        ib.force[k] = ibm_marker_force_si([mf[5 * k] as f64, mf[5 * k + 1] as f64, mf[5 * k + 2] as f64], fs, k_mom, o.w, dt, self.dim3);
                        // surface pressure from the probes off the surface (shells: + side minus − side)
                        ib.press_m[k] = ibm_marker_pressure_pa(mf[5 * k + 3] as f64, mf[5 * k + 4] as f64, ib.m.normal[k], ib.mode & 2 != 0, ps);
                        if ib.press_m[k].is_finite() {
                            lo = lo.min(ib.press_m[k]);
                            hi = hi.max(ib.press_m[k]);
                        }
                    }
                    ib.p_range = if lo <= hi { (lo, hi) } else { (0.0, 0.0) };
                }
                // the markers also accelerate the fluid enclosed by a closed surface with the body: its momentum change
                // belongs to the load of the structure (Kempe & Fröhlich 2012). The change since the end of the
                // previous call (coupling::enclosed_impulse), so that the momentum of the structure and the outer fluid
                // holds exactly, spread over the study step (Δt ≥ Δt_LBM, as k_mom) or over the LBM steps of the call
                // (held mean). Strong coupling: RESTORE returns the previous values
                if ib.mode & 4 != 0 {
                    if nsteps == 0 {
                        // no lattice step (field output of a study step shorter than an LBM step): the held load stays
                        // (f_enc, t_enc), the enclosed fluid of the new pose is taken at the next call with steps
                    } else if let Some(e) = ibmp.get(&o.id) {
                        let n = nsteps as f64;
                        let (jp, jl) = coupling::enclosed_impulse(&mut ib.enc_prev, e, ib.up.0, ib.up.1, n);
                        // lattice impulse → load over the study step [N, N·m]
                        let k_imp = if dt >= dtl { dtl / dt } else { 1.0 / n };
                        ib.f_enc = scale(jp, fs * k_imp);
                        ib.t_enc = scale(jl, ts * k_imp);
                        if !self.dim3 {
                            ib.f_enc[2] = 0.0;
                            ib.t_enc = [0.0, 0.0, ib.t_enc[2]];
                        }
                    } else {
                        // not measured in this call: the next measurement takes the whole change since enc_prev
                        (ib.f_enc, ib.t_enc) = ([0.0; 3], [0.0; 3]);
                    }
                    let (fc, tc) = (ib.f_enc, ib.t_enc);
                    o.f = add(o.f, fc);
                    o.tq = add(o.tq, tc);
                    ib_corr = (fc, tc);
                } else {
                    ib.f_enc = [0.0; 3];
                    // older helper: the momentum rate ρ_f·d/dt ∫u dV from the rigid motion of the reference point
                    let (a, al) = match ib.prev {
                        Some((v0, w0)) if dt > 0.0 => (scale(sub(o.v, v0), 1.0 / dt), scale(sub(o.w, w0), 1.0 / dt)),
                        _ => ([0.0; 3], [0.0; 3]),
                    };
                    ib.prev = Some((o.v, o.w));
                    if let Some((vv, cl, jl)) = ib.vol {
                        let (fc, tc) = enclosed_fluid_rigid_wrench(vv, cl, jl, o.q, a, al, o.w, rho, self.dim3);
                        o.f = add(o.f, fc);
                        o.tq = add(o.tq, tc);
                        ib_corr = (fc, tc);
                        ib.f_enc = fc;
                    }
                }
            }
            // nodal loads of an FE part: the marker forces (detailed) or the resultant spread over the nodes
            if let Some(fx) = o.flex.as_mut() {
                let (target, torque) = match &o.ibm {
                    Some(ib) => {
                        let mut f = fx.gather(&ib.m, &ib.force);
                        for (a, b) in f.iter_mut().zip(fx.distribute(ib_corr.0, ib_corr.1)) {
                            *a = add(*a, b);
                        }
                        (f, fx.gather_torque(&ib.m, &ib.force))
                    }
                    None => match o.vof.as_mut() {
                        // wall pressure of the liquid at the faces of the FE solid, mapped to its nodes
                        Some(v) => (v.loads(fx, &self.sampled).map_err(ctx)?, vec![[0.0; 3]; fx.nodes.len()]),
                        None => (fx.distribute(o.f, o.tq), vec![[0.0; 3]; fx.nodes.len()]),
                    },
                };
                for (a, b) in fx.f_nodes.iter_mut().zip(&target) {
                    *a = add(scale(*b, o.relax), scale(*a, 1.0 - o.relax));
                }
                for (a, b) in fx.t_nodes.iter_mut().zip(&torque) {
                    *a = add(scale(*b, o.relax), scale(*a, 1.0 - o.relax));
                }
                if let Some(ib) = o.ibm.as_mut() {
                    ib.press = fx.node_pressure(&ib.m, &ib.press_m);
                }
            }
            o.drag = dot(o.f, flow_dir);
            o.lift = dot(o.f, lift_dir);
            // loads on Chrono
            if let Some(r) = o.rotor.as_mut() {
                if is_async
                    && let Src::Body(b) = o.src
                {
                    let s = sim.body_get(b);
                    o.body_pos = [s[0], s[1], s[2]];
                    o.body_q = [s[3], s[4], s[5], s[6]];
                    let vb = [s[7], s[8], s[9]];
                    let wb = [s[10], s[11], s[12]];
                    o.c = add(o.body_pos, qrot(o.body_q, o.off));
                    o.v = add(vb, cross(wb, sub(o.c, o.body_pos)));
                    o.w = wb;
                }
                if is_async
                    && let Some((sid, _)) = r.shaft
                {
                    let s = sim.shaft_get(sid);
                    r.angle = s[0];
                    r.omega = s[1];
                }
                let axis = qrot(qmul(o.body_q, o.q_off), [0.0, 0.0, 1.0]);
                let split = rotor_load_split(o.f, o.tq, o.c, o.body_pos, o.body_q, o.q_off, r.sense, r.shaft.is_some());
                r.thrust = split.thrust;
                r.torque = split.drive_torque;
                r.side = split.side_force;
                o.f_app = o.f;
                o.tq_app = o.tq;
                if let Some((_, item)) = r.shaft {
                    sim.shaft_torque_set(item, split.shaft_torque);
                }
                if let Some(fns) = o.loads {
                    // with a shaft the torque about the axis goes to the shaft (its drive reacts on its own housing);
                    // with a prescribed speed the (implicit) drive sits on the mount, which takes the whole torque:
                    // the yaw reaction of the rotor
                    for k in 0..3 {
                        sim.function_set_const(fns[k], split.mount_force_local[k]);
                        sim.function_set_const(fns[3 + k], split.mount_torque_local[k]);
                    }
                }
                // tonal noise at the microphone: steady loading and thickness noise of compact rotating blade elements
                // (FW-H, Farassat 1A) at the blade passing harmonics; the microphone lies in the plane of the thrust
                // axis and the horizontal normal to it, at mic_dist from the hub and mic_theta from the axis
                let rot_q = qmul(o.body_q, o.q_off);
                let side = {
                    let s = cross([0.0, 0.0, 1.0], axis);
                    if norm(s) > 1e-6 { unit(s) } else { qrot(rot_q, [1.0, 0.0, 0.0]) }
                };
                let mic = add(o.c, add(scale(axis, r.mic_dist * r.mic_theta.cos()), scale(side, r.mic_dist * r.mic_theta.sin())));
                // the loads are forces on the blades with the tangential one along the positive shaft direction (the
                // blades' sense); the compact source counts it along the actual motion, which a reversed rotor turns
                // against: its drag torque is then −r.torque (the thrust stays a force along the axis)
                let dir = if r.omega < 0.0 { -1.0 } else { 1.0 };
                let elems: Vec<acoustic::Element> = match &r.act {
                    Some(a) => (0..a.r.len()).map(|i| acoustic::Element { r: a.r[i], thrust: a.thrust[i], ftan: dir * a.ftan[i], volume: acoustic::blade_volume(a.chord[i], r.tc, a.dr[i]) }).collect(),
                    None => vec![acoustic::Element { r: 0.8 * r.radius, thrust: r.thrust, ftan: -dir * r.torque / (0.8 * r.radius), volume: r.blade_vol }],
                };
                let rsrc = acoustic::RotorSource {
                    blades: r.blades,
                    hub: o.c,
                    axis,
                    ref_dir: qrot(rot_q, [1.0, 0.0, 0.0]),
                    phase: r.sense * r.angle,
                    spin: if r.sense * r.omega < 0.0 { -1.0 } else { 1.0 },
                    elems,
                    c0: r.c0,
                    rho0: self.rho,
                };
                let p = rsrc.harmonics(r.omega, mic, r.harmonics, r.floor.as_ref());
                // t = 0 of the harmonics is the present blade position: the present pressure is the sum of their real parts
                r.p_sig = acoustic::signal(&p, 0.0);
                r.noise = acoustic::rms(&p);
                r.gutin1 = acoustic::gutin(r.blades, r.omega, r.radius, r.thrust, dir * r.torque, r.mic_dist, r.mic_theta, r.c0, 1)[0];
                r.tonal.record(acoustic::ToneState { t: t0, src: rsrc, omega: r.omega, p, mic, floor: r.floor, p_common: vec![] });
            } else {
                let v_lbm = pred_vel.and_then(|pv| pv.get(oi)).map(|x| x.0).unwrap_or(o.v);
                if is_async
                    && o.flex.is_none()
                    && let Src::Body(b) = o.src
                {
                    let s = sim.body_get(b);
                    o.body_pos = [s[0], s[1], s[2]];
                    o.body_q = [s[3], s[4], s[5], s[6]];
                    let vb = [s[7], s[8], s[9]];
                    let wb = [s[10], s[11], s[12]];
                    o.c = add(o.body_pos, qrot(o.body_q, o.off));
                    o.q = qmul(o.body_q, o.q_off);
                    o.v = add(vb, cross(wb, sub(o.c, o.body_pos)));
                    o.w = wb;
                }
                if o.loads.is_some() {
                    o.f_app = add(scale(o.f, o.relax), scale(o.f_app, 1.0 - o.relax));
                    o.tq_app = add(scale(o.tq, o.relax), scale(o.tq_app, 1.0 - o.relax));
                }
                // Robin / impedance splitting for light rigid bodies under stiff drag
                if o.flex.is_none() && o.loads.is_some() && o.apply {
                    o.v_pred = v_lbm;
                    o.d_imp = coupling::drag_impedance(o.f_app, sub(v_lbm, u_ff_world), o.m_s, dt);
                } else {
                    o.d_imp = 0.0;
                }
                if o.d_imp > 0.0 {
                    o.refresh_robin_load(sim, self.rho, dt, dim3);
                } else {
                    o.apply_loads(sim, self.rho).map_err(ctx)?;
                }
            }
            if nsteps > 0 && (is_async || had_prev_steps) {
                o.bond_valid = true;
            }
            // heat
            if o.heat != HeatMode::None {
                let th = thermal.as_deref_mut();
                let tw = match (o.heat_ext, th.as_deref()) {
                    (Some(i), Some(t)) => t.ext_temp(i),
                    (Some(_), None) => if o.t_wall.is_finite() && o.t_wall > 0.0 { o.t_wall } else { self.t0 },
                    (None, _) => o.t_wall_fn.eval(t0 + dt),
                };
                // the approach flow (correlation, and the coupling conductance of resolved walls)
                // samples in the fluid: inside the box (a cell from its faces) and two cells off the other objects (outside
                // their staircase walls and the cell layer their correlation heat goes into)
                let (a, n) = o.samples;
                let hi = add(self.lo, [self.n[0] as f64 * self.dx, self.n[1] as f64 * self.dx, self.n[2] as f64 * self.dx]);
                let id = o.id;
                let ok = |p: V3| -> bool {
                    let dims = if self.dim3 { 3 } else { 2 };
                    (0..dims).all(|k| p[k] > self.lo[k] + self.dx && p[k] < hi[k] - self.dx) && others.iter().all(|(oid, oc, orr)| {
                            let mut d = sub(p, *oc);
                            if !self.dim3 {
                                d[2] = 0.0;
                            }
                            *oid == id || norm(d) > *orr + if *orr > 0.0 { 2.0 * self.dx } else { 0.0 }
                        })
                };
                let pick: Vec<(V3, [f64; 5])> =
                    (a..(a + n).min(self.sampled.len()).min(self.samples.len())).filter(|k| ok(self.samples[*k])).map(|k| (self.samples[k], self.sampled[k])).collect();
                let ring = ring_dirs(self.dim3).len().min(n);
                let far = n.saturating_sub(ring + 1);
                let rel_u = |s: &[f64; 5]| sub([s[1], s[2], s[3]], o.v);
                // local flow direction: vector mean of the ring (next step's upstream points)
                let mut um = [0.0; 3];
                for k in a..(a + ring).min(self.sampled.len()) {
                    if ok(self.samples[k]) {
                        um = add(um, rel_u(&self.sampled[k]));
                    }
                }
                if !self.dim3 {
                    um[2] = 0.0;
                }
                if norm(um) > 1e-9 {
                    o.flow_dir = unit(um);
                }
                // approach flow: the mean over the far upstream points (one characteristic length off), else the
                // upstream point two cells off, else the mean of the ring
                let valid = |k: usize| k < self.sampled.len() && k < self.samples.len() && ok(self.samples[k]);
                let far_pts: Vec<[f64; 5]> = (a + ring..a + ring + far).filter(|k| valid(*k)).map(|k| self.sampled[k]).collect();
                let near = a + ring + far;
                let cnt = pick.len().max(1) as f64;
                let (u_app, t_app) = if !far_pts.is_empty() {
                    let nf = far_pts.len() as f64;
                    // the component along the flow (a fan jet's swirl does not reach the surface)
                    (far_pts.iter().map(|s| dot(rel_u(s), o.flow_dir).max(0.0)).sum::<f64>() / nf, far_pts.iter().map(|s| s[4]).sum::<f64>() / nf)
                } else if valid(near) {
                    let s = self.sampled[near];
                    (norm(rel_u(&s)), s[4])
                } else {
                    (pick.iter().map(|(_, s)| norm(rel_u(s))).sum::<f64>() / cnt, if pick.is_empty() { self.t0 } else { pick.iter().map(|(_, s)| s[4]).sum::<f64>() / cnt })
                };
                o.u_app = u_app;
                o.t_app = if has_t { t_app.max(t_lo.min(tw)).min(t_hi.max(tw)) } else { temp_ref };
                let t_f = o.t_app;
                let l = o.l_char.max(1e-6);
                let re = o.u_app * l / self.nu;
                let ra = norm(o.g) * self.beta * (tw - t_f).abs() * l.powi(3) / (self.nu * alpha);
                let h_corr = self.k / l * nusselt(o.corr, re, pr).max(nusselt_natural(o.corr, ra, pr));
                match o.heat {
                    HeatMode::Corr => {
                        o.t_wall = tw;
                        o.h = h_corr;
                        let g_ha = o.h * o.area;
                        o.q_heat = g_ha * (tw - t_f);
                        if let (Some(i), Some(t)) = (o.heat_ext, th) {
                            t.ext_set(i, g_ha, t_f, 0.0);
                        }
                        (o.cpl_g, o.cpl_tf, o.cpl_q, o.cpl_dt) = (g_ha, t_f, 0.0, dt_study);
                    }
                    HeatMode::Resolved => {
                        // the lattice saw the wall ramp; its heat over the call goes to the node over the study step
                        let rc = resolved_heat_robin_bc(
                            o.q_heat,
                            nsteps,
                            dtl,
                            dt,
                            o.tw_ramp,
                            t_f,
                            self.t_span,
                            h_corr,
                            o.area,
                            o.shell_cells,
                            dx,
                            depth,
                            rho,
                            self.cp,
                            alpha,
                            o.heat_pending,
                        );
                        o.t_wall = rc.twm;
                        o.h = rc.h_eff;
                        // Robin with the running debt (eq. 2): heat leaving the node = Q + g·(T − T̄w) + debt/Δt
                        if let (Some(i), Some(t)) = (o.heat_ext, th) {
                            t.ext_set(i, rc.g_c, rc.t_ref, rc.q_debt);
                            let a = rc.g_c * dt / o.cap.max(1e-300);
                            if a > 1.0 && o.cap.is_finite() && !o.stiff_warned {
                                o.stiff_warned = true;
                                self.warnings.push(format!(
                                    "{}: Warning: the thermal node of {} relaxes within one study step against the fluid (coupling conductance {} W/K, heat capacity {} J/K, g·Δt/C = {}): the run stays stable and conserves the heat, but the node lags the fluid; a study step of at most {} s follows it",
                                    self.comp,
                                    o.comp,
                                    fmt(rc.g_c),
                                    fmt(o.cap),
                                    fmt(a),
                                    fmt(o.cap / rc.g_c)
                                ));
                            }
                        }
                        if rc.g_c > 0.0 {
                            o.cpl_g = rc.g_c;
                        }
                        (o.cpl_tf, o.cpl_q, o.cpl_dt) = (rc.twm, rc.q_study, dt);
                        // the channel: the heat flow over the lattice time of the call
                    }
                    HeatMode::None => {}
                }
            }
        }
        // probes
        for p in self.probes.iter_mut() {
            let Some(s) = self.sampled.get(p.idx).copied() else { continue };
            let mean = p.p_mean.get_or_insert(s[0]);
            let a = dt / (p.tau + dt);
            *mean += a * (s[0] - *mean);
            let sp = (s[1] * s[1] + s[2] * s[2] + s[3] * s[3]).sqrt();
            p.vals = [s[1], s[2], s[3], sp, s[0], s[0] - *mean, s[4]];
        }
        // sanity / divergence check on global thermal lattice temperature range (TRANGE) and probe temperatures
        if self.thermal {
            if let Some(f) = r.first("TRANGE")
                && let (Some(tlo), Some(thi)) = (f.first().and_then(|x| x.parse::<f64>().ok()), f.get(1).and_then(|x| x.parse::<f64>().ok()))
            {
                let t_min = self.t0 + (tlo - 1.0) * self.t_span;
                let t_max = self.t0 + (thi - 1.0) * self.t_span;
                self.t_guard(t_max, "the peak fluid temperature").map_err(ctx)?;
                self.t_guard(t_min, "the minimum fluid temperature").map_err(ctx)?;
            }
            let t_probe: Vec<(f64, String)> = self.probes.iter().map(|p| (p.vals[6], p.comp.clone())).collect();
            for (t, c) in t_probe {
                self.t_guard(t, &format!("the fluid temperature at {c}")).map_err(ctx)?;
            }
        }
        for i in 0..self.probes.len() {
            if let Some(j) = self.probes[i].reference {
                let (a, b) = (self.probes[i].vals, self.probes[j].vals);
                self.probes[i].diff = [a[4] - b[4] + self.probes[i].dp_hydro, a[6] - b[6]];
            }
        }
        // FW-H surfaces take their samples and propagate them to the observers, droplet parcels move with the gas the
        // lattice has at them
        let has_t = self.has_t();
        for f in self.fwh.iter_mut() {
            f.update(&self.sampled, t0 + dt).map_err(ctx)?;
        }
        for sp in self.sprays.iter_mut() {
            sp.update(&self.sampled, has_t, dt).map_err(ctx)?;
        }
        // If a coarse 3D VOLUME payload arrived in this reply and particle clouds are attached,
        // cache its world-frame velocity grid before updating clouds so spatial velocity gradients
        // are computed with zero extra IPC.
        if !self.clouds.is_empty()
            && let Some(vn) = self.vol
            && let Some(dims) = r.first("VOLUME")
            && let Some(b_vol) = r.more.first()
        {
            let got: Vec<usize> = dims.iter().take(3).filter_map(|x| x.parse().ok()).collect();
            let nv = vn[0] * vn[1] * vn[2];
            if got == vn && nv > 0 {
                let vv = helper::f32s(b_vol);
                if vv.len() >= 3 * nv {
                    let usf = us as f32;
                    let vf_g = self.v_frame;
                    let ch = |k: usize| &vv[k * nv..(k + 1) * nv];
                    let bs = [
                        (self.n[0] as f64 * dx) / vn[0] as f64,
                        (self.n[1] as f64 * dx) / vn[1] as f64,
                        (self.n[2] as f64 * dx) / vn[2] as f64,
                    ];
                    self.last_vol_vel = Some(VolVelGrid {
                        n: vn,
                        lo: self.lo,
                        bs,
                        ux: ch(0).iter().map(|x| x * usf + vf_g[0] as f32).collect(),
                        uy: ch(1).iter().map(|x| x * usf + vf_g[1] as f32).collect(),
                        uz: ch(2).iter().map(|x| x * usf + vf_g[2] as f32).collect(),
                    });
                }
            }
        }
        // CFD-DEM coupled Chrono particle clouds: update cached fluid velocities + spatial velocity
        // gradient tensors and apply Schiller–Naumann drag + buoyancy
        if !self.clouds.is_empty() {
            let (nu, rho, g_dom, dx_dom) = (self.nu, self.rho, self.g_dom, self.dx);
            let vol_vel = self.last_vol_vel.as_ref();
            for cl in self.clouds.iter_mut() {
                cl.u_fluid.fill(None);
                cl.u_grad.fill([[0.0; 3]; 3]);
                cl.has_grad = false;
                let stride = if cl.grad_probes { 4 } else { 1 };
                for (k, &pi) in cl.s_idx.iter().enumerate() {
                    let base = cl.s0 + stride * k;
                    if let Some(&samp) = self.sampled.get(base) {
                        let u0 = [samp[1], samp[2], samp[3]];
                        cl.u_fluid[pi] = Some(u0);
                        cl.rho_fluid[pi] = rho;
                        let mut grad = [[0.0; 3]; 3];
                        if cl.grad_probes {
                            if let Some(&sgns) = cl.grad_signs.get(k) {
                                let inv_h = if cl.grad_h > 1e-12 { 1.0 / cl.grad_h } else { 0.0 };
                                for j in 0..3 {
                                    if sgns[j] != 0.0
                                        && let Some(&sj) = self.sampled.get(base + 1 + j)
                                    {
                                        for i in 0..3 {
                                            grad[i][j] = sgns[j] * (sj[1 + i] - u0[i]) * inv_h;
                                        }
                                    }
                                }
                            }
                        } else if let Some(vg) = vol_vel {
                            grad = vg.gradient(cl.x_sample[pi]);
                        }
                        if grad.iter().flatten().all(|x| x.is_finite()) {
                            if grad.iter().flatten().any(|x| *x != 0.0) {
                                cl.has_grad = true;
                            }
                            cl.u_grad[pi] = grad;
                        }
                    }
                }
                compute_and_apply_cloud_drag(cl, sim, nu, rho, g_dom, dx_dom, dt);
            }
        }
        // particles: convert lattice coords -> world [m] and lattice velocity -> [m/s]
        let mut part_frames: Vec<PartFrame> = Vec::new();
        if !self.part_sets.is_empty() {
            let mut pmap: HashMap<u16, (usize, usize, Vec<f32>)> = HashMap::new();
            for (fields, bytes) in &r.part {
                let Some(id) = fields.first().and_then(|s| s.parse::<u16>().ok()) else { continue };
                let n_out = fields.get(1).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
                let stride = fields.get(3).and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).max(1);
                let vals = helper::f32s(bytes);
                if vals.iter().any(|x| !x.is_finite()) {
                    return Err(ctx(format!("the particles diverged at t = {} s (non-finite position or velocity)", fmt(t0 + dt))));
                }
                pmap.insert(id, (n_out, stride, vals));
            }
            for ps_set in self.part_sets.iter_mut() {
                if let Some((n_out, stride, vals)) = pmap.get(&ps_set.id) {
                    let count_in = (*n_out).min(vals.len() / 6);
                    ps_set.active_count = (count_in * *stride) as f64;
                    if count_in == 0 {
                        ps_set.mean_pos = [0.0; 3];
                        ps_set.mean_vel = [0.0; 3];
                        ps_set.mean_speed = 0.0;
                        ps_set.max_speed = 0.0;
                        ps_set.kinetic_energy = 0.0;
                        if field {
                            part_frames.push(PartFrame { set_id: ps_set.id, pos: vec![], vel: vec![], ..Default::default() });
                        }
                    } else {
                        let (mut sp_pos, mut sp_vel) = ([0.0; 3], [0.0; 3]);
                        let (mut sum_spd, mut max_spd, mut sum_v2) = (0.0, 0.0f64, 0.0);
                        let mut f_pos = if field { Vec::with_capacity(count_in) } else { Vec::new() };
                        let mut f_vel = if field { Vec::with_capacity(count_in) } else { Vec::new() };
                        for k in 0..count_in {
                            let b = 6 * k;
                            let pw = [
                                self.lo[0] + vals[b] as f64 * dx,
                                self.lo[1] + vals[b + 1] as f64 * dx,
                                self.lo[2] + vals[b + 2] as f64 * dx,
                            ];
                            let vw = [
                                vals[b + 3] as f64 * us + self.v_frame[0],
                                vals[b + 4] as f64 * us + self.v_frame[1],
                                vals[b + 5] as f64 * us + self.v_frame[2],
                            ];
                            for a in 0..3 {
                                sp_pos[a] += pw[a];
                                sp_vel[a] += vw[a];
                            }
                            let v2 = vw[0] * vw[0] + vw[1] * vw[1] + vw[2] * vw[2];
                            let spd = v2.sqrt();
                            sum_spd += spd;
                            max_spd = max_spd.max(spd);
                            sum_v2 += v2;
                            if field {
                                f_pos.push([pw[0] as f32, pw[1] as f32, pw[2] as f32]);
                                f_vel.push([vw[0] as f32, vw[1] as f32, vw[2] as f32]);
                            }
                        }
                        let inv = 1.0 / count_in as f64;
                        ps_set.mean_pos = scale(sp_pos, inv);
                        ps_set.mean_vel = scale(sp_vel, inv);
                        ps_set.mean_speed = sum_spd * inv;
                        ps_set.max_speed = max_spd;
                        ps_set.kinetic_energy = 0.5 * ps_set.m_p * sum_v2 * (*stride as f64);
                        if field {
                            part_frames.push(PartFrame { set_id: ps_set.id, pos: f_pos, vel: f_vel, ..Default::default() });
                        }
                    }
                }
            }
        }
        // field frame
        if let Some(b) = r.payload.as_ref() {
            let v = helper::f32s(b);
            let dims = r.first("FIELD").map(|f| (f.first().and_then(|x| x.parse::<usize>().ok()).unwrap_or(0), f.get(1).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0))).unwrap_or((0, 0));
            let (w, h) = dims;
            let np = w * h;
            if np > 0 && v.len() >= 6 * np {
                let (n_, ha, va) = self.plane;
                let vf = self.v_frame;
                let usf = us as f32;
                let plane = |k: usize| &v[k * np..(k + 1) * np];
                let mut frame_extra: Vec<ExtraPlane> = match self.sp.as_ref().filter(|s| !s.names.is_empty() && v.len() >= (6 + s.names.len()) * np) {
                    Some(s) => {
                        let ys: Vec<&[f32]> = (0..s.names.len()).map(|k| plane(6 + k)).collect();
                        s.extras(&ys, np).into_iter().map(|v| ExtraPlane { v }).collect()
                    }
                    None => vec![],
                };
                if self.free_surface && v.len() >= 7 * np {
                    frame_extra.push(ExtraPlane { v: plane(6).to_vec() });
                }
                let frame = FieldFrame {
                    t: t0 + dt,
                    w,
                    h,
                    origin: [self.lo[ha], self.lo[va]],
                    ua: plane(0).iter().map(|x| x * usf + vf[ha] as f32).collect(),
                    ub: plane(1).iter().map(|x| x * usf + vf[va] as f32).collect(),
                    un: if self.dim3 { plane(2).iter().map(|x| x * usf + vf[n_] as f32).collect() } else { vec![] },
                    p: plane(3).iter().map(|x| ((*x as f64 - 1.0) * ps) as f32).collect(),
                    temp: if self.has_t() { plane(4).iter().map(|x| (self.t0 + (*x as f64 - 1.0) * self.t_span) as f32).collect() } else { vec![] },
                    solid: plane(5).iter().map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8).collect(),
                    lo_n: self.lo[n_],
                    vol: self.vol.and_then(|vn| {
                        let dims = r.first("VOLUME")?;
                        let got: Vec<usize> = dims.iter().take(3).filter_map(|x| x.parse().ok()).collect();
                        let nv = vn[0] * vn[1] * vn[2];
                        let b = r.more.first()?;
                        let v = helper::f32s(b);
                        if got != vn || v.len() < 6 * nv {
                            return None;
                        }
                        let ch = |k: usize| &v[k * nv..(k + 1) * nv];
                        let vel = |k: usize| QField::new(&ch(k).iter().map(|x| x * usf + vf[k] as f32).collect::<Vec<f32>>());
                        let mut vol_extra: Vec<QField> = match self.sp.as_ref().filter(|s| !s.names.is_empty() && v.len() >= (6 + s.names.len()) * nv) {
                            Some(s) => {
                                let ys: Vec<&[f32]> = (0..s.names.len()).map(|k| ch(6 + k)).collect();
                                s.extras(&ys, nv).iter().map(|e| QField::new(e)).collect()
                            }
                            None => vec![],
                        };
                        if self.free_surface && v.len() >= 7 * nv {
                            vol_extra.push(QField::new(ch(6)));
                        }
                        Some(Box::new(VolFrame {
                            n: vn,
                            ux: vel(0),
                            uy: vel(1),
                            uz: vel(2),
                            p: QField::new(&ch(3).iter().map(|x| ((*x as f64 - 1.0) * ps) as f32).collect::<Vec<f32>>()),
                            temp: if self.has_t() { QField::new(&ch(4).iter().map(|x| (self.t0 + (*x as f64 - 1.0) * self.t_span) as f32).collect::<Vec<f32>>()) } else { QField::default() },
                            solid: ch(5).iter().map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8).collect(),
                            // species or VOF fill-fraction planes follow the six flow volumes
                            extra: vol_extra,
                        }))
                    }),
                    extra: frame_extra,
                    particles: part_frames,
                    surf_p: self.objs.iter().filter_map(|o| o.ibm.as_ref().filter(|ib| ib.viz.is_some())).map(|ib| SurfFrame { p: ib.press.iter().map(|x| if x.is_finite() { *x as f32 } else { 0.0 }).collect() }).collect(),
                    poses: self
                        .objs
                        .iter()
                        .map(|o| {
                            // a 2D lattice: the object in the plane, turned about z only (as the lattice sees it)
                            let (c, q) = if self.dim3 { (o.c, o.q) } else { ([o.c[0], o.c[1], self.lo[2] + 0.5 * self.dx], qaxis([0.0, 0.0, 1.0], yaw(o.q))) };
                            [c[0] as f32, c[1] as f32, c[2] as f32, q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]
                        })
                        .collect(),
                };
                self.viz.frames.push(frame);
            }
        }
        self.helper.recycle_reply(r);
        Ok(())
    }
}

impl CfdRt {
    /// Returns `(total_mlups, cumulative_gpu_busy_secs)` across all active CFD domains.
    pub fn gpu_perf(&self) -> (f64, f64) {
        let mlups: f64 = self.domains.iter().map(|d| d.mlups).sum();
        let busy: f64 = self.domains.iter().map(|d| d.gpu_busy_secs).sum();
        (mlups, busy)
    }

    /// Whether any domain uses strong fluid–structure coupling sub-iterations.
    pub fn has_strong_coupling(&self) -> bool {
        self.domains.iter().any(|d| d.fsi_iter > 1)
    }

    /// Peak solver convergence indicators across all CFD domains:
    /// `(max_lattice_velocity, max_coupling_iterations, max_coupling_residual)`.
    pub fn convergence_stats(&self) -> (f64, f64, f64) {
        let mut max_u_lat = 0.0_f64;
        let mut max_iters = 0.0_f64;
        let mut max_res = 0.0_f64;
        for d in &self.domains {
            let u_lat = if d.dx > 0.0 { d.umax * d.dt / d.dx } else { 0.0 };
            if u_lat.is_finite() {
                max_u_lat = max_u_lat.max(u_lat);
            }
            if d.cpl_iters.is_finite() {
                max_iters = max_iters.max(d.cpl_iters);
            }
            if d.cpl_res.is_finite() {
                max_res = max_res.max(d.cpl_res);
            }
        }
        (max_u_lat, max_iters, max_res)
    }

    /// Whether `comp` has a live-controllable input `key` in the assembled CFD runtime.
    pub(crate) fn has_live_input(&self, comp: &str, key: &str) -> bool {
        match key {
            "u_inf" => self.domains.iter().any(|d| d.comp == comp && d.has_ff),
            "rpm" => self.domains.iter().any(|d| d.objs.iter().any(|o| o.comp == comp && o.rotor.as_ref().is_some_and(|r| r.shaft.is_none()))),
            "flow" => self.domains.iter().any(|d| d.inlets.iter().any(|i| i.comp == comp && !i.gas)),
            _ => false,
        }
    }

    /// Real-time manual override (`Some(v)`) or Auto restore (`None`) on a CFD domain / rotor / inlet.
    pub fn set_live(&mut self, comp: &str, key: &str, val: Option<f64>) {
        let lk = (comp.to_string(), key.to_string());
        match key {
            "u_inf" => {
                for d in self.domains.iter_mut().filter(|d| d.comp == comp) {
                    match val {
                        Some(v) => {
                            self.saved_fn.entry(lk.clone()).or_insert_with(|| d.u_inf.clone());
                            d.u_inf = FnSpec::Const { v };
                        }
                        None => {
                            if let Some(orig) = self.saved_fn.remove(&lk) {
                                d.u_inf = orig;
                            }
                        }
                    }
                }
            }
            "rpm" => {
                for d in self.domains.iter_mut() {
                    for o in d.objs.iter_mut().filter(|o| o.comp == comp) {
                        if let Some(r) = o.rotor.as_mut().filter(|r| r.shaft.is_none()) {
                            match val {
                                Some(v) => {
                                    self.saved_fn.entry(lk.clone()).or_insert_with(|| r.rpm.clone());
                                    r.rpm = FnSpec::Const { v };
                                }
                                None => {
                                    if let Some(orig) = self.saved_fn.remove(&lk) {
                                        r.rpm = orig;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            "flow" => {
                for d in self.domains.iter_mut() {
                    for inl in d.inlets.iter_mut().filter(|i| i.comp == comp && !i.gas) {
                        match val {
                            Some(v) => {
                                self.saved_fn.entry(lk.clone()).or_insert_with(|| inl.flow.clone());
                                inl.flow = FnSpec::Const { v: v.max(0.0) };
                            }
                            None => {
                                if let Some(orig) = self.saved_fn.remove(&lk) {
                                    inl.flow = orig;
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    /// Channel names, units and present values, in a fixed order.
    fn values(&self) -> Vec<(String, String, &'static str, f64)> {
        let mut v = vec![];
        let mut put = |c: &str, n: &str, u: &'static str, x: f64| v.push((c.to_string(), n.to_string(), u, x));
        for d in &self.domains {
            put(&d.comp, "max. flow speed", "m/s", d.umax);
            put(&d.comp, "max. lattice velocity", "-", d.umax * d.dt / d.dx);
            put(&d.comp, "LBM time steps", "-", d.steps as f64);
            put(&d.comp, "performance", "MLUPs", d.mlups);
            if d.fsi_iter > 1 {
                put(&d.comp, "coupling iterations", "-", d.cpl_iters);
                put(&d.comp, "coupling residual", "-", d.cpl_res);
            }
            // transported scalars: what leaves through the far-field faces (net, out of the box positive)
            let n_sp = d.sp.as_ref().map_or(0, |s| s.names.len());
            if let Some(sp) = d.sp.as_ref() {
                for (k, nm) in sp.names.iter().enumerate() {
                    put(&d.comp, &format!("{nm} mass flow out of the box"), "kg/s", d.sc_out.get(k).copied().unwrap_or(0.0));
                }
            }
            if d.passive {
                put(&d.comp, "heat flow out of the box", "W", d.sc_out.get(n_sp).copied().unwrap_or(0.0));
            }
            if n_sp > 0 || d.passive {
                put(&d.comp, "scalar substeps per LBM step", "-", d.sc_sub);
            }
            // reactions in the flow: heat release, fuel burned and its conversion (burned / fed through the far-field
            // faces and the inlets; steady state: 1 − what leaves / what enters)
            if let Some(rc) = &d.react {
                put(&d.comp, "heat release rate", "W", rc.q);
                for (q, st) in rc.tab.steps.iter().enumerate() {
                    put(&d.comp, &format!("{} burned", st.fuel), "kg/s", rc.burned[q]);
                    put(&d.comp, &format!("{} conversion", st.fuel), "-", if rc.fed[q] > 1e-30 { rc.burned[q] / rc.fed[q] } else { 0.0 });
                }
                put(&d.comp, "chemistry substeps", "-", rc.sub);
            }
            // heat content of the thermal lattice relative to T0 (updated at the result frames)
            if d.thermal {
                put(&d.comp, "heat content of the fluid", "J", d.heat_fluid.unwrap_or(0.0));
            }
            if d.free_surface {
                put(&d.comp, "liquid mass", "kg", d.fs_mass);
                put(&d.comp, "liquid volume", "m³", d.fs_vol);
                put(&d.comp, "interface cells", "-", d.fs_iface);
            }
            for ps in &d.part_sets {
                put(&ps.comp, "active count", "-", ps.active_count);
                put(&ps.comp, "mean x", "m", ps.mean_pos[0]);
                put(&ps.comp, "mean y", "m", ps.mean_pos[1]);
                put(&ps.comp, "mean z", "m", ps.mean_pos[2]);
                put(&ps.comp, "mean speed", "m/s", ps.mean_speed);
                put(&ps.comp, "mean vx", "m/s", ps.mean_vel[0]);
                put(&ps.comp, "mean vy", "m/s", ps.mean_vel[1]);
                put(&ps.comp, "mean vz", "m/s", ps.mean_vel[2]);
                put(&ps.comp, "max speed", "m/s", ps.max_speed);
                put(&ps.comp, "kinetic energy", "J", ps.kinetic_energy);
            }
            for sp in &d.sprays {
                put(&sp.comp, "airborne parcels", "-", sp.n_air);
                put(&sp.comp, "evaporated mass", "kg", sp.evaporated_mass());
                put(&sp.comp, "evaporated mass fraction", "-", sp.evaporated_fraction());
                put(&sp.comp, "mean diameter", "m", sp.mean_d);
                put(&sp.comp, "mean d²", "m²", sp.mean_d2);
                put(&sp.comp, "mean droplet temperature", "K", sp.mean_t);
                put(&sp.comp, "mean x", "m", sp.mean_pos[0]);
                put(&sp.comp, "mean y", "m", sp.mean_pos[1]);
                put(&sp.comp, "mean z", "m", sp.mean_pos[2]);
                put(&sp.comp, "mean speed", "m/s", sp.mean_speed);
                put(&sp.comp, "wall impacts", "-", sp.impacts());
                if sp.has_erosion() {
                    let (vol, depth) = sp.erosion();
                    put(&sp.comp, "eroded volume", "m³", vol);
                    put(&sp.comp, "peak erosion depth", "m", depth);
                }
            }
            for cl in &d.clouds {
                put(&cl.comp, "fluid drag force x", "N", cl.total_drag[0]);
                put(&cl.comp, "fluid drag force y", "N", cl.total_drag[1]);
                put(&cl.comp, "fluid drag force z", "N", cl.total_drag[2]);
                put(&cl.comp, "mean drag force", "N", cl.mean_drag);
                put(&cl.comp, "mean slip speed", "m/s", cl.mean_slip);
                put(&cl.comp, "particles in domain", "-", cl.in_domain as f64);
            }
            for f in &d.fwh {
                for i in 0..f.n_obs() {
                    put(&f.comp, &format!("p' at observer {}", i + 1), "Pa", f.p_obs[i]);
                    put(&f.comp, &format!("OASPL at observer {}", i + 1), "dB", f.oaspl(i));
                }
            }
            for o in d.objs.iter().filter(|o| o.vof.is_some()) {
                if let Some(v) = &o.vof {
                    for (k, a) in ["x", "y", "z"].iter().enumerate() {
                        put(&o.comp, &format!("wall pressure force {a}"), "N", v.force[k]);
                    }
                    put(&o.comp, "mean wall pressure", "Pa", v.p_mean);
                    put(&o.comp, "max. wall pressure", "Pa", v.p_max);
                }
            }
            if d.has_t() && (!d.inlets.is_empty() || d.objs.iter().any(|o| o.heat == HeatMode::Corr)) {
                let q: f64 = d.inlets.iter().map(|i| i.q_sens).sum::<f64>() + d.objs.iter().filter(|o| o.heat == HeatMode::Corr).map(|o| o.q_fluid).sum::<f64>();
                put(&d.comp, "heat into the fluid", "W", q);
            }
            for i in &d.inlets {
                put(&i.comp, "mass flow into the box", "kg/s", i.mdot);
                put(&i.comp, "sensible heat flow into the box", "W", i.q_sens);
                put(&i.comp, "gas temperature", "K", i.t_gas);
                put(&i.comp, "equivalent temperature", "K", i.t_eq);
                put(&i.comp, "jet velocity", "m/s", i.u_jet);
                if i.gas {
                    put(&i.comp, "backflow not taken from the box", "kg", i.backflow);
                }
                put(&i.comp, "opening area", "m²", i.area);
                if let Some(sp) = d.sp.as_ref() {
                    for (k, nm) in sp.names.iter().enumerate() {
                        put(&i.comp, &format!("Y_{nm} of the gas"), "-", i.y_now.get(sp.idx[k]).copied().unwrap_or(0.0));
                    }
                }
            }
            for o in &d.objs {
                if let Some(r) = &o.rotor {
                    let axis = qrot(qmul(o.body_q, o.q_off), [0.0, 0.0, 1.0]);
                    // axial flight speed: the rotor's velocity relative to the far field along the thrust axis
                    // (a free stream towards the rotor, or the rotor moving through a box that does not follow it)
                    let v_ax = dot(sub(sub(o.v, d.v_frame), d.u_rel), axis);
                    let perf = rotor_performance(r.thrust, r.torque, r.omega, r.radius, d.rho, v_ax);
                    put(&o.comp, "thrust", "N", r.thrust);
                    put(&o.comp, "torque", "N·m", r.torque);
                    put(&o.comp, "power", "W", perf.power);
                    put(&o.comp, "speed", "rpm", r.omega * 30.0 / PI);
                    put(&o.comp, "thrust coefficient C_T", "-", perf.ct);
                    put(&o.comp, "power coefficient C_P", "-", perf.cp);
                    put(&o.comp, "advance ratio J", "-", perf.j);
                    // propulsive efficiency T·V/P is zero by definition at static thrust (V = 0); the static
                    // measures are the figure of merit and the power loading T/P
                    put(&o.comp, "propulsive efficiency", "-", perf.eta);
                    put(&o.comp, "figure of merit", "-", perf.fm);
                    put(&o.comp, "power loading", "N/W", perf.power_loading);
                    put(&o.comp, "side force", "N", r.side);
                    if let Some(a) = &r.act {
                        put(&o.comp, "disk inflow velocity", "m/s", a.v_in);
                    }
                    put(&o.comp, "sound pressure", "Pa", r.p_sig);
                    for (m, p) in r.noise.iter().enumerate() {
                        v_push_spl(&mut put, &o.comp, m, *p);
                    }
                    put(&o.comp, "tonal OASPL", "dB", acoustic::oaspl(&r.noise));
                    put(&o.comp, "SPL BPF1 Gutin (far field, free)", "dB", acoustic::spl(r.gutin1));
                } else {
                    for (k, a) in ["x", "y", "z"].iter().enumerate() {
                        put(&o.comp, &format!("force {a}"), "N", o.f[k]);
                    }
                    put(&o.comp, "force magnitude", "N", norm(o.f));
                    for (k, a) in ["x", "y", "z"].iter().enumerate() {
                        put(&o.comp, &format!("torque {a}"), "N·m", o.tq[k]);
                    }
                    if norm(o.g) > 0.0 {
                        for (k, a) in ["x", "y", "z"].iter().enumerate() {
                            put(&o.comp, &format!("buoyancy {a}"), "N", o.f_buoy[k]);
                        }
                    }
                    put(&o.comp, "drag", "N", o.drag);
                    put(&o.comp, "lift", "N", o.lift);
                    let u = norm(d.u_rel);
                    let qa = 0.5 * d.rho * u * u * o.a_ref;
                    put(&o.comp, "drag coefficient C_d", "-", if qa > 1e-12 { o.drag / qa } else { 0.0 });
                    put(&o.comp, "lift coefficient C_l", "-", if qa > 1e-12 { o.lift / qa } else { 0.0 });
                    // aerodynamic efficiency; 0 while the drag is still negligible (start-up, no approach flow)
                    put(&o.comp, "lift/drag ratio L/D", "-", if o.drag.abs() > 1e-9 * (1.0 + o.lift.abs()) { o.lift / o.drag } else { 0.0 });
                    if !d.dim3 {
                        // pitching moment about z at the reference point, reference length: the characteristic length
                        put(&o.comp, "moment coefficient C_m", "-", if qa > 1e-12 { o.tq[2] / (qa * o.l_char.max(1e-9)) } else { 0.0 });
                    }
                    if let Some(ib) = &o.ibm {
                        put(&o.comp, "max. surface pressure", "Pa", ib.p_range.1);
                        put(&o.comp, "min. surface pressure", "Pa", ib.p_range.0);
                        let q_dyn = 0.5 * d.rho * u * u;
                        put(&o.comp, "min. pressure coefficient C_p", "-", if q_dyn > 1e-12 { ib.p_range.0 / q_dyn } else { 0.0 });
                        // the force of the fluid the closed surface carries along (included in the force)
                        if ib.vol.is_some() {
                            for (k, a) in ["x", "y", "z"].iter().enumerate() {
                                put(&o.comp, &format!("enclosed fluid force {a}"), "N", ib.f_enc[k]);
                            }
                        }
                    }
                    if o.m_add > 0.0 {
                        put(&o.comp, "added mass (estimate)", "kg", o.m_add);
                        put(&o.comp, "added-mass ratio", "-", o.r_add);
                    }
                    if let Some(fx) = &o.flex {
                        let (el, mx) = fx.deformation();
                        put(&o.comp, "elastic deformation (mean)", "m", el);
                        put(&o.comp, "max. displacement", "m", mx);
                        let fa: f64 = fx.f_nodes.iter().map(|f| norm(*f)).fold(0.0, f64::max);
                        put(&o.comp, "max. nodal fluid load", "N", fa);
                    }
                    if o.heat != HeatMode::None {
                        put(&o.comp, "heat flow", "W", o.q_heat);
                        put(&o.comp, "film coefficient h", "W/(m²·K)", o.h);
                        put(&o.comp, "Nusselt number h·L/k", "-", o.h * o.l_char / d.k);
                        put(&o.comp, "wall temperature", "K", o.t_wall);
                        put(&o.comp, "approach temperature", "K", o.t_app);
                        // heat in transit between the thermal node and the fluid (Correlation: given by the node, not yet
                        // by the fluid; Resolved: taken by the fluid, not yet paid by the node)
                        if o.heat_ext.is_some() {
                            put(&o.comp, "coupling energy pending", "J", o.heat_pending);
                        }
                        if o.heat == HeatMode::Corr {
                            put(&o.comp, "approach speed", "m/s", o.u_app);
                            if d.has_t() {
                                put(&o.comp, "heat into the fluid", "W", o.q_fluid);
                            }
                        }
                    }
                }
            }
            for p in &d.probes {
                put(&p.comp, "velocity x", "m/s", p.vals[0]);
                put(&p.comp, "velocity y", "m/s", p.vals[1]);
                put(&p.comp, "velocity z", "m/s", p.vals[2]);
                put(&p.comp, "speed", "m/s", p.vals[3]);
                put(&p.comp, "gauge pressure", "Pa", p.vals[4]);
                put(&p.comp, "sound pressure", "Pa", p.vals[5]);
                if d.has_t() {
                    put(&p.comp, "temperature", "K", p.vals[6]);
                }
                if let Some(sp) = d.sp.as_ref() {
                    let y = d.sampled_y.get(p.idx).cloned().unwrap_or_default();
                    for (k, nm) in sp.names.iter().enumerate() {
                        put(&p.comp, &format!("Y_{nm}"), "-", y.get(k).copied().unwrap_or(0.0));
                    }
                    if !sp.names.is_empty() {
                        let yf: Vec<f32> = (0..sp.names.len()).map(|k| y.get(k).copied().unwrap_or(0.0) as f32).collect();
                        let (x, _, mm) = sp.moles(&yf);
                        for (k, nm) in sp.names.iter().enumerate() {
                            put(&p.comp, &format!("X_{nm}"), "-", x[k] as f64);
                        }
                        put(&p.comp, "mixture molar mass", "kg/kmol", mm as f64);
                    }
                }
                if p.reference.is_some() {
                    put(&p.comp, "pressure difference", "Pa", p.diff[0]);
                    if d.has_t() {
                        put(&p.comp, "temperature difference", "K", p.diff[1]);
                    }
                }
            }
        }
        // all rotors together at the combined microphone (centroid of their microphones): the sum of the rotors'
        // pressures, per harmonic the lines at the same frequency added as complex amplitudes
        if let Some((comp, nh)) = self.combined_info() {
            put(comp, "sound pressure (all rotors)", "Pa", self.comb.p_sig);
            for m in 0..nh {
                put(comp, &format!("SPL BPF{} (all rotors)", m + 1), "dB", acoustic::spl(self.comb.rms.get(m).copied().unwrap_or(0.0)));
            }
            put(comp, "tonal OASPL (all rotors)", "dB", acoustic::oaspl(&self.comb.rms));
        }
        v
    }

    /// Whether multiple domains share a GPU device whose active domain count exceeds the
    /// configured per-GPU concurrency limit (`> 250k` cells defaults to 1, tunable via
    /// `OMP_LBM_GPU_CONCURRENCY`).
    fn has_same_gpu_throttled(&self) -> bool {
        if self.domains.len() <= 1 {
            return false;
        }
        let mut per_dev: HashMap<usize, (usize, usize)> = HashMap::new();
        for d in &self.domains {
            if let Some(lim) = d.helper.gpu_concurrency_limit() {
                let dev = d.helper.gpu_device_id().unwrap_or(0);
                let entry = per_dev.entry(dev).or_insert((0, lim));
                entry.0 += 1;
                entry.1 = entry.1.min(lim);
                if entry.0 > entry.1 {
                    return true;
                }
            }
        }
        false
    }

    /// Advances all domains concurrently when `domains.len() > 1` and targeting distinct GPUs
    /// (or small grids), launching `STEP` via non-blocking `send_async_with_external_permit`
    /// under canonical ascending-`device_id` batch permits before collecting replies.
    /// Same-GPU throttled multi-domain setups run sequentially to avoid GPU cache/queue thrashing.
    fn step_all_domains(
        &mut self,
        sim: &mut Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        mut gas: Option<&mut crate::gas::link::GasRt>,
        t0: f64,
        dt: f64,
        field: bool,
    ) -> Result<(), String> {
        if self.domains.len() <= 1 || self.has_same_gpu_throttled() {
            for d in self.domains.iter_mut() {
                d.step(sim, thermal.as_deref_mut(), gas.as_deref_mut(), t0, dt, field, self.g)?;
            }
            return Ok(());
        }
        let _batch_permits = helper::acquire_gpu_permits_ordered(
            self.domains.iter().filter_map(|d| d.helper.gpu_slot()),
        );
        let mut launched: Vec<Option<(u64, V3, f64, f64, f64)>> = Vec::with_capacity(self.domains.len());
        for i in 0..self.domains.len() {
            match self.domains[i].begin_sync_step(
                sim,
                thermal.as_deref_mut(),
                gas.as_deref_mut(),
                t0,
                dt,
                field,
                true,
            ) {
                Ok(opt) => launched.push(opt),
                Err(e) => {
                    for (prev, opt) in self.domains[..i].iter_mut().zip(launched) {
                        if opt.is_some() {
                            let _ = prev.helper.recv_async_draining(Duration::from_secs(30));
                        }
                    }
                    return Err(e);
                }
            }
        }
        let g = self.g;
        let mut first_err: Option<String> = None;
        for (d, opt) in self.domains.iter_mut().zip(launched) {
            if let Some((nsteps, u_world, t0_exch, dt_exch, dt_study)) = opt {
                if first_err.is_some() {
                    let _ = d.helper.recv_async_draining(Duration::from_secs(30));
                    continue;
                }
                if let Err(e) = d.finish_sync_step(
                    sim,
                    thermal.as_deref_mut(),
                    t0_exch,
                    dt_exch,
                    dt_study,
                    nsteps,
                    field,
                    u_world,
                    g,
                ) {
                    first_err = Some(e);
                }
            }
        }
        drop(_batch_permits);
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(())
    }

    /// One study step of every domain (before the Chrono step).
    pub fn step(&mut self, sim: &mut Sim, thermal: Option<&mut crate::thermal_net::Runtime>, gas: Option<&mut crate::gas::link::GasRt>, t0: f64, dt: f64) -> Result<(), String> {
        let field = std::mem::take(&mut self.want_field);
        self.step_all_domains(sim, thermal, gas, t0, dt, field)?;
        self.finish_step(t0, dt);
        Ok(())
    }

    /// Enables or disables strictly Real-Time-gated fast mode on this CFD runtime (default `false`;
    /// never active in Regular, Optimization/FD, Monte Carlo, or V&V runs).
    ///
    /// When enabled:
    /// 1. Raises automatic sub-rate exchange `batch_max` from `6` to `12` when stable and `fsi_iter <= 1`
    ///    (overridable via `OMP_CFD_BATCH_MAX`).
    /// 2. Relaxes [`CfdRt::can_pipeline_async`] to allow overlapped GPU stepping even when lumped
    ///    thermal-network wall heat transfer (`heat_ext`) is present, using an explicit 1-step
    ///    zero-order wall-temperature hold with exact `heat_pending` flux accumulation when paired
    ///    with [`CfdRt::begin_async_step_with_thermal`] / [`CfdRt::finish_async_step_with_thermal`].
    ///
    /// Note: to also auto-select `FP16S` shifted-population DDF storage for 2D domains that did not
    /// explicitly lock `FP32`, wrap assembly in [`with_rt_fast_mode`] (since GPU DDF storage precision
    /// is allocated at `INIT` time).
    pub fn set_rt_fast_mode(&mut self, enabled: bool) {
        self.rt_fast_mode = enabled;
        for d in &mut self.domains {
            d.rt_fast_mode = enabled;
        }
    }

    /// Whether strictly RT-gated fast mode is active on this CFD runtime.
    pub fn rt_fast_mode(&self) -> bool {
        self.rt_fast_mode
    }

    /// Whether every CFD domain is eligible for staggered asynchronous CPU-Chrono / GPU-LBM
    /// overlap: non-strong coupling, not same-GPU multi-domain throttled, no gas-network inlets
    /// (`has_gas_inlets`), no flexible FE parts, no external thermal-network coupling (`heat_ext`)
    /// unless RT fast mode is active, and all applied moving bodies have staggered added-mass
    /// feedback ratio `r0 < 0.8`. Purely explicit free-surface (VOF), thermal, passive-temperature,
    /// species, reaction, smooth prescribed non-gas inlets, and prescribed-wall-temperature domains
    /// are eligible because their GPU step has no synchronous dependency on Chrono's `t0 -> t1` step.
    pub fn can_pipeline_async(&self) -> bool {
        if self.has_same_gpu_throttled() {
            return false;
        }
        let doms: Vec<DomainAsyncEligibility> = self.domains.iter().map(Dom::async_eligibility).collect();
        cfd_can_pipeline_async_rt(self.strong(), &doms, self.rt_fast_mode)
    }

    /// Starts an asynchronous pipelined CFD exchange over `[t0, t0 + dt]` without external thermal
    /// network handles (falls back to synchronous [`CfdRt::step`] if any domain has `heat_ext`).
    /// See [`CfdRt::begin_async_step_with_thermal`] for RT-fast overlapped stepping with `heat_ext`.
    pub fn begin_async_step(&mut self, sim: &mut crate::chrono::Sim, t0: f64, dt: f64) -> Result<bool, String> {
        self.begin_async_step_with_thermal(sim, None, t0, dt)
    }

    /// Starts an asynchronous pipelined CFD exchange over `[t0, t0 + dt]`: predicts
    /// moving-body trajectories using clamped 2nd-order kinematic Taylor expansion
    /// `x + v·dt + 0.5·a·dt²`, sends `POSE`/`IBM`/`PROBES` and asynchronous `STEP` commands
    /// without blocking for replies, and returns `Ok(true)` when steps are in flight.
    ///
    /// When `rt_fast_mode` is enabled and a domain has `heat_ext` external thermal-network walls,
    /// `thermal` must be `Some(...)` so wall temperatures are sampled under an explicit 1-step
    /// zero-order hold and `heat_pending` flux debt is reconciled; if `thermal` is `None` while
    /// `heat_ext` is present, returns `Ok(false)` to fall back safely to synchronous [`CfdRt::step`].
    ///
    /// Returns `Ok(false)` (leaving `want_field` untouched) when pipelining is ineligible, on
    /// the initial bootstrap step (`steps == 0`), when sub-rate batching defers the step, or when
    /// any domain has zero LBM steps to take, so the caller cleanly falls back to [`CfdRt::step`].
    pub fn begin_async_step_with_thermal(
        &mut self,
        sim: &mut crate::chrono::Sim,
        thermal: Option<&crate::thermal_net::Runtime>,
        t0: f64,
        dt: f64,
    ) -> Result<bool, String> {
        if !self.can_pipeline_async() || self.async_pending.is_some() || !(dt > 0.0 && dt.is_finite()) {
            return Ok(false);
        }
        let has_ext_thermal = self
            .domains
            .iter()
            .any(|d| d.objs.iter().any(|o| o.heat_ext.is_some()));
        if has_ext_thermal && thermal.is_none() {
            return Ok(false);
        }
        let field = self.want_field;
        // Bootstrap step 0 synchronously so initial loads, body accelerations, and particle cloud
        // fluid samples are populated; also fall back when any domain takes zero LBM steps or
        // defers into a sub-rate batch.
        for d in &self.domains {
            if d.steps == 0 {
                return Ok(false);
            }
            let target = ((t0 + dt) / d.dt).round().max(0.0) as u64;
            let nsteps = target.saturating_sub(d.steps);
            if (nsteps == 0 && !field) || d.should_defer_batch(sim, t0, dt, nsteps, field) {
                return Ok(false);
            }
        }
        let field = std::mem::take(&mut self.want_field);
        // Pass 1: prepare poses, boundaries, probes, and revox on every domain before launching
        // asynchronous GPU STEP commands.
        let mut launch: Vec<(u64, usize, V3, Vec<(V3, V3)>, f64, f64)> = Vec::with_capacity(self.domains.len());
        for d in self.domains.iter_mut() {
            launch.push(d.prepare_async_step(sim, thermal, t0, dt, field)?);
        }
        // Acquire per-GPU concurrency permits in canonical ascending `device_id` order before
        // dispatching any `STEP`, stored via RAII on `AsyncStepPending` (automatically dropped
        // on partial error or completion).
        let batch_permits = helper::acquire_gpu_permits_ordered(
            self.domains.iter().filter_map(|d| d.helper.gpu_slot()),
        );
        // Pass 2: dispatch non-blocking STEP commands across all domains so GPU execution overlaps
        // concurrently with Chrono substeps on the CPU.
        for (i, (nsteps, revox_eff, u_world, pred_vel, t0_exch, dt_exch)) in launch.into_iter().enumerate() {
            let name = self.domains[i].comp.clone();
            let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
            if let Err(e) = self.domains[i]
                .helper
                .send_async_with_external_permit(&format!("STEP {nsteps} {revox_eff} {}", field as i32))
                .map_err(ctx)
            {
                for prev in &mut self.domains[..i] {
                    if prev.async_flight.take().is_some() {
                        let _ = prev.helper.recv_async_draining(Duration::from_secs(30));
                    }
                }
                drop(batch_permits);
                return Err(e);
            }
            self.domains[i].async_flight = Some(AsyncFlight {
                t0: t0_exch,
                dt: dt_exch,
                dt_study: dt,
                nsteps,
                field,
                u_world,
                pred_vel,
            });
        }
        self.async_pending = Some(AsyncStepPending {
            t0,
            dt,
            _gpu_permits: batch_permits,
        });
        Ok(true)
    }

    /// Collects replies from all in-flight asynchronous `STEP` commands started by
    /// [`CfdRt::begin_async_step`] (without external thermal-network updates).
    pub fn finish_async_step(&mut self, sim: &mut crate::chrono::Sim, t1: f64, dt: f64) -> Result<(), String> {
        self.finish_async_step_with_thermal(sim, None, t1, dt)
    }

    /// Collects replies from all in-flight asynchronous `STEP` commands started by
    /// [`CfdRt::begin_async_step_with_thermal`], updates fluid loads (with Robin drag impedance),
    /// external thermal-network Robin heat transfer (when `thermal` is `Some`), particle
    /// cloud velocities & spatial gradients, probes, fields, and result channels at `t1`.
    pub fn finish_async_step_with_thermal(
        &mut self,
        sim: &mut crate::chrono::Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        t1: f64,
        dt: f64,
    ) -> Result<(), String> {
        let Some(pending) = self.async_pending.take() else {
            return Ok(());
        };
        let AsyncStepPending {
            t0: t0_flight,
            dt: dt_flight,
            _gpu_permits,
        } = pending;
        let g = self.g;
        let mut first_err: Option<String> = None;
        for d in self.domains.iter_mut() {
            if let Some(flight) = d.async_flight.take() {
                if first_err.is_some() {
                    let _ = d.helper.recv_async_draining(Duration::from_secs(30));
                    continue;
                }
                let name = d.comp.clone();
                let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
                let res = (|| -> Result<(), String> {
                    let (pre, r) = d.helper.recv_async_draining(T_STEP).map_err(ctx)?;
                    d.apply_pipelined_replies(&pre);
                    let umax_fresh = !d.frozen_active && (flight.field || d.step_calls < 4 || (d.step_calls % 8 == 0));
                    d.process_step_reply(
                        sim,
                        thermal.as_deref_mut(),
                        r,
                        flight.t0,
                        flight.dt,
                        flight.dt_study,
                        flight.nsteps,
                        flight.field,
                        flight.u_world,
                        g,
                        true,
                        Some(&flight.pred_vel),
                    )?;
                    d.update_auto_freeze(flight.t0, flight.dt, flight.nsteps, umax_fresh)?;
                    Ok(())
                })();
                if let Err(e) = res {
                    first_err = Some(e);
                }
            }
        }
        drop(_gpu_permits);
        if let Some(e) = first_err {
            return Err(e);
        }
        let dt_use = if dt > 0.0 && dt.is_finite() { dt } else { dt_flight };
        let t0_use = if t1.is_finite() { t1 - dt_use } else { t0_flight };
        self.finish_step(t0_use, dt_use);
        Ok(())
    }

    /// Maximum staggered added-mass feedback ratio `r0 = κ · k_imp / m_s` across coupled moving
    /// bodies for stability and power-bond monitoring.
    pub fn max_added_mass_ratio(&self) -> f64 {
        self.domains
            .iter()
            .flat_map(|d| d.objs.iter())
            .filter(|o| o.apply && (o.flex.is_some() || matches!(o.src, Src::Body(_))))
            .map(|o| o.r0)
            .fold(0.0_f64, f64::max)
    }

    /// Returns `(e_transferred_abs, e_bond_residual)` [J] across all fluid–structure
    /// force/velocity coupling ports over the last exchange step `dt` [s] (Sadjina et al. 2017,
    /// *Engineering with Computers* 33:607):
    ///
    /// - `P_struct = F_ext · v_mid + T_ext · w_mid` (mechanical power delivered to Chrono)
    /// - `P_fluid  = F_now · v_lbm + T_now · w_lbm` (mechanical power extracted from LBM)
    /// - `e_transferred_abs = Σ 0.5 · (|P_struct| + |P_fluid|) · dt`
    /// - `e_bond_residual   = Σ (P_struct − P_fluid) · dt`
    pub fn power_bond_work(&self, dt: f64) -> (f64, f64) {
        if !(dt > 0.0 && dt.is_finite()) {
            return (0.0, 0.0);
        }
        let mut e_abs = 0.0_f64;
        let mut e_res = 0.0_f64;
        for d in &self.domains {
            for o in &d.objs {
                if !o.apply || !o.bond_valid {
                    continue;
                }
                let v_mid = scale(add(o.bond_v_prev, o.v), 0.5);
                let w_mid = scale(add(o.bond_w_prev, o.w), 0.5);
                let p_struct = dot(o.bond_f_ext, v_mid) + dot(o.bond_tq_ext, w_mid);
                let p_fluid = dot(o.f, o.bond_v_lbm) + dot(o.tq, o.bond_w_lbm);
                if p_struct.is_finite() && p_fluid.is_finite() {
                    e_abs += 0.5 * (p_struct.abs() + p_fluid.abs()) * dt;
                    e_res += (p_struct - p_fluid) * dt;
                }
            }
        }
        (e_abs, e_res)
    }

    /// Refreshes velocity-dependent substep loads across all CFD domains:
    /// 1. Spatial-gradient Taylor Schiller–Naumann drag on CFD-coupled particle clouds.
    /// 2. Robin/impedance-stabilized drag forces on light rigid bodies.
    pub fn refresh_substep_loads(&mut self, sim: &mut crate::chrono::Sim, dt_sub: f64) {
        for dom in &mut self.domains {
            let (nu, rho, g_dom, dx, dim3) = (dom.nu, dom.rho, dom.g_dom, dom.dx, dom.dim3);
            for cl in &mut dom.clouds {
                compute_and_apply_cloud_drag(cl, sim, nu, rho, g_dom, dx, dt_sub);
            }
            for o in &mut dom.objs {
                if o.d_imp > 0.0 {
                    o.refresh_robin_load(sim, rho, dt_sub, dim3);
                }
            }
        }
    }

    /// Recomputes velocity-dependent drag forces on CFD-coupled particle clouds and Robin-damped
    /// light rigid bodies using the fluid state cached at the last CFD exchange and current Chrono
    /// positions and velocities.
    pub(crate) fn refresh_cloud_drag(&mut self, sim: &mut crate::chrono::Sim, dt_sub: f64) {
        self.refresh_substep_loads(sim, dt_sub);
    }

    /// Whether the domains are strongly coupled (`fsi_iter` > 1): `Built::step` then calls `coupled_step` in place of
    /// `step` and the Chrono step.
    pub fn strong(&self) -> bool {
        self.strong.is_some()
    }

    /// Interface velocities of the coupled structures (absolute frame): rigid bodies v and ω·L (L the object's reach,
    /// so both parts are speeds), FE parts the velocities of their coupled nodes.
    fn interface(&self, sim: &mut Sim) -> Vec<f64> {
        let mut x = vec![];
        for d in &self.domains {
            for o in d.objs.iter().filter(|o| o.apply && o.rotor.is_none()) {
                match (&o.flex, o.src) {
                    (Some(fx), _) => {
                        for s in sim.nodes_state(&fx.nodes) {
                            x.extend_from_slice(&s[3..6]);
                        }
                    }
                    (None, Src::Body(b)) => {
                        let s = sim.body_get(b);
                        let l = o.reach.max(d.dx);
                        x.extend_from_slice(&[s[7], s[8], s[9], s[10] * l, s[11] * l, s[12] * l]);
                    }
                    (None, Src::Fixed) => {}
                }
            }
        }
        x
    }

    /// Sets (Some) or clears (None) the interface velocities the lattice holds in the coming calls (layout of `interface`).
    fn set_guess(&mut self, x: Option<&[f64]>) {
        let mut i = 0;
        for d in self.domains.iter_mut() {
            let dx = d.dx;
            for o in d.objs.iter_mut().filter(|o| o.apply && o.rotor.is_none()) {
                match (o.flex.as_ref().map(|fx| fx.nodes.len()), o.src) {
                    (Some(n), _) => {
                        o.guess = x.map(|x| (0..n).map(|k| [x[i + 3 * k], x[i + 3 * k + 1], x[i + 3 * k + 2]]).collect());
                        i += 3 * n;
                    }
                    (None, Src::Body(_)) => {
                        let l = o.reach.max(dx);
                        o.guess = x.map(|x| vec![[x[i], x[i + 1], x[i + 2]], [x[i + 3] / l, x[i + 4] / l, x[i + 5] / l]]);
                        i += 6;
                    }
                    (None, Src::Fixed) => {}
                }
            }
        }
    }

    /// Strongly coupled study step: the lattice and Chrono are saved at the start,
    /// then each sub-iteration uploads the guess ũ_k of the interface velocities (held by the lattice over the call),
    /// runs the lattice call, applies its loads and takes the Chrono step; the velocities at its end u(F_k) give the
    /// residual r_k = u(F_k) − ũ_k and, unless ‖r_k‖ ≤ tol·(‖uⁿ‖ + 0.01·u_ref·√N), the next guess (Aitken / IQN-ILS) after
    /// both are restored. Converged, the lattice saw the structure move with its end-of-step velocity (an implicit
    /// interface, stable for any added-mass ratio). The thermal network and the other domains are not iterated (the
    /// caller runs them around this call).
    pub fn coupled_step(&mut self, sim: &mut Sim, mut thermal: Option<&mut crate::thermal_net::Runtime>, mut gas: Option<&mut crate::gas::link::GasRt>, t0: f64, dt: f64) -> Result<(), String> {
        let Some(mut sc) = self.strong.take() else {
            self.step(sim, thermal, gas, t0, dt)?;
            return sim.step(dt);
        };
        let field = std::mem::take(&mut self.want_field);
        let res = (|| -> Result<(), String> {
            for d in self.domains.iter_mut() {
                d.save()?;
            }
            sim.state_save().map_err(|e| format!("strong fluid–structure coupling: the Chrono system cannot be saved for the sub-iterations ({e}); set 'Coupling iterations' to 1"))?;
            let u_n = self.interface(sim);
            // predictor: uⁿ + Δt·aⁿ with aⁿ from the last two steps
            let mut x = match sc.u_prev.as_ref() {
                Some(up) if up.len() == u_n.len() => u_n.iter().zip(up).map(|(a, b)| 2.0 * a - b).collect(),
                _ => u_n.clone(),
            };
            sc.update.reset();
            // relative to the interface speed, with a floor of 1 % of the reference speed per component: a floor of the
            // full reference speed accepted the predictor of a slow structure at once (an error of tol·u_ref per step,
            // amplified by the added-mass ratio in the next one)
            let scale_r = coupling::l2(&u_n) + RES_FLOOR * sc.u_ref * (u_n.len().max(1) as f64).sqrt();
            let mut k = 0usize;
            let mut res;
            loop {
                if k > 0 {
                    for d in self.domains.iter_mut() {
                        d.restore()?;
                    }
                    sim.state_restore_fsi().map_err(|e| format!("strong fluid–structure coupling: the Chrono system cannot be restored ({e})"))?;
                }
                self.set_guess(Some(&x));
                self.step_all_domains(sim, thermal.as_deref_mut(), gas.as_deref_mut(), t0, dt, field)?;
                sim.step(dt)?;
                let xt = self.interface(sim);
                let r: Vec<f64> = xt.iter().zip(&x).map(|(a, b)| a - b).collect();
                res = coupling::l2(&r) / scale_r.max(1e-300);
                k += 1;
                if !res.is_finite() {
                    return Err(format!("strong fluid–structure coupling: the sub-iterations diverged at t = {} s (non-finite interface velocities): use a smaller Run Setup step", fmt(t0 + dt)));
                }
                if res <= sc.tol || k >= sc.max_iter {
                    break;
                }
                x = sc.update.next(&x, &xt);
            }
            if res > sc.tol {
                sc.unconverged += 1;
                if sc.unconverged == 1
                    && let Some(d) = self.domains.first_mut()
                {
                    d.warnings.push(format!(
                        "{}: Warning: the strong fluid–structure coupling reached its {} sub-iterations at t = {} s with the interface residual {} (tolerance {}): the step was accepted as it is; raise 'Coupling iterations' or the tolerance, or use a smaller Run Setup step (the metric 'steps at the coupling iteration limit' counts such steps)",
                        d.comp,
                        k,
                        fmt(t0 + dt),
                        fmt(res),
                        fmt(sc.tol)
                    ));
                }
            }
            for d in self.domains.iter_mut() {
                d.cpl_iters = k as f64;
                d.cpl_res = res;
                d.saved = None;
            }
            sc.u_prev = Some(u_n);
            sc.steps += 1;
            sc.iters += k;
            Ok(())
        })();
        self.set_guess(None);
        self.strong = Some(sc);
        res?;
        self.finish_step(t0, dt);
        Ok(())
    }

    /// Bookkeeping after the domains took a study step: combined rotor tones, second-half histories and means, channels.
    fn finish_step(&mut self, t0: f64, dt: f64) {
        // several rotors: their tones add at one microphone, with the phase each rotor has now
        let nh = self.combined_info().map(|(_, nh)| nh);
        if let Some(nh) = nh {
            let mut logs: Vec<&mut acoustic::TonalLog> = self.domains.iter_mut().flat_map(|d| d.objs.iter_mut()).filter_map(|o| o.rotor.as_mut().map(|r| &mut r.tonal)).collect();
            self.comb = acoustic::combine_tones(&mut logs, nh).unwrap_or_else(|| acoustic::Combined::new(nh));
        }
        if t0 + dt >= 0.5 * self.t_end {
            for d in self.domains.iter_mut() {
                let u = norm(d.u_rel);
                for o in d.objs.iter_mut().filter(|o| o.rotor.is_none()) {
                    o.lift_hist.push((t0 + dt, o.lift));
                    o.u_sum += u;
                }
                // rotor loads averaged over the second half of the run (tonal source of wave based acoustics)
                for r in d.objs.iter_mut().filter_map(|o| o.rotor.as_mut()) {
                    r.tonal.accumulate();
                }
            }
        }
        let vals = self.values();
        self.out = vals.iter().map(|x| x.3).collect();
        if t0 + dt >= 0.5 * self.t_end {
            for m in self.means.iter_mut() {
                if let Some(x) = vals.iter().find(|x| x.0 == m.0 && x.1 == m.1) {
                    m.3 += x.3;
                    m.4 += 1.0;
                }
            }
        }
    }

    /// The component that carries the combined rotor channels (the first domain with a rotor) and the largest
    /// number of blade passing harmonics of the rotors, when the model has two rotors or more.
    pub fn combined_info(&self) -> Option<(&str, usize)> {
        let rotors = || self.domains.iter().flat_map(|d| d.objs.iter()).filter_map(|o| o.rotor.as_ref());
        if rotors().count() < 2 {
            return None;
        }
        let dom = self.domains.iter().find(|d| d.objs.iter().any(|o| o.rotor.is_some()))?;
        Some((dom.comp.as_str(), rotors().map(|r| r.harmonics).max().unwrap_or(1)))
    }

    /// Tonal source records of the rotors (component name, record), for the audio recorder.
    pub fn rotor_logs(&self) -> impl Iterator<Item = (&str, &acoustic::TonalLog)> {
        self.domains.iter().flat_map(|d| d.objs.iter()).filter_map(|o| o.rotor.as_ref().map(|r| (o.comp.as_str(), &r.tonal)))
    }

    /// The rotors as sources of wave based acoustics: compact sources with the loads and the speed averaged over
    /// the second half of the run (rotors that have not turned are left out).
    pub fn rotor_tones(&self) -> Vec<acoustic::RotorTones> {
        self.domains
            .iter()
            .flat_map(|d| d.objs.iter())
            .filter_map(|o| {
                let r = o.rotor.as_ref()?;
                let (src, omega) = r.tonal.mean()?;
                (omega.abs() > 1e-6).then(|| acoustic::RotorTones { comp: o.comp.clone(), src, omega, harmonics: r.harmonics })
            })
            .collect()
    }

    /// Field frames of the run (taken once, at the end).
    pub fn viz(&mut self) -> Option<CfdViz> {
        let domains: Vec<DomainViz> = self.domains.iter_mut().map(|d| std::mem::take(&mut d.viz)).collect();
        if domains.is_empty() { None } else { Some(CfdViz { domains }) }
    }

    /// Scalar results: means over the second half of the run.
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        // strong coupling: sub-iterations per step over the run and the steps accepted at the iteration limit
        if let (Some(sc), Some(d)) = (self.strong.as_ref(), self.domains.first()) {
            out.push((d.comp.clone(), "mean coupling iterations".into(), sc.iters as f64 / sc.steps.max(1) as f64, "-".into()));
            out.push((d.comp.clone(), "steps at the coupling iteration limit".into(), sc.unconverged as f64, "-".into()));
        }
        // Strouhal number of the lift oscillation: frequency from the upward mean crossings over the second half
        for o in self.domains.iter().flat_map(|d| d.objs.iter()) {
            let h = &o.lift_hist;
            if h.len() < 8 {
                continue;
            }
            let mean = h.iter().map(|x| x.1).sum::<f64>() / h.len() as f64;
            let rms = (h.iter().map(|x| (x.1 - mean).powi(2)).sum::<f64>() / h.len() as f64).sqrt();
            // a lift oscillation, not the step-to-step jitter of a re-voxelized body or a steady wake: a moving average over
            // 5 samples, upward crossings with a hysteresis of half the rms
            let sm: Vec<(f64, f64)> = (0..h.len()).map(|i| {
                let (lo, hi) = (i.saturating_sub(2), (i + 3).min(h.len()));
                (h[i].0, h[lo..hi].iter().map(|x| x.1).sum::<f64>() / (hi - lo) as f64 - mean)
            }).collect();
            let rms_s = (sm.iter().map(|x| x.1 * x.1).sum::<f64>() / sm.len() as f64).sqrt();
            if rms_s <= 1e-12 || rms_s < 0.5 * rms {
                continue;
            }
            let hy = 0.5 * rms_s;
            let (mut armed, mut ups) = (false, vec![]);
            for w in sm.windows(2) {
                if w[0].1 < -hy {
                    armed = true;
                }
                if armed && w[0].1 < 0.0 && w[1].1 >= 0.0 {
                    ups.push(w[0].0 + (w[1].0 - w[0].0) * (-w[0].1) / (w[1].1 - w[0].1));
                    armed = false;
                }
            }
            if ups.len() >= 3 {
                let f = (ups.len() - 1) as f64 / (ups[ups.len() - 1] - ups[0]);
                let u = o.u_sum / h.len() as f64;
                out.push((o.comp.clone(), "lift frequency (second half)".into(), f, "Hz".into()));
                if u > 1e-9 {
                    out.push((o.comp.clone(), "Strouhal number f·L/U∞".into(), f * o.l_char / u, "-".into()));
                }
            }
        }
        // FW-H observers: level and peak since the surface is fully heard
        for f in self.domains.iter().flat_map(|d| d.fwh.iter()) {
            for i in 0..f.n_obs() {
                out.push((f.comp.clone(), format!("OASPL observer {}", i + 1), f.oaspl(i), "dB".into()));
                out.push((f.comp.clone(), format!("rms p' observer {}", i + 1), f.rms(i), "Pa".into()));
                out.push((f.comp.clone(), format!("peak p' observer {}", i + 1), f.peak(i), "Pa".into()));
            }
        }
        for (c, n, u, s, k) in &self.means {
            if *k > 0.0 {
                out.push((c.clone(), format!("mean {n} (second half)"), s / k, u.clone()));
            }
        }
        // lift/drag ratio of the means (not the mean of the instantaneous ratio, which a drag crossing zero spoils)
        for o in self.domains.iter().flat_map(|d| d.objs.iter()).filter(|o| o.rotor.is_none()) {
            let mean = |n: &str| self.means.iter().find(|m| m.0 == o.comp && m.1 == n && m.4 > 0.0).map(|m| m.3 / m.4);
            if let (Some(l), Some(dr)) = (mean("lift"), mean("drag"))
                && dr.abs() > 1e-12
            {
                out.push((o.comp.clone(), "mean lift/drag ratio L/D (second half)".into(), l / dr, "-".into()));
            }
        }
    }

    /// Engine console lines printed since the last call (run log).
    pub fn take_console(&mut self) -> Vec<String> {
        let mut v: Vec<String> = self.domains.iter_mut().flat_map(|d| std::mem::take(&mut d.warnings)).collect();
        v.extend(self.domains.iter().flat_map(|d| {
            d.helper
                .take_console()
                .into_iter()
                .filter(|l| l.contains("Warning") || l.contains("Error"))
                .map(move |l| format!("{}: {l}", d.comp))
        }));
        v
    }
}

fn v_push_spl(put: &mut impl FnMut(&str, &str, &'static str, f64), comp: &str, m: usize, p: f64) {
    put(comp, &format!("SPL BPF{}", m + 1), "dB", acoustic::spl(p));
}

impl crate::assemble::Built {
    /// Advances the CFD domains over a study step (after the gas network, before the Chrono step).
    pub(crate) fn cfd_step(&mut self, t0: f64, dt: f64) -> Result<(), String> {
        if let Some(c) = self.cfd.as_mut() {
            c.step(&mut self.sim, self.thermal.as_mut(), self.gas.as_mut(), t0, dt)?;
        }
        Ok(())
    }

    /// Whether the CFD domains are strongly coupled to Chrono ('Coupling iterations' > 1): the study step then calls
    /// `cfd_coupled_step` in place of `cfd_step` and the Chrono step.
    pub(crate) fn cfd_strong(&self) -> bool {
        self.cfd.as_ref().is_some_and(|c| c.strong())
    }

    /// Strongly coupled CFD + Chrono step (sub-iterations; it takes the Chrono step itself).
    pub(crate) fn cfd_coupled_step(&mut self, t0: f64, dt: f64) -> Result<(), String> {
        if let Some(td) = self.tendon.as_mut() {
            td.pre_step(&mut self.sim, dt)?;
        }
        if let Some(he) = self.hydroelastic.as_mut() {
            he.pre_step(&mut self.sim, dt)?;
        }
        if let Some(vb) = self.vbd.as_mut() {
            vb.pre_step(&mut self.sim, dt)?;
        }
        let r = match self.cfd.as_mut() {
            Some(c) => c.coupled_step(&mut self.sim, self.thermal.as_mut(), self.gas.as_mut(), t0, dt),
            None => self.sim.step(dt),
        };
        r?;
        if let Some(td) = self.tendon.as_mut() {
            td.post_step(&mut self.sim)?;
        }
        if let Some(he) = self.hydroelastic.as_mut() {
            he.post_step(&mut self.sim)?;
        }
        if let Some(vb) = self.vbd.as_mut() {
            vb.post_step(&mut self.sim)?;
        }
        Ok(())
    }
}

// ----------------------------------------------------------------------------------- model checks

/// Compute devices seen by an installed CFD helper with runtime/backend metadata (asked once per process).
pub(crate) fn device_info_list() -> &'static Option<Vec<DeviceInfo>> {
    static INFOS: std::sync::OnceLock<Option<Vec<DeviceInfo>>> = std::sync::OnceLock::new();
    INFOS.get_or_init(|| helper::device_infos().ok())
}

fn gravity_confined(dp: &P, dim3: bool, g_dom: V3) -> bool {
    (g_dom[0].abs() <= 1e-12 || dp.choice("bc_x") == BCS[2])
        && (g_dom[1].abs() <= 1e-12 || dp.choice("bc_y") == BCS[2])
        && (!dim3 || g_dom[2].abs() <= 1e-12 || dp.choice("bc_z") == BCS[2])
}

/// Device bytes per cell estimate of `cfd_domain` `dp`, accounting for lattice (`D2Q9`/`D3Q19`/`D3Q27`),
/// DDF precision (`FP32`/`FP16S`), thermal lattice, free-surface VOF, and transported scalars.
fn domain_bytes_per_cell(dp: &P, dim3: bool) -> f64 {
    let q = if !dim3 {
        9.0
    } else if dp.choice("dim") == DIMS[2] || dp.choice("lattice") == "D3Q27" {
        27.0
    } else {
        19.0
    };
    let bpe = match dp.choice("precision").as_str() {
        p if p == PRECISIONS[1] => 4.0,
        p if p == PRECISIONS[2] => 2.0,
        _ => if dim3 { 2.0 } else { 4.0 },
    };
    let thermal = dp.boolean("thermal");
    let fs = dp.boolean("free_surface");
    // 29 B/cell base overhead (flags, rho, u, f_field) preserves 65 B (2D D2Q9 FP32) and 67 B (3D D3Q19 FP16S)
    29.0
        + q * bpe
        + if thermal { 32.0 } else { 0.0 }
        + if fs { 28.0 } else { 0.0 }
        + scalar_bytes(dp)
}

/// Device memory in bytes that the lattices of the CFD domains of case `case` need (the estimate of the model check):
/// the total of the domains that leave the device to the program (attribute −1 and empty `devices`), and `(device id, bytes)`
/// for domains that name `device` or multi-GPU `devices` (weighted by explicit `device_weights` when given, else by slot count).
/// Used to spread parallel cases over several devices (`run::CasePlan`).
pub(crate) fn lattice_demand(project: &Project, case: usize) -> (f64, Vec<(i32, f64)>) {
    // strong coupling (any domain): every lattice keeps a saved copy
    let any_strong = project.components.iter().any(|c| c.kind == "cfd_domain" && P { comp: c, project, case }.int("fsi_iter").unwrap_or(1) > 1);
    let mut auto = 0.0;
    let mut explicit = vec![];
    for c in project.components.iter().filter(|c| c.kind == "cfd_domain") {
        let dp = P { comp: c, project, case };
        let dim3 = is_dim3(&dp.choice("dim"));
        let (Ok((_, size)), Ok(cells)) = (domain_bounds(project, case, c, dim3), dp.int("cells")) else { continue };
        let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
        let dx = longest / cells.max(8) as f64;
        let n = |s: f64| (s / dx).round().max(4.0);
        let count = n(size[0]) * n(size[1]) * if dim3 { n(size[2]) } else { 1.0 };
        let copies = if any_strong { 2.0 } else { 1.0 };
        let bytes = copies * count * domain_bytes_per_cell(&dp, dim3);
        if !bytes.is_finite() {
            continue;
        }
        if let Ok(dev_ids) = parse_device_ids(&dp.text("devices"))
            && !dev_ids.is_empty()
        {
            let parsed_w = parse_device_weights(&dp.text("device_weights"), Some(dev_ids.len())).ok();
            for (id, share) in per_device_weight_shares(&dev_ids, parsed_w.as_ref()) {
                explicit.push((id, bytes * share));
            }
            continue;
        }
        match dp.int("device") {
            Ok(d) if d >= 0 => explicit.push((d, bytes)),
            _ => auto += bytes,
        }
    }
    (auto, explicit)
}

/// Device bytes per cell of the transported scalars of a domain (species and the passive temperature, with the
/// source map and the cell masses), 0 without them.
fn scalar_bytes(dp: &P) -> f64 {
    let mut names: Vec<String> = dp.text("species").split([',', ';', ' ']).map(|s| s.trim().to_uppercase()).filter(|s| !s.is_empty()).collect();
    if REACTIONS[1..].contains(&dp.choice("reaction").as_str()) {
        // the reactions transport their fuels, O2 and (at most) CO2 and H2O too
        names.extend(dp.text("r_fuels").split([',', ';', ' ']).map(|s| s.trim().to_uppercase()).filter(|s| !s.is_empty()));
        names.extend(["O2", "CO2", "H2O"].map(String::from));
        names.sort();
        names.dedup();
    }
    let ns = names.len();
    let nt = usize::from(!dp.boolean("thermal") && dp.boolean("passive_t"));
    if ns + nt == 0 { 0.0 } else { (8 * (ns + nt) + 6) as f64 }
}

/// Whether the body interface of component `id` is wired to a shell part.
fn peers_are_shell(p: &Project, id: u32) -> bool {
    p.connections.iter().any(|x| {
        let other = if x.a.comp == id && x.a.interface == "body" {
            x.b.comp
        } else if x.b.comp == id && x.b.interface == "body" {
            x.a.comp
        } else {
            return false;
        };
        p.comp(other).is_some_and(|c| c.kind == "fe_shell")
    })
}

pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let err = |out: &mut Vec<Issue>, c: u32, m: String| out.push(Issue { error: true, comp: Some(c), conn: None, msg: m });
    let warn = |out: &mut Vec<Issue>, c: u32, m: String| out.push(Issue { error: false, comp: Some(c), conn: None, msg: m });
    let comps: Vec<&crate::model::Component> = p.components.iter().filter(|c| is_cfd(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let wired = |id: u32, interface: &str| p.connections.iter().any(|c| (c.a.comp == id && c.a.interface == interface) || (c.b.comp == id && c.b.interface == interface));
    // strong coupling (any domain): every lattice keeps a saved copy on the device
    let any_strong = comps.iter().any(|c| c.kind == "cfd_domain" && P { comp: c, project: p, case: 0 }.int("fsi_iter").unwrap_or(1) > 1);
    let get = |c: &crate::model::Component, k: &str| -> String {
        match c.params.get(k) {
            Some(crate::model::Value::Choice(s)) | Some(crate::model::Value::Text(s)) => s.clone(),
            Some(crate::model::Value::Bool(b)) => b.to_string(),
            _ => match crate::library::def(&c.kind).and_then(|d| d.param(k)).map(|x| x.default.clone()) {
                Some(crate::model::Value::Choice(s)) | Some(crate::model::Value::Text(s)) => s,
                Some(crate::model::Value::Bool(b)) => b.to_string(),
                _ => String::new(),
            },
        }
    };
    for c in &comps {
        if c.kind == "cfd_domain" {
            let topopt_driven = crate::validate::analysis_map::is_wired_to_any_analysis(p, c.id);
            if p.study.kind != StudyKind::Transient && !topopt_driven {
                warn(out, c.id, "CFD runs in the Transient study only: the domain is ignored in this study".into());
            }
            let dim3 = is_dim3(&get(c, "dim"));
            let thermal = get(c, "thermal") == "true";
            let free_surface = get(c, "free_surface") == "true";
            let (dev_ids, devs_ok) = match parse_device_ids(&get(c, "devices")) {
                Ok(v) => (v, true),
                Err(e) => {
                    err(out, c.id, e);
                    (vec![], false)
                }
            };
            let expected_devs = devs_ok.then_some(if dev_ids.is_empty() { 1 } else { dev_ids.len() });
            let parsed_weights = match parse_device_weights(&get(c, "device_weights"), expected_devs) {
                Ok(w) => Some(w),
                Err(e) => {
                    err(out, c.id, e);
                    None
                }
            };
            if free_surface {
                if thermal {
                    err(out, c.id, "'Free surface (VOF)' cannot be combined with 'Heat transfer and buoyancy' (thermal=1)".into());
                }
                if get(c, "passive_t") == "true" {
                    err(out, c.id, "'Free surface (VOF)' cannot be combined with 'Passive temperature field'".into());
                }
                if !get(c, "species").trim().is_empty() {
                    err(out, c.id, "'Free surface (VOF)' cannot be combined with 'Transported species'".into());
                }
                if get(c, "reaction") != REACTIONS[0] {
                    err(out, c.id, "'Free surface (VOF)' cannot be combined with 'Reactions in the flow'".into());
                }
                if (P { comp: c, project: p, case: 0 }).int("fsi_iter").unwrap_or(1) > 1 {
                    err(out, c.id, "'Free surface (VOF)' cannot be combined with strong fluid–structure coupling ('Coupling iterations' > 1)".into());
                }
                if get(c, "fsi") == FSI_MODES[2] {
                    err(out, c.id, "'Free surface (VOF)' cannot be combined with 'Detailed for every object' (immersed boundary markers)".into());
                }
                let ca = (P { comp: c, project: p, case: 0 }).num("contact_angle").unwrap_or(90.0);
                if !(0.0..=180.0).contains(&ca) {
                    err(out, c.id, "VOF wall contact angle θ_w must lie in [0°, 180°]".into());
                }
            }
            let dp_chk = P { comp: c, project: p, case: 0 };
            if get(c, "rheology") == RHEOLOGIES[1] {
                let nu0 = dp_chk.num("nu_zero").unwrap_or(0.0);
                let nui = dp_chk.num("nu_inf").unwrap_or(0.0);
                let lam = dp_chk.num("cy_lambda").unwrap_or(-1.0);
                let n_cy = dp_chk.num("cy_n").unwrap_or(-1.0);
                let a_cy = dp_chk.num("cy_a").unwrap_or(0.0);
                if nu0 <= 0.0 || nui <= 0.0 || lam < 0.0 || n_cy < 0.0 || a_cy <= 0.0 {
                    err(out, c.id, "Carreau-Yasuda rheology requires ν₀ > 0, ν_∞ > 0, λ >= 0, n >= 0, a > 0".into());
                }
            }
            let freeze_t = dp_chk.num("frozen_flow_after").unwrap_or(0.0);
            if freeze_t < 0.0 {
                err(out, c.id, "'Freeze flow after time' must be >= 0".into());
            } else if freeze_t > 0.0 && free_surface {
                err(out, c.id, "frozen-flow acceleration cannot be combined with 'Free surface (VOF)'".into());
            } else if freeze_t > 0.0 && !thermal && get(c, "passive_t") != "true" && get(c, "species").trim().is_empty() && get(c, "reaction") == REACTIONS[0] {
                warn(out, c.id, "'Freeze flow after time' > 0 without thermal, passive temperature, species, or reactions freezes all advancing fields".into());
            }
            let mhd_sigma = dp_chk.num("mhd_sigma").unwrap_or(0.0);
            let mhd_wall_c = dp_chk.num("mhd_wall_c").unwrap_or(-1.0);
            let mhd_b = dp_chk.vec3("mhd_b_vec").unwrap_or([0.0; 3]);
            if mhd_sigma < 0.0 {
                err(out, c.id, "MHD electrical conductivity σ must be >= 0".into());
            }
            if mhd_wall_c < 0.0 && (mhd_wall_c + 1.0).abs() > 1e-5 {
                err(out, c.id, "MHD wall conductance ratio c_w must be >= 0 (or −1 for fixed E)".into());
            }
            if free_surface && mhd_sigma > 0.0 && norm(mhd_b) > 0.0 {
                err(out, c.id, "MHD cannot be combined with 'Free surface (VOF)'".into());
            }
            if !topopt_driven && helper::locate_lbm().is_none() {
                warn(
                    out,
                    c.id,
                    "the omp-lbm CFD helper is not installed (cargo build --release -p lbm --bin omp-lbm); the run will fail".into(),
                );
            } else if !topopt_driven && p.study.kind == StudyKind::Transient {
                match device_info_list() {
                    None => {}
                    Some(devs) if devs.is_empty() => warn(
                        out,
                        c.id,
                        "no compute device found: the CFD run will fail. Install a GPU driver (CUDA / Vulkan / Metal / DX12), or a CPU runtime (lavapipe / WARP); 'omp-cli cfd-devices' lists what omp-lbm finds".into(),
                    ),
                    Some(devs) => {
                        if !dev_ids.is_empty() {
                            let mut runtimes: Vec<&str> = Vec::new();
                            for &did in &dev_ids {
                                match devs.iter().find(|d| d.id == did) {
                                    Some(di) if !di.runtime.is_empty() => runtimes.push(di.runtime.as_str()),
                                    None => warn(out, c.id, format!("device id {did} in 'Devices' was not found in 'omp-cli cfd-devices'")),
                                    _ => {}
                                }
                            }
                            runtimes.sort_unstable();
                            runtimes.dedup();
                            if runtimes.len() > 1 {
                                err(out, c.id, format!("'Devices' mixes compute runtimes ({}): all sub-domains of a domain must use one runtime", runtimes.join(", ")));
                            }
                        }
                        // lattice memory: DDFs, density, velocity, flags and force field (+ temperature, free surface, scalars)
                        let dp = P { comp: c, project: p, case: 0 };
                        if let (Ok((_, size)), Ok(cells)) = (domain_bounds(p, 0, c, dim3), dp.int("cells")) {
                            let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
                            let dx = longest / cells.max(8) as f64;
                            let n = |s: f64| (s / dx).round().max(4.0);
                            let count = n(size[0]) * n(size[1]) * if dim3 { n(size[2]) } else { 1.0 };
                            // strong coupling keeps a second copy of the lattice on the device
                            let copies = if any_strong { 2.0 } else { 1.0 };
                            let bytes = copies * count * domain_bytes_per_cell(&dp, dim3);
                            if !dev_ids.is_empty() {
                                for (did, share) in per_device_weight_shares(&dev_ids, parsed_weights.as_ref()) {
                                    let per_dev = bytes * share;
                                    if let Some(d) = devs.iter().find(|d| d.id == did)
                                        && per_dev > 0.9 * d.mem_mb as f64 * 1048576.0
                                    {
                                        warn(
                                            out,
                                            c.id,
                                            format!(
                                                "the sub-domains on device {} ({}) need about {} MB of {} M cells total, more than its {} MB VRAM",
                                                d.id,
                                                d.name,
                                                fmt((per_dev / 1048576.0).round()),
                                                fmt(count / 1e6),
                                                d.mem_mb
                                            ),
                                        );
                                    }
                                }
                            } else {
                                let want = dp.int("device").unwrap_or(-1);
                                let dev = devs.iter().find(|d| d.id == want as i32).or_else(|| devs.iter().max_by_key(|d| d.mem_mb));
                                if let Some(d) = dev
                                    && bytes > 0.9 * d.mem_mb as f64 * 1048576.0
                                {
                                    warn(
                                        out,
                                        c.id,
                                        format!(
                                            "the lattice of {} M cells needs about {} MB, more than the {} MB of '{}': reduce 'Cells along the longest side' (memory grows with its cube in 3D) or the box size (strong coupling, 'Coupling iterations' > 1, doubles it)",
                                            fmt(count / 1e6),
                                            fmt((bytes / 1048576.0).round()),
                                            d.mem_mb,
                                            d.name
                                        ),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            // the free stream against faces that do not let it through, and a free stream that reverses
            let dp = P { comp: c, project: p, case: 0 };
            let mut u_inf_peak = 0.0_f64;
            if let Ok(dir) = dp.vec3("dir") {
                let dir = if dim3 { unit(dir) } else { unit([dir[0], dir[1], 0.0]) };
                let u_inf = dp.func("u_inf");
                let ns = 400;
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for i in 0..=ns {
                    let u = u_inf.eval(p.study.t_end * i as f64 / ns as f64);
                    lo = lo.min(u);
                    hi = hi.max(u);
                }
                u_inf_peak = lo.abs().max(hi.abs());
                if u_inf_peak > 1e-12 {
                    for (k, key, axis) in [(0, "bc_x", "x"), (1, "bc_y", "y"), (2, "bc_z", "z")] {
                        if (k == 2 && !dim3) || dir[k].abs() < 1e-6 {
                            continue;
                        }
                        if get(c, key) == BCS[2] {
                            warn(
                                out,
                                c.id,
                                format!(
                                    "the free-stream direction has a component along {axis} ({}) but the {axis} faces are no-slip walls: the flow cannot enter or leave through them and piles up against them. Use far-field faces along the flow, or a direction along the walls",
                                    fmt(dir[k])
                                ),
                            );
                        }
                    }
                    if lo < -1e-9 && hi > 1e-9 {
                        warn(
                            out,
                            c.id,
                            format!(
                                "the free-stream speed U∞(t) reverses (from {} to {} m/s): inflow and outflow faces swap and the wakes of the bodies sweep back over them. Bodies, and flexible parts clamped behind them, that were laid out for one flow direction can buckle or fold onto solids, which ends the run with a diverged lattice. The lattice is also sized by the largest |U∞| (reference speed)",
                                fmt(lo),
                                fmt(hi)
                            ),
                        );
                    }
                }
            }
            if p.study.kind == StudyKind::Transient {
                let u_lat_raw = dp.num("u_lat").unwrap_or(0.1);
                if u_lat_raw > 0.15 + 1e-12 {
                    let ma = u_lat_raw * 3.0_f64.sqrt();
                    warn(
                        out,
                        c.id,
                        format!(
                            "lattice velocity u_lat = {} (lattice Mach number ≈ {}) exceeds 0.15: incompressible LBM suffers artificial compressibility errors scaling as Ma² (and instability above ~0.25). Lower 'Lattice velocity of the reference speed' to ≤ 0.10–0.15",
                            fmt(u_lat_raw),
                            fmt(ma)
                        ),
                    );
                }
                let members: Vec<&crate::model::Component> = p
                    .components
                    .iter()
                    .filter(|m| is_cfd(&m.kind) && m.kind != "cfd_domain" && connected_domain(p, m.id).contains(&c.id))
                    .collect();
                let u_ref_given = dp.num("u_ref").ok().filter(|v| *v > 0.0);
                let has_other_speed_src = members.iter().any(|m| matches!(m.kind.as_str(), "cfd_rotor" | "cfd_inlet"))
                    || (thermal && dp.boolean("buoyancy"));
                let u_ref_known = u_ref_given.or_else(|| (!has_other_speed_src && u_inf_peak > 1e-12).then_some(u_inf_peak));
                if let (Some(u_ref), Ok((_, size)), Ok(cells)) = (u_ref_known, domain_bounds(p, 0, c, dim3), dp.int("cells")) {
                    let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
                    let dx = longest / cells.max(8) as f64;
                    let props = fluid_props(&dp.choice("fluid")).or_else(|| {
                        Some([
                            dp.num("rho").ok()?,
                            dp.num("nu").ok()?,
                            dp.num("k").ok()?,
                            dp.num("cp").ok()?,
                            dp.num("beta").ok()?,
                        ])
                    });
                    if let Some([rho, nu, k, cp, _]) = props
                        && rho > 0.0
                        && nu > 0.0
                        && dx > 0.0
                    {
                        let u_lat = u_lat_raw.clamp(1e-4, 0.3);
                        let dt_lbm = u_lat * dx / u_ref;
                        let nu_lat = nu * dt_lbm / (dx * dx);
                        let tau = 3.0 * nu_lat + 0.5;
                        if tau > 1.2 {
                            warn(
                                out,
                                c.id,
                                format!(
                                    "lattice relaxation time τ = {} is large: single-relaxation-time bounce-back walls shift into the fluid and underestimate wall shear and drag (about −13 % at τ = 1.5); use a smaller lattice velocity (τ ≈ 0.93 is best)",
                                    fmt(tau)
                                ),
                            );
                        }
                        if !dim3 && tau - 0.5 < 0.01 {
                            warn(
                                out,
                                c.id,
                                format!(
                                    "lattice relaxation time τ = {} is close to 0.5 (cell Reynolds number {}): the 2D lattice (no subgrid model) may oscillate or diverge; use more cells or a smaller reference speed",
                                    fmt(tau),
                                    fmt(u_lat / nu_lat)
                                ),
                            );
                        }
                        if !dim3 && thermal && k > 0.0 && cp > 0.0 {
                            let alpha_lat = (k / (rho * cp)) * dt_lbm / (dx * dx);
                            if 4.0 * alpha_lat < 0.005 {
                                warn(
                                    out,
                                    c.id,
                                    format!(
                                        "thermal relaxation time τ_T = {} is close to 0.5 (lattice thermal diffusivity {}, no subgrid model in 2D): the temperature field may oscillate or diverge; use more cells or a smaller reference speed",
                                        fmt(4.0 * alpha_lat + 0.5),
                                        fmt(alpha_lat)
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            let n_sp = get(c, "species").split([',', ';', ' ']).filter(|s| !s.trim().is_empty()).count();
            if n_sp > 16 {
                err(out, c.id, format!("at most 16 transported species ({n_sp} listed)"));
            } else if n_sp > 0 {
                let mech = crate::gas::link::setup(p, 0).and_then(|s| crate::gas::thermo::load(&s.file, &s.phase));
                if let Ok(m) = mech {
                    for nm in get(c, "species").split([',', ';', ' ']).map(str::trim).filter(|s| !s.is_empty()) {
                        if m.index(nm).is_none() {
                            err(out, c.id, format!("transported species '{nm}' is not in the mechanism {} of the Gas Setup", m.file));
                        }
                    }
                }
            }
            // reactions in the flow: a fuel, O2 and the products in the mechanism, at most 16 species in all
            if REACTIONS[1..].contains(&get(c, "reaction").as_str()) {
                match crate::gas::link::setup(p, 0).and_then(|s| crate::gas::thermo::load(&s.file, &s.phase)) {
                    Ok(m) => {
                        let mut idx: Vec<usize> = get(c, "species").split([',', ';', ' ']).filter_map(|n| m.index(n.trim())).collect();
                        match react::fuels(&m, &get(c, "r_fuels"), &idx).and_then(|f| react::species_needed(&m, &f)) {
                            Ok(need) => {
                                idx.extend(need.iter().filter_map(|n| m.index(n)));
                                idx.sort_unstable();
                                idx.dedup();
                                if idx.len() > 16 {
                                    err(out, c.id, format!("the transported species and those of the reactions are {} species, at most 16 can be transported", idx.len()));
                                }
                            }
                            Err(e) => err(out, c.id, e),
                        }
                    }
                    Err(e) => err(out, c.id, format!("reactions in the flow need the mechanism of the Gas Setup: {e}")),
                }
                // without a temperature field the kinetics run at T0 (isothermal; the run log says so): a valid choice
            }
            if !p.connections.iter().any(|x| (x.a.comp == c.id && x.a.interface == "objects") || (x.b.comp == c.id && x.b.interface == "objects")) {
                warn(out, c.id, "no bodies, rotors or probes are wired to the objects interface".into());
            }
            let follow_bodies: Vec<&crate::model::Component> = mech_group_comps(p, c.id, "follow")
                .into_iter()
                .filter(|x| x.kind == "body")
                .collect();
            if follow_bodies.len() > 1 {
                let names = follow_bodies.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(", ");
                warn(
                    out,
                    c.id,
                    format!("multiple rigid bodies ({names}) are wired to 'follow': wiring them together rigidly welds them into one assembly"),
                );
            }
            continue;
        }
        let doms = connected_domain(p, c.id);
        match doms.as_slice() {
            [] => {
                err(out, c.id, "wire its domain interface to the objects interface of a CFD Fluid Domain".into());
                continue;
            }
            [_] => {
                if c.kind == INLET && connected_comp_ifaces(p, c.id, "domain").len() > 1 {
                    err(out, c.id, "wire 'domain' to a single opening face on one CFD Fluid Domain".into());
                }
            }
            _ => {
                if c.kind == INLET {
                    err(out, c.id, "wire 'domain' to a single opening face on one CFD Fluid Domain".into());
                } else {
                    err(out, c.id, "is wired to more than one CFD Fluid Domain".into());
                }
            }
        }
        let Some(d) = p.comp(doms[0]) else { continue };
        let dim3 = is_dim3(&get(d, "dim"));
        let domain_fs = get(d, "free_surface") == "true";
        match c.kind.as_str() {
            k if k == INLET => {
                let mp = P { comp: c, project: p, case: 0 };
                let wave = get(c, "mode") == INLET_MODES[1];
                if wave {
                    if !domain_fs {
                        err(out, c.id, format!("wave-maker mode needs 'Free surface (VOF)' enabled on {}", d.name));
                    }
                    if wired(c.id, "gas") {
                        err(out, c.id, "wave-maker inlet cannot connect its 'gas' interface".into());
                    }
                    let amp = mp.num("wave_amp").unwrap_or(0.0);
                    let period = mp.num("wave_period").unwrap_or(0.0);
                    let depth_m = mp.num("wave_depth").unwrap_or(0.0);
                    let gamma = mp.num("jonswap_gamma").unwrap_or(0.0);
                    let n_comp = mp.int("wave_components").unwrap_or(1);
                    if amp <= 0.0 || period <= 0.0 || depth_m < 0.0 || gamma < 0.0 || n_comp < 1 {
                        err(out, c.id, "wave maker requires wave_amp > 0, wave_period > 0, wave_depth >= 0, jonswap_gamma >= 0, wave_components >= 1".into());
                    }
                    if let Ok((center, size)) = domain_bounds(p, 0, d, dim3) {
                        let lo = sub(center, scale(size, 0.5));
                        if let Ok(sp) = inlet_spec(p, 0, d, c, lo, size, dim3)
                            && !dim3
                            && sp.fi >= 4
                        {
                            err(out, c.id, "a 2D CFD domain has no z faces: put the wave maker on an x or y face".into());
                        }
                    }
                } else {
                    if domain_fs {
                        err(out, c.id, format!("{} has 'Free surface (VOF)' enabled, which does not support gas inlets (select 'Wave maker' mode for VOF waves)", d.name));
                    }
                    if let Ok((center, size)) = domain_bounds(p, 0, d, dim3) {
                        let lo = sub(center, scale(size, 0.5));
                        if let Ok(sp) = inlet_spec(p, 0, d, c, lo, size, dim3) {
                            if !dim3 && sp.fi >= 4 {
                                err(out, c.id, "a 2D CFD domain has no z faces: put the inlet on an x or y face".into());
                            } else if get(d, ["bc_x", "bc_y", "bc_z"][sp.fi / 2]) != BCS[2] {
                                warn(out, c.id, format!("the {} of {} is not a no-slip wall: part of the gas leaves through it at once (set that face to '{}')", sp.label, d.name, BCS[2]));
                            }
                        }
                    }
                    if get(d, "thermal") != "true" && get(d, "passive_t") != "true" {
                        warn(out, c.id, format!("{} carries no temperature field: the enthalpy of the gas is not carried (switch on 'Heat transfer and buoyancy' or 'Passive temperature field')", d.name));
                    }
                }
            }
            "cfd_rotor" if !dim3 => err(out, c.id, "a rotor needs a 3D CFD domain".into()),
            "cfd_rotor" => {
                if domain_fs {
                    err(out, c.id, format!("{} has 'Free surface (VOF)' enabled, which does not support rotors", d.name));
                }
                let mount_bodies: Vec<&crate::model::Component> = mech_group_comps(p, c.id, "mount")
                    .into_iter()
                    .filter(|x| x.kind == "body")
                    .collect();
                if mount_bodies.len() > 1 {
                    let names = mount_bodies.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(", ");
                    warn(
                        out,
                        c.id,
                        format!("multiple rigid bodies ({names}) are wired to 'mount': wiring them together rigidly welds them into one assembly"),
                    );
                }
                // re-voxelized (staircase) blades: meaningless loads on coarse lattices (the propeller example with 30 cells
                // across the diameter: torque ≈ 20× the actuator-disk / blade-element value)
                if get(c, "model") == ROTOR_MODELS[1] && get(d, "fsi") != FSI_MODES[2] {
                    let (dp, mp) = (P { comp: d, project: p, case: 0 }, P { comp: c, project: p, case: 0 });
                    if let (Ok((_, size)), Ok(cells), Ok(dia), Ok(cr), Ok(ct)) = (domain_bounds(p, 0, d, dim3), dp.int("cells"), mp.num("diameter"), mp.num("chord_root"), mp.num("chord_tip")) {
                        let longest = size[0].max(size[1]).max(size[2]);
                        let dx = longest / cells.max(8) as f64;
                        let (nd, nc) = (dia / dx, cr.min(ct) / dx);
                        let k = (100.0 / nd).max(10.0 / nc);
                        if k > 1.0 {
                            let need = (cells.max(8) as f64 * k).ceil();
                            let n = |s: f64| (s / longest * need).round().max(4.0);
                            let mb = n(size[0]) * n(size[1]) * n(size[2]) * 67.0 / 1048576.0;
                            warn(
                                out,
                                c.id,
                                format!(
                                    "resolved (re-voxelized) blades with {} cells across the diameter and {} across the chord: the staircase blades are far too thick and their loads meaningless (with 30 cells across, the torque came out ≈ 20 times the blade-element value). They need ≥ 100 cells across the diameter and ≥ 10 across the chord: ≥ {} cells along the longest side of the box (≈ {} MB, about {} times the run time, which grows with the 4th power of the cells). Use the actuator disk (coarse lattices: thrust, torque and slipstream from blade element theory) or the immersed-boundary blades (≥ 4–8 cells across the chord, no thickening of thin blades) instead",
                                    fmt(nd),
                                    fmt(nc),
                                    need,
                                    fmt(mb.round()),
                                    fmt(k.powi(4).round())
                                ),
                            );
                        }
                    }
                }
            }
            "cfd_probe" if get(c, "mode") == PROBE_MODES[1] => {
                let mp = P { comp: c, project: p, case: 0 };
                if !dim3 {
                    err(out, c.id, format!("the FW-H surface needs a 3D domain ({} is 2D)", d.name));
                }
                if wired(d.id, "follow") {
                    err(out, c.id, format!("the FW-H surface needs a fixed box: {} follows a body", d.name));
                }
                let radius = mp.num("fwh_radius").unwrap_or(0.0);
                if !(radius > 0.0) {
                    err(out, c.id, "the FW-H surface radius must be positive".into());
                }
                let pos = mp.vec3("pos").unwrap_or([0.0; 3]);
                match super::post::parse_observers(&mp.text("fwh_observers")) {
                    Err(e) => err(out, c.id, format!("FW-H observers: {e}")),
                    Ok(obs) => {
                        for (i, x) in obs.iter().enumerate() {
                            if norm(sub(*x, pos)) <= 1.05 * radius {
                                err(out, c.id, format!("FW-H observer {} lies inside the surface (radius {} m about the position)", i + 1, fmt(radius)));
                            }
                        }
                    }
                }
                if let (Ok((ctr, size)), Ok(cells)) = (domain_bounds(p, 0, d, dim3), P { comp: d, project: p, case: 0 }.int("cells")) {
                    let longest = size[0].max(size[1]).max(size[2]);
                    let dx = longest / cells.max(8) as f64;
                    for a in 0..3 {
                        if pos[a] - radius < ctr[a] - 0.5 * size[a] + 3.0 * dx || pos[a] + radius > ctr[a] + 0.5 * size[a] - 3.0 * dx {
                            err(out, c.id, format!("the FW-H surface must lie inside the box of {}, at least 3 cells from its faces", d.name));
                            break;
                        }
                    }
                }
                if mp.int("fwh_panels").unwrap_or(8) < 4 {
                    warn(out, c.id, "fewer than 4 panels along the meridian: the surface is clamped to 4".into());
                }
                let u_inf_peak = P { comp: d, project: p, case: 0 }.func("u_inf").eval(0.0).abs();
                if u_inf_peak > 1e-9 {
                    warn(out, c.id, format!("{} has a free stream: the FW-H formulation assumes a medium at rest (the mean flux through the surface is removed, the convection of the sound is not modelled): use it at low Mach numbers", d.name));
                }
                if mp.num("fwh_c0").unwrap_or(0.0) < 0.0 {
                    err(out, c.id, "the FW-H speed of sound must not be negative (0: lattice)".into());
                }
                if mp.num("tau").unwrap_or(0.0) <= 0.0 {
                    warn(out, c.id, "'Mean-pressure time constant' is 0: the steady and hydrostatic part of the surface data radiates (set it to several periods of the lowest frequency)".into());
                }
            }
            "cfd_body" => {
                if get(c, "vof_loads") == "true" {
                    if !domain_fs {
                        err(out, c.id, format!("'VOF wall pressure → FE loads' needs 'Free surface (VOF)' on {}", d.name));
                    }
                    if !wired(c.id, "body") {
                        err(out, c.id, "'VOF wall pressure → FE loads' needs an FE solid wired to the 'body' interface".into());
                    }
                    if !dim3 {
                        err(out, c.id, "'VOF wall pressure → FE loads' needs a 3D domain".into());
                    }
                    if detailed(&get(d, "fsi"), get(c, "coupling") == COUPLINGS[1]) {
                        err(out, c.id, "'VOF wall pressure → FE loads' replaces the loads of the simplified coupling: set the coupling to 'Simplified' (also in the domain's 'Fluid–structure coupling')".into());
                    }
                }
                if get(c, "source") == BODY_SOURCES[2] {
                    let mp = P { comp: c, project: p, case: 0 };
                    if let Ok(sz) = mp.vec3("porous_size")
                        && (sz[0] <= 0.0 || sz[1] <= 0.0 || (dim3 && sz[2] <= 0.0))
                    {
                        err(out, c.id, "porous / fan blockage size must be positive along every active axis".into());
                    }
                    if mp.num("porous_k").unwrap_or(0.0) < 0.0 || mp.num("forchheimer_c2").unwrap_or(0.0) < 0.0 || mp.num("fan_slope").unwrap_or(0.0) < 0.0 {
                        err(out, c.id, "porous K, forchheimer_c2, and fan_slope must be >= 0".into());
                    }
                    let mut ignored = Vec::new();
                    if wired(c.id, "body") {
                        ignored.push("'body'");
                    }
                    if wired(c.id, "heat") {
                        ignored.push("'heat'");
                    }
                    if c.geom.is_some() {
                        ignored.push("bound Geometry Asset");
                    }
                    if !ignored.is_empty() {
                        warn(
                            out,
                            c.id,
                            format!(
                                "{} {} ignored while 'Geometry from' is '{}' (the blockage uses only its own box position and size)",
                                ignored.join(", "),
                                if ignored.len() == 1 { "is" } else { "are" },
                                BODY_SOURCES[2]
                            ),
                        );
                    }
                    continue;
                }
                let use_own = get(c, "source") == BODY_SOURCES[1] || (!c.params.contains_key("source") && c.geom.is_some());
                if !use_own && !wired(c.id, "body") {
                    err(out, c.id, "'Wired body' needs a rigid body or FE part wired to the 'body' interface".into());
                }
                if !use_own && c.geom.is_some() {
                    warn(
                        out,
                        c.id,
                        "a Geometry Asset is bound to this component, but 'Geometry from' is 'Wired body' — the bound asset is ignored (switch 'Geometry from' to 'Geometry asset' to use it, or unbind it)".into(),
                    );
                }
                if use_own && c.geom.is_none() {
                    err(out, c.id, "'Geometry asset' needs a Geometry Asset bound to this component".into());
                }
                if get(c, "heat") == HEAT_MODES[2] && get(d, "thermal") != "true" {
                    err(out, c.id, format!("resolved heat transfer needs 'Heat transfer and buoyancy' on in {}", d.name));
                }
                if get(c, "heat") == HEAT_MODES[0] && wired(c.id, "heat") {
                    warn(out, c.id, "the heat interface is wired but heat transfer is 'Adiabatic'".into());
                }
                if get(c, "heat") == HEAT_MODES[1] && get(d, "thermal") != "true" && get(d, "passive_t") != "true" {
                    warn(
                        out,
                        c.id,
                        format!(
                            "the heat of {} leaves with the free stream at the fluid temperature T0 of {}: its fluid has no temperature field, so the fluid stays at T0 and bodies downstream see no warming; switch on 'Heat transfer and buoyancy' or 'Passive temperature field' there",
                            c.name, d.name
                        ),
                    );
                }
                // a fixed geometry (body unwired, box not following a body) that reaches out of the box
                if !wired(c.id, "body")
                    && !wired(d.id, "follow")
                    && let Some(gr) = &c.geom
                    && let Some(asset) = p.geometry(gr.asset_id)
                    && let Ok((center, size)) = domain_bounds(p, 0, d, dim3)
                {
                    let env0 = crate::geom::eval::case_env(&p.cases, 0);
                    if let Ok(prev) = crate::geom::eval::eval_preview(asset, &env0, Some(&p.geometries)) {
                        let pts = if !prev.verts.is_empty() { &prev.verts } else { &prev.edge_pts };
                        if !pts.is_empty() {
                            let mut blo = [f64::INFINITY; 3];
                            let mut bhi = [f64::NEG_INFINITY; 3];
                            for q in pts {
                                for k in 0..3 {
                                    blo[k] = blo[k].min(q[k]);
                                    bhi[k] = bhi[k].max(q[k]);
                                }
                            }
                            let nd = if dim3 { 3 } else { 2 };
                            let over = (0..nd)
                                .map(|k| (bhi[k] - (center[k] + 0.5 * size[k])).max((center[k] - 0.5 * size[k]) - blo[k]))
                                .fold(0.0f64, f64::max);
                            if over > 1e-9 {
                                warn(
                                    out,
                                    c.id,
                                    format!(
                                        "the shape reaches {} m out of the box of {}: the part outside is cut off; on a far-field face the body stays solid up to the face, a wall stays a wall, and the force counts only the cells inside the box (not those in the face layers)",
                                        fmt(over),
                                        d.name
                                    ),
                                );
                            }
                        }
                    }
                }
                let det = detailed(&get(d, "fsi"), get(c, "coupling") == COUPLINGS[1]);
                if domain_fs && det {
                    err(out, c.id, format!("{} has 'Free surface (VOF)' enabled, which does not support the detailed immersed-boundary coupling", d.name));
                }
                if det && get(c, "wall_model") == "true" && peers_are_shell(p, c.id) {
                    warn(out, c.id, "the log-law wall model needs a closed surface: it is not applied to shells".into());
                }
                if det && get(c, "heat") == HEAT_MODES[2] {
                    err(out, c.id, "resolved heat transfer needs the simplified coupling (a voxelized wall): use the convection correlation with the detailed coupling".into());
                }
                // rigid bodies and flexible FE parts attached to the 'body' interface
                let peers = mech_group_comps(p, c.id, "body");
                let rigid_bodies: Vec<&crate::model::Component> = peers.iter().copied().filter(|x| x.kind == "body").collect();
                let fe_parts: Vec<&crate::model::Component> = peers
                    .iter()
                    .copied()
                    .filter(|x| matches!(x.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid"))
                    .collect();
                if rigid_bodies.len() > 1 {
                    let names = rigid_bodies.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(", ");
                    warn(
                        out,
                        c.id,
                        format!(
                            "more than one rigid body ({names}) is directly attached to 'body': there is no way to select a single body's geometry — they are rigidly welded together into one assembly and their geometries are combined in the fluid. If they should move separately or only one should interact with the flow, connect them with a Fixed Joint and wire only the fluid-facing rigid body to 'body'"
                        ),
                    );
                }
                if fe_parts.len() > 1 {
                    let fnames = fe_parts.iter().map(|f| f.name.as_str()).collect::<Vec<_>>().join(", ");
                    err(
                        out,
                        c.id,
                        format!(
                            "more than one FE part ({fnames}) is attached to 'body': a CFD Immersed Body couples to a single FE part (use one CFD Immersed Body per FE part)"
                        ),
                    );
                }
                if !rigid_bodies.is_empty() && !fe_parts.is_empty() {
                    let rnames = rigid_bodies.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(", ");
                    let fnames = fe_parts.iter().map(|f| f.name.as_str()).collect::<Vec<_>>().join(", ");
                    warn(
                        out,
                        c.id,
                        format!(
                            "both rigid bodies ({rnames}) and FE parts ({fnames}) are attached to 'body': they are rigidly welded together and the FE surface takes precedence over the rigid body geometry in the flow"
                        ),
                    );
                }
                for fe in fe_parts {
                    // under VOF a flexible part is loaded only through 'VOF wall pressure → FE loads' (an FE solid, checked above)
                    if domain_fs && !(get(c, "vof_loads") == "true" && fe.kind == "fe_solid") {
                        err(out, c.id, format!("{} has 'Free surface (VOF)' enabled, which does not support flexible FE parts ({}) unless 'VOF wall pressure → FE loads' is on for an FE solid", d.name, fe.name));
                    }
                    if !dim3 && matches!(fe.kind.as_str(), "fe_shell" | "fe_solid") {
                        warn(out, c.id, format!("2D CFD domain: {} is coupled through its cross-section with the plane z = box center z (it must cross that plane)", fe.name));
                    }
                    if fe.kind == "fe_solid" && get(fe, "physics") != crate::library::PHYSICS_3D[0] {
                        err(out, c.id, format!("{}: CFD fluid loads need the 'Elastic (corotational / ANCF)' physics", fe.name));
                    }
                    if get(c, "source") == BODY_SOURCES[1] {
                        warn(out, c.id, format!("the geometry is the surface of {} ('Geometry asset' is ignored)", fe.name));
                    }
                    // 'VOF wall pressure → FE loads' needs the simplified coupling and already gives element-wise loads
                    if !det && get(c, "vof_loads") != "true" {
                        warn(out, c.id, format!("{} is coupled with the simplified coupling (rigid voxelized shape, resultant loads): choose the detailed coupling for element-wise fluid loads", fe.name));
                    }
                }
            }
            k if k == LIQUID => {
                if !domain_fs {
                    err(out, c.id, format!("{} does not have 'Free surface (VOF)' switched on", d.name));
                }
                let mp = P { comp: c, project: p, case: 0 };
                let src = get(c, "source");
                if src == LIQUID_SOURCES[0] {
                    if let Ok(sz) = mp.vec3("size")
                        && (sz[0] <= 0.0 || sz[1] <= 0.0 || (dim3 && sz[2] <= 0.0))
                    {
                        err(out, c.id, "liquid box size must be positive along every active axis".into());
                    }
                } else if src == LIQUID_SOURCES[1] {
                    if mp.num("radius").unwrap_or(0.0) <= 0.0 {
                        err(out, c.id, "liquid sphere / circle radius must be positive".into());
                    }
                } else if c.geom.is_none() {
                    err(out, c.id, "'Geometry asset' needs a Geometry Asset bound to this component".into());
                }
            }
            k if k == PARTICLES => {
                let mp = P { comp: c, project: p, case: 0 };
                let coupled = get(c, "mode") == PARTICLE_MODES[1];
                if domain_fs && coupled {
                    err(out, c.id, format!("two-way coupled particles are not supported with 'Free surface (VOF)' on {}: use '{}'", d.name, PARTICLE_MODES[0]));
                }
                if get(c, "mode") == PARTICLE_MODES[2] {
                    if wired(d.id, "follow") {
                        err(out, c.id, format!("droplets need a fixed box: {} follows a body", d.name));
                    }
                    if get(c, "erosion") == EROSION_MODES[1] {
                        let face = FACES.iter().position(|f| *f == get(c, "erosion_wall")).unwrap_or(2);
                        if !dim3 && face >= 4 {
                            err(out, c.id, "a 2D domain has no z faces: choose an x or y face as the eroding wall".into());
                        }
                        for key in ["flow_stress", "fin_psi", "fin_k"] {
                            if mp.num(key).unwrap_or(0.0) <= 0.0 {
                                err(out, c.id, format!("the Finnie parameter '{key}' must be positive"));
                            }
                        }
                    }
                    if get(c, "evaporation") != EVAP_MODES[0] {
                        for key in ["h_lv", "m_vap", "t_boil", "d_vap", "p_gas", "t_drop"] {
                            if mp.num(key).unwrap_or(0.0) <= 0.0 {
                                err(out, c.id, format!("the evaporation parameter '{key}' must be positive"));
                            }
                        }
                        let t_d = mp.num("t_drop").unwrap_or(300.0);
                        let t_b = mp.num("t_boil").unwrap_or(373.15);
                        if t_d >= t_b {
                            warn(out, c.id, format!("the droplet temperature {} K is not below the boiling temperature {} K: the saturation pressure exceeds the reference pressure", fmt(t_d), fmt(t_b)));
                        }
                        if get(d, "thermal") != "true" && get(d, "passive_t") != "true" {
                            warn(out, c.id, format!("{} has no temperature field: the gas stays at its T0 for the evaporation", d.name));
                        }
                    }
                    if mp.num("weight").unwrap_or(1.0) < 0.0 {
                        err(out, c.id, "droplets per parcel must not be negative".into());
                    }
                }
                if mp.int("count").unwrap_or(0) <= 0 {
                    err(out, c.id, "particle count must be positive".into());
                }
                if mp.num("rho_p").unwrap_or(0.0) <= 0.0 {
                    err(out, c.id, "particle density ρ_p must be positive".into());
                }
                let d_phys = mp.num("diameter").unwrap_or(0.0);
                if d_phys <= 0.0 {
                    err(out, c.id, "particle diameter must be positive".into());
                }
                let rest = mp.num("restitution").unwrap_or(0.8);
                if !(0.0..=1.0).contains(&rest) {
                    err(out, c.id, "wall restitution e must lie in [0, 1]".into());
                }
                if mp.int("stride").unwrap_or(1) < 1 {
                    err(out, c.id, "output decimation stride must be >= 1".into());
                }
                let reg = get(c, "region");
                if reg == PARTICLE_REGIONS[0] {
                    if let Ok(sz) = mp.vec3("size")
                        && (sz[0] < 0.0 || sz[1] < 0.0 || (dim3 && sz[2] < 0.0))
                    {
                        err(out, c.id, "particle box size must be non-negative".into());
                    }
                } else if reg == PARTICLE_REGIONS[2] && c.geom.is_none() {
                    err(out, c.id, "'Geometry asset' needs a Geometry Asset bound to this component".into());
                }
                if coupled {
                    let dp = P { comp: d, project: p, case: 0 };
                    if d_phys > 0.0
                        && let (Ok((_, size)), Ok(cells)) = (domain_bounds(p, 0, d, dim3), dp.int("cells"))
                    {
                        let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
                        let dx = longest / cells.max(8) as f64;
                        if dx > 0.0 && d_phys / dx > 0.5 {
                            warn(out, c.id, format!("particle diameter ({} m = {} cells) exceeds 0.5 cells: point-particle Schiller–Naumann drag accuracy degrades; consider 'CFD Immersed Body' for resolved particles", fmt(d_phys), fmt(d_phys / dx)));
                        }
                    }
                    if !domain_fs && get(d, "thermal") != "true" && get(d, "gravity") == "true" {
                        let g_dom = p.study.gravity;
                        if norm(g_dom) > 0.0 && !gravity_confined(&dp, dim3, g_dom) {
                            warn(out, c.id, format!("{} has gravity along an open or periodic face: two-way coupled particle weight/buoyancy is suppressed so the open domain does not drain (set 'No-slip walls' along the gravity axis, or disable gravity)", d.name));
                        }
                    }
                }
                if get(c, "dep") == "true" {
                    if get(c, "mode") == PARTICLE_MODES[2] {
                        err(out, c.id, "dielectrophoresis (DEP) is supported on Passive or Two-way coupled particles, not Droplets".into());
                    }
                    if mp.num("dep_eps_r_m").unwrap_or(0.0) <= 0.0 {
                        err(out, c.id, "DEP medium relative permittivity ε_r,m must be positive".into());
                    }
                    if get(c, "dep_cm_mode") == DEP_CM_MODES[1] {
                        if mp.num("dep_sigma_m").unwrap_or(-1.0) < 0.0
                            || mp.num("dep_eps_r_p").unwrap_or(0.0) <= 0.0
                            || mp.num("dep_sigma_p").unwrap_or(-1.0) < 0.0
                            || mp.num("dep_freq").unwrap_or(0.0) <= 0.0
                        {
                            err(out, c.id, "DEP Clausius–Mossotti model requires ε_r > 0, σ >= 0, and frequency f > 0".into());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // Chrono DEM particle clouds optionally wired to a CFD Fluid Domain (unwired DEM-only clouds are valid)
    for c in p.components.iter().filter(|c| c.kind == "particle_cloud") {
        let doms = connected_domain(p, c.id);
        if doms.is_empty() {
            continue;
        }
        if doms.len() > 1 {
            err(out, c.id, "is wired to more than one CFD Fluid Domain".into());
        }
        if let Some(d) = p.comp(doms[0]) {
            if !is_dim3(&get(d, "dim")) {
                err(out, c.id, "Particle Cloud is 3D and requires a 3D CFD Fluid Domain".into());
            }
            if any_strong {
                err(
                    out,
                    c.id,
                    "the strong fluid–structure coupling ('Coupling iterations' > 1 in a CFD domain) does not support CFD-coupled Particle Clouds yet: set 'Coupling iterations' to 1 in every CFD domain".into(),
                );
            }
        }
    }
    // strong fluid–structure coupling (Aitken / IQN-ILS sub-iterations): one sub-iteration loop runs every CFD domain of
    // the model, so what it does not support yet is an error anywhere once a domain asks for it
    if any_strong {
        let no = "the strong fluid–structure coupling ('Coupling iterations' > 1 in a CFD domain) does not support";
        let fix = "set 'Coupling iterations' to 1 in every CFD domain";
        for c in &comps {
            match c.kind.as_str() {
                "cfd_domain" => {
                    if wired(c.id, "follow") {
                        err(out, c.id, format!("{no} a box that follows a body yet: {fix}"));
                    }
                    let passive = get(c, "passive_t") == "true" && get(c, "thermal") != "true";
                    if !get(c, "species").trim().is_empty() || passive || get(c, "reaction") != REACTIONS[0] {
                        err(out, c.id, format!("{no} transported species, a passive temperature or reactions yet: {fix}"));
                    }
                }
                k if k == INLET => err(out, c.id, format!("{no} inlets yet: {fix}")),
                "cfd_rotor" => err(out, c.id, format!("{no} rotors yet: {fix}")),
                "cfd_probe" if get(c, "mode") == PROBE_MODES[1] => err(out, c.id, format!("{no} an FW-H surface yet: {fix}")),
                k if k == PARTICLES && get(c, "mode") == PARTICLE_MODES[2] => err(out, c.id, format!("{no} droplets yet: {fix}")),
                "cfd_body" => {
                    if get(c, "vof_loads") == "true" {
                        err(out, c.id, format!("{no} 'VOF wall pressure → FE loads' yet: {fix}"));
                    }
                    if get(c, "heat") != HEAT_MODES[0] {
                        err(out, c.id, format!("{no} heat transfer of bodies yet: set 'Heat transfer' to 'Adiabatic' or {fix}"));
                    }
                    let det = connected_domain(p, c.id).first().and_then(|d| p.comp(*d)).is_some_and(|d| detailed(&get(d, "fsi"), get(c, "coupling") == COUPLINGS[1]));
                    if wired(c.id, "body") && !det {
                        err(out, c.id, format!("{no} the simplified coupling of a body or FE part (a re-voxelized solid): choose the detailed coupling (here or with the domain's 'Fluid–structure coupling'), or {fix}"));
                    }
                }
                _ => {}
            }
        }
    }
}

/// Selects `omp-lbm` `INIT fp=` precision from the component choice, dimension, and strictly
/// RT-gated fast mode. Explicit `FP32` locks always win; `rt_fast == false` preserves bit-identical
/// defaults (`FP32` in 2D, `FP16S` in 3D); `rt_fast == true` auto-selects `FP16S` whenever `FP32`
/// was not explicitly locked.
#[inline]
fn resolve_init_fp(precision_choice: &str, dim3: bool, rt_fast: bool) -> &'static str {
    if precision_choice == PRECISIONS[1] {
        "FP32"
    } else if precision_choice == PRECISIONS[2] {
        "FP16S"
    } else if dim3 || rt_fast {
        "FP16S"
    } else {
        "FP32"
    }
}

/// Resolves automatic sub-rate CFD exchange batch cap (`OMP_CFD_BATCH_MAX` override wins;
/// default `6` in Regular/Opt/MC/V&V, `12` in RT fast mode when `fsi_iter <= 1`).
#[inline]
fn effective_batch_max_for(env_override: Option<u64>, rt_fast: bool, fsi_iter: usize) -> u64 {
    if let Some(v) = env_override {
        return v.max(1);
    }
    if rt_fast && fsi_iter <= 1 {
        12
    } else {
        6
    }
}

/// Domain-level feature descriptor evaluated by [`CfdRt::can_pipeline_async`].
#[derive(Clone, Copy, Debug, Default)]
struct DomainAsyncEligibility {
    free_surface: bool,
    thermal: bool,
    passive: bool,
    has_species: bool,
    has_reactions: bool,
    has_inlets: bool,
    has_gas_inlets: bool,
    has_flex: bool,
    has_ext_thermal: bool,
    max_applied_r0: f64,
}

impl DomainAsyncEligibility {
    #[inline]
    fn eligible(self, allow_ext_thermal: bool) -> bool {
        let _ = (
            self.free_surface,
            self.thermal,
            self.passive,
            self.has_species,
            self.has_reactions,
            self.has_inlets,
        );
        !self.has_gas_inlets
            && !self.has_flex
            && (allow_ext_thermal || !self.has_ext_thermal)
            && self.max_applied_r0 < 0.8
    }
}

#[inline]
fn cfd_can_pipeline_async_rt(
    strong: bool,
    domains: &[DomainAsyncEligibility],
    rt_fast_mode: bool,
) -> bool {
    !domains.is_empty() && !strong && domains.iter().all(|d| d.eligible(rt_fast_mode))
}

/// Archimedes buoyancy force `F_b = −ρ V_disp g` [N] and world-frame center of buoyancy
/// `p_b = c + R(q) c_buoy_local` [m] for a rigid body at pose `(c, q)` in a fluid of density
/// `rho` [kg/m³] under gravity `g` [m/s²].
fn body_buoyancy_wrench(c: V3, q: [f64; 4], disp_vol: f64, c_buoy_local: V3, rho: f64, g: V3) -> (V3, V3) {
    (scale(g, -rho * disp_vol), add(c, qrot(q, c_buoy_local)))
}

/// Transfers world-frame hydrodynamic wrench `(f_flow [N], tq_flow_at_c [N·m])` about object
/// reference point `c` [m] and buoyancy force `f_buoy` [N] acting at `p_buoy` [m] to the rigid
/// body's reference point `body_pos` [m], and rotates the resultant wrench into the body-local
/// frame defined by quaternion `body_q`:
///
/// ```text
/// F_world        = F_flow + F_buoy
/// M_body         = M_flow + (c − x_body) × F_flow + (p_buoy − x_body) × F_buoy
/// (F_loc, M_loc) = (R(q_body)ᵀ F_world, R(q_body)ᵀ M_body)
/// ```
fn rigid_body_local_wrench(
    f_flow: V3,
    tq_flow_at_c: V3,
    c: V3,
    f_buoy: V3,
    p_buoy: V3,
    body_pos: V3,
    body_q: [f64; 4],
) -> (V3, V3) {
    let f = add(f_flow, f_buoy);
    let tq_flow = add(tq_flow_at_c, cross(sub(c, body_pos), f_flow));
    let tq_ref = add(tq_flow, cross(sub(p_buoy, body_pos), f_buoy));
    (qrot(qconj(body_q), f), qrot(qconj(body_q), tq_ref))
}

/// SI conversion factors `(F_scale [N], M_scale [N·m])` from lattice force and torque units:
/// `depth = 1` (3D) or `span / Δx` (2D), `F_scale = ρ Δx⁴ / Δt_LBM² · depth`,
/// `M_scale = ρ Δx⁵ / Δt_LBM² · depth`.
fn lattice_load_scales(rho: f64, dx: f64, dtl: f64, span: f64, dim3: bool) -> (f64, f64) {
    let depth = if dim3 { 1.0 } else { span / dx };
    let fs = rho * dx.powi(4) / (dtl * dtl) * depth;
    let ts = rho * dx.powi(5) / (dtl * dtl) * depth;
    (fs, ts)
}

/// Momentum-conserving impulse spread factor `nsteps · Δt_LBM / Δt` when `Δt ≥ Δt_LBM` (so
/// lattice impulses telescope across calls whose step count alternates between `n` and `n + 1`),
/// or `1.0` when `Δt < Δt_LBM`.
fn impulse_scale_factor(nsteps: u64, dtl: f64, dt: f64) -> f64 {
    if dt >= dtl { nsteps as f64 * dtl / dt } else { 1.0 }
}

/// Converts a lattice wrench `[Fx, Fy, Fz, Mx, My, Mz]` to SI `(F [N], M [N·m])` using force
/// scale `fs`, torque scale `ts`, and impulse factor `km`, zeroing out-of-plane components in 2D.
fn scale_lattice_wrench(raw: [f64; 6], fs: f64, ts: f64, km: f64, dim3: bool) -> (V3, V3) {
    let mut f = scale([raw[0], raw[1], raw[2]], fs * km);
    let mut tq = scale([raw[3], raw[4], raw[5]], ts * km);
    if !dim3 {
        f[2] = 0.0;
        tq = [0.0, 0.0, tq[2]];
    }
    (f, tq)
}

/// Converts one immersed-boundary marker force from lattice units (upload orientation) to SI [N]
/// rotated to the mid-step orientation `R(0.5 ω Δt)` during the coming Chrono step, masking `z` in 2D.
fn ibm_marker_force_si(f_lat: V3, fs: f64, k_mom: f64, w: V3, dt: f64, dim3: bool) -> V3 {
    let mut fk = scale(f_lat, fs * k_mom);
    if !dim3 {
        fk[2] = 0.0;
    }
    rotv(scale(w, 0.5 * dt), fk)
}

/// Surface pressure [Pa] at an immersed-boundary marker from probe lattice pressures `(p+, p−)`:
/// `ps · (p+ − p−)` for two-sided shells, `ps · p+` for single-sided walls, or `NaN` when the
/// marker carries no normal.
fn ibm_marker_pressure_pa(p_plus: f64, p_minus: f64, normal: V3, two_sided: bool, ps: f64) -> f64 {
    if norm(normal) > 0.0 {
        let pm = if two_sided { p_minus } else { 0.0 };
        ps * (p_plus - pm)
    } else {
        f64::NAN
    }
}

/// Rigid-motion momentum rate `(F_enc [N], M_enc [N·m])` of fluid of density `rho` [kg/m³]
/// enclosed by a closed immersed-boundary surface of volume `vol` [m³], local centroid `c_local`
/// [m], and unit-density inertia tensor `j_local` [m⁵] about `c_local`:
///
/// ```text
/// r     = R(q) c_local
/// a_c   = a + α × r + ω × (ω × r)
/// F_enc = ρ V a_c
/// J_w   = ρ R(q) J_local R(q)ᵀ
/// M_enc = r × F_enc + J_w α + ω × (J_w ω)
/// ```
///
/// Out-of-plane components are zeroed when `!dim3`.
#[allow(clippy::too_many_arguments)]
fn enclosed_fluid_rigid_wrench(
    vol: f64,
    c_local: V3,
    j_local: [[f64; 3]; 3],
    q: [f64; 4],
    a: V3,
    alpha: V3,
    w: V3,
    rho: f64,
    dim3: bool,
) -> (V3, V3) {
    let r = qrot(q, c_local);
    let ac = add(add(a, cross(alpha, r)), cross(w, cross(w, r)));
    let mut fc = scale(ac, rho * vol);
    let jw = |x: V3| -> V3 {
        let xl = qrot(qconj(q), x);
        let y = [0, 1, 2].map(|i| j_local[i][0] * xl[0] + j_local[i][1] * xl[1] + j_local[i][2] * xl[2]);
        scale(qrot(q, y), rho)
    };
    let mut tc = add(cross(r, fc), add(jw(alpha), cross(w, jw(w))));
    if !dim3 {
        fc[2] = 0.0;
        tc = [0.0, 0.0, tc[2]];
    }
    (fc, tc)
}

/// Blade-element theory loads `(thrust [N], f_tan [N])` on one rotor annulus of radius `ri` [m],
/// width `dr` [m], tip radius `rt` [m], chord `chord` [m], blade pitch `beta` [rad], and `blades`
/// blades in fluid density `rho` [kg/m³] spinning at `omega` [rad/s] with sampled mean axial flow
/// `ua` [m/s] (along thrust axis) and swirl `ut` [m/s] (along `spin × e_r`):
///
/// ```text
/// v_a   = −u_a,  v_t = ω r_i − u_t,  W² = v_a² + v_t²,  φ = atan2(v_a, v_t)
/// F_tip = (2/π) arccos(clamp(exp(−B (r_t − r_i) / (2 r_i max(|sin φ|, 0.02))), 0, 1))
/// q_d   = ½ ρ W² c Δr B F_tip
/// T_i   = q_d (C_L l_a + C_D w_a),   F_tan,i = q_d (C_L l_t + C_D w_t)
/// ```
///
/// Sign convention: `thrust > 0` pushes along `+axis`; `f_tan < 0` resists positive rotation `omega > 0`.
#[allow(clippy::too_many_arguments)]
fn actuator_annulus_loads(
    ri: f64,
    dr: f64,
    rt: f64,
    chord: f64,
    beta: f64,
    blades: usize,
    rho: f64,
    omega: f64,
    ua: f64,
    ut: f64,
) -> (f64, f64) {
    let v_a = -ua;
    let v_t = omega * ri - ut;
    let w2 = v_a * v_a + v_t * v_t;
    if w2 > 1e-12 {
        let wm = w2.sqrt();
        let phi = v_a.atan2(v_t);
        let (c_l, c_d) = polar(beta - phi);
        // relative wind and lift direction in (tangential, axial) components
        let (wt, wa) = (-v_t / wm, -v_a / wm);
        let (lt, la) = (wa, -wt);
        let ex = (-(blades as f64) * (rt - ri) / (2.0 * ri * phi.sin().abs().max(0.02))).exp();
        let f_tip = 2.0 / PI * ex.clamp(0.0, 1.0).acos();
        let qd = 0.5 * rho * w2 * chord * dr * blades as f64 * f_tip;
        (qd * (c_l * la + c_d * wa), qd * (c_l * lt + c_d * wt))
    } else {
        (0.0, 0.0)
    }
}

/// Decomposition of a rotor's world-frame aerodynamic wrench `(F, M)` about the hub into thrust,
/// shaft/drive torque, side force, and mount-body local reaction wrench.
#[derive(Clone, Copy, Debug)]
struct RotorLoadSplit {
    /// aerodynamic thrust along `+axis` [N]
    thrust: f64,
    /// aerodynamic drag torque that the drive must supply along `spin` [N·m] (`−τ_spin`)
    drive_torque: f64,
    /// signed aerodynamic torque exerted by the fluid on the Chrono shaft along `spin` [N·m] (`τ_spin`)
    shaft_torque: f64,
    /// magnitude of lateral force perpendicular to `axis` [N]
    side_force: f64,
    /// force applied to the mount body in body-local coordinates [N]
    mount_force_local: V3,
    /// torque applied to the mount body about `body_pos` in body-local coordinates [N·m]
    mount_torque_local: V3,
}

/// Splits world-frame rotor aerodynamic wrench `(f_world [N], tq_world [N·m])` about hub `hub_pos`
/// [m] between the rotating shaft (when `has_shaft == true`) and the mount body at `(body_pos, body_q)`:
///
/// ```text
/// axis           = R(q_body · q_off) e_z,   spin = sense · axis
/// τ_spin         = M · spin,                T = F · axis,   Q_drive = −τ_spin
/// M_mount        = (has_shaft ? M − τ_spin · spin : M) + (x_hub − x_body) × F
/// (F_loc, M_loc) = (R(q_body)ᵀ F, R(q_body)ᵀ M_mount)
/// ```
///
/// With a shaft, the shaft receives `τ_spin` (its drive reacts on its own housing), while the
/// mount receives the perpendicular moment plus lever-arm moment; without a shaft (prescribed RPM),
/// the implicit drive sits on the mount so the mount takes the full aerodynamic yaw reaction.
#[allow(clippy::too_many_arguments)]
fn rotor_load_split(
    f_world: V3,
    tq_world: V3,
    hub_pos: V3,
    body_pos: V3,
    body_q: [f64; 4],
    q_off: [f64; 4],
    sense: f64,
    has_shaft: bool,
) -> RotorLoadSplit {
    let axis = qrot(qmul(body_q, q_off), [0.0, 0.0, 1.0]);
    let spin = scale(axis, sense);
    let tau_spin = dot(tq_world, spin);
    let thrust = dot(f_world, axis);
    let drive_torque = -tau_spin;
    let side_force = norm(sub(f_world, scale(axis, thrust)));
    let tq_perp = if has_shaft { sub(tq_world, scale(spin, tau_spin)) } else { tq_world };
    let tq_ref = add(tq_perp, cross(sub(hub_pos, body_pos), f_world));
    let (mount_force_local, mount_torque_local) = (qrot(qconj(body_q), f_world), qrot(qconj(body_q), tq_ref));
    RotorLoadSplit {
        thrust,
        drive_torque,
        shaft_torque: tau_spin,
        side_force,
        mount_force_local,
        mount_torque_local,
    }
}

/// Rotor shaft power and dimensionless performance metrics.
#[derive(Clone, Copy, Debug)]
struct RotorPerformance {
    /// aerodynamic drive power `P = Q_drive · ω` [W] (`> 0` driving, `< 0` windmilling)
    power: f64,
    /// thrust coefficient `C_T = T / (ρ n² D⁴)` [-]
    ct: f64,
    /// power coefficient `C_P = P / (ρ n³ D⁵)` [-]
    cp: f64,
    /// advance ratio `J = V_ax / (n D)` [-]
    j: f64,
    /// propulsive efficiency `η = clamp(T V_ax / P, 0, 1)` [-]
    eta: f64,
    /// hover figure of merit `FM = T^(3/2) / (P √(2 ρ π R²))` [-]
    fm: f64,
    /// power loading `T / P` [N/W]
    power_loading: f64,
}

/// Evaluates rotor aerodynamic shaft power [W] and dimensionless coefficients from `thrust` [N],
/// `drive_torque` [N·m], signed angular velocity `omega` [rad/s], rotor `radius` [m], fluid
/// density `rho` [kg/m³], and axial flight speed `v_ax` [m/s].
fn rotor_performance(thrust: f64, drive_torque: f64, omega: f64, radius: f64, rho: f64, v_ax: f64) -> RotorPerformance {
    let n = omega.abs() / (2.0 * PI);
    let dia = 2.0 * radius;
    let v_tip = omega.abs() * radius;
    // aerodynamic power taken from the drive: the drive torque about the spin axis of the rotor's sense
    // (`torque`) times the signed speed about the same axis (positive when the drive turns the rotor,
    // also when it runs backwards; negative when the flow drives it: windmilling)
    let power = drive_torque * omega;
    // Nondimensional rotor coefficients and propulsive efficiency are only defined once the
    // rotor is actually spinning (v_tip > 0.25 m/s) and taking non-trivial positive drive power
    // (guarding against 0/0 spikes as torque crosses zero during spin-up from rest).
    let p_ref = 0.5 * rho * v_tip.powi(3) * PI * radius * radius;
    let spinning = v_tip > 0.25 && n > 1e-6;
    let (ct, cp, j) = if spinning {
        (thrust / (rho * n * n * dia.powi(4)), power / (rho * n.powi(3) * dia.powi(5)), v_ax / (n * dia))
    } else {
        (0.0, 0.0, 0.0)
    };
    let eta = if spinning && power > 1e-4 * p_ref && thrust > 0.0 && v_ax > 0.0 {
        (thrust * v_ax / power).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fm = if spinning && power > 1e-4 * p_ref && thrust > 0.0 {
        thrust.powf(1.5) / (power * (2.0 * rho * PI * radius * radius).sqrt())
    } else {
        0.0
    };
    let power_loading = if power > 1e-9 { thrust / power } else { 0.0 };
    RotorPerformance { power, ct, cp, j, eta, fm, power_loading }
}

/// Updates the fluid–thermal interface energy-in-transit balance `heat_pending` [J] after the
/// thermal network advances by `cpl_dt` [s] while delivering power `ext_heat` [W]:
///
/// - `HeatMode::Resolved`: `heat_pending += (Q_lattice − Q_node) · cpl_dt` (unpaid lattice heat debt).
/// - `HeatMode::Corr` (when fluid carries temperature): `heat_pending += Q_node · cpl_dt`
///   (energy delivered by the thermal node waiting to be deposited into the fluid).
/// - Otherwise: unchanged.
fn heat_pending_after_thermal_step(
    mode: HeatMode,
    carry_t: bool,
    heat_pending: f64,
    cpl_q: f64,
    ext_heat: f64,
    cpl_dt: f64,
) -> f64 {
    match mode {
        HeatMode::Resolved => heat_pending + (cpl_q - ext_heat) * cpl_dt,
        HeatMode::Corr if carry_t => heat_pending + ext_heat * cpl_dt,
        _ => heat_pending,
    }
}

/// Computes correlation-mode energy `e` [J] to deposit into the fluid over a CFD exchange and the
/// updated `heat_pending` [J] balance:
///
/// - Coupled thermal node (`has_ext == true`):
///   `e = cpl_g · (T_wall − cpl_tf) · dt_study + heat_pending`, `heat_pending' = heat_pending − e`.
///   Exact energy conservation holds across staggered steps and `nsteps == 0` gaps:
///   `Σ E_fluid + heat_pending == Σ E_node`.
/// - Unwired prescribed wall (`has_ext == false`):
///   `e = cpl_g · (T_wall − cpl_tf) · dt_exch`, `heat_pending' = heat_pending`.
fn correlation_heat_injection(
    has_ext: bool,
    cpl_g: f64,
    cpl_tf: f64,
    t_wall: f64,
    dt_study: f64,
    dt_exch: f64,
    heat_pending: f64,
) -> (f64, f64) {
    if has_ext {
        let e = cpl_g * (t_wall - cpl_tf) * dt_study + heat_pending;
        (e, heat_pending - e)
    } else {
        (cpl_g * (t_wall - cpl_tf) * dt_exch, heat_pending)
    }
}

/// Predicts the linear wall-temperature ramp `(T_w0, T_w1)` [K] sent to `TWALL` for a resolved
/// thermal wall coupled to a thermal node of capacity `cap` [J/K] and conductance `cpl_g` [W/K]:
///
/// ```text
/// a    = (cap > 0) ? cpl_g · step_dt / cap : 0
/// T_w1 = T_w0 + (T_w0 − T_prev) · (step_dt / cpl_dt) / (1 + a)
/// ```
///
/// Returns `(tw, tw)` when `hold_only` is true or no prior temperature history exists.
fn resolved_wall_ramp(
    tw: f64,
    t_prev: f64,
    cpl_g: f64,
    cap: f64,
    step_dt: f64,
    cpl_dt: f64,
    hold_only: bool,
) -> (f64, f64) {
    if hold_only {
        return (tw, tw);
    }
    let a = if cap > 0.0 { cpl_g * step_dt / cap } else { 0.0 };
    let tp = if t_prev.is_finite() && step_dt > 0.0 && cpl_dt > 0.0 {
        tw + (tw - t_prev) * (step_dt / cpl_dt) / (1.0 + a)
    } else {
        tw
    };
    (tw, tp)
}

/// Robin boundary condition and diagnostics for a resolved-wall CFD–thermal coupling step.
#[derive(Clone, Copy, Debug)]
struct ResolvedHeatCoupling {
    /// mean wall temperature over the ramp `0.5 (T_w0 + T_w1)` [K]
    twm: f64,
    /// energy-conserving study-step heat rate `Q_lat · (nsteps · Δt_LBM / Δt)` [W]
    q_study: f64,
    /// effective convective film coefficient `Q_lat / (A · (T_wm − T_f))` [W/(m²·K)]
    h_eff: f64,
    /// Robin coupling conductance `g_c` [W/K] (`0` when `nsteps == 0`)
    g_c: f64,
    /// Robin reference temperature `T_ref = T_wm − Q_study / g_c` [K] (`T_wm` when `g_c == 0`)
    t_ref: f64,
    /// additive debt-settlement power `heat_pending / Δt` [W]
    q_debt: f64,
}

/// Computes the Robin boundary condition `(g_c, T_ref, q_debt)` supplied to `thermal_net::Runtime::ext_set`
/// for a resolved thermal wall so that the thermal node loses
/// `Q_node(T) = g_c · (T − T_wm) + Q_study + heat_pending / Δt` [W]
/// and total energy exchanged across the port closes identically across study steps.
#[allow(clippy::too_many_arguments)]
fn resolved_heat_robin_bc(
    q_lat: f64,
    nsteps: u64,
    dtl: f64,
    dt: f64,
    tw_ramp: (f64, f64),
    t_f: f64,
    t_span: f64,
    h_corr: f64,
    area: f64,
    shell_cells: usize,
    dx: f64,
    depth: f64,
    rho: f64,
    cp: f64,
    alpha: f64,
    heat_pending: f64,
) -> ResolvedHeatCoupling {
    let twm = 0.5 * (tw_ramp.0 + tw_ramp.1);
    let q_study = q_lat * nsteps as f64 * dtl / dt;
    let h_eff = if (twm - t_f).abs() > 1e-9 && area > 0.0 {
        q_lat / (area * (twm - t_f))
    } else {
        0.0
    };
    // coupling conductance (eq. 11): the step-mean conductance of the wall layer and of the transient
    // conduction into the fluid (eq. 10), at least the correlation's, and the observed heat per
    // temperature difference (at most 4 × the others)
    let dxs = if shell_cells > 0 && area > 0.0 {
        shell_cells as f64 * dx.powi(3) * depth / area
    } else {
        dx
    };
    let g_eff = rho * cp * area * (dxs + 2.0 * (alpha * dt / PI).sqrt()) / dt.max(1e-300);
    let base = (h_corr * area).max(g_eff);
    let g_obs = q_study.abs() / (twm - t_f).abs().max(1e-3 * t_span);
    let g_c = if nsteps > 0 { base.max(g_obs.min(4.0 * base)) } else { 0.0 };
    let t_ref = if g_c > 0.0 { twm - q_study / g_c } else { twm };
    let q_debt = heat_pending / dt;
    ResolvedHeatCoupling { twm, q_study, h_eff, g_c, t_ref, q_debt }
}

/// Extracts entering mass flow `mdot` [kg/s], total specific enthalpy `h0` [J/kg], and clipped
/// reverse-flow mass `backflow_kg` [kg] over study step `dt` [s] from a gas-network boundary
/// reservoir's step-mean rates `(mdot_mean [kg/s], hdot_mean [W])`:
///
/// ```text
/// backflow_kg = max(0, −mdot_mean) · dt
/// mdot        = max(0, mdot_mean)
/// h0          = (mdot_mean > 1e-15) ? hdot_mean / mdot_mean : h_ref()
/// ```
fn gas_inlet_flow_and_enthalpy(mdot_mean: f64, hdot_mean: f64, h_ref: impl FnOnce() -> f64, dt: f64) -> (f64, f64, f64) {
    let backflow_kg = if mdot_mean < 0.0 { -mdot_mean * dt } else { 0.0 };
    let md = mdot_mean.max(0.0);
    let h0 = if mdot_mean > 1e-15 { hdot_mean / mdot_mean } else { h_ref() };
    (md, h0, backflow_kg)
}

/// Remaps species mass fractions `y_gas` from a gas-network mechanism into a CFD domain mechanism
/// vector of length `n_dst` according to index mapping `map`.
fn remap_gas_species(y_gas: &[f64], map: &[Option<usize>], n_dst: usize) -> Vec<f64> {
    let mut y_full = vec![0.0; n_dst];
    for (&yk, &dst) in y_gas.iter().zip(map.iter()) {
        if let Some(j) = dst {
            y_full[j] += yk;
        }
    }
    y_full
}

/// Computes sensible enthalpy rate `q_raw` [W], reported `q_sens` [W] (`0` when `!carry_t`),
/// constant-`cp` equivalent temperature `t_eq` [K], and jet speed `u_jet` [m/s] for a CFD inlet:
///
/// ```text
/// q_raw  = mdot · (h0 − h(T0))
/// q_sens = carry_t ? q_raw : 0
/// T_eq   = (mdot > 0) ? T0 + q_raw / (mdot · cp) : T0
/// u_jet  = mdot / (ρ · max(A, 1e-30))
/// ```
#[allow(clippy::too_many_arguments)]
fn inlet_sensible_state(
    mdot: f64,
    h0: f64,
    h_t0: f64,
    t0d: f64,
    cp: f64,
    rho: f64,
    area: f64,
    carry_t: bool,
) -> (f64, f64, f64, f64) {
    let q = mdot * (h0 - h_t0);
    let q_sens = if carry_t { q } else { 0.0 };
    let t_eq = if mdot > 0.0 { t0d + q / (mdot * cp) } else { t0d };
    let u_jet = mdot / (rho * area.max(1e-30));
    (q, q_sens, t_eq, u_jet)
}

/// Lattice source parameters and updated carryover balance for one CFD inlet exchange step.
#[derive(Clone, Copy, Debug)]
struct InletInjection {
    /// mass injected in this call [kg]
    m_kg: f64,
    /// sensible enthalpy injected in this call [J]
    e_j: f64,
    /// remaining uninjected `(mass [kg], sensible enthalpy [J])`
    pending_after: (f64, f64),
    /// lattice mass source per LBM step [lattice mass / step]
    m_lat: f64,
    /// lattice temperature of injected mass [-]
    t_lat: f64,
    /// equivalent physical temperature [K] of injected mass (`Some` when `m_kg > 0 && carry_t`)
    t_inj_k: Option<f64>,
    /// lattice jet momentum force per source cell along inward normal [lattice force]
    f_jet_per_cell: f64,
}

/// Advances a CFD inlet's pending `(mass [kg], sensible enthalpy [J])` carryover by `(mdot·dt, q·dt)`
/// and computes the smoothed mass, enthalpy, and jet-momentum injection over `nsteps` LBM steps (`dtl` [s]):
///
/// ```text
/// pending'    = pending + (mdot · dt, q · dt)
/// want        = mdot · nsteps · dtl
/// frac        = clamp((want + 0.5 · (pending'_m − want)) / pending'_m, 0, 1)
/// (m_kg, e_j) = frac · pending',   pending_after = pending' − (m_kg, e_j)
/// m_lat       = m_kg / (nsteps · m_unit)
/// t_lat       = 1 + e_j / (m_kg · cp · t_span)   (when m_kg > 0 and carry_t, else 1)
/// f_jet       = (m_lat · (m_lat / per_layer)) / npts   (when momentum enabled, else 0)
/// ```
///
/// Because mass and sensible enthalpy share `frac`, `Σ m_kg + pending_m == Σ mdot·dt` and
/// `Σ e_j + pending_e == Σ q·dt` hold identically across non-integer `dt / dtl` ratios and `nsteps == 0` gaps.
#[allow(clippy::too_many_arguments)]
fn inlet_step_injection(
    pending: (f64, f64),
    mdot: f64,
    q_sens: f64,
    dt: f64,
    dtl: f64,
    nsteps: u64,
    m_unit: f64,
    cp: f64,
    t0d: f64,
    t_span: f64,
    carry_t: bool,
    per_layer: usize,
    npts: usize,
    momentum: bool,
) -> InletInjection {
    let pend_m = pending.0 + mdot * dt;
    let pend_e = pending.1 + q_sens * dt;
    if nsteps == 0 {
        return InletInjection {
            m_kg: 0.0,
            e_j: 0.0,
            pending_after: (pend_m, pend_e),
            m_lat: 0.0,
            t_lat: 1.0,
            t_inj_k: None,
            f_jet_per_cell: 0.0,
        };
    }
    // the amount of the lattice time of this call (nsteps LBM steps, e.g. 8 or 9 for a study step of 8.5): injected
    // at the steady rate, the difference to what the network delivered carried over (half of it per call). Spreading
    // the whole study step's amount over 8 or 9 steps would inject ±6 % from call to call, which the lattice-time
    // rates of the box (fluxes out of the box, reactions) then show as a bias of the sampled values
    let want = mdot * nsteps as f64 * dtl;
    let frac = if pend_m > 0.0 {
        ((want + 0.5 * (pend_m - want)) / pend_m).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let (m_kg, e_j) = (pend_m * frac, pend_e * frac);
    let pending_after = (pend_m - m_kg, pend_e - e_j);
    let m_lat = m_kg / (nsteps as f64 * m_unit);
    // lattice temperature of the mass: its sensible enthalpy per unit of lattice heat
    let t_lat = if m_kg > 0.0 && carry_t {
        1.0 + e_j / (m_kg * cp * t_span)
    } else {
        1.0
    };
    let t_inj_k = if m_kg > 0.0 && carry_t {
        Some(t0d + e_j / (m_kg * cp))
    } else {
        None
    };
    // the jet momentum m·u along the inward normal, u = m / (lattice density 1 × area in cells²)
    let u_lat = m_lat / per_layer.max(1) as f64;
    let f_jet_per_cell = if momentum {
        m_lat * u_lat / npts.max(1) as f64
    } else {
        0.0
    };
    InletInjection {
        m_kg,
        e_j,
        pending_after,
        m_lat,
        t_lat,
        t_inj_k,
        f_jet_per_cell,
    }
}

/// Absolute reservoir back-pressure `p_abs = p_amb + p_gauge` [Pa] and boundary temperature [K]
/// fed back to the gas network from the CFD opening probe (`t_fluid` when `carry_t`, else `t0`).
fn gas_inlet_boundary_state(p_amb: f64, p_gauge: f64, t_fluid: f64, t0: f64, carry_t: bool) -> (f64, f64) {
    (p_amb + p_gauge, if carry_t { t_fluid } else { t0 })
}

#[cfg(test)]
#[inline]
fn cfd_can_pipeline_async(strong: bool, domains: &[DomainAsyncEligibility]) -> bool {
    cfd_can_pipeline_async_rt(strong, domains, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn can_pipeline_async_eligibility_matrix() {
        let base = DomainAsyncEligibility {
            max_applied_r0: 0.25,
            ..Default::default()
        };

        // Empty or strongly coupled (Aitken / IQN-ILS) must stay synchronous
        assert!(!cfd_can_pipeline_async(false, &[]));
        assert!(!cfd_can_pipeline_async(true, &[base]));

        // Plain explicit domain with r0 < 0.8 is eligible
        assert!(cfd_can_pipeline_async(false, &[base]));

        // Explicit VOF, thermal, passive, species, reactions, and prescribed non-gas inlets with r0 < 0.8 are eligible
        assert!(cfd_can_pipeline_async(
            false,
            &[DomainAsyncEligibility { free_surface: true, ..base }]
        ));
        assert!(cfd_can_pipeline_async(
            false,
            &[DomainAsyncEligibility { thermal: true, ..base }]
        ));
        assert!(cfd_can_pipeline_async(
            false,
            &[DomainAsyncEligibility { passive: true, has_species: true, has_reactions: true, has_inlets: true, ..base }]
        ));
        assert!(cfd_can_pipeline_async(
            false,
            &[
                DomainAsyncEligibility { free_surface: true, max_applied_r0: 0.79, ..Default::default() },
                DomainAsyncEligibility { thermal: true, has_species: true, max_applied_r0: 0.0, ..Default::default() },
            ]
        ));

        // Flexible FE coupling must stay synchronous
        assert!(!cfd_can_pipeline_async(
            false,
            &[DomainAsyncEligibility { has_flex: true, ..base }]
        ));

        // Gas-network coupled inlets must stay synchronous (require &mut GasRt)
        assert!(!cfd_can_pipeline_async(
            false,
            &[DomainAsyncEligibility { has_inlets: true, has_gas_inlets: true, ..base }]
        ));

        // External thermal-network coupled walls (`heat_ext`) must stay synchronous (require &mut thermal_net::Runtime)
        assert!(!cfd_can_pipeline_async(
            false,
            &[DomainAsyncEligibility { thermal: true, has_ext_thermal: true, ..base }]
        ));

        // High added-mass ratio (`r0 >= 0.8`) must stay synchronous
        assert!(!cfd_can_pipeline_async(
            false,
            &[DomainAsyncEligibility { max_applied_r0: 0.8, ..base }]
        ));
        assert!(!cfd_can_pipeline_async(
            false,
            &[DomainAsyncEligibility { max_applied_r0: 1.2, ..base }]
        ));

        // Multi-domain: one ineligible domain blocks pipelining for the study
        assert!(!cfd_can_pipeline_async(
            false,
            &[
                DomainAsyncEligibility { free_surface: true, ..base },
                DomainAsyncEligibility { has_inlets: true, has_gas_inlets: true, ..base },
            ]
        ));
    }

    #[test]
    fn rt_fast_mode_gating_precision_batch_max_and_async_thermal_hold() {
        // 1. Precision auto-selection: Regular mode keeps FP32 in 2D and FP16S in 3D;
        //    RT fast mode upgrades Automatic 2D to FP16S while respecting explicit FP32 lock.
        assert_eq!(resolve_init_fp(PRECISIONS[0], false, false), "FP32");
        assert_eq!(resolve_init_fp(PRECISIONS[0], true, false), "FP16S");
        assert_eq!(resolve_init_fp(PRECISIONS[1], false, false), "FP32");
        assert_eq!(resolve_init_fp(PRECISIONS[1], true, false), "FP32");
        assert_eq!(resolve_init_fp(PRECISIONS[2], false, false), "FP16S");

        assert_eq!(resolve_init_fp(PRECISIONS[0], false, true), "FP16S");
        assert_eq!(resolve_init_fp(PRECISIONS[0], true, true), "FP16S");
        assert_eq!(resolve_init_fp(PRECISIONS[1], false, true), "FP32");
        assert_eq!(resolve_init_fp(PRECISIONS[1], true, true), "FP32");
        assert_eq!(resolve_init_fp(PRECISIONS[2], false, true), "FP16S");

        // 2. Dynamic sub-rate batch_max: 6 in regular, 12 in RT fast when fsi_iter <= 1, env wins.
        assert_eq!(effective_batch_max_for(None, false, 1), 6);
        assert_eq!(effective_batch_max_for(None, true, 1), 12);
        assert_eq!(effective_batch_max_for(None, true, 4), 6);
        assert_eq!(effective_batch_max_for(Some(3), true, 1), 3);

        // 3. Relaxed async pipeline: heat_ext is rejected when rt_fast == false and allowed
        //    only when rt_fast == true (while strong, flex, gas inlets, and r0 >= 0.8 stay blocked).
        let ext_th = DomainAsyncEligibility {
            thermal: true,
            has_ext_thermal: true,
            max_applied_r0: 0.25,
            ..Default::default()
        };
        assert!(!cfd_can_pipeline_async_rt(false, &[ext_th], false));
        assert!(cfd_can_pipeline_async_rt(false, &[ext_th], true));
        assert!(!cfd_can_pipeline_async_rt(true, &[ext_th], true));
        assert!(!cfd_can_pipeline_async_rt(
            false,
            &[DomainAsyncEligibility { has_flex: true, ..ext_th }],
            true
        ));
        assert!(!cfd_can_pipeline_async_rt(
            false,
            &[DomainAsyncEligibility { has_gas_inlets: true, ..ext_th }],
            true
        ));
        assert!(!cfd_can_pipeline_async_rt(
            false,
            &[DomainAsyncEligibility { max_applied_r0: 0.8, ..ext_th }],
            true
        ));
    }
}

#[cfg(test)]
mod interface_arithmetic_tests {
    use super::*;

    fn close(got: f64, want: f64, tol: f64, what: &str) {
        assert!((got - want).abs() <= tol * want.abs().max(1e-300), "{what}: got {got}, expected {want}");
    }

    #[test]
    fn forced_convection_correlations_match_their_published_forms() {
        // Ranz–Marshall sphere: Nu = 2 + 0.6 Re^(1/2) Pr^(1/3)
        close(nusselt(Corr::Sphere, 100.0, 0.7), 7.327_424_010, 1e-9, "sphere Re = 100, Pr = 0.7");
        // Churchill–Bernstein cylinder
        close(nusselt(Corr::Cylinder, 1000.0, 0.71), 16.018_791_874, 1e-9, "cylinder Re = 1e3, Pr = 0.71");
        close(nusselt(Corr::Cylinder, 1.0e5, 0.71), 215.346_093_02, 1e-9, "cylinder Re = 1e5, Pr = 0.71");
        // flat plate: laminar 0.664 Re^(1/2) Pr^(1/3), mixed 0.037 Re^(4/5) - 871 above Re = 5e5
        close(nusselt(Corr::Plate, 1.0e4, 1.0), 66.4, 1e-12, "plate laminar");
        close(nusselt(Corr::Plate, 1.0e6, 1.0), 1463.542_174_6, 1e-9, "plate mixed");
        // no flow: pure conduction limits of the sphere (Nu = 2) and of the cylinder's correlation (0.3)
        close(nusselt(Corr::Sphere, 0.0, 0.7), 2.0, 1e-12, "sphere at rest");
        close(nusselt(Corr::Cylinder, 0.0, 0.7), 0.3, 1e-12, "cylinder at rest");
        assert_eq!(nusselt(Corr::Plate, 0.0, 0.7), 0.0);
        // a negative Reynolds number (a sampled speed of the wrong sign) is clamped, not NaN
        assert!(nusselt(Corr::Cylinder, -5.0, 0.7).is_finite());
        // heat transfer grows with the flow
        for c in [Corr::Sphere, Corr::Cylinder, Corr::Plate] {
            let mut prev = 0.0;
            for re in [1.0, 10.0, 100.0, 1.0e3, 1.0e4] {
                let nu = nusselt(c, re, 0.71);
                assert!(nu > prev, "Nu must rise with Re (Re = {re})");
                prev = nu;
            }
        }
    }

    #[test]
    fn natural_convection_correlations_match_churchill_and_chu() {
        close(nusselt_natural(Corr::Cylinder, 1.0e6, 0.7), 14.510_190_847, 1e-9, "horizontal cylinder Ra = 1e6");
        close(nusselt_natural(Corr::Sphere, 1.0e6, 0.7), 16.349_707_339, 1e-9, "sphere Ra = 1e6");
        close(nusselt_natural(Corr::Plate, 1.0e9, 0.7), 122.615_057_66, 1e-9, "vertical plate Ra = 1e9");
        // conduction limits Ra -> 0: sphere 2, cylinder 0.6^2, plate 0.825^2
        close(nusselt_natural(Corr::Sphere, 0.0, 0.7), 2.0, 1e-12, "sphere conduction");
        close(nusselt_natural(Corr::Cylinder, 0.0, 0.7), 0.36, 1e-12, "cylinder conduction");
        close(nusselt_natural(Corr::Plate, 0.0, 0.7), 0.680_625, 1e-12, "plate conduction");
    }

    #[test]
    fn startup_ramp_is_a_smooth_step() {
        assert_eq!(startup_ramp(1.0, 0.0), 1.0, "no ramp: full value at once");
        assert_eq!(startup_ramp(-1.0, 2.0), 0.0);
        assert_eq!(startup_ramp(0.0, 2.0), 0.0);
        close(startup_ramp(1.0, 2.0), 0.5, 1e-15, "half way");
        assert_eq!(startup_ramp(2.0, 2.0), 1.0);
        assert_eq!(startup_ramp(5.0, 2.0), 1.0);
        // monotone, with zero slope at both ends (smootherstep 6x^5 - 15x^4 + 10x^3)
        let mut prev = 0.0;
        for k in 1..=100 {
            let v = startup_ramp(k as f64 * 0.02, 2.0);
            assert!(v >= prev, "ramp must not decrease");
            prev = v;
        }
        assert!(startup_ramp(0.002, 2.0) < 1e-8 && 1.0 - startup_ramp(1.998, 2.0) < 1e-8);
    }

    #[test]
    fn hydrostatic_pressure_difference_of_a_probe_pair() {
        // 2 m of water column below the reference probe: rho g dz
        close(probe_dp_hydro(1000.0, [0.0, 0.0, -9.81], [0.0, 0.0, 2.0], false), -19_620.0, 1e-12, "probe 2 m above its reference");
        // the lattice already carries the weight (free surface, closed particle boxes): nothing added
        assert_eq!(probe_dp_hydro(1000.0, [0.0, 0.0, -9.81], [0.0, 0.0, 2.0], true), 0.0);
        // horizontal separation: no hydrostatic part
        assert_eq!(probe_dp_hydro(1000.0, [0.0, 0.0, -9.81], [1.0, 0.5, 0.0], false), 0.0);
    }

    #[test]
    fn sample_directions_and_frames_are_orthonormal() {
        for a in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], unit([1.0, 2.0, 3.0]), unit([-0.3, 0.1, 0.9])] {
            let (e1, e2) = perp(a);
            for v in [e1, e2] {
                close(norm(v), 1.0, 1e-12, "unit length");
            }
            assert!(dot(e1, a).abs() < 1e-12 && dot(e2, a).abs() < 1e-12 && dot(e1, e2).abs() < 1e-12, "not orthogonal for {a:?}");
            // right-handed: a x e1 = e2
            assert!(norm(sub(cross(a, e1), e2)) < 1e-12, "not right-handed for {a:?}");
        }
        // approach-flow rings: unit vectors that balance (no preferred direction)
        for (dim3, n) in [(false, 8usize), (true, 14)] {
            let dirs = ring_dirs(dim3);
            assert_eq!(dirs.len(), n);
            let mut sum = [0.0; 3];
            for d in &dirs {
                close(norm(*d), 1.0, 1e-12, "ring direction");
                sum = add(sum, *d);
            }
            assert!(norm(sum) < 1e-12, "ring directions do not cancel: {sum:?}");
        }
        assert!(ring_dirs(false).iter().all(|d| d[2] == 0.0), "2D ring leaves the plane");
        // yaw of a rotation about z
        for a in [-2.5, -0.4, 0.0, 0.7, 3.0] {
            close(yaw(qaxis([0.0, 0.0, 1.0], a)), a, 1e-12, "yaw");
        }
    }

    fn close_v3(got: V3, want: V3, tol: f64, what: &str) {
        let scale_w = norm(want).max(1.0);
        assert!(norm(sub(got, want)) <= tol * scale_w, "{what}: got {got:?}, expected {want:?}");
    }

    /// Resultant rigid-body wrench `(F [N], M [N·m])` about `ref_point` from discrete marker forces.
    fn markers_wrench_about(positions: &[V3], forces: &[V3], ref_point: V3) -> (V3, V3) {
        let mut f_sum = [0.0; 3];
        let mut m_sum = [0.0; 3];
        for (&x, &f) in positions.iter().zip(forces.iter()) {
            f_sum = add(f_sum, f);
            m_sum = add(m_sum, cross(sub(x, ref_point), f));
        }
        (f_sum, m_sum)
    }

    #[test]
    fn rigid_body_wrench_transfer_and_buoyancy_in_offset_rotated_frame() {
        let body_pos = [1.5, -2.0, 0.7];
        let body_q = qaxis(unit([1.0, 2.0, -1.0]), 1.1);
        let off = [0.3, -0.4, 0.25];
        let q_off = qaxis([0.0, 1.0, 0.0], 0.4);
        let c = add(body_pos, qrot(body_q, off));
        let q = qmul(body_q, q_off);

        let rho = 1025.0;
        let v_disp = 0.08;
        let c_buoy_local = [0.1, 0.2, -0.05];
        let g = [0.0, 0.0, -9.81];
        let (f_buoy, p_buoy) = body_buoyancy_wrench(c, q, v_disp, c_buoy_local, rho, g);
        close_v3(f_buoy, [0.0, 0.0, rho * v_disp * 9.81], 1e-12, "Archimedes buoyancy force");
        close_v3(p_buoy, add(c, qrot(q, c_buoy_local)), 1e-12, "world center of buoyancy");

        // Discrete markers around offset center `c` -> resultant wrench about `c` vs `body_pos`
        let marker_local = [[0.2, 0.0, 0.0], [-0.2, 0.15, 0.1], [0.05, -0.25, 0.3], [-0.1, 0.05, -0.2]];
        let marker_pos: Vec<V3> = marker_local.iter().map(|&p| add(c, qrot(q, p))).collect();
        let marker_f = [[12.0, -4.0, 3.0], [-5.0, 8.0, 2.0], [3.5, 1.5, -7.0], [1.5, -2.5, 4.0]];
        let (f_flow, tq_flow_c) = markers_wrench_about(&marker_pos, &marker_f, c);
        let (f_flow_b, tq_flow_b) = markers_wrench_about(&marker_pos, &marker_f, body_pos);
        close_v3(f_flow, f_flow_b, 1e-12, "force invariant to reference point");
        close_v3(tq_flow_b, add(tq_flow_c, cross(sub(c, body_pos), f_flow)), 1e-12, "parallel-axis wrench shift");

        // Transfer combined flow + buoyancy wrench to body-local frame
        let (fl, tl) = rigid_body_local_wrench(f_flow, tq_flow_c, c, f_buoy, p_buoy, body_pos, body_q);
        let f_world_want = add(f_flow, f_buoy);
        let m_body_want = add(tq_flow_b, cross(sub(p_buoy, body_pos), f_buoy));
        close_v3(qrot(body_q, fl), f_world_want, 1e-12, "rotated local force matches world total");
        close_v3(qrot(body_q, tl), m_body_want, 1e-12, "rotated local torque matches world total about body_pos");
        close(norm(fl), norm(f_world_want), 1e-12, "force norm preserved by rotation");
        close(norm(tl), norm(m_body_want), 1e-12, "torque norm preserved by rotation");

        // Exact sign reversal when forces, torques, and gravity flip sign
        let (fb_neg, pb_neg) = body_buoyancy_wrench(c, q, v_disp, c_buoy_local, rho, scale(g, -1.0));
        let (fl_neg, tl_neg) = rigid_body_local_wrench(
            scale(f_flow, -1.0),
            scale(tq_flow_c, -1.0),
            c,
            fb_neg,
            pb_neg,
            body_pos,
            body_q,
        );
        close_v3(fl_neg, scale(fl, -1.0), 1e-12, "force sign reversal");
        close_v3(tl_neg, scale(tl, -1.0), 1e-12, "torque sign reversal");
    }

    #[test]
    fn ibm_lattice_scaling_marker_rotation_pressure_and_enclosed_fluid() {
        // 3D and 2D lattice scales
        let (rho, dx, dtl, span) = (1.2, 0.01, 2e-4, 0.5);
        let (fs3, ts3) = lattice_load_scales(rho, dx, dtl, span, true);
        let (fs2, ts2) = lattice_load_scales(rho, dx, dtl, span, false);
        close(fs3, rho * dx.powi(4) / (dtl * dtl), 1e-12, "3D force scale");
        close(ts3, fs3 * dx, 1e-12, "3D torque scale");
        close(fs2, fs3 * (span / dx), 1e-12, "2D force scale includes span/dx");
        close(ts2, ts3 * (span / dx), 1e-12, "2D torque scale includes span/dx");

        // Momentum-conserving impulse spread across alternating 4- and 5-step calls (dt = 4.5 dtl)
        let dt = 4.5 * dtl;
        let k4 = impulse_scale_factor(4, dtl, dt);
        let k5 = impulse_scale_factor(5, dtl, dt);
        close((k4 + k5) * dt, 9.0 * dtl, 1e-12, "impulses telescope across alternating step counts");
        assert_eq!(impulse_scale_factor(0, dtl, 0.5 * dtl), 1.0, "sub-LBM step holds mean");

        // 2D planar wrench masking vs 3D full wrench
        let raw = [1.0, -2.0, 3.0, 4.0, -5.0, 6.0];
        let (f3, m3) = scale_lattice_wrench(raw, fs3, ts3, k4, true);
        let (f2, m2) = scale_lattice_wrench(raw, fs2, ts2, k4, false);
        close_v3(f3, [fs3 * k4, -2.0 * fs3 * k4, 3.0 * fs3 * k4], 1e-12, "3D wrench force");
        close_v3(m3, [4.0 * ts3 * k4, -5.0 * ts3 * k4, 6.0 * ts3 * k4], 1e-12, "3D wrench torque");
        close_v3(f2, [fs2 * k4, -2.0 * fs2 * k4, 0.0], 1e-12, "2D masks Fz");
        close_v3(m2, [0.0, 0.0, 6.0 * ts2 * k4], 1e-12, "2D masks Mx, My");

        // Marker force mid-step Rodrigues rotation: w = [0, 0, pi] over dt = 1.0 -> 90 deg rotation
        let fm_rot = ibm_marker_force_si([1.0, 0.0, 2.0], 10.0, 1.0, [0.0, 0.0, PI], 1.0, true);
        close_v3(fm_rot, [0.0, 10.0, 20.0], 1e-12, "3D marker force mid-step rotation");
        let fm_2d = ibm_marker_force_si([1.0, 0.0, 2.0], 10.0, 1.0, [0.0, 0.0, PI], 1.0, false);
        close_v3(fm_2d, [0.0, 10.0, 0.0], 1e-12, "2D marker force masks z before rotation");

        // Marker surface pressure: single-sided, two-sided shell, and normal-less marker
        close(ibm_marker_pressure_pa(1.2, 0.5, [0.0, 1.0, 0.0], false, 100.0), 120.0, 1e-12, "single-sided pressure");
        close(ibm_marker_pressure_pa(1.2, 0.5, [0.0, 1.0, 0.0], true, 100.0), 70.0, 1e-12, "two-sided shell pressure jump");
        assert!(ibm_marker_pressure_pa(1.2, 0.5, [0.0, 0.0, 0.0], true, 100.0).is_nan());

        // Enclosed fluid rigid-motion wrench: rotated anisotropic inertia tensor + offset COM
        // Local principal inertia diag(1, 3, 5) rotated +90 deg about z -> world diag(3, 1, 5).
        let j_loc = [[1.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 5.0]];
        let q_z90 = qaxis([0.0, 0.0, 1.0], 0.5 * PI);
        let c_loc = [0.2, 0.0, 0.0]; // rotated -> r = [0, 0.2, 0]
        let vol = 0.05;
        let rho_f = 1000.0;
        let a = [2.0, 0.0, -1.0];
        let alpha = [0.5, -0.3, 1.2];
        let w = [1.0, 2.0, 0.0];
        let (fc, tc) = enclosed_fluid_rigid_wrench(vol, c_loc, j_loc, q_z90, a, alpha, w, rho_f, true);
        // r = [0, 0.2, 0], alpha x r = [-0.24, 0, 0.1], w x (w x r) = [2, -1, 0] * 0.2 = [0.4, -0.2, 0]
        let r = [0.0, 0.2, 0.0];
        let ac_want = [2.0 - 0.24 + 0.4, 0.0 - 0.2, -1.0 + 0.1];
        let fc_want = scale(ac_want, rho_f * vol);
        // J_w = rho * diag(3, 1, 5): J_w*alpha = rho*[1.5, -0.3, 6.0], J_w*w = rho*[3, 2, 0],
        // w x (J_w w) = rho * [0, 0, 1*2 - 2*3] = rho * [0, 0, -4]
        let tc_want = add(cross(r, fc_want), scale([1.5, -0.3, 6.0 - 4.0], rho_f));
        close_v3(fc, fc_want, 1e-12, "enclosed fluid rigid-motion force");
        close_v3(tc, tc_want, 1e-12, "enclosed fluid rigid-motion torque with gyroscopic coupling");

        let (fc2, tc2) = enclosed_fluid_rigid_wrench(vol, c_loc, j_loc, q_z90, a, alpha, w, rho_f, false);
        close_v3(fc2, [fc_want[0], fc_want[1], 0.0], 1e-12, "2D enclosed force masks z");
        close_v3(tc2, [0.0, 0.0, tc_want[2]], 1e-12, "2D enclosed torque keeps z only");
    }

    #[test]
    fn rotor_actuator_blade_element_torque_split_and_power() {
        // 1. Actuator-disk blade element theory: hover inflow, sign check, tip-loss limit, zero-speed guard
        let (ri, dr, rt, chord, beta, blades, rho, omega, ua, ut) =
            (0.18, 0.04, 0.25, 0.03, 10f64.to_radians(), 2usize, 1.225, 300.0, -2.0, 0.0);
        let (thr, ftan) = actuator_annulus_loads(ri, dr, rt, chord, beta, blades, rho, omega, ua, ut);
        assert!(thr > 0.0, "positive pitch + positive omega must produce positive thrust: {thr}");
        assert!(ftan < 0.0, "aerodynamic drag must oppose positive rotation: {ftan}");
        // Direct analytic verification of BET equation
        let (va, vt) = (-ua, omega * ri - ut);
        let w2 = va * va + vt * vt;
        let wm = w2.sqrt();
        let phi = va.atan2(vt);
        let (cl, cd) = polar(beta - phi);
        let f_tip = 2.0 / PI * (-(blades as f64) * (rt - ri) / (2.0 * ri * phi.sin().abs().max(0.02))).exp().clamp(0.0, 1.0).acos();
        let qd = 0.5 * rho * w2 * chord * dr * blades as f64 * f_tip;
        close(thr, qd * (cl * (vt / wm) + cd * (-va / wm)), 1e-12, "BET thrust analytic formula");
        close(ftan, qd * (cl * (-va / wm) + cd * (-vt / wm)), 1e-12, "BET tangential force analytic formula");
        // Tip limit ri == rt -> Prandtl tip loss F_tip = 0 -> zero loads
        assert_eq!(actuator_annulus_loads(rt, dr, rt, chord, beta, blades, rho, omega, ua, ut), (0.0, 0.0));
        // Zero relative speed -> zero loads
        assert_eq!(actuator_annulus_loads(ri, dr, rt, chord, beta, blades, rho, 0.0, 0.0, 0.0), (0.0, 0.0));

        // 2. Rotor load split to shaft vs mount housing in offset & tilted frame
        let body_pos = [0.5, -0.3, 1.0];
        let body_q = qaxis(unit([0.3, -0.5, 0.8]), 0.65);
        let q_off = qaxis([1.0, 0.0, 0.0], 0.25);
        let hub_pos = add(body_pos, qrot(body_q, [0.4, 0.2, 0.15]));
        let axis = qrot(qmul(body_q, q_off), [0.0, 0.0, 1.0]);
        let (e1, e2) = perp(axis);

        // Aerodynamic wrench: T = 18 N along axis, side force 3 N along e1, drag torque -0.45 N*m along axis,
        // pitching moment 0.22 N*m along e2
        let f_world = add(scale(axis, 18.0), scale(e1, 3.0));
        let tq_world = add(scale(axis, -0.45), scale(e2, 0.22));

        for &sense in &[1.0, -1.0] {
            let spin = scale(axis, sense);
            let with_shaft = rotor_load_split(f_world, tq_world, hub_pos, body_pos, body_q, q_off, sense, true);
            let no_shaft = rotor_load_split(f_world, tq_world, hub_pos, body_pos, body_q, q_off, sense, false);

            close(with_shaft.thrust, 18.0, 1e-12, "thrust along tilted axis");
            close(with_shaft.side_force, 3.0, 1e-12, "side force perpendicular to axis");
            close(with_shaft.shaft_torque, -0.45 * sense, 1e-12, "shaft torque flips with rotor sense");
            close(with_shaft.drive_torque, 0.45 * sense, 1e-12, "drive torque = -shaft_torque");

            // Exact world-frame force & torque conservation: shaft + mount == total wrench about body_pos
            let m_total_about_body = add(tq_world, cross(sub(hub_pos, body_pos), f_world));
            close_v3(qrot(body_q, with_shaft.mount_force_local), f_world, 1e-12, "mount carries full force (with shaft)");
            close_v3(
                add(qrot(body_q, with_shaft.mount_torque_local), scale(spin, with_shaft.shaft_torque)),
                m_total_about_body,
                1e-12,
                "shaft + mount torque closes angular momentum balance",
            );
            // Prescribed speed (no shaft): implicit motor on mount takes full yaw reaction torque
            close_v3(qrot(body_q, no_shaft.mount_force_local), f_world, 1e-12, "mount carries full force (prescribed RPM)");
            close_v3(qrot(body_q, no_shaft.mount_torque_local), m_total_about_body, 1e-12, "mount takes full yaw reaction without shaft");
        }

        // 3. Rotor power & dimensionless performance (forward flight, hover, reversed spin, windmilling, stopped)
        let (r_rad, rho_a, om, t_n, q_dr, v_ax) = (0.25, 1.225, 200.0, 12.0, 0.35, 4.0);
        let perf = rotor_performance(t_n, q_dr, om, r_rad, rho_a, v_ax);
        let n_rps = om / (2.0 * PI);
        let d_m = 2.0 * r_rad;
        let p_w = q_dr * om;
        close(perf.power, p_w, 1e-12, "shaft power P = Q * omega");
        close(perf.ct, t_n / (rho_a * n_rps.powi(2) * d_m.powi(4)), 1e-12, "C_T");
        close(perf.cp, p_w / (rho_a * n_rps.powi(3) * d_m.powi(5)), 1e-12, "C_P");
        close(perf.j, v_ax / (n_rps * d_m), 1e-12, "advance ratio J");
        close(perf.eta, t_n * v_ax / p_w, 1e-12, "propulsive efficiency T*V/P");
        close(perf.fm, t_n.powf(1.5) / (p_w * (2.0 * rho_a * PI * r_rad * r_rad).sqrt()), 1e-12, "hover figure of merit");
        close(perf.power_loading, t_n / p_w, 1e-12, "power loading T/P");

        // Reversed spin (negative omega & negative drive_torque) still draws positive drive power
        let perf_rev = rotor_performance(t_n, -q_dr, -om, r_rad, rho_a, 0.0);
        close(perf_rev.power, p_w, 1e-12, "reversed spin power positive");
        assert_eq!(perf_rev.eta, 0.0, "static thrust has zero propulsive efficiency");

        // Windmilling (flow drives shaft: omega > 0, drive_torque < 0) -> negative power, guarded metrics
        let perf_wm = rotor_performance(-2.0, -0.2, om, r_rad, rho_a, 10.0);
        close(perf_wm.power, -40.0, 1e-12, "windmilling power negative");
        assert_eq!((perf_wm.eta, perf_wm.fm, perf_wm.power_loading), (0.0, 0.0, 0.0));

        // Stopped / very slow rotor: dimensionless coefficients guarded against 0/0
        let perf_slow = rotor_performance(0.1, 0.01, 0.5, r_rad, rho_a, 1.0);
        assert_eq!((perf_slow.ct, perf_slow.cp, perf_slow.j, perf_slow.eta, perf_slow.fm), (0.0, 0.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn heat_bookkeeping_correlation_and_resolved_energy_conservation() {
        // 1. Correlation mode: exact cumulative energy conservation across varying T_w, g, sign reversal, and nsteps == 0
        let dt = 0.01;
        let mut heat_pending = 0.0;
        let mut sum_node_j = 0.0;
        let mut sum_fluid_j = 0.0;
        let mut cpl_g = 12.0;
        let mut cpl_tf = 300.0;
        let traj = [
            // (tw_node, g_next, tf_next, nsteps)
            (350.0, 15.0, 302.0, 5u64),
            (360.0, 18.0, 305.0, 4u64),
            (340.0, 18.0, 305.0, 0u64), // zero-LBM-step gap: node heat waits in heat_pending
            (320.0, 10.0, 310.0, 5u64),
            (280.0, 14.0, 310.0, 5u64), // sign reversal: cold wall cools fluid (negative energy)
            (275.0, 14.0, 308.0, 0u64),
            (290.0, 12.0, 305.0, 4u64),
            (330.0, 16.0, 300.0, 5u64),
        ];
        for &(tw, g_next, tf_next, nsteps) in &traj {
            // Thermal step delivers Q_node = cpl_g * (tw - cpl_tf) over dt
            let q_node = cpl_g * (tw - cpl_tf);
            sum_node_j += q_node * dt;
            heat_pending = heat_pending_after_thermal_step(HeatMode::Corr, true, heat_pending, 0.0, q_node, dt);
            if nsteps > 0 {
                let (e_inj, pend_after) = correlation_heat_injection(true, cpl_g, cpl_tf, tw, dt, dt, heat_pending);
                heat_pending = pend_after;
                sum_fluid_j += e_inj;
            }
            assert!(
                ((sum_fluid_j + heat_pending) - sum_node_j).abs() < 1e-11,
                "correlation energy conservation broken: fluid={sum_fluid_j}, pending={heat_pending}, node={sum_node_j}"
            );
            cpl_g = g_next;
            cpl_tf = tf_next;
        }
        // Unwired prescribed wall leaves heat_pending unchanged
        let (e_unwired, p_unwired) = correlation_heat_injection(false, 20.0, 300.0, 350.0, dt, 2.0 * dt, 1.25);
        close(e_unwired, 20.0 * 50.0 * 2.0 * dt, 1e-12, "unwired correlation heat");
        close(p_unwired, 1.25, 1e-12, "unwired heat_pending unchanged");
        // Without temperature field, correlation heat_pending does not accumulate
        close(heat_pending_after_thermal_step(HeatMode::Corr, false, 0.5, 0.0, 100.0, dt), 0.5, 1e-12, "carry_t == false");

        // 2. Resolved wall ramp damping (first step, ZOH hold, damped extrapolation, infinite capacity)
        assert_eq!(resolved_wall_ramp(350.0, 340.0, 10.0, 100.0, 0.1, 0.1, true), (350.0, 350.0));
        assert_eq!(resolved_wall_ramp(350.0, f64::NAN, 10.0, 100.0, 0.1, 0.1, false), (350.0, 350.0));
        let (r0, r1) = resolved_wall_ramp(350.0, 340.0, 10.0, 1.0, 0.1, 0.1, false); // a = 1 -> damped by 1/2
        close(r0, 350.0, 1e-12, "ramp start");
        close(r1, 355.0, 1e-12, "ramp damped by 1/(1+a)");
        let (_, r1_inf) = resolved_wall_ramp(350.0, 340.0, 10.0, f64::INFINITY, 0.2, 0.1, false);
        close(r1_inf, 370.0, 1e-12, "infinite capacity linear extrapolation");

        // 3. Resolved mode Robin BC & exact multi-step energy conservation across alternating nsteps & nsteps == 0
        let (dtl, dt_s) = (2e-3, 9e-3);
        let (rho, cp, alpha, dx, area, t_span) = (1.2, 1005.0, 2.2e-5, 0.01, 0.05, 50.0);
        let mut pending = 0.0;
        let mut e_lattice_tot = 0.0;
        let mut e_node_tot = 0.0;
        let cases = [
            // (q_lat_power [W], nsteps, tw_ramp, t_node_actual [K])
            (120.0, 4u64, (350.0, 352.0), 349.0),
            (115.0, 5u64, (349.0, 348.0), 351.0),
            (0.0, 0u64, (351.0, 351.0), 351.0), // zero-LBM-step call: node pays debt only
            (-80.0, 5u64, (280.0, 279.0), 282.0), // cooling wall (negative heat flow)
            (-75.0, 4u64, (282.0, 281.0), 280.0),
            (60.0, 5u64, (330.0, 331.0), 330.5),
        ];
        for &(q_lat, nsteps, tw_ramp, t_node) in &cases {
            let rc = resolved_heat_robin_bc(q_lat, nsteps, dtl, dt_s, tw_ramp, 300.0, t_span, 25.0, area, 40, dx, 1.0, rho, cp, alpha, pending);
            // Energy over LBM steps equals study-step energy
            close(rc.q_study * dt_s, q_lat * (nsteps as f64 * dtl), 1e-12, "resolved lattice->study energy match");
            // Robin heat drawn from thermal node at temperature t_node
            let q_node = rc.g_c * (t_node - rc.t_ref) + rc.q_debt;
            close(q_node, rc.g_c * (t_node - rc.twm) + rc.q_study + pending / dt_s, 1e-10, "Robin identity");
            if nsteps == 0 {
                assert_eq!(rc.g_c, 0.0);
                close(q_node * dt_s, pending, 1e-12, "zero-step pays exact debt");
            }
            e_lattice_tot += rc.q_study * dt_s;
            e_node_tot += q_node * dt_s;
            pending = heat_pending_after_thermal_step(HeatMode::Resolved, true, pending, rc.q_study, q_node, dt_s);
            assert!(
                ((e_node_tot + pending) - e_lattice_tot).abs() < 1e-11,
                "resolved energy conservation broken: node={e_node_tot}, pending={pending}, lattice={e_lattice_tot}"
            );
        }
    }

    #[test]
    fn gas_network_inlet_mass_enthalpy_momentum_and_backflow_conservation() {
        // 1. Gas-network reservoir flow extraction & backflow clipping
        let dt = 0.005;
        let (md, h0, bf) = gas_inlet_flow_and_enthalpy(0.2, 1.5e5, || -999.0, dt);
        close(md, 0.2, 1e-12, "forward mass flow");
        close(h0, 7.5e5, 1e-12, "forward specific enthalpy hdot/mdot");
        assert_eq!(bf, 0.0, "no backflow on forward flow");

        let (md_r, h0_r, bf_r) = gas_inlet_flow_and_enthalpy(-0.08, -6.0e4, || 3.0e5, dt);
        assert_eq!(md_r, 0.0, "backflow clipped to zero mass injection");
        close(h0_r, 3.0e5, 1e-12, "backflow falls back to reference enthalpy");
        close(bf_r, 0.08 * dt, 1e-12, "clipped backflow mass recorded");

        // 2. Species remapping from active gas mechanism to full CFD mechanism
        let y_gas = [0.21, 0.72, 0.07];
        let map = [Some(2), Some(0), Some(4)];
        let y_full = remap_gas_species(&y_gas, &map, 5);
        assert_eq!(y_full, vec![0.72, 0.0, 0.21, 0.0, 0.07]);
        close(y_full.iter().sum::<f64>(), 1.0, 1e-12, "species mass-fraction sum conserved");

        // 3. Sensible enthalpy, equivalent temperature, and jet speed
        let (t0d, cp, rho, area) = (300.0, 1005.0, 1.2, 0.01);
        let h_t0 = 3.0e5;
        let h_hot = h_t0 + cp * 200.0; // T_eq = 500 K
        let (q_raw, q_sens, t_eq, u_jet) = inlet_sensible_state(0.12, h_hot, h_t0, t0d, cp, rho, area, true);
        close(q_raw, 0.12 * cp * 200.0, 1e-12, "sensible enthalpy rate");
        close(q_sens, q_raw, 1e-12, "reported sensible enthalpy when carry_t");
        close(t_eq, 500.0, 1e-12, "equivalent inlet temperature");
        close(u_jet, 0.12 / (rho * area), 1e-12, "jet velocity");
        let (_, q_off, _, _) = inlet_sensible_state(0.12, h_hot, h_t0, t0d, cp, rho, area, false);
        assert_eq!(q_off, 0.0, "q_sens is 0 when domain has no temperature field");

        // 4. Multi-step carryover mass & enthalpy conservation + SI jet momentum flux identity
        let dx: f64 = 0.01;
        let dtl = 1e-4;
        let dt_s = 8.5 * dtl; // non-integer ratio -> alternating 8 and 9 LBM steps
        let m_unit = rho * dx.powi(3);
        let (fs, _) = lattice_load_scales(rho, dx, dtl, 1.0, true);
        let t_span = 100.0;
        let per_layer = 16usize;
        let npts = 32usize;
        let mut pending = (0.0, 0.0);
        let mut sum_m_in = 0.0;
        let mut sum_e_in = 0.0;
        let mut sum_m_inj = 0.0;
        let mut sum_e_inj = 0.0;
        let schedule = [
            (0.05, 8u64, 200.0),
            (0.05, 9u64, 200.0),
            (0.05, 0u64, 200.0), // zero-LBM-step gap: mass & enthalpy wait in pending
            (0.05, 9u64, 200.0),
            (0.08, 8u64, 200.0), // step change in mass flow at constant T_eq = 500 K
            (0.08, 9u64, 200.0),
            (0.04, 8u64, -50.0), // cold gas below T0 (negative sensible enthalpy)
            (0.04, 9u64, -50.0),
        ];
        for (idx, &(mdot_k, nsteps, dt_k)) in schedule.iter().enumerate() {
            let q_k = mdot_k * cp * dt_k;
            sum_m_in += mdot_k * dt_s;
            sum_e_in += q_k * dt_s;
            let inj = inlet_step_injection(
                pending,
                mdot_k,
                q_k,
                dt_s,
                dtl,
                nsteps,
                m_unit,
                cp,
                t0d,
                t_span,
                true,
                per_layer,
                npts,
                true,
            );
            pending = inj.pending_after;
            sum_m_inj += inj.m_kg;
            sum_e_inj += inj.e_j;
            assert!(
                ((sum_m_inj + pending.0) - sum_m_in).abs() < 1e-12,
                "step {idx}: mass conservation mismatch"
            );
            assert!(
                ((sum_e_inj + pending.1) - sum_e_in).abs() < 1e-10,
                "step {idx}: sensible enthalpy conservation mismatch"
            );
            if nsteps > 0 {
                // Constant-temperature segments preserve exact lattice & physical temperature
                if idx <= 5 {
                    close(inj.t_lat, 1.0 + 200.0 / t_span, 1e-12, "constant-T lattice temperature preserved");
                    close(inj.t_inj_k.unwrap(), t0d + 200.0, 1e-12, "constant-T physical temperature preserved");
                }
                // Analytic jet momentum flux identity: Σ F_SI == mdot_call * u_jet_call
                let mdot_call = inj.m_kg / (nsteps as f64 * dtl);
                let area_layer = per_layer as f64 * dx * dx;
                let u_jet_call = mdot_call / (rho * area_layer);
                let f_si_total = (npts as f64) * inj.f_jet_per_cell * fs;
                close(f_si_total, mdot_call * u_jet_call, 1e-12, "SI jet momentum equals mdot * u_jet");
            } else {
                assert_eq!((inj.m_kg, inj.e_j, inj.m_lat, inj.f_jet_per_cell), (0.0, 0.0, 0.0, 0.0));
                assert!(inj.t_inj_k.is_none());
            }
        }
        // Momentum disabled zeroes VFORCE jet thrust
        let inj_no_mom = inlet_step_injection((0.0, 0.0), 0.05, 1000.0, dt_s, dtl, 8, m_unit, cp, t0d, t_span, true, per_layer, npts, false);
        assert_eq!(inj_no_mom.f_jet_per_cell, 0.0);

        // 5. Reservoir back-pressure and temperature feedback to gas network
        let (p_abs, t_fb) = gas_inlet_boundary_state(101_325.0, -420.0, 412.5, t0d, true);
        close(p_abs, 100_905.0, 1e-12, "absolute pressure includes negative gauge pressure");
        close(t_fb, 412.5, 1e-12, "temperature feedback carries fluid T when thermal/passive");
        let (p_abs2, t_fb2) = gas_inlet_boundary_state(101_325.0, 250.0, 412.5, t0d, false);
        close(p_abs2, 101_575.0, 1e-12, "positive gauge pressure");
        close(t_fb2, t0d, 1e-12, "isothermal domain feeds back T0");
    }
}
