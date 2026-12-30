//! Turns a model map (components + connections) into a Chrono system.
//!
//! Connection semantics:
//! * Interfaces wired together form a *node*. Owner interfaces (bodies, shafts, beam ends, edges,
//!   faces, connection areas of FE parts, vehicle chassis) contribute their Chrono object;
//!   connector interfaces (joints, springs, gears, boundary conditions, probes ...) act on the
//!   node's primary owner.
//! * Several owners in one node are rigidly joined (fixed joint, node attachment, node
//!   weld, unit-ratio shaft gear). Distributed owners (node sets) without a body are tied
//!   to an automatically created rigid spider frame at their centroid.
//! * Joints attached to a node set act on such a spider frame.
//! * An unconnected joint interface is attached to ground.
//! * Objects carry no boundary conditions of their own: supports, imposed motions, loads,
//!   temperatures and heat loads come from boundary-condition components.

mod bcs;
pub mod connectors;
mod detect;
mod fe;
mod live;
mod pipeline;
mod probes;

use crate::chrono::{BodySpec, FrameRef, Sim};
use crate::math::{qconj, v3_add as add, v3_cross as cross3, v3_dot as dot3, v3_sub as sub};
use crate::model::{FnSpec, Project};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use connectors::attach;
use live::fn_live_bounds;
use pipeline::assemble_impl;

pub(crate) use bcs::params as bc_params;
pub use bcs::PressureChannelLink;
pub(crate) use bcs::update_pressure_links;
pub(crate) use connectors::params as connector_params;
pub use connectors::{
    MechHeatEntry, MechHeatKind, mech_heat_after, mech_heat_attach, mech_heat_before, mech_heat_has_thermal,
    mech_heat_pull_temp,
};

/// Shared registry of per-body 6-DOF local-frame `body_load` constant function handles
/// (`[fx, fy, fz, tx, ty, tz]`), ensuring each Chrono body gets at most one 6-load set.
#[derive(Clone, Debug, Default)]
pub struct BodyWrenchSet {
    loads: HashMap<i32, [i32; 6]>,
}

impl BodyWrenchSet {
    pub fn new() -> Self {
        Self { loads: HashMap::new() }
    }

    /// Registers a 6-DOF local-frame `body_load` set at the body reference origin on `bid`
    /// if `bid >= 0` and not already registered.
    pub fn ensure(&mut self, cx: &mut Ctx, bid: i32) -> Result<(), String> {
        if bid < 0 || self.loads.contains_key(&bid) {
            return Ok(());
        }
        let mut fns = [-1i32; 6];
        for (k, slot) in fns.iter_mut().enumerate() {
            let fid = cx.sim.function(0, &[0.0])?;
            let mut e = [0.0; 3];
            e[k % 3] = 1.0;
            // local = true, point = [0, 0, 0] applies wrench at body reference origin in body ref frame
            cx.sim.body_load(bid, k >= 3, [0.0; 3], e, true, fid)?;
            *slot = fid;
        }
        self.loads.insert(bid, fns);
        Ok(())
    }

    pub fn get(&self, bid: i32) -> Option<[i32; 6]> {
        self.loads.get(&bid).copied()
    }

    pub fn len(&self) -> usize {
        self.loads.len()
    }

    pub fn is_empty(&self) -> bool {
        self.loads.is_empty()
    }
}

/// Resolves a component or visual body name to its Chrono body handle (`-1` for ground/empty names).
pub(crate) fn resolve_body_name(
    cx: &Ctx,
    project: &Project,
    targets: &HashMap<(u32, String), Target>,
    name: &str,
) -> Result<i32, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("ground") {
        return Ok(-1);
    }
    if let Some(comp) = project.components.iter().find(|o| o.name == trimmed) {
        if let Some(Target::Body(id)) = targets.get(&(comp.id, "frame".to_string())) {
            return Ok(*id);
        }
        if let Some(Target::Body(id)) = targets.get(&(comp.id, "chassis".to_string())) {
            return Ok(*id);
        }
        for ((cid, _), t) in targets {
            if *cid == comp.id
                && let Target::Body(id) = t
            {
                return Ok(*id);
            }
        }
        for v in &cx.visuals {
            if let Visual::Body { id, comp: vcomp, .. } = v
                && *vcomp == comp.id
            {
                return Ok(*id);
            }
        }
        return Err(format!("body '{trimmed}' is not a rigid body with a Chrono body handle"));
    }
    for v in &cx.visuals {
        if let Visual::Body { id, name: vname, .. } = v
            && vname == trimmed
        {
            return Ok(*id);
        }
    }
    Err(format!("body '{trimmed}' was not found in the model"))
}
pub use crate::math::{euler_quat, palette, parse_points, qmul, qrot, quat_euler};
pub use crate::params::{P, parse_cap_hardening};
pub use crate::scene::{
    AnalysisReq, Anchor, ArrowMeta, ArrowSrc, DynTerrain, LinkStyle, MultiRateState, NodeSet, NodeSrc, SetRef, TriSurf,
};
pub use detect::{
    MULTICORE_AUTO_BODIES, granular_centers, has_joint_limits, has_unreduced_linear_fea, multicore_compatible,
    needs_chrono, needs_linearized_euler, particle_cloud_centers, recommended_rt_fe_solver, use_multicore,
};
pub use probes::{EvalCache, SolverConvSnap, eval_probe};

/// Source of an output channel.
#[derive(Clone, Debug)]
pub enum Probe {
    /// index into `Sim::body_get` (pos 0-2, quat 3-6, vel 7-9, angvel 10-12, acc 13-15);
    /// 100 = speed magnitude, 101-103 Euler angles (roll, pitch, yaw) [deg], 104 |ω|
    Body(i32, usize),
    /// index into `Sim::body_get_ext` (angacc 0-2, contact force 3-5, contact torque 6-8,
    /// kinetic energy 9, mass 10, potential energy 11); 20 = |contact force|
    BodyExt(i32, usize),
    /// point fixed to a body (local coordinates): 0-2 position, 3-5 velocity, 6-8 acceleration, 9 |v|, 10-12 displacement
    Point(i32, [f64; 3], usize, [f64; 3]),
    /// two body points: 0 distance, 1 distance rate, 2-4 relative position (B − A), 5-7 relative velocity
    Relative(i32, [f64; 3], i32, [f64; 3], usize),
    /// angle, speed, acceleration, 3 = speed in rpm
    Shaft(i32, usize),
    /// index into `Sim::item_get`; 100 = magnitude of entries 0-2, 101 = magnitude of 3-5
    Item(i32, usize),
    /// displacement component (0-2) or magnitude (3) of a node relative to its initial position
    NodeDisp(i32, usize, [f64; 3]),
    /// mean displacement (0-2, magnitude 3) or maximum magnitude (4) over a node set
    SetDisp(Arc<SetRef>, usize),
    /// temperature over a node set of a multiphysics part: 0 min, 1 max, 2 mean
    SetTemp(Arc<SetRef>, usize),
    /// scalar field (Tetra 4_P) over nodes: 0 min, 1 max, 2 mean
    Field(Arc<Vec<i32>>, usize),
    /// von Mises stress of a part: (part, elements, 0 max / 1 mean)
    Stress(i32, usize, usize),
    /// equivalent plastic strain of a multiphysics J2 solid: (solid, elements, 0 max / 1 mean over the elements)
    MpPlastic(i32, usize, usize),
    /// Fourier conduction heat-flux magnitude `|q| = k |∇T|` [W/m²] of a multiphysics thermal solid:
    /// `(solid, mesh, k, what)` where `what` is `0` for max and `1` for mean over elements
    MpHeatFlux(i32, Arc<crate::fe::Mesh>, f64, u8),
    /// other stress scalars of a part: (part, elements, 1 max principal (max over elements) / 2 min principal (min) /
    /// 3 mean hydrostatic (value of largest magnitude))
    StressKind(i32, usize, usize),
    /// single-pass FE stress invariants, peak von Mises position, and shell section resultants
    /// (`Sim::fe_part_stress_all`): `(part_id, nelem, want_shell_res, field)`:
    /// 0 vm max [Pa], 1 vm mean [Pa], 2 s1 max [Pa], 3 s3 min [Pa], 4 Tresca max [Pa],
    /// 5 hydrostatic peak signed [Pa], 6..=8 peak von Mises position x/y/z [m],
    /// 10..=17 shell resultant signed peaks `[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]`
    StressAll(i32, usize, bool, u8),
    /// section resultant of a line part (`Sim::fe_part_section`): 0 N, 1 Vy, 2 Vz, 3 T, 4 My, 5 Mz, 6 bar axial stress
    Section(i32, usize),
    /// velocity (0-2, magnitude 3) and acceleration (4-6, magnitude 7) of an FEA node
    NodeKin(i32, usize),
    /// peak beam stress [Pa] over beam parts (part, c, A, I) once t >= t_skip
    BeamStress(Arc<Vec<(i32, f64, f64, f64)>>, f64),
    /// peak combined beam stress and station position across beam parts `(parts, t_skip, field)`:
    /// 0 peak von Mises stress [Pa], 1..=3 peak station global x/y/z [m]
    BeamStressLoc(Arc<Vec<(i32, f64, f64, f64)>>, f64, u8),
    /// quantity of an electrostatics part (`fe::electro::Post`)
    Electro(Arc<crate::fe::electro::Post>, crate::fe::electro::Quantity),
    /// a ChFunction value times a scale
    Func(i32, f64),
    /// whole model: 0 KE bodies, 1 KE shafts, 2 PE gravity, 3 contacts, 4 total mechanical energy
    Energy(usize),
    /// solver and contact diagnostics of the whole model: 0 Newton iterations of the last step, 1 iterative
    /// solver iterations, 2 iterative solver error, 3 wall time of the step [s], 4 real-time factor,
    /// 5 largest link constraint violation, 6 deepest contact penetration, 7 largest normal contact force,
    /// 8 total normal contact force
    SysStat(usize),
    /// solver convergence indicators emitted automatically under the `Solver` channel group
    Conv(u8),
    /// number of contacts of a body
    BodyContacts(i32),
    /// contact friction diagnostics of a body (`body_id >= 0`) or the whole model (`body_id = -1`):
    /// 0 tangential force sum [N], 1 max tangential force [N], 2 sliding contact count [-]
    BodyFriction(i32, u8),
    /// FE contact statistics of an FE part (`part_id >= 0`) or multiphysics solid (`part_id < 0`):
    /// 0 normal force sum [N], 1 tangential force sum [N], 2 max contact pressure [Pa]
    FeContact(i32, u8),
    /// peridynamic matter: 0 nodes, 1 bonds, 2 broken bonds, 3 mean / 4 max node speed,
    /// 5 broken fraction
    Peri(i32, usize),
    /// Chrono::Vehicle output index (see `omp_vehicle_get`)
    Vehicle(i32, usize),
    /// a set of bodies (granular material): 0 mean z, 1 max z, 2 max speed, 3 kinetic energy,
    /// 4 mean speed
    Bodies(Arc<Vec<i32>>, usize),
    /// output of the electrical circuit (index into the circuit's output vector)
    Circuit(usize),
    /// output of the lumped thermal network (index into its output vector)
    Thermal(usize),
    /// output of the gas dynamics network (index into its output vector)
    Gas(usize),
    /// output of the CFD domains (index into their output vector)
    Cfd(usize),
    /// output of the SPH domains (index into their output vector)
    Sph(usize),
    /// output of the refrigerant loops (index into their output vector)
    Refrig(usize),
    /// output of the liquid hydraulic network (index into its output vector)
    Hyd(usize),
    /// output of the magnetics solver (index into `MagRuntime::out`)
    Mag(usize),
    /// output of the valvetrain dynamics: shared output buffer of the valvetrain and the index into it
    Vt(Arc<std::sync::Mutex<Vec<f64>>>, usize),
    /// a constant (parameter of a boundary condition)
    Value(f64),
    /// another probe times a factor
    Scaled(Arc<Probe>, f64),
    /// sum of probes
    Sum(Arc<Vec<Probe>>),
    /// Euclidean norm of probes
    Norm(Arc<Vec<Probe>>),
    /// product of two probes
    Prod(Arc<Probe>, Arc<Probe>),
    /// time derivative of a ChFunction times a scale
    FuncDer(i32, f64),
    /// sum of entry `k` of `Sim::item_get` over several items (supports on node sets)
    ItemSum(Arc<Vec<i32>>, usize),
    /// value `k` of a boundary monitor (`Sim::monitor_add`)
    Monitor(i32, usize),
    /// heat exchange of a thermal surface with a fluid (h·A, `rad` = false) or an environment (ε·σ·A, `rad` = true) at the
    /// temperature f(t): what 0 = heat flow into the part [W], 1 = the fluid / environment temperature [K]
    SurfHeat { set: Arc<SetRef>, fid: i32, coef: f64, rad: bool, what: usize },
}

#[derive(Clone, Debug)]
pub struct Channel {
    pub comp: String,
    pub name: String,
    pub unit: String,
    pub probe: Probe,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum Visual {
    /// shape 0 box (dims = size), 1 sphere (r), 2 cylinder (r, length, axis 0/1/2),
    /// 3 ellipsoid (semi-axes), 4 triangle surface (`surf`), 5 point
    Body {
        id: i32,
        comp: u32,
        shape: u8,
        dims: [f64; 3],
        offset: [f64; 3],
        color: [u8; 3],
        name: String,
        surf: Option<Arc<TriSurf>>,
    },
    Floor {
        height: f64,
        size: f64,
    },
    Mesh {
        comp: u32,
        src: NodeSrc,
        /// node ids (global or mp-local) of the mesh's local nodes
        nodes: Arc<Vec<i32>>,
        tris: Arc<Vec<[u32; 3]>>,
        /// element of each triangle (stress coloring)
        tri_elem: Arc<Vec<u32>>,
        lines: Arc<Vec<[u32; 2]>>,
        color: [u8; 3],
        name: String,
        /// index into `Built::stress_parts`
        stress: Option<usize>,
        scalar: bool,
        /// index into `Built::electro` / `Snapshot::efield` (|E| per element of an electrostatics part)
        efield: Option<usize>,
        /// radius of the section of a 1D part (beam, cable, truss) [m]: drawn as a tube (0: thin lines)
        #[serde(default)]
        line_radius: f32,
    },
    /// `l0`: free length of a spring / housing length of an actuator [m]; `r`: coil radius of a spring [m]
    /// (0: the viewer derives both from the first frame)
    Link {
        a: Anchor,
        b: Anchor,
        style: LinkStyle,
        comp: u32,
        #[serde(default)]
        l0: f64,
        #[serde(default)]
        r: f64,
    },
    Joint {
        at: Anchor,
        axis: [f64; 3],
        comp: u32,
        name: String,
    },
    /// joint or drivetrain part drawn as a glyph (revolute pin, motor housing and rotor, gear teeth, belt): `at` is the
    /// anchor on the guide / stator body (or the second gear), `first` on the moving / rotor body (or the first gear)
    Glyph {
        at: Anchor,
        first: Anchor,
        glyph: crate::mechviz::glyph::Glyph,
        comp: u32,
        name: String,
    },
    /// boundary condition / probe marker
    Marker {
        at: Anchor,
        comp: u32,
        name: String,
        kind: char,
    },
    /// ground of a vehicle terrain: a height grid (static), or deformable SCM soil whose heights are
    /// tiles in `Snapshot::soil[dynamic]` (the grid then gives the extent of the soil patch)
    Terrain {
        comp: u32,
        dynamic: Option<usize>,
        x0: f64,
        y0: f64,
        dx: f64,
        dy: f64,
        nx: usize,
        ny: usize,
        heights: Arc<Vec<f32>>,
        base: f64,
        deformable: bool,
    },
    /// particles of a cloud (positions in `Snapshot::particles[cloud]`)
    Particles {
        comp: u32,
        cloud: usize,
        radius: f64,
        color: [u8; 3],
        name: String,
    },
    /// a valve of a valvetrain (`vt_valve`) with its cam, followers and spring, drawn from the per-frame values in
    /// `Snapshot::scalars` (see [`crate::valvetrain::viz`]): the valvetrain is not made of Chrono bodies
    Valvetrain {
        comp: u32,
        name: String,
        viz: Arc<crate::valvetrain::viz::Viz>,
    },
    /// Shaded 3D solid gear mesh rigidly attached to body `body` (vertices already in body local frame).
    GearMesh {
        body: i32,
        comp: u32,
        surf: Arc<TriSurf>,
        color: [u8; 3],
        name: String,
    },
}

/// Orbital motion and carrier-relative spin for a planetary planet gear 3D preview mesh.
///
/// Governing kinematics (Willis carrier frame, SI units [m], [rad]):
/// - Planet center orbits at $\alpha = \theta_0 + \theta_c$:
///   $\mathbf{p}_{\text{local}} = \mathbf{c} + R_{\text{orbit}}(\cos\alpha\,\hat{\mathbf{u}} + \sin\alpha\,\hat{\mathbf{v}})$
/// - Total planet spin about $\hat{\mathbf{w}}$:
///   $\theta_{\text{planet}} = \theta_c + k_{\text{rel}}(\theta_s - \theta_c)$
///   with $k_{\text{rel}} = -z_{\text{sun}} / z_{\text{planet}}$ (exact external sun–planet rolling
///   and rigid-body rotation when $\theta_s = \theta_c$).
#[derive(Clone, Debug)]
pub struct GearOrbitDrive {
    pub carrier_shaft: i32,
    pub sun_shaft: i32,
    pub orbit_center: [f64; 3],
    pub orbit_u: [f64; 3],
    pub orbit_v: [f64; 3],
    pub orbit_w: [f64; 3],
    pub orbit_radius: f64,
    pub theta0: f64,
    pub spin_ratio_rel_carrier: f64,
}

/// Pose driver for an animated 3D solid gear preview (`Visual::GearMesh`) driven by Chrono
/// shafts and optionally mounted in a rigid housing body frame.
#[derive(Clone, Debug)]
pub struct GearPreviewDrive {
    /// Parent Chrono housing body (`-1` = world frame).
    pub housing_body: i32,
    /// Base center position in parent/world frame [m].
    pub base_pos: [f64; 3],
    /// Base orientation quaternion `[w, x, y, z]` mapping local gear Z onto shaft axis.
    pub base_rot: [f64; 4],
    /// Shaft id driving local-Z spin (`-1` = static).
    pub spin_shaft: i32,
    /// Spin scale (`+1.0` or `-1.0`).
    pub spin_scale: f64,
    /// Optional planetary carrier orbit + relative self-spin.
    pub orbit: Option<GearOrbitDrive>,
}

impl GearPreviewDrive {
    /// Evaluates the world pose `[x, y, z, qw, qx, qy, qz]` from the current simulation state.
    pub fn pose(&self, bodies: &[[f64; 7]], sim: &mut Sim) -> [f64; 7] {
        let (pos_loc, th) = if let Some(ref orb) = self.orbit {
            let th_c = if orb.carrier_shaft >= 0 { sim.shaft_get(orb.carrier_shaft)[0] } else { 0.0 };
            let th_s = if orb.sun_shaft >= 0 { sim.shaft_get(orb.sun_shaft)[0] } else { 0.0 };
            let ang = orb.theta0 + th_c;
            let (sa, ca) = ang.sin_cos();
            let pos = [
                orb.orbit_center[0] + orb.orbit_radius * (ca * orb.orbit_u[0] + sa * orb.orbit_v[0]),
                orb.orbit_center[1] + orb.orbit_radius * (ca * orb.orbit_u[1] + sa * orb.orbit_v[1]),
                orb.orbit_center[2] + orb.orbit_radius * (ca * orb.orbit_u[2] + sa * orb.orbit_v[2]),
            ];
            let th_total = th_c + orb.spin_ratio_rel_carrier * (th_s - th_c);
            (pos, th_total)
        } else {
            let th = if self.spin_shaft >= 0 {
                sim.shaft_get(self.spin_shaft)[0] * self.spin_scale
            } else {
                0.0
            };
            (self.base_pos, th)
        };
        self.compose_with_housing(bodies, pos_loc, th)
    }

    /// Evaluates the rest pose `[x, y, z, qw, qx, qy, qz]` at zero shaft angles (`t = 0` / modal).
    pub fn rest_pose(&self, bodies: &[[f64; 7]]) -> [f64; 7] {
        let pos_loc = if let Some(ref orb) = self.orbit {
            let (sa, ca) = orb.theta0.sin_cos();
            [
                orb.orbit_center[0] + orb.orbit_radius * (ca * orb.orbit_u[0] + sa * orb.orbit_v[0]),
                orb.orbit_center[1] + orb.orbit_radius * (ca * orb.orbit_u[1] + sa * orb.orbit_v[1]),
                orb.orbit_center[2] + orb.orbit_radius * (ca * orb.orbit_u[2] + sa * orb.orbit_v[2]),
            ]
        } else {
            self.base_pos
        };
        self.compose_with_housing(bodies, pos_loc, 0.0)
    }

    fn compose_with_housing(&self, bodies: &[[f64; 7]], pos_loc: [f64; 3], spin_rad: f64) -> [f64; 7] {
        let (hs, hc) = (0.5 * spin_rad).sin_cos();
        let q_spin = [hc, 0.0, 0.0, hs];
        let q_loc = qmul(self.base_rot, q_spin);
        if self.housing_body >= 0
            && let Some(hb) = bodies.get(self.housing_body as usize)
        {
            let hp = [hb[0], hb[1], hb[2]];
            let hq = [hb[3], hb[4], hb[5], hb[6]];
            let wp = add(hp, qrot(hq, pos_loc));
            let wq = qmul(hq, q_loc);
            [wp[0], wp[1], wp[2], wq[0], wq[1], wq[2], wq[3]]
        } else {
            [pos_loc[0], pos_loc[1], pos_loc[2], q_loc[0], q_loc[1], q_loc[2], q_loc[3]]
        }
    }
}

/// Captured `t = 0` state of pure-Rust domains that support fast in-place restore alongside
/// Chrono's in-memory binary checkpoint (`Sim::state_save` / `Sim::state_restore`).
pub(crate) struct BuiltInitialState {
    pub(crate) domain_states:
        [Option<Box<dyn crate::domain_runtime::DomainResetState>>; crate::domain_runtime::DomainId::COUNT],
    pub(crate) mr: MultiRateState,
}

pub struct Built {
    pub sim: Sim,
    pub channels: Vec<Channel>,
    pub visuals: Vec<Visual>,
    /// 3D solid FE volume-cell connectivity for VTU / VTKHDF interior export
    pub fe_volumes: Vec<crate::result::FeVolumeCells>,
    pub n_bodies: usize,
    pub mp_solids: Vec<i32>,
    /// (part id, element count) of parts with stress output
    pub stress_parts: Vec<(i32, usize)>,
    /// (stress part index, multiphysics solid, element count) of J2 plastic parts, for the plastic strain colour field
    pub plastic_parts: Vec<(usize, i32, usize)>,
    pub has_field: bool,
    /// electrostatics parts (result evaluation, circuit ports, |E| per element)
    pub electro: Vec<Arc<crate::fe::electro::Post>>,
    pub log: Vec<String>,
    /// characteristic model size [m]
    pub size: f64,
    /// resolved locations of joints and connectors: (component id, description, position)
    pub resolved: Vec<(u32, String, [f64; 3])>,
    pub analyses: Vec<AnalysisReq>,
    /// force / moment arrows (joints and contacts)
    pub arrows: Vec<ArrowMeta>,
    /// particle clouds: (cloud id, particle count)
    pub clouds: Vec<(i32, usize)>,
    /// deformable terrains sampled every frame
    pub terrains: Vec<DynTerrain>,
    /// last stored heights of every deformable terrain tile, per terrain: (i, j) -> heights
    pub soil: Vec<HashMap<(i32, i32), Arc<Vec<f32>>>>,
    /// vehicles of the model for the Vehicle view of the results
    pub vehicle_viz: Vec<crate::vehicle::VehicleViz>,
    /// slot-indexed runtime store for all 18 co-simulated physics domains
    pub domains: crate::domain_runtime::DomainStore,
    /// channel-driven pressure loads updated before Chrono steps
    pub pressure_links: Vec<bcs::PressureChannelLink>,
    /// live wear/aging clearance deltas [m] pushed atomically into bearing/gear laws
    pub bearing_clearance_handles: HashMap<String, Arc<std::sync::atomic::AtomicU64>>,
    /// live wear/aging backlash deltas [m] registered by gear/gearbox/planetary/elastic_gear
    /// (`(chrono_item_id, delta_m_atomic)`)
    pub gear_backlash_handles: HashMap<String, (i32, Arc<std::sync::atomic::AtomicU64>)>,
    /// virtual pose drivers for animated 3D solid gear previews (`Visual::GearMesh`)
    pub gear_preview_drives: Vec<GearPreviewDrive>,
    /// mechanical loss / thermal-fade coupling entries wired to lumped thermal nodes
    pub(crate) mech_heat: Vec<MechHeatEntry>,
    /// live moving Goldak / Gaussian welding heat sources coupled to Chrono multiphysics FE parts
    pub(crate) weld_fe: Vec<crate::am::LiveWeldFe>,
    /// vehicles registered for interactive real-time driving (populated only by [`assemble_interactive`])
    pub live_vehicles: Vec<crate::realtime::LiveVehicle>,
    /// actuator / motor / load controls registered for interactive real-time driving (populated only by [`assemble_interactive`])
    pub live_controls: Vec<crate::realtime::LiveControl>,
    /// Per-physics time steps for multi-rate co-simulation (all 0 = single global `dt`).
    pub substeps: crate::model::PhysicsSteps,
    /// Multi-rate accumulator and adaptive-stepping state across macro steps.
    pub mr: MultiRateState,
    /// End-of-run interface energy-error ledger across all active non-iterated couplings.
    pub cosim_energy: crate::cosim_energy::InterfaceEnergyLedger,
    /// Effective study macro time step [s] recorded at assembly time.
    pub(crate) study_dt: f64,
    /// Study gravity vector [m/s²] recorded at assembly time (re-applied on in-place reset).
    pub(crate) initial_gravity: [f64; 3],
    /// `true` when assembled via [`assemble_interactive`] (real-time / CoSim mode).
    pub(crate) interactive: bool,
    /// Captured `t = 0` snapshot for [`Built::reset_in_place`], when supported by active domains.
    pub(crate) initial_state: Option<BuiltInitialState>,
    /// Ensures automatic `t = 0` checkpoint capture runs at most once per assembly.
    pub(crate) initial_checkpoint_attempted: bool,
}

impl Built {
    /// Typed shared access to the supervisory control runtime (`CtlRt`), if active.
    #[inline]
    pub fn control(&self) -> Option<&crate::control::CtlRt> {
        self.domains.get_typed::<crate::control::CtlRt>()
    }

    /// Typed mutable access to the supervisory control runtime (`CtlRt`), if active.
    #[inline]
    pub fn control_mut(&mut self) -> Option<&mut crate::control::CtlRt> {
        self.domains.get_mut_typed::<crate::control::CtlRt>()
    }

    /// Typed shared access to the electrical circuit runtime (`circuit::link::Runtime`), if active.
    #[inline]
    pub fn circuit(&self) -> Option<&crate::circuit::link::Runtime> {
        self.domains.get_typed::<crate::circuit::link::Runtime>()
    }

    /// Typed mutable access to the electrical circuit runtime (`circuit::link::Runtime`), if active.
    #[inline]
    pub fn circuit_mut(&mut self) -> Option<&mut crate::circuit::link::Runtime> {
        self.domains.get_mut_typed::<crate::circuit::link::Runtime>()
    }

    /// Typed shared access to the magnetics runtime (`MagRuntime`), if active.
    #[inline]
    pub fn mag(&self) -> Option<&crate::mag::link::MagRuntime> {
        self.domains.get_typed::<crate::mag::link::MagRuntime>()
    }

    /// Typed mutable access to the magnetics runtime (`MagRuntime`), if active.
    #[inline]
    pub fn mag_mut(&mut self) -> Option<&mut crate::mag::link::MagRuntime> {
        self.domains.get_mut_typed::<crate::mag::link::MagRuntime>()
    }

    /// Typed shared access to the valvetrain runtime (`VtRt`), if active.
    #[inline]
    pub fn valvetrain(&self) -> Option<&crate::valvetrain::link::VtRt> {
        self.domains.get_typed::<crate::valvetrain::link::VtRt>()
    }

    /// Typed mutable access to the valvetrain runtime (`VtRt`), if active.
    #[inline]
    pub fn valvetrain_mut(&mut self) -> Option<&mut crate::valvetrain::link::VtRt> {
        self.domains.get_mut_typed::<crate::valvetrain::link::VtRt>()
    }

    /// Typed shared access to the gas dynamics runtime (`GasRt`), if active.
    #[inline]
    pub fn gas(&self) -> Option<&crate::gas::link::GasRt> {
        self.domains.get_typed::<crate::gas::link::GasRt>()
    }

    /// Typed mutable access to the gas dynamics runtime (`GasRt`), if active.
    #[inline]
    pub fn gas_mut(&mut self) -> Option<&mut crate::gas::link::GasRt> {
        self.domains.get_mut_typed::<crate::gas::link::GasRt>()
    }

    /// Typed shared access to the CFD runtime (`CfdRt`), if active.
    #[inline]
    pub fn cfd(&self) -> Option<&crate::cfd::link::CfdRt> {
        self.domains.get_typed::<crate::cfd::link::CfdRt>()
    }

    /// Typed mutable access to the CFD runtime (`CfdRt`), if active.
    #[inline]
    pub fn cfd_mut(&mut self) -> Option<&mut crate::cfd::link::CfdRt> {
        self.domains.get_mut_typed::<crate::cfd::link::CfdRt>()
    }

    /// Typed shared access to the SPH fluid runtime (`SphRt`), if active.
    #[inline]
    pub fn sph(&self) -> Option<&crate::sph::link::SphRt> {
        self.domains.get_typed::<crate::sph::link::SphRt>()
    }

    /// Typed mutable access to the SPH fluid runtime (`SphRt`), if active.
    #[inline]
    pub fn sph_mut(&mut self) -> Option<&mut crate::sph::link::SphRt> {
        self.domains.get_mut_typed::<crate::sph::link::SphRt>()
    }

    /// Typed shared access to the MLS-MPM continuum runtime (`MpmRt`), if active.
    #[inline]
    pub fn mpm(&self) -> Option<&crate::mpm::link::MpmRt> {
        self.domains.get_typed::<crate::mpm::link::MpmRt>()
    }

    /// Typed mutable access to the MLS-MPM continuum runtime (`MpmRt`), if active.
    #[inline]
    pub fn mpm_mut(&mut self) -> Option<&mut crate::mpm::link::MpmRt> {
        self.domains.get_mut_typed::<crate::mpm::link::MpmRt>()
    }

    /// Typed shared access to the refrigerant loop runtime (`RefRt`), if active.
    #[inline]
    pub fn refrig(&self) -> Option<&crate::refrig::link::RefRt> {
        self.domains.get_typed::<crate::refrig::link::RefRt>()
    }

    /// Typed mutable access to the refrigerant loop runtime (`RefRt`), if active.
    #[inline]
    pub fn refrig_mut(&mut self) -> Option<&mut crate::refrig::link::RefRt> {
        self.domains.get_mut_typed::<crate::refrig::link::RefRt>()
    }

    /// Typed shared access to the liquid hydraulic network runtime (`HydRt`), if active.
    #[inline]
    pub fn hyd(&self) -> Option<&crate::hyd::link::HydRt> {
        self.domains.get_typed::<crate::hyd::link::HydRt>()
    }

    /// Typed mutable access to the liquid hydraulic network runtime (`HydRt`), if active.
    #[inline]
    pub fn hyd_mut(&mut self) -> Option<&mut crate::hyd::link::HydRt> {
        self.domains.get_mut_typed::<crate::hyd::link::HydRt>()
    }

    /// Typed shared access to the coupled reduced-order model runtime (`RomRt`), if active.
    #[inline]
    pub fn rom(&self) -> Option<&crate::domain_runtime::RomRt> {
        self.domains.get_typed::<crate::domain_runtime::RomRt>()
    }

    /// Typed mutable access to the coupled reduced-order model runtime (`RomRt`), if active.
    #[inline]
    pub fn rom_mut(&mut self) -> Option<&mut crate::domain_runtime::RomRt> {
        self.domains.get_mut_typed::<crate::domain_runtime::RomRt>()
    }

    /// Typed shared access to the lumped thermal network runtime (`thermal_net::Runtime`), if active.
    #[inline]
    pub fn thermal(&self) -> Option<&crate::thermal_net::Runtime> {
        self.domains.get_typed::<crate::thermal_net::Runtime>()
    }

    /// Typed mutable access to the lumped thermal network runtime (`thermal_net::Runtime`), if active.
    #[inline]
    pub fn thermal_mut(&mut self) -> Option<&mut crate::thermal_net::Runtime> {
        self.domains.get_mut_typed::<crate::thermal_net::Runtime>()
    }

    /// Typed shared access to the wave hydrodynamics runtime (`HydroRt`), if active.
    #[inline]
    pub fn hydro(&self) -> Option<&crate::hydro::link::HydroRt> {
        self.domains.get_typed::<crate::hydro::link::HydroRt>()
    }

    /// Typed mutable access to the wave hydrodynamics runtime (`HydroRt`), if active.
    #[inline]
    pub fn hydro_mut(&mut self) -> Option<&mut crate::hydro::link::HydroRt> {
        self.domains.get_mut_typed::<crate::hydro::link::HydroRt>()
    }

    /// Typed shared access to the body sensors runtime (`SensorRt`), if active.
    #[inline]
    pub fn sensors(&self) -> Option<&crate::sensors::link::SensorRt> {
        self.domains.get_typed::<crate::sensors::link::SensorRt>()
    }

    /// Typed mutable access to the body sensors runtime (`SensorRt`), if active.
    #[inline]
    pub fn sensors_mut(&mut self) -> Option<&mut crate::sensors::link::SensorRt> {
        self.domains.get_mut_typed::<crate::sensors::link::SensorRt>()
    }

    /// Typed shared access to the spatial tendon / mimic joint runtime (`TendonRt`), if active.
    #[inline]
    pub fn tendon(&self) -> Option<&crate::tendon::link::TendonRt> {
        self.domains.get_typed::<crate::tendon::link::TendonRt>()
    }

    /// Typed mutable access to the spatial tendon / mimic joint runtime (`TendonRt`), if active.
    #[inline]
    pub fn tendon_mut(&mut self) -> Option<&mut crate::tendon::link::TendonRt> {
        self.domains.get_mut_typed::<crate::tendon::link::TendonRt>()
    }

    /// Typed shared access to the hydroelastic contact runtime (`HydroelasticRt`), if active.
    #[inline]
    pub fn hydroelastic(&self) -> Option<&crate::hydroelastic::link::HydroelasticRt> {
        self.domains.get_typed::<crate::hydroelastic::link::HydroelasticRt>()
    }

    /// Typed mutable access to the hydroelastic contact runtime (`HydroelasticRt`), if active.
    #[inline]
    pub fn hydroelastic_mut(&mut self) -> Option<&mut crate::hydroelastic::link::HydroelasticRt> {
        self.domains.get_mut_typed::<crate::hydroelastic::link::HydroelasticRt>()
    }

    /// Typed shared access to the VBD deformable body runtime (`VbdRt`), if active.
    #[inline]
    pub fn vbd(&self) -> Option<&crate::vbd::link::VbdRt> {
        self.domains.get_typed::<crate::vbd::link::VbdRt>()
    }

    /// Typed mutable access to the VBD deformable body runtime (`VbdRt`), if active.
    #[inline]
    pub fn vbd_mut(&mut self) -> Option<&mut crate::vbd::link::VbdRt> {
        self.domains.get_mut_typed::<crate::vbd::link::VbdRt>()
    }

    /// Typed shared access to the lumped aerodynamic rotor runtime (`AeroRt`), if active.
    #[inline]
    pub fn aero(&self) -> Option<&crate::aero::AeroRt> {
        self.domains.get_typed::<crate::aero::AeroRt>()
    }

    /// Typed mutable access to the lumped aerodynamic rotor runtime (`AeroRt`), if active.
    #[inline]
    pub fn aero_mut(&mut self) -> Option<&mut crate::aero::AeroRt> {
        self.domains.get_mut_typed::<crate::aero::AeroRt>()
    }

    /// Pushes an accumulated wear clearance delta `delta_m` [m] atomically into a monitored
    /// bearing component's clearance handle (exact match, then case-insensitive fallback).
    pub fn set_bearing_clearance_delta(&self, comp: &str, delta_m: f64) -> bool {
        let bits = delta_m.max(0.0).to_bits();
        if let Some(h) = self.bearing_clearance_handles.get(comp) {
            h.store(bits, std::sync::atomic::Ordering::Relaxed);
            return true;
        }
        let target = comp.trim();
        for (k, h) in &self.bearing_clearance_handles {
            if k.trim().eq_ignore_ascii_case(target) {
                h.store(bits, std::sync::atomic::Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    /// Pushes an accumulated wear backlash delta `delta_m` [m] into a monitored gear component
    /// (`gear`, `gearbox`, `planetary`, `elastic_gear`), updating its atomic handle and forwarding
    /// to Chrono's elastic gear mesh deadband when supported (`elastic_gear`).
    pub fn set_gear_backlash_delta(&mut self, comp: &str, delta_m: f64) -> bool {
        let d = delta_m.max(0.0);
        let bits = d.to_bits();
        if let Some((item_id, h)) = self.gear_backlash_handles.get(comp).cloned() {
            h.store(bits, std::sync::atomic::Ordering::Relaxed);
            self.sim.shaft_gear_backlash_set(item_id, d);
            return true;
        }
        let target = comp.trim();
        let found = self
            .gear_backlash_handles
            .iter()
            .find(|(k, _)| k.trim().eq_ignore_ascii_case(target))
            .map(|(_, v)| v.clone());
        if let Some((item_id, h)) = found {
            h.store(bits, std::sync::atomic::Ordering::Relaxed);
            self.sim.shaft_gear_backlash_set(item_id, d);
            return true;
        }
        false
    }

    /// Default element-count threshold below which full 6-component Cauchy stress tensors are
    /// automatically recorded when `Study::store_stress_tensor` is `None`.
    pub const STRESS_TENSOR_AUTO_LIMIT: usize = 50_000;

    /// Evaluates every stress part in a single `omp_fe_part_stress_all` pass per part, returning:
    /// 1. per-element von Mises stress arrays (`Vec<Vec<f32>>`) for [`crate::result::Snapshot::stress`], and
    /// 2. full 6-component [`crate::result::StressTensorFrame`] entries (plus 8-component shell section
    ///    resultants for shells) for each part whose element count satisfies `store_override`
    ///    (`Some(true)` always, `Some(false)` never, `None` when `nelem <= STRESS_TENSOR_AUTO_LIMIT`).
    pub fn capture_stress_frame(
        &mut self,
        t: f64,
        store_override: Option<bool>,
    ) -> (Vec<Vec<f32>>, Vec<crate::result::StressTensorFrame>) {
        let Built { sim, stress_parts, channels, visuals, .. } = self;
        let mut vm_out = Vec::with_capacity(stress_parts.len());
        let mut tensor_frames = Vec::new();
        for (si, &(pid, ne)) in stress_parts.iter().enumerate() {
            let store_tensor = store_override.unwrap_or(ne <= Self::STRESS_TENSOR_AUTO_LIMIT) && ne > 0;
            let is_shell = store_tensor
                && channels.iter().any(|c| matches!(c.probe, Probe::StressAll(p, _, true, _) if p == pid));
            let res = sim.fe_part_stress_all(pid, ne, store_tensor, is_shell);
            vm_out.push(res.vm.iter().map(|&v| v as f32).collect());
            if store_tensor && !res.tensors.is_empty() {
                let part_name = visuals
                    .iter()
                    .find_map(|v| match v {
                        Visual::Mesh { name, stress: Some(idx), .. } if *idx == si => Some(name.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| format!("fe_part_{pid}"));
                let tensors: Vec<[f32; 6]> =
                    res.tensors.iter().map(|s| [s[0] as f32, s[1] as f32, s[2] as f32, s[3] as f32, s[4] as f32, s[5] as f32]).collect();
                let shell_resultants: Vec<[f32; 8]> = res
                    .shell_res
                    .iter()
                    .map(|r| {
                        [
                            r[0] as f32,
                            r[1] as f32,
                            r[2] as f32,
                            r[3] as f32,
                            r[4] as f32,
                            r[5] as f32,
                            r[6] as f32,
                            r[7] as f32,
                        ]
                    })
                    .collect();
                let (nodal_tensors, nodal_coords) =
                    if pid < 0 { sim.mp_nodal_stresses(-pid - 1) } else { sim.part_nodal_stresses(pid) };
                tensor_frames.push(crate::result::StressTensorFrame {
                    part: part_name,
                    t,
                    tensors,
                    shell_resultants,
                    nodal_tensors,
                    nodal_coords,
                    max_vm: res.max_vm,
                    max_elem: res.max_elem.max(0) as u32,
                    max_pos: res.max_pos,
                });
            }
        }
        (vm_out, tensor_frames)
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Target {
    Ground,
    Body(i32),
    Node(i32, bool),
    Set(Arc<NodeSet>),
    Shaft(i32),
    ShaftGround,
    Vehicle(i32),
}

#[derive(Clone, Debug)]
pub(crate) enum Ref {
    Frame(FrameRef),
    NodeXyz(i32),
    Set(Arc<NodeSet>),
    Shaft(i32),
    Vehicle(i32),
}

#[derive(Clone, Copy, Debug)]
struct Extent {
    pos: [f64; 3],
    quat: [f64; 4],
    lo: [f64; 3],
    hi: [f64; 3],
}

pub struct Ctx {
    pub sim: Sim,
    channels: Vec<Channel>,
    pub(crate) visuals: Vec<Visual>,
    /// 3D solid FE volume-cell connectivity collected during FE part assembly
    pub fe_volumes: Vec<crate::result::FeVolumeCells>,
    pub(crate) arrows: Vec<ArrowMeta>,
    /// particle clouds: (cloud id, particle count)
    clouds: Vec<(i32, usize)>,
    pub(crate) terrains: Vec<DynTerrain>,
    pub(crate) vehicle_viz: Vec<crate::vehicle::VehicleViz>,
    pub(crate) log: Vec<String>,
    fn_cache: HashMap<String, i32>,
    /// set-point functions of the Chrono components that a control block drives, per (component, attribute)
    pub(crate) driven: HashMap<(String, String), i32>,
    ground_shaft: Option<i32>,
    /// bodies of the 3D mechanical connector interfaces (housing interfaces of shaft drives) and the reaction shafts made for
    /// them, per (body, axis in the body frame ×1e6)
    pub(crate) frame_interfaces: HashMap<(u32, String), FrameRef>,
    /// global Chrono node ids of FEA connection-area interfaces wired to non-owner connectors (e.g. `el_piezo` faces)
    pub(crate) fe_face_interfaces: HashMap<(u32, String), Vec<i32>>,
    /// thermal FE solid parts collected during assembly for co-located electro-thermal Joule coupling
    pub(crate) thermal_fe_parts: Vec<crate::fe::electro::ThermalFePart>,
    /// channel-driven pressure loads collected during assembly
    pub(crate) pressure_links: Vec<bcs::PressureChannelLink>,
    /// live wear/aging clearance deltas [m] registered by bearings during assembly
    pub(crate) bearing_clearance_handles: HashMap<String, Arc<std::sync::atomic::AtomicU64>>,
    /// live wear/aging backlash deltas [m] registered by gears during assembly
    pub(crate) gear_backlash_handles: HashMap<String, (i32, Arc<std::sync::atomic::AtomicU64>)>,
    /// virtual pose drivers for animated 3D solid gear previews emitted during connector assembly
    pub(crate) gear_preview_drives: Vec<GearPreviewDrive>,
    /// running axial offset [m] separating standalone 0D shaft gear previews along world +Z
    pub(crate) gear_preview_cursor_z: f64,
    /// mechanical loss / thermal-fade entries collected during connector assembly
    pub(crate) mech_heat: Vec<MechHeatEntry>,
    reaction_shafts: HashMap<(i32, [i64; 3]), i32>,
    reaction_shafts_trans: HashMap<(i32, [i64; 3]), i32>,
    max_body: i32,
    mp_solids: Vec<i32>,
    stress_parts: Vec<(i32, usize)>,
    /// node ranges (first, count) of the FE parts reduced with Chrono::Modal
    modal_node_ranges: Vec<(i32, i32)>,
    plastic_parts: Vec<(usize, i32, usize)>,
    /// IGA beam parts with their stress-recovery section data (part, c, A, I)
    beam_parts: Vec<(i32, f64, f64, f64)>,
    has_field: bool,
    /// electrostatics parts collected during assembly, and their evaluators once finished
    pub(crate) electro: Vec<crate::fe::electro::Builder>,
    pub(crate) electro_posts: Vec<Arc<crate::fe::electro::Post>>,
    pts: Vec<[f64; 3]>,
    body_half: HashMap<i32, [f64; 3]>,
    body_shape: HashMap<i32, (u8, [f64; 3])>,
    /// local anchors of named geometry interfaces on rigid bodies / floors: (comp_id, iface_name) -> (local_pos, optional_local_axis)
    body_iface_anchors: HashMap<(u32, String), ([f64; 3], Option<[f64; 3]>)>,
    /// world anchors inherited by connectors wired to a named geometry interface: (connector_comp_id, connector_iface_name) -> (world_pos, optional_world_axis)
    connector_anchors: HashMap<(u32, String), ([f64; 3], Option<[f64; 3]>)>,
    aux: HashMap<usize, i32>,
    resolved: Vec<(u32, String, [f64; 3])>,
    analyses: Vec<AnalysisReq>,
    pub vehicles: Vec<i32>,
    pub(crate) interactive: bool,
    pub(crate) live_vehicles: Vec<crate::realtime::LiveVehicle>,
    pub(crate) live_controls: Vec<crate::realtime::LiveControl>,
    /// Shared non-modal, non-contacting `ChMesh` handles keyed by `(auto_gravity, scalar_field)`
    /// so multiple FE parts (e.g. beam frame segments) share one `ChMesh` instead of triggering
    /// separate per-mesh OpenMP barrier sweeps every step.
    shared_fe_meshes: HashMap<(bool, bool), i32>,
    /// True if any real Chrono shaft, peridynamic solid, conveyor, or feeder was added during assembly.
    has_real_mech_items: bool,
    /// Optional real-time assembly overrides (default preserves exact Regular/Opt/MC behavior).
    opts: AssemblyOptions,
}

impl Ctx {
    pub fn func(&mut self, f: &FnSpec) -> Result<i32, String> {
        let key = format!("{f:?}");
        if let Some(i) = self.fn_cache.get(&key) {
            return Ok(*i);
        }
        let (k, p) = f.to_chrono();
        let id = self.sim.function(k, &p)?;
        self.fn_cache.insert(key, id);
        Ok(id)
    }

    /// Function id of attribute `key` of component `comp`: a function of its own, updated every step, while a control
    /// block drives the attribute (the shared functions of equal specifications must stay untouched), else as [`Self::func`].
    fn func_of(&mut self, project: &Project, comp: &str, key: &str, f: &FnSpec) -> Result<i32, String> {
        if !crate::control::drives(project, comp, key) {
            return self.func(f);
        }
        let id = self.sim.function(0, &[f.eval(0.0)])?;
        self.driven.insert((comp.to_string(), key.to_string()), id);
        Ok(id)
    }

    /// Function id, or -1 for the constant `none`.
    fn func_or(&mut self, f: &FnSpec, none: f64) -> Result<i32, String> {
        if *f == (FnSpec::Const { v: none }) { Ok(-1) } else { self.func(f) }
    }

    /// Function id for an interactive-controllable attribute. When `self.interactive` is false,
    /// behaves identically to [`Self::func_of`]. When true, wraps the base function in a live
    /// override function (`omp_function_wrap_live`) and registers a [`crate::realtime::LiveControl`].
    fn func_live(
        &mut self,
        project: &Project,
        comp_id: u32,
        comp_name: &str,
        comp_kind: &str,
        key: &str,
        label: &str,
        unit: &str,
        default_min: f64,
        default_max: f64,
        is_position: bool,
        f: &FnSpec,
    ) -> Result<i32, String> {
        let base_id = self.func_of(project, comp_name, key, f)?;
        if !self.interactive {
            return Ok(base_id);
        }
        let live_id = self.sim.function_wrap_live(base_id)?;
        let (initial, min, max) = fn_live_bounds(f, project.study.t_end, default_min, default_max);
        let id = self.live_controls.len();
        self.live_controls.push(crate::realtime::LiveControl {
            id,
            comp_id,
            comp_name: comp_name.to_string(),
            comp_kind: comp_kind.to_string(),
            label: label.to_string(),
            unit: unit.to_string(),
            min,
            max,
            initial,
            target: crate::realtime::ControlTarget::ChronoFn(live_id),
            is_position,
        });
        Ok(live_id)
    }

    fn push_live_control(
        &mut self,
        comp_id: u32,
        comp_name: &str,
        comp_kind: &str,
        label: &str,
        unit: &str,
        min: f64,
        max: f64,
        initial: f64,
        target: crate::realtime::ControlTarget,
        is_position: bool,
    ) {
        let id = self.live_controls.len();
        let initial = if initial.is_finite() { initial } else { 0.0 };
        let min = if min.is_finite() { min } else { -1.0 };
        let max = if max.is_finite() && max > min { max } else { min + 1.0 };
        self.live_controls.push(crate::realtime::LiveControl {
            id,
            comp_id,
            comp_name: comp_name.to_string(),
            comp_kind: comp_kind.to_string(),
            label: label.to_string(),
            unit: unit.to_string(),
            min,
            max,
            initial,
            target,
            is_position,
        });
    }

    /// The ground shaft, if one was created.
    pub(crate) fn ground_shaft_id(&self) -> Option<i32> {
        self.ground_shaft
    }

    /// Body wired to the housing interface `interface` of component `comp` (None: open, ground or an FE node).
    pub(crate) fn housing_body(&self, comp: u32, interface: &str) -> Option<i32> {
        self.frame_interfaces.get(&(comp, interface.to_string())).and_then(|f| f.body_id()).filter(|b| *b >= 0)
    }

    /// The shaft an externally driven shaft torque of component `comp` reacts on: the ground shaft while its housing
    /// interface `interface` is open, else a shaft that turns with the housing body about `axis` (body frame; ChShaftBodyRotation), so
    /// that the reaction torque acts on that body. One per (body, axis).
    pub(crate) fn reaction_shaft(&mut self, comp: u32, interface: &str, axis: [f64; 3]) -> Result<i32, String> {
        let Some(b) = self.housing_body(comp, interface) else { return self.ground_shaft() };
        let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if l < 1e-12 {
            return Err("the shaft axis in the housing frame must not be zero".into());
        }
        let a = axis.map(|x| x / l);
        let key = (b, a.map(|x| (x * 1e6).round() as i64));
        if let Some(s) = self.reaction_shafts.get(&key) {
            return Ok(*s);
        }
        let s = self.sim.shaft_add(1e-6, 0.0, 0.0, false)?;
        self.sim.shaft_body_add(0, s, b, a, [0.0; 3])?;
        self.reaction_shafts.insert(key, s);
        Ok(s)
    }

    /// Translational counterpart of [`Self::reaction_shaft`] (`ChShaftBodyTranslation`, `mode = 1`):
    /// applies the equal-and-opposite linear reaction force onto `interface`'s body along `axis`.
    pub(crate) fn reaction_shaft_translation(
        &mut self,
        comp: u32,
        interface: &str,
        axis: [f64; 3],
    ) -> Result<i32, String> {
        let Some(b) = self.housing_body(comp, interface) else { return self.ground_shaft() };
        let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if l < 1e-12 {
            return Err("the shaft axis in the housing frame must not be zero".into());
        }
        let a = axis.map(|x| x / l);
        let key = (b, a.map(|x| (x * 1e6).round() as i64));
        if let Some(s) = self.reaction_shafts_trans.get(&key) {
            return Ok(*s);
        }
        let s = self.sim.shaft_add(1e-6, 0.0, 0.0, false)?;
        self.sim.shaft_body_add(1, s, b, a, [0.0; 3])?;
        self.reaction_shafts_trans.insert(key, s);
        Ok(s)
    }

    pub(crate) fn ground_shaft(&mut self) -> Result<i32, String> {
        if let Some(g) = self.ground_shaft {
            return Ok(g);
        }
        let g = self.sim.shaft_add(1.0, 0.0, 0.0, true)?;
        self.ground_shaft = Some(g);
        Ok(g)
    }

    pub(crate) fn ch(&mut self, comp: &str, name: &str, unit: &str, probe: Probe) {
        self.channels.push(Channel { comp: comp.into(), name: name.into(), unit: unit.into(), probe });
    }

    fn note_body(&mut self, id: i32) {
        self.max_body = self.max_body.max(id);
    }

    fn anchor(&mut self, f: FrameRef, world: [f64; 3]) -> Option<Anchor> {
        match f {
            FrameRef::Ground => Some(Anchor { body: -1, local: world }),
            FrameRef::Body(b) => {
                let s = self.sim.body_get(b);
                let q = [s[3], -s[4], -s[5], -s[6]];
                Some(Anchor { body: b, local: qrot(q, sub(world, [s[0], s[1], s[2]])) })
            }
            FrameRef::Node(n) => {
                let p = self.sim.node_get(n);
                Some(Anchor { body: -1, local: [p[0], p[1], p[2]] }).map(|mut a| {
                    a.local = world;
                    a
                })
            }
        }
    }

    fn extent(&mut self, f: FrameRef) -> Extent {
        match f {
            FrameRef::Ground => Extent { pos: [0.0; 3], quat: [1.0, 0.0, 0.0, 0.0], lo: [0.0; 3], hi: [0.0; 3] },
            FrameRef::Body(b) => {
                let s = self.sim.body_get(b);
                let pos = [s[0], s[1], s[2]];
                let quat = [s[3], s[4], s[5], s[6]];
                let h = self.body_half.get(&b).copied().unwrap_or([0.0; 3]);
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                for sx in [-1.0, 1.0] {
                    for sy in [-1.0, 1.0] {
                        for sz in [-1.0, 1.0] {
                            let w = add(pos, qrot(quat, [sx * h[0], sy * h[1], sz * h[2]]));
                            for k in 0..3 {
                                lo[k] = lo[k].min(w[k]);
                                hi[k] = hi[k].max(w[k]);
                            }
                        }
                    }
                }
                Extent { pos, quat, lo, hi }
            }
            FrameRef::Node(n) => {
                let p = self.sim.node_get(n);
                let pos = [p[0], p[1], p[2]];
                Extent { pos, quat: [p[3], p[4], p[5], p[6]], lo: pos, hi: pos }
            }
        }
    }

    /// Rigid spider body at `center`; returns its id.
    fn aux_body(&mut self, center: [f64; 3]) -> Result<i32, String> {
        let b = self.sim.body_add(&BodySpec {
            shape: 6,
            mass_mode: 2,
            mass: 0.01,
            inertia: [1e-6, 1e-6, 1e-6, 0.0, 0.0, 0.0],
            pos: center,
            ..Default::default()
        })?;
        self.note_body(b);
        Ok(b)
    }

    /// Frame usable by joints for a connector reference (spider bodies for node sets and
    /// translational nodes are created on demand).
    fn frame_of(&mut self, r: &Ref) -> Result<FrameRef, String> {
        Ok(match r {
            Ref::Frame(f) => *f,
            Ref::NodeXyz(n) => {
                let key = 1_000_000_000 + *n as usize;
                if let Some(b) = self.aux.get(&key) {
                    return Ok(FrameRef::Body(*b));
                }
                let p = self.sim.node_get(*n);
                let b = self.aux_body([p[0], p[1], p[2]])?;
                self.sim.node_attach(*n, b)?;
                self.aux.insert(key, b);
                FrameRef::Body(b)
            }
            Ref::Set(s) => {
                let key = Arc::as_ptr(s) as usize;
                if let Some(b) = self.aux.get(&key) {
                    return Ok(FrameRef::Body(*b));
                }
                let b = self.aux_body(s.center)?;
                attach(self, FrameRef::Body(b), &Target::Set(s.clone()))?;
                self.aux.insert(key, b);
                FrameRef::Body(b)
            }
            Ref::Shaft(_) | Ref::Vehicle(_) => return Err("a 3D mechanical interface is wired (directly or through other connectors) to a shaft or vehicle-system interface: only interfaces of the same domain connect; use a Shaft–Body coupling between a shaft and a body".into()),
        })
    }

    fn node_disp_channels(&mut self, comp: &str, label: &str, node: i32) {
        let p = self.sim.node_get(node);
        let r = [p[0], p[1], p[2]];
        for (k, ax) in ["x", "y", "z"].iter().enumerate() {
            self.ch(comp, &format!("{label} displacement {ax}"), "m", Probe::NodeDisp(node, k, r));
        }
        self.ch(comp, &format!("{label} displacement |u|"), "m", Probe::NodeDisp(node, 3, r));
        for (k, ax) in ["x", "y", "z", "|v|"].iter().enumerate() {
            self.ch(comp, &format!("{label} velocity {ax}"), "m/s", Probe::NodeKin(node, k));
        }
        for (k, ax) in ["x", "y", "z", "|a|"].iter().enumerate() {
            self.ch(comp, &format!("{label} acceleration {ax}"), "m/s²", Probe::NodeKin(node, 4 + k));
        }
    }

    fn set_channels(&mut self, comp: &str, label: &str, s: &NodeSet) {
        // the temperature of the whole part is a volume mean (lumped nodal volumes); other sets are node means
        let weights = if label == "part" && s.node_vol.len() == s.nodes.len() && s.node_vol.iter().sum::<f64>() > 0.0 {
            s.node_vol.clone()
        } else {
            vec![]
        };
        let sr = Arc::new(SetRef { nodes: s.nodes.clone(), mp: s.mp, reference: s.pos.clone(), weights });
        if !s.scalar {
            for (k, ax) in ["x", "y", "z"].iter().enumerate() {
                self.ch(comp, &format!("{label} mean displacement {ax}"), "m", Probe::SetDisp(sr.clone(), k));
            }
            self.ch(comp, &format!("{label} mean displacement |u|"), "m", Probe::SetDisp(sr.clone(), 3));
            self.ch(comp, &format!("{label} max displacement |u|"), "m", Probe::SetDisp(sr.clone(), 4));
        }
        if s.thermal && s.mp.is_some() {
            for (k, n) in ["min", "max", "mean"].iter().enumerate() {
                self.ch(comp, &format!("{label} temperature {n}"), "K", Probe::SetTemp(sr.clone(), k));
            }
        }
        if s.scalar {
            let nodes = Arc::new(s.nodes.clone());
            // the scalar field by its name: temperature (heat conduction) or electric potential
            let (fname, unit) = if s.thermal { ("temperature", "K") } else { ("electric potential", "V") };
            for (k, n) in ["min", "max", "mean"].iter().enumerate() {
                self.ch(comp, &format!("{label} {fname} {n}"), unit, Probe::Field(nodes.clone(), k));
            }
        }
    }

    fn body_channels(&mut self, name: &str, id: i32) {
        for (k, l) in ["x", "y", "z"].iter().enumerate() {
            self.ch(name, &format!("position {l}"), "m", Probe::Body(id, k));
        }
        for (k, l) in ["roll (X)", "pitch (Y)", "yaw (Z)"].iter().enumerate() {
            self.ch(name, &format!("orientation {l}"), "deg", Probe::Body(id, 101 + k));
        }
        for (k, l) in ["w", "x", "y", "z"].iter().enumerate() {
            self.ch(name, &format!("quaternion {l}"), "-", Probe::Body(id, 3 + k));
        }
        for (k, l) in ["x", "y", "z"].iter().enumerate() {
            self.ch(name, &format!("velocity {l}"), "m/s", Probe::Body(id, 7 + k));
        }
        self.ch(name, "speed |v|", "m/s", Probe::Body(id, 100));
        for (k, l) in ["x", "y", "z"].iter().enumerate() {
            self.ch(name, &format!("angular velocity {l}"), "rad/s", Probe::Body(id, 10 + k));
        }
        self.ch(name, "angular speed |ω|", "rad/s", Probe::Body(id, 104));
        for (k, l) in ["x", "y", "z"].iter().enumerate() {
            self.ch(name, &format!("acceleration {l}"), "m/s²", Probe::Body(id, 13 + k));
        }
        for (k, l) in ["x", "y", "z"].iter().enumerate() {
            self.ch(name, &format!("angular acceleration {l}"), "rad/s²", Probe::BodyExt(id, k));
        }
        for (k, l) in ["x", "y", "z"].iter().enumerate() {
            self.ch(name, &format!("contact force {l}"), "N", Probe::BodyExt(id, 3 + k));
        }
        self.ch(name, "contact force |F|", "N", Probe::BodyExt(id, 20));
        for (k, l) in ["x", "y", "z"].iter().enumerate() {
            self.ch(name, &format!("contact torque {l}"), "N·m", Probe::BodyExt(id, 6 + k));
        }
        self.ch(name, "kinetic energy", "J", Probe::BodyExt(id, 9));
        self.ch(name, "potential energy (gravity)", "J", Probe::BodyExt(id, 11));
        self.ch(name, "number of contacts", "-", Probe::BodyContacts(id));
        if self.sim.body_collision(id)[3] > 0.5 {
            self.ch(name, "contact tangential force (sum)", "N", Probe::BodyFriction(id, 0));
            self.ch(name, "contact tangential force (max)", "N", Probe::BodyFriction(id, 1));
            self.ch(name, "sliding contacts", "-", Probe::BodyFriction(id, 2));
        }
    }

    /// Reaction of a support on FE nodes: the constraint items (partial supports; rotational ones add the moments) plus the
    /// internal element forces on the fixed nodes (`fixed`, global node ids, or local ids of the multiphysics part `mp`;
    /// in the absolute frame; moments about the centroid of fully fixed rotational nodes).
    fn support_channels(
        &mut self,
        name: &str,
        items: &[i32],
        fixed: &[i32],
        mp: Option<i32>,
        moments: bool,
    ) -> Result<(), String> {
        let mon = if fixed.is_empty() {
            None
        } else {
            Some(match mp {
                Some(m) => self.sim.monitor_add(1, m, fixed)?,
                None => self.sim.monitor_add(2, 0, fixed)?,
            })
        };
        let items = Arc::new(items.to_vec());
        let comp = |k: usize| -> Probe {
            let mut v = vec![];
            if !items.is_empty() {
                v.push(Probe::ItemSum(items.clone(), k));
            }
            if let (Some(m), true) = (mon, k < 3) {
                v.push(Probe::Monitor(m, k));
            }
            Probe::Sum(Arc::new(v))
        };
        let mut fs = vec![];
        for (k, l) in ["Fx", "Fy", "Fz"].iter().enumerate() {
            self.ch(name, &format!("reaction {l}"), "N", comp(k));
            fs.push(comp(k));
        }
        self.ch(name, "reaction |F|", "N", Probe::Norm(Arc::new(fs)));
        // moments: of the constraint items, or (fully fixed rotational nodes) of the element loads on
        // the fixed nodes about their centroid
        let mon_moments = items.is_empty() && mp.is_none() && mon.is_some();
        if moments && (!items.is_empty() || mon_moments) {
            let mut ts = vec![];
            for (k, l) in ["Tx", "Ty", "Tz"].iter().enumerate() {
                let p = if mon_moments {
                    Probe::Monitor(mon.unwrap(), 3 + k)
                } else {
                    Probe::ItemSum(items.clone(), 3 + k)
                };
                self.ch(name, &format!("reaction {l}"), "N·m", p.clone());
                ts.push(p);
            }
            self.ch(name, "reaction |T|", "N·m", Probe::Norm(Arc::new(ts)));
        }
        Ok(())
    }

    fn reaction_channels(&mut self, name: &str, id: i32, relative: bool) {
        for (k, l) in ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"].iter().enumerate() {
            self.ch(name, &format!("reaction {l}"), if k < 3 { "N" } else { "N·m" }, Probe::Item(id, k));
        }
        self.ch(name, "reaction |F|", "N", Probe::Item(id, 100));
        self.ch(name, "reaction |T|", "N·m", Probe::Item(id, 101));
        if relative {
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                self.ch(name, &format!("relative displacement {l} (joint frame)"), "m", Probe::Item(id, 7 + k));
            }
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                self.ch(name, &format!("relative rotation {l} (joint frame)"), "rad", Probe::Item(id, 10 + k));
            }
        }
        self.ch(name, "constraint violation", "m", Probe::Item(id, 13));
    }
}

/// Optional controls for real-time simulation assembly.
///
/// [`AssemblyOptions::default()`] preserves exact Regular, Optimization, and Monte Carlo solver
/// selection and disables automatic modal reduction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AssemblyOptions {
    /// When `true` and [`recommended_rt_fe_solver`] returns [`LinearSolver::PardisoMkl`]
    /// (Apple Accelerate `LDL^T`/`LU` on macOS, Pardiso MKL when linked), uses that direct solver
    /// even for small/medium FEA systems or studies defaulting to `SparseQR`.
    pub rt_auto_accel_solver: bool,
    /// When `true`, engages Craig-Bampton modal reduction (`reduce = true`) on eligible unreduced
    /// linear 6-DOF structural `fe_line` / `fe_shell` parts with sufficient internal DOFs.
    pub rt_auto_reduce_fea: bool,
    /// Target fixed-interface normal modes when [`Self::rt_auto_reduce_fea`] triggers (`0` selects 8,
    /// clamped cleanly to the internal DOF limit).
    pub rt_modal_modes: i32,
}

/// Builds the Chrono system for case `case` of the project.
pub fn assemble(project: &Project, case: usize) -> Result<Built, String> {
    assemble_impl(project, case, false, None, AssemblyOptions::default())
}

/// Builds the Chrono system for case `case`, polling `cancel` during meshing and assembly so
/// stopping a study interrupts long FE meshing or multi-case assembly promptly.
pub fn assemble_with_cancel(project: &Project, case: usize, cancel: Option<&AtomicBool>) -> Result<Built, String> {
    assemble_impl(project, case, false, cancel, AssemblyOptions::default())
}

/// Builds the Chrono system with live-overridable controls and vehicle inputs for real-time simulation.
pub fn assemble_interactive(project: &Project, case: usize) -> Result<Built, String> {
    assemble_impl(project, case, true, None, AssemblyOptions::default())
}

/// Builds the Chrono system with explicit [`AssemblyOptions`] (e.g. for real-time fast profiles).
pub fn assemble_with_options(
    project: &Project,
    case: usize,
    interactive: bool,
    cancel: Option<&AtomicBool>,
    opts: AssemblyOptions,
) -> Result<Built, String> {
    assemble_impl(project, case, interactive, cancel, opts)
}

// helpers used by the vehicle module
impl Ctx {
    pub fn add_channel(&mut self, comp: &str, name: &str, unit: &str, probe: Probe) {
        self.ch(comp, name, unit, probe);
    }
    pub fn add_visual(&mut self, v: Visual) {
        self.visuals.push(v);
    }
    pub fn add_log(&mut self, s: String) {
        self.log.push(s);
    }
    pub fn body_seen(&mut self, id: i32) {
        self.note_body(id);
    }
    pub fn add_point(&mut self, p: [f64; 3]) {
        self.pts.push(p);
    }
    pub fn fn_id(&mut self, f: &FnSpec) -> Result<i32, String> {
        self.func(f)
    }
}

#[allow(dead_code)]
fn _q(q: [f64; 4]) -> [f64; 4] {
    qconj(q)
}

/// Peridynamic material models (Chrono::Peridynamics).
pub const PERI_MATERIALS: &[&str] = &[
    "Bond-based (ChMatterPeriBB)",
    "Bond-based implicit (ChMatterPeriBBimplicit)",
    "Linear elastic state-based (ChMatterPeriLinearElastic)",
    "Springs (ChMatterPeriSprings)",
    "Breakable springs (ChMatterPeriSpringsBreakable)",
    "Liquid (ChMatterPeriLiquid)",
];

/// Converts a 3D solid finite-element mesh into VTK unstructured-grid volume connectivity
/// ([`crate::result::FeVolumeCells`]) with VTK-compliant local node ordering and cumulative
/// end-offsets (`offsets.len() == vtk_types.len() == elem_ids.len()`).
///
/// # VTK Cell Types & Local Node Ordering
///
/// All OpenMultiPhysics / Chrono solid element shapes map directly to VTK cell type codes:
/// * `ElemShape::Tet4` (4 nodes) → `VTK_TETRA` (`10`): `[0, 1, 2, 3]`, matching Chrono
///   `ChElementTetraCorot_4` with positive Jacobian $((p_1 - p_0) \times (p_2 - p_0)) \cdot (p_3 - p_0) > 0$.
/// * `ElemShape::Hex8` (8 nodes) → `VTK_HEXAHEDRON` (`12`): bottom face CCW `[0, 1, 2, 3]`, top face
///   CCW `[4, 5, 6, 7]`, matching Chrono `ChElementHexaCorot_8`.
/// * `ElemShape::Tet10` (10 nodes) → `VTK_QUADRATIC_TETRA` (`24`): corners `0..4`, mid-edge nodes
///   `4..10` on edges `(0,1), (1,2), (2,0), (0,3), (1,3), (2,3)` — identical to Chrono
///   `ChElementTetraCorot_10` and `ElemShape::Tet10::mid_edges()`.
/// * `ElemShape::Hex20` (20 nodes) → `VTK_QUADRATIC_HEXAHEDRON` (`25`): corners `0..8`, mid-edge
///   nodes `8..20` on edges `(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5),
///   (2,6), (3,7)` — identical to Chrono `ChElementHexaCorot_20` and `ElemShape::Hex20::mid_edges()`.
/// * Mixed 3D 5-node pyramids → `VTK_PYRAMID` (`14`): quad base `[0, 1, 2, 3]` + apex `4`, with base
///   reversed to `[0, 3, 2, 1, 4]` if $((p_1 - p_0) \times (p_3 - p_0)) \cdot (p_4 - p_0) < 0$.
/// * Mixed 3D 6-node wedges/prisms → `VTK_WEDGE` (`13`): bottom triangle `[0, 1, 2]` + top triangle
///   `[3, 4, 5]`, reordered to `[0, 2, 1, 3, 5, 4]` when $((p_1 - p_0) \times (p_2 - p_0)) \cdot (p_3 - p_0) > 0$
///   to match VTK's `vtkWedge` outward bottom-normal convention.
///
/// Non-3D meshes (`mesh.shape.dim() != 3`, i.e. shells and beams) return an empty
/// [`crate::result::FeVolumeCells`].
pub fn build_fe_volume_cells(
    comp: u32,
    name: String,
    src: NodeSrc,
    mesh: &crate::fe::Mesh,
    node_ids: Arc<Vec<i32>>,
) -> crate::result::FeVolumeCells {
    const VTK_TETRA: u8 = 10;
    const VTK_HEXAHEDRON: u8 = 12;
    const VTK_WEDGE: u8 = 13;
    const VTK_PYRAMID: u8 = 14;
    const VTK_QUADRATIC_TETRA: u8 = 24;
    const VTK_QUADRATIC_HEXAHEDRON: u8 = 25;

    if mesh.shape.dim() != 3 || mesh.elems.is_empty() || node_ids.is_empty() {
        return crate::result::FeVolumeCells {
            comp,
            name,
            src,
            nodes: node_ids,
            conn: Arc::new(Vec::new()),
            offsets: Arc::new(Vec::new()),
            vtk_types: Arc::new(Vec::new()),
            elem_ids: Arc::new(Vec::new()),
        };
    }

    let n_nodes = node_ids.len();
    let total_conn: usize = mesh.elems.iter().map(Vec::len).sum();
    let mut conn: Vec<u32> = Vec::with_capacity(total_conn);
    let mut offsets: Vec<u32> = Vec::with_capacity(mesh.elems.len());
    let mut vtk_types: Vec<u8> = Vec::with_capacity(mesh.elems.len());
    let mut elem_ids: Vec<u32> = Vec::with_capacity(mesh.elems.len());

    let node_pos = |idx: u32| -> Option<[f64; 3]> { mesh.nodes.get(idx as usize).copied() };

    for (ei, elem) in mesh.elems.iter().enumerate() {
        if elem.iter().any(|&n| (n as usize) >= n_nodes) {
            continue;
        }
        match elem.len() {
            4 => {
                // VTK_TETRA (10): Chrono / OMP Tet4 ordering [0, 1, 2, 3] matches VTK directly.
                conn.extend_from_slice(elem);
                offsets.push(conn.len() as u32);
                vtk_types.push(VTK_TETRA);
                elem_ids.push(ei as u32);
            }
            5 => {
                // VTK_PYRAMID (14): base quad [0, 1, 2, 3] CCW when viewed from apex 4.
                let mut ordered = [elem[0], elem[1], elem[2], elem[3], elem[4]];
                if let (Some(p0), Some(p1), Some(p3), Some(p4)) =
                    (node_pos(elem[0]), node_pos(elem[1]), node_pos(elem[3]), node_pos(elem[4]))
                    && dot3(cross3(sub(p1, p0), sub(p3, p0)), sub(p4, p0)) < 0.0
                {
                    ordered = [elem[0], elem[3], elem[2], elem[1], elem[4]];
                }
                conn.extend_from_slice(&ordered);
                offsets.push(conn.len() as u32);
                vtk_types.push(VTK_PYRAMID);
                elem_ids.push(ei as u32);
            }
            6 => {
                // VTK_WEDGE (13): VTK expects bottom triangle (0,1,2) oriented CW looking from top
                // (3,4,5) so ((p1-p0) x (p2-p0)) . (p3-p0) <= 0 (outward normal on bottom face).
                let mut ordered = [elem[0], elem[1], elem[2], elem[3], elem[4], elem[5]];
                if let (Some(p0), Some(p1), Some(p2), Some(p3)) =
                    (node_pos(elem[0]), node_pos(elem[1]), node_pos(elem[2]), node_pos(elem[3]))
                    && dot3(cross3(sub(p1, p0), sub(p2, p0)), sub(p3, p0)) > 0.0
                {
                    ordered = [elem[0], elem[2], elem[1], elem[3], elem[5], elem[4]];
                }
                conn.extend_from_slice(&ordered);
                offsets.push(conn.len() as u32);
                vtk_types.push(VTK_WEDGE);
                elem_ids.push(ei as u32);
            }
            8 => {
                // VTK_HEXAHEDRON (12): Chrono / OMP Hex8 ordering [0..8] matches VTK directly.
                conn.extend_from_slice(elem);
                offsets.push(conn.len() as u32);
                vtk_types.push(VTK_HEXAHEDRON);
                elem_ids.push(ei as u32);
            }
            10 => {
                // VTK_QUADRATIC_TETRA (24): corners 0..4 + mid-edges (01,12,20,03,13,23) match
                // Chrono ChElementTetraCorot_10 and ElemShape::Tet10::mid_edges() directly.
                conn.extend_from_slice(elem);
                offsets.push(conn.len() as u32);
                vtk_types.push(VTK_QUADRATIC_TETRA);
                elem_ids.push(ei as u32);
            }
            20 => {
                // VTK_QUADRATIC_HEXAHEDRON (25): corners 0..8 + mid-edges (01,12,23,30,45,56,67,74,
                // 04,15,26,37) match Chrono ChElementHexaCorot_20 and ElemShape::Hex20::mid_edges().
                conn.extend_from_slice(elem);
                offsets.push(conn.len() as u32);
                vtk_types.push(VTK_QUADRATIC_HEXAHEDRON);
                elem_ids.push(ei as u32);
            }
            _ => {}
        }
    }

    crate::result::FeVolumeCells {
        comp,
        name,
        src,
        nodes: node_ids,
        conn: Arc::new(conn),
        offsets: Arc::new(offsets),
        vtk_types: Arc::new(vtk_types),
        elem_ids: Arc::new(elem_ids),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library;
    use crate::model::{LinearSolver, Value};
    use std::collections::BTreeMap;

    fn test_comp(kind: &str, name: &str) -> crate::model::Component {
        crate::model::Component {
            id: 1,
            kind: kind.into(),
            name: name.into(),
            pos: [0.0, 0.0],
            params: BTreeMap::new(),
            note: String::new(),
            legacy_fe: None,
            interface_places: BTreeMap::new(),
            size: None,
            image: None,
            units: BTreeMap::new(),
            fn_exprs: BTreeMap::new(),
            sub: None,
            geom: None,
            mag_regions: None,
            material: None,
            table_links: Default::default(),
            cad_link: None,
        }
    }

    #[test]
    fn p_rejects_unknown_key_and_returns_valid_default() {
        let project = Project::default();
        let mut comp = test_comp("shaft", "Rotor");
        let p = P { comp: &comp, project: &project, case: 0 };

        // Valid library key returns default from CompDef.
        let def_inertia = match library::def("shaft").unwrap().param("inertia").unwrap().default {
            Value::Num(v) => v,
            _ => panic!("expected numeric default for shaft.inertia"),
        };
        assert_eq!(p.try_get("inertia").unwrap(), Value::Num(def_inertia));
        assert!((p.num("inertia").unwrap() - def_inertia).abs() < 1e-15);

        // Unknown / typo keys fail loudly instead of silently returning 0.0.
        let err = p.try_get("inretia_typo").unwrap_err();
        assert!(err.contains("unknown parameter 'inretia_typo'"), "err = {err}");
        assert!(err.contains("Rotor"), "err = {err}");
        assert!(err.contains("shaft"), "err = {err}");
        assert!(p.num("inretia_typo").is_err());
        assert!(p.int("inretia_typo").is_err());
        assert!(p.vec3("inretia_typo").is_err());
        assert!(p.get_opt("inretia_typo").is_none());

        // Explicitly populated component overrides (including legacy params) remain accessible.
        comp.params.insert("legacy_key".into(), Value::Num(42.0));
        let p2 = P { comp: &comp, project: &project, case: 0 };
        assert_eq!(p2.get_opt("legacy_key"), Some(Value::Num(42.0)));
        assert_eq!(p2.num("legacy_key").unwrap(), 42.0);
    }

    #[test]
    fn eval_cache_reuses_cached_body_and_shaft_entries() {
        let mut sim = Sim::new(false).expect("create sim");
        let bid = sim
            .body_add(&BodySpec {
                pos: [1.25, -2.5, 3.75],
                vel: [0.5, -0.25, 1.0],
                mass: 2.0,
                mass_mode: 2,
                inertia: [0.1, 0.1, 0.1, 0.0, 0.0, 0.0],
                ..Default::default()
            })
            .expect("add body");
        let sid = sim.shaft_add(0.5, 0.25, 12.0, false).expect("add shaft");
        sim.initialize().expect("init sim");

        let mut cache = EvalCache::default();
        assert!(cache.bodies.is_empty());
        assert!(cache.bodies_ext.is_empty());
        assert!(cache.shafts.is_empty());

        // First queries populate the per-sample caches.
        let x = eval_probe(&mut sim, &mut cache, &Probe::Body(bid, 0));
        assert!((x - 1.25).abs() < 1e-12);
        assert_eq!(cache.bodies.len(), 1);
        let _ = eval_probe(&mut sim, &mut cache, &Probe::BodyExt(bid, 0));
        assert_eq!(cache.bodies_ext.len(), 1);
        let w = eval_probe(&mut sim, &mut cache, &Probe::Shaft(sid, 1));
        assert!((w - 12.0).abs() < 1e-12);
        assert_eq!(cache.shafts.len(), 1);

        // Mutate the cached entries in-place and confirm subsequent probes read the cache
        // rather than re-querying FFI.
        cache.bodies.get_mut(&bid).unwrap()[1] = 99.5;
        cache.bodies_ext.get_mut(&bid).unwrap()[3] = -77.25;
        cache.shafts.get_mut(&sid).unwrap()[1] = 33.0;

        assert!((eval_probe(&mut sim, &mut cache, &Probe::Body(bid, 1)) - 99.5).abs() < 1e-12);
        assert!((eval_probe(&mut sim, &mut cache, &Probe::BodyExt(bid, 3)) - (-77.25)).abs() < 1e-12);
        assert!((eval_probe(&mut sim, &mut cache, &Probe::Shaft(sid, 1)) - 33.0).abs() < 1e-12);
    }

    #[test]
    fn build_fe_volume_cells_maps_all_solid_vtk_types_and_skips_shells() {
        use crate::fe::{ElemShape, Mesh};

        // Mixed 3D solid mesh containing Tet4 (4), Pyramid (5), Wedge (6), Hex8 (8), Tet10 (10), Hex20 (20).
        let nodes = vec![
            // Tet4 / Pyramid / Wedge / Hex8 corners (0..8)
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            // Extra nodes (8..20) for Tet10 / Hex20 mid-edges
            [0.5, 0.0, 0.0],
            [1.0, 0.5, 0.0],
            [0.5, 1.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.5, 0.0, 1.0],
            [1.0, 0.5, 1.0],
            [0.5, 1.0, 1.0],
            [0.0, 0.5, 1.0],
            [0.0, 0.0, 0.5],
            [1.0, 0.0, 0.5],
            [1.0, 1.0, 0.5],
            [0.0, 1.0, 0.5],
        ];
        let gids: Arc<Vec<i32>> = Arc::new((0..nodes.len() as i32).collect());
        let mesh = Mesh {
            nodes,
            elems: vec![
                vec![0, 1, 3, 4],                         // Tet4
                vec![0, 1, 2, 3, 4],                      // Pyramid (positive orientation)
                vec![0, 1, 3, 4, 5, 7],                   // Wedge (standard FEM prism -> reordered for VTK)
                vec![0, 1, 2, 3, 4, 5, 6, 7],             // Hex8
                vec![0, 1, 3, 4, 8, 9, 11, 16, 17, 19],   // Tet10
                (0..20u32).collect(),                     // Hex20
            ],
            shape: ElemShape::Hex20,
            ..Default::default()
        };

        let vol = build_fe_volume_cells(7, "Solid".into(), NodeSrc::Global, &mesh, gids.clone());
        assert_eq!(vol.comp, 7);
        assert_eq!(vol.name, "Solid");
        assert_eq!(vol.vtk_types.as_slice(), &[10, 14, 13, 12, 24, 25]);
        assert_eq!(vol.offsets.as_slice(), &[4, 9, 15, 23, 33, 53]);
        assert_eq!(vol.elem_ids.as_slice(), &[0, 1, 2, 3, 4, 5]);
        assert_eq!(vol.conn.len(), 53);
        // Wedge [0,1,3,4,5,7] had ((p1-p0)x(p3-p0)).(p4-p0) = +1 > 0 -> reordered to [0,3,1,4,7,5] for VTK_WEDGE.
        assert_eq!(&vol.conn[9..15], &[0, 3, 1, 4, 7, 5]);
        // Tet10 and Hex20 preserve identity Chrono/VTK ordering.
        assert_eq!(&vol.conn[23..33], &[0, 1, 3, 4, 8, 9, 11, 16, 17, 19]);
        assert_eq!(&vol.conn[33..53], &(0..20u32).collect::<Vec<_>>()[..]);

        // 2D shells (Quad4 = 4 nodes) must NOT be misclassified as 3D Tet4.
        let shell = Mesh {
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            elems: vec![vec![0, 1, 2, 3]],
            shape: ElemShape::Quad4,
            ..Default::default()
        };
        let empty = build_fe_volume_cells(8, "Shell".into(), NodeSrc::Global, &shell, Arc::new(vec![0, 1, 2, 3]));
        assert!(empty.vtk_types.is_empty());
        assert!(empty.conn.is_empty());
    }
}
