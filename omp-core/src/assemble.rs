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

use crate::chrono::{BodySpec, FrameRef, Sim};
use crate::fe::{self, ElemShape, PartDim};
use crate::library::{self, Domain};
use crate::model::{ContactMethod, FnSpec, LinearSolver, Project, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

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
    /// other stress scalars of a part: (part, elements, 1 max principal (max over elements) / 2 min principal (min) /
    /// 3 mean hydrostatic (value of largest magnitude))
    StressKind(i32, usize, usize),
    /// section resultant of a line part (`Sim::fe_part_section`): 0 N, 1 Vy, 2 Vz, 3 T, 4 My, 5 Mz, 6 bar axial stress
    Section(i32, usize),
    /// velocity (0-2, magnitude 3) and acceleration (4-6, magnitude 7) of an FEA node
    NodeKin(i32, usize),
    /// peak beam stress [Pa] over IGA beam parts (part, c, A, I) once t >= t_skip
    BeamStress(Arc<Vec<(i32, f64, f64, f64)>>, f64),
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

/// Nodes with reference positions, in the global FEA node numbering or (mp = Some) the
/// local numbering of a multiphysics part.
#[derive(Clone, Debug)]
pub struct SetRef {
    pub nodes: Vec<i32>,
    pub mp: Option<i32>,
    pub reference: Vec<[f64; 3]>,
}

#[derive(Clone, Debug)]
pub struct Channel {
    pub comp: String,
    pub name: String,
    pub unit: String,
    pub probe: Probe,
}

/// A point fixed to a body (body -1 = ground) given in body coordinates.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Anchor {
    pub body: i32,
    pub local: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum LinkStyle {
    Spring,
    Rod,
    Actuator,
}

/// Where the nodes of a mesh visual come from.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum NodeSrc {
    /// global FEA node list
    Global,
    /// multiphysics part (index into `Built::mp_solids`)
    Mp(usize),
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TriSurf {
    pub verts: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum Visual {
    /// shape 0 box (dims = size), 1 sphere (r), 2 cylinder (r, length, axis 0/1/2),
    /// 3 ellipsoid (semi-axes), 4 triangle surface (`surf`), 5 point
    Body { id: i32, comp: u32, shape: u8, dims: [f64; 3], offset: [f64; 3], color: [u8; 3], name: String, surf: Option<Arc<TriSurf>> },
    Floor { height: f64, size: f64 },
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
    Link { a: Anchor, b: Anchor, style: LinkStyle, comp: u32, #[serde(default)] l0: f64, #[serde(default)] r: f64 },
    Joint { at: Anchor, axis: [f64; 3], comp: u32, name: String },
    /// joint or drivetrain part drawn as a glyph (revolute pin, motor housing and rotor, gear teeth, belt): `at` is the
    /// anchor on the guide / stator body (or the second gear), `first` on the moving / rotor body (or the first gear)
    Glyph { at: Anchor, first: Anchor, glyph: crate::mechviz::glyph::Glyph, comp: u32, name: String },
    /// boundary condition / probe marker
    Marker { at: Anchor, comp: u32, name: String, kind: char },
    /// ground of a vehicle terrain: a height grid (static), or deformable SCM soil whose heights are
    /// tiles in `Snapshot::soil[dynamic]` (the grid then gives the extent of the soil patch)
    Terrain { comp: u32, dynamic: Option<usize>, x0: f64, y0: f64, dx: f64, dy: f64, nx: usize, ny: usize, heights: Arc<Vec<f32>>, base: f64, deformable: bool },
    /// particles of a cloud (positions in `Snapshot::particles[cloud]`)
    Particles { comp: u32, cloud: usize, radius: f64, color: [u8; 3], name: String },
    /// a valve of a valvetrain (`vt_valve`) with its cam, followers and spring, drawn from the per-frame values in
    /// `Snapshot::scalars` (see [`crate::valvetrain::viz`]): the valvetrain is not made of Chrono bodies
    Valvetrain { comp: u32, name: String, viz: Arc<crate::valvetrain::viz::Viz> },
}

/// Request for an analysis run after the Chrono study (e.g. WBM acoustics).
/// Source of a force / moment arrow drawn in the animation.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum ArrowSrc {
    /// reaction of a joint / motor item (force and torque, absolute frame)
    Item(i32),
    /// total contact force and torque on a body (absolute frame)
    Contact(i32),
}

/// A force / moment vector drawn in the animation at a joint or contact-enabled body.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ArrowMeta {
    pub comp: u32,
    pub name: String,
    pub at: Anchor,
    pub src: ArrowSrc,
}

#[derive(Clone, Debug)]
pub struct AnalysisReq {
    pub comp: u32,
    /// connected rigid body, its shape (as in Visual::Body) and dimensions
    pub body: Option<(i32, u8, [f64; 3])>,
    /// connected flexible FE solid part (component id): its surface radiates
    pub fe: Option<u32>,
}

/// Accumulated elapsed time, adaptive step-size controller state, and diagnostic counters
/// for multi-rate and adaptive co-simulation.
#[derive(Clone, Debug)]
pub struct MultiRateState {
    pub mech_acc: f64,
    pub cfd_acc: f64,
    pub cfd_started: bool,
    pub thermal_acc: f64,
    pub gas_acc: f64,
    pub hyd_acc: f64,
    pub refrig_acc: f64,
    pub mag_acc: f64,
    pub control_acc: f64,
    pub control_started: bool,
    /// Current adaptive mechanics substep [s] (0.0 before initialization).
    pub mech_dt_cur: f64,
    /// Consecutive quiet mechanical substeps for hysteretic coarsening / hibernation dwell.
    pub mech_quiet_steps: u32,
    /// Remaining steps during which a recent or active live control / vehicle input blocks
    /// FEA/contact hibernation (allowing quiet idle intervals with wired live controls to hibernate).
    pub live_input_dirty_steps: u32,
    /// Last sampled scalar values of Chrono live-control functions (`ControlTarget::ChronoFn`),
    /// used to detect live input changes or non-zero loads automatically.
    pub live_fn_last: Vec<f64>,
    /// True while Chrono mechanics/FEA is hibernating via analytical coasting.
    pub mech_hibernating: bool,
    /// Total simulated time [s] advanced via analytical coasting while FEA/mechanics hibernated.
    pub mech_hibernated_time: f64,
    /// Total Chrono dynamics steps executed.
    pub mech_steps_taken: u64,
    /// Minimum Chrono step size [s] executed (`f64::INFINITY` before first step).
    pub mech_dt_min: f64,
    /// Maximum Chrono step size [s] executed.
    pub mech_dt_max: f64,
    /// Current adaptive thermal network step [s] (0.0 before initialization).
    pub thermal_dt_cur: f64,
    /// Total lumped thermal network steps executed.
    pub thermal_steps_taken: u64,
    /// Minimum thermal network step [s] executed (`f64::INFINITY` before first step).
    pub thermal_dt_min: f64,
    /// Maximum thermal network step [s] executed.
    pub thermal_dt_max: f64,
    /// Number of cross-domain zero-crossing events localized.
    pub events_localized: u64,
    /// Peak normalized Sadjina power-bond interface energy residual [-].
    pub power_bond_max_eps: f64,
    /// Normalized Sadjina power-bond interface energy residual on the most recent macro step [-].
    pub power_bond_last_eps: f64,
    /// Most recent macro time step [s] passed to `Built::step`.
    pub last_dt: f64,
    /// Circuit stats snapshots at the previous recorded output frame (for per-step iteration averages).
    pub circ_prev_steps: u64,
    pub circ_prev_iters: u64,
    /// Cumulative sparse LU factorizations saved via modified-Newton frozen-Jacobian reuse.
    pub lu_fact_saved: u64,
    /// Number of pipelined asynchronous GPU CFD steps overlapped with CPU mechanics.
    pub async_cfd_steps: u64,
    /// Contact count after the previous Chrono step (for new-contact onset detection).
    pub last_contacts: u64,
}

impl Default for MultiRateState {
    fn default() -> Self {
        Self {
            mech_acc: 0.0,
            cfd_acc: 0.0,
            cfd_started: false,
            thermal_acc: 0.0,
            gas_acc: 0.0,
            hyd_acc: 0.0,
            refrig_acc: 0.0,
            mag_acc: 0.0,
            control_acc: 0.0,
            control_started: false,
            mech_dt_cur: 0.0,
            mech_quiet_steps: 0,
            live_input_dirty_steps: 0,
            live_fn_last: Vec::new(),
            mech_hibernating: false,
            mech_hibernated_time: 0.0,
            mech_steps_taken: 0,
            mech_dt_min: f64::INFINITY,
            mech_dt_max: 0.0,
            thermal_dt_cur: 0.0,
            thermal_steps_taken: 0,
            thermal_dt_min: f64::INFINITY,
            thermal_dt_max: 0.0,
            events_localized: 0,
            power_bond_max_eps: 0.0,
            power_bond_last_eps: 0.0,
            last_dt: 0.0,
            circ_prev_steps: 0,
            circ_prev_iters: 0,
            lu_fact_saved: 0,
            async_cfd_steps: 0,
            last_contacts: 0,
        }
    }
}

/// Captured `t = 0` state of pure-Rust domains that support fast in-place restore alongside
/// Chrono's in-memory binary checkpoint (`Sim::state_save` / `Sim::state_restore`).
pub(crate) struct BuiltInitialState {
    pub(crate) thermal: Option<crate::thermal_net::Runtime>,
    pub(crate) mr: MultiRateState,
}

pub struct Built {
    pub sim: Sim,
    pub channels: Vec<Channel>,
    pub visuals: Vec<Visual>,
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
    /// electrical circuit of the `el_*` components, co-simulated with the Chrono system
    pub circuit: Option<crate::circuit::link::Runtime>,
    /// lumped thermal network (`th_*` components, heat interfaces), coupled to circuits and FE parts
    pub thermal: Option<crate::thermal_net::Runtime>,
    /// reduced-order models on heat and shaft interfaces (`rom_thermal`, `rom_shaft`)
    pub rom: Option<crate::rom::couple::RomRt>,
    /// gas dynamics network (`gas_*` components), coupled to Chrono shafts and bodies
    pub gas: Option<crate::gas::link::GasRt>,
    /// CFD domains (`cfd_*` components, `omp-lbm` helper process), coupled to bodies, shafts and the thermal network
    pub cfd: Option<crate::cfd::link::CfdRt>,
    /// SPH fluid domains (`sph_*` components), coupled to Chrono bodies and the thermal network
    pub sph: Option<crate::sph::link::SphRt>,
    /// MLS-MPM continuum domains (`mpm_domain`, `omp-mpm` CubeCL GPU / Rayon CPU fallback), coupled two-way to Chrono bodies
    pub mpm: Option<crate::mpm::link::MpmRt>,
    /// refrigerant loops (`ref_*` components), coupled to the thermal network and Chrono shafts
    pub refrig: Option<crate::refrig::link::RefRt>,
    /// liquid hydraulic and coolant networks (`hyd_*` components), coupled to the thermal network, shafts and bodies
    pub hyd: Option<crate::hyd::link::HydRt>,
    /// magnetics solver (0D reluctance networks and 2D/axi/3D magnetic FE domains)
    pub mag: Option<crate::mag::link::MagRuntime>,
    /// wave hydrodynamics of floating bodies (`hydro_body`, Chrono::FSI-TDPF)
    pub hydro: Option<crate::hydro::link::HydroRt>,
    /// body sensors (`sens_*`, Chrono::Sensor), sampled after each Chrono step
    pub sensors: Option<crate::sensors::link::SensorRt>,
    /// pure-Rust routed spatial tendons (`spatial_tendon`) and kinematic mimic joint couplers (`mimic_joint`)
    pub tendon: Option<crate::tendon::link::TendonRt>,
    /// pure-Rust hydroelastic SDF + pressure-patch contact pairs (`hydroelastic_contact`)
    pub hydroelastic: Option<crate::hydroelastic::link::HydroelasticRt>,
    /// Unified Vertex Block Descent deformable bodies (`vbd_body`), `omp-vbd` CubeCL GPU or Rayon CPU fallback
    pub vbd: Option<crate::vbd::link::VbdRt>,
    /// valvetrains (`vt_*` components): cams, followers, springs and valves, coupled to Chrono shafts and the gas network
    pub valvetrain: Option<crate::valvetrain::link::VtRt>,
    /// control blocks (`ctl_*` components) sampling channels and driving inputs of the other solvers
    pub control: Option<crate::control::CtlRt>,
    /// vehicles registered for interactive real-time driving (populated only by [`assemble_interactive`])
    pub live_vehicles: Vec<crate::realtime::LiveVehicle>,
    /// actuator / motor / load controls registered for interactive real-time driving (populated only by [`assemble_interactive`])
    pub live_controls: Vec<crate::realtime::LiveControl>,
    /// Per-physics time steps for multi-rate co-simulation (all 0 = single global `dt`).
    pub substeps: crate::model::PhysicsSteps,
    /// Multi-rate accumulator and adaptive-stepping state across macro steps.
    pub mr: MultiRateState,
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

/// A deformable terrain, sampled in tiles (see `run::TerrainTile`) within `reach` of a vehicle body.
#[derive(Clone, Debug)]
pub struct DynTerrain {
    pub vehicle: i32,
    pub body: i32,
    /// grid step [m]
    pub dx: f64,
    /// initial undisturbed height [m]
    pub base: f64,
    /// radius around the body whose tiles are sampled every frame [m]
    pub reach: f64,
    /// extent of the terrain patch: lower and upper corner (x, y) [m]
    pub lo: [f64; 2],
    pub hi: [f64; 2],
}

/// Distributed owner: nodes of an edge, face or connection area.
#[derive(Clone, Debug)]
pub struct NodeSet {
    pub label: String,
    /// global FEA node ids, or local ids of the multiphysics part `mp`
    pub nodes: Vec<i32>,
    pub pos: Vec<[f64; 3]>,
    pub mp: Option<i32>,
    pub rot: bool,
    pub scalar: bool,
    /// boundary facets inside the set: node ids and area vector (outward × area for solids,
    /// normal × area for shells)
    pub facets: Vec<(Vec<i32>, [f64; 3])>,
    /// (element, corner nodes) of the facets (multiphysics face loads)
    pub facet_elems: Vec<(i32, Vec<i32>)>,
    /// elements whose nodes all belong to the set (volume loads), and node volume shares
    pub elems: Vec<i32>,
    pub node_vol: Vec<f64>,
    pub thermal: bool,
    pub center: [f64; 3],
    /// dimension of the part the set belongs to: 1 line, 2 shell, 3 solid (0: unknown)
    pub part_dim: u8,
    /// line elements inside the set: global ids of their end nodes
    pub segs: Vec<[i32; 2]>,
    /// section of the line elements: circular, width y (diameter), width z, section y direction
    /// (shells: false, thickness, 0, 0)
    pub section: Option<(bool, f64, f64, [f64; 3])>,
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
enum Ref {
    Frame(FrameRef),
    NodeXyz(i32),
    Set(Arc<NodeSet>),
    Shaft(i32),
    Vehicle(i32),
}

/// Attribute access with case-parameter substitution.
pub struct P<'a> {
    pub comp: &'a crate::model::Component,
    pub project: &'a Project,
    pub case: usize,
}

impl<'a> P<'a> {
    /// Optional/legacy parameter lookup: returns `None` when `key` is neither present in
    /// `comp.params` nor defined on `library::def(&comp.kind)`.
    pub fn get_opt(&self, key: &str) -> Option<Value> {
        if let Some(v) = self.comp.params.get(key) {
            return Some(v.clone());
        }
        library::def(&self.comp.kind)
            .and_then(|d| d.param(key))
            .map(|p| p.default.clone())
    }
    /// Strict parameter lookup: returns an error when `key` is neither present in `comp.params`
    /// nor defined on `library::def(&comp.kind)`.
    pub fn try_get(&self, key: &str) -> Result<Value, String> {
        self.get_opt(key).ok_or_else(|| {
            format!(
                "internal error: unknown parameter '{}' on component '{}' (kind '{}')",
                key, self.comp.name, self.comp.kind
            )
        })
    }
    pub fn get(&self, key: &str) -> Value {
        match self.try_get(key) {
            Ok(v) => v,
            Err(e) => {
                debug_assert!(false, "{e}");
                Value::Num(0.0)
            }
        }
    }
    pub fn num(&self, key: &str) -> Result<f64, String> {
        match self.try_get(key)? {
            Value::Num(v) => Ok(v),
            Value::Int(i) => Ok(i as f64),
            Value::Param(name) => self.project.cases.eval_attr(&name, self.case, &crate::model::attr_unit(&self.comp.kind, key)).map_err(|e| format!("{}: [{}]: {e} (Case Setup)", self.comp.name, name)),
            Value::Bool(b) => Ok(b as i32 as f64),
            other => Err(format!("{}: attribute '{key}' is not a number ({})", self.comp.name, other.display())),
        }
    }
    pub fn int(&self, key: &str) -> Result<i32, String> {
        Ok(self.num(key)?.round() as i32)
    }
    pub fn vec3(&self, key: &str) -> Result<[f64; 3], String> {
        match self.try_get(key)? {
            Value::Vec3(v) => Ok(v),
            Value::Num(v) => Ok([v, v, v]),
            // a vector of expressions "x; y; z" over case parameters
            Value::Param(text) => {
                let part: Vec<&str> = text.split(';').collect();
                if part.len() != 3 {
                    return Err(format!("{}: attribute '{key}' needs three expressions separated by ';'", self.comp.name));
                }
                let mut v = [0.0; 3];
                for (k, t) in part.iter().enumerate() {
                    v[k] = self.project.cases.eval_attr(t, self.case, &crate::model::attr_unit(&self.comp.kind, key)).map_err(|e| format!("{}: '{key}' [{}]: {e} (Case Setup)", self.comp.name, t.trim()))?;
                }
                Ok(v)
            }
            _ => Err(format!("{}: attribute '{key}' must be a vector", self.comp.name)),
        }
    }
    pub fn boolean(&self, key: &str) -> bool {
        matches!(self.get(key), Value::Bool(true))
    }
    pub fn choice(&self, key: &str) -> String {
        // harmonic forces are always "direction (amplitude vector) × harmonic"
        if key == "mode" && self.comp.kind == "force" && self.project.study.kind == crate::model::StudyKind::Frequency {
            return "Direction × f(t)".into();
        }
        match self.get(key) {
            Value::Choice(s) | Value::Text(s) => s,
            Value::Param(name) => self
                .project
                .cases
                .choice_value(name.trim(), self.case)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("[{name}]")),
            other => other.display(),
        }
    }
    pub fn text(&self, key: &str) -> String {
        self.choice(key)
    }
    pub fn func(&self, key: &str) -> FnSpec {
        // frequency-domain study: loads become A·sin(2πt + φ) at 1 Hz, from which the bridge
        // extracts the complex load vector (cos φ at t = 1/4, sin φ at t = 0); A is 1 when the
        // amplitude sits in other attributes (force vector, pressure)
        if self.project.study.kind == crate::model::StudyKind::Frequency
            && let Some((_, _, amp)) = library::HARMONIC_LOADS.iter().find(|(k, f, _)| *k == self.comp.kind && (*f == key || (self.comp.kind == "force" && matches!(key, "fx" | "fy" | "fz")))) {
                let a = if amp.is_empty() { 1.0 } else { self.num(amp).unwrap_or(1.0) };
                let phase = self.num("phase").unwrap_or(0.0).to_radians();
                return FnSpec::Sine { amp: a, freq: 1.0, phase, offset: 0.0 };
            }
        match self.get(key) {
            // numeric fields given as expressions of case parameters (Component::fn_exprs) are resolved for this case
            Value::Func(f) => self.project.resolve_fn_fields(self.comp, key, &f, self.case).unwrap_or(f),
            Value::Num(v) => FnSpec::Const { v },
            Value::Param(_) => FnSpec::Const { v: self.num(key).unwrap_or(0.0) },
            _ => FnSpec::Const { v: 0.0 },
        }
    }
}

/// Cap hardening table of a Drucker-Prager cap solid: pairs `alpha:p_b` (plastic volumetric compaction, hydrostatic
/// compression strength in Pa) separated by commas, semicolons, spaces or lines. At least two pairs, alpha strictly
/// increasing, p_b > 0 and non-decreasing (a hardening cap; the table is interpolated and extrapolated linearly).
pub fn parse_cap_hardening(text: &str) -> Result<Vec<(f64, f64)>, String> {
    let mut out: Vec<(f64, f64)> = Vec::new();
    for tok in text.split(|c: char| c == ',' || c == ';' || c == '\n' || c.is_whitespace()).filter(|t| !t.is_empty()) {
        let (a, b) = tok.split_once(':').ok_or_else(|| format!("'{tok}' is not an 'alpha:p_b' pair"))?;
        let a: f64 = a.trim().parse().map_err(|_| format!("'{a}' is not a number"))?;
        let b: f64 = b.trim().parse().map_err(|_| format!("'{b}' is not a number"))?;
        if !a.is_finite() || !b.is_finite() {
            return Err(format!("'{tok}' is not finite"));
        }
        out.push((a, b));
    }
    if out.is_empty() {
        return Err("empty: give the cap hardening as 'alpha:p_b' pairs (plastic volumetric compaction : hydrostatic compression strength in Pa), for example '0:1e6, 0.02:2e6'".into());
    }
    if out.len() < 2 {
        return Err("needs at least two 'alpha:p_b' pairs".into());
    }
    if out[0].1 <= 0.0 {
        return Err("the hydrostatic compression strength p_b must be positive".into());
    }
    for w in out.windows(2) {
        if w[1].0 <= w[0].0 {
            return Err("alpha must increase from pair to pair".into());
        }
        if w[1].1 < w[0].1 {
            return Err("p_b must not decrease with alpha (the cap hardens with compaction)".into());
        }
    }
    Ok(out)
}

pub fn euler_quat(deg: [f64; 3]) -> [f64; 4] {
    let h = |a: f64| (a.to_radians() * 0.5).sin_cos();
    let (sx, cx) = h(deg[0]);
    let (sy, cy) = h(deg[1]);
    let (sz, cz) = h(deg[2]);
    // q = qz * qy * qx (rotate about X, then Y, then Z in the absolute frame)
    let qx = [cx, sx, 0.0, 0.0];
    let qy = [cy, 0.0, sy, 0.0];
    let qz = [cz, 0.0, 0.0, sz];
    qmul(qz, qmul(qy, qx))
}

pub fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Rotates v by unit quaternion q.
pub fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let r = qmul(qmul(q, [0.0, v[0], v[1], v[2]]), [q[0], -q[1], -q[2], -q[3]]);
    [r[1], r[2], r[3]]
}

fn qconj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

/// Roll, pitch, yaw (Cardan Z-Y-X) in degrees.
pub fn quat_euler(q: [f64; 4]) -> [f64; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let roll = (2.0 * (w * x + y * z)).atan2(1.0 - 2.0 * (x * x + y * y));
    let pitch = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0).asin();
    let yaw = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
    [roll.to_degrees(), pitch.to_degrees(), yaw.to_degrees()]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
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
    #[allow(clippy::too_many_arguments)]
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

    #[allow(clippy::too_many_arguments)]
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
    pub(crate) fn reaction_shaft_translation(&mut self, comp: u32, interface: &str, axis: [f64; 3]) -> Result<i32, String> {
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
        let b = self.sim.body_add(&BodySpec { shape: 6, mass_mode: 2, mass: 0.01, inertia: [1e-6, 1e-6, 1e-6, 0.0, 0.0, 0.0], pos: center, ..Default::default() })?;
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
        let sr = Arc::new(SetRef { nodes: s.nodes.clone(), mp: s.mp, reference: s.pos.clone() });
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
    }

    /// Reaction of a support on FE nodes: the constraint items (partial supports; rotational ones add the moments) plus the
    /// internal element forces on the fixed nodes (`fixed`, global node ids, or local ids of the multiphysics part `mp`;
    /// in the absolute frame; moments about the centroid of fully fixed rotational nodes).
    fn support_channels(&mut self, name: &str, items: &[i32], fixed: &[i32], mp: Option<i32>, moments: bool) -> Result<(), String> {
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
                let p = if mon_moments { Probe::Monitor(mon.unwrap(), 3 + k) } else { Probe::ItemSum(items.clone(), 3 + k) };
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

/// Returns `true` when `c` is a rigid body bound to a single unmodified axis-aligned `Box`
/// centered at `[0, 0, 0]` (assembled as an exact analytic `ChBodyEasyBox`).
fn is_single_origin_box(project: &Project, c: &crate::model::Component, case: usize) -> bool {
    let Some(gr) = &c.geom else { return false };
    let Some(asset) = project.geometry(gr.asset_id) else { return false };
    let env = crate::geom::eval::case_env(&project.cases, case);
    matches!(
        asset.single_primitive(&env),
        Ok(Some(crate::geom::eval::EvaluatedPrimitive::Box { center, rot_deg, .. }))
            if norm(center) < 1e-12 && norm(rot_deg) < 1e-12
    )
}

fn outcome_bbox(outcome: &crate::geom::eval::EvalOutcome, default_lo: [f64; 3], default_hi: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in &outcome.preview.verts {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    if !lo[0].is_finite() {
        for (_, s) in &outcome.regions_3d {
            let bb = s.bbox();
            if bb.is_valid() {
                for k in 0..3 {
                    lo[k] = lo[k].min(bb.lo[k]);
                    hi[k] = hi[k].max(bb.hi[k]);
                }
            }
        }
    }
    if lo[0].is_finite() { (lo, hi) } else { (default_lo, default_hi) }
}

fn transform_aabb(lo: [f64; 3], hi: [f64; 3], pos: [f64; 3], quat: [f64; 4]) -> ([f64; 3], [f64; 3]) {
    let mut wlo = [f64::INFINITY; 3];
    let mut whi = [f64::NEG_INFINITY; 3];
    for sx in [lo[0], hi[0]] {
        for sy in [lo[1], hi[1]] {
            for sz in [lo[2], hi[2]] {
                let w = add(pos, qrot(quat, [sx, sy, sz]));
                for k in 0..3 {
                    wlo[k] = wlo[k].min(w[k]);
                    whi[k] = whi[k].max(w[k]);
                }
            }
        }
    }
    (wlo, whi)
}

fn selector_bbox_local(
    sel: &crate::geom::GeomSelector,
    asset: &crate::geom::GeometryAsset,
    outcome: &crate::geom::eval::EvalOutcome,
    pad: f64,
) -> Option<([f64; 3], [f64; 3])> {
    use crate::geom::GeomSelector;
    match sel {
        GeomSelector::Box { min, max } => Some((*min, *max)),
        GeomSelector::Sphere { center, radius } => Some((
            [center[0] - radius, center[1] - radius, center[2] - radius],
            [center[0] + radius, center[1] + radius, center[2] + radius],
        )),
        GeomSelector::Paint { pts, radius } if !pts.is_empty() => {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for p in pts {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k] - radius);
                    hi[k] = hi[k].max(p[k] + radius);
                }
            }
            Some((lo, hi))
        }
        GeomSelector::Nearest { point } | GeomSelector::Tangent { seed: point, .. } => Some((
            [point[0] - pad, point[1] - pad, point[2] - pad],
            [point[0] + pad, point[1] + pad, point[2] + pad],
        )),
        GeomSelector::Plane { point, normal, tol } => {
            let n = {
                let l = norm(*normal);
                if l > 1e-12 { scale(*normal, 1.0 / l) } else { [0.0, 0.0, 1.0] }
            };
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for &v in &outcome.preview.verts {
                if dot3(sub(v, *point), n).abs() <= *tol + pad {
                    for k in 0..3 {
                        lo[k] = lo[k].min(v[k] - pad);
                        hi[k] = hi[k].max(v[k] + pad);
                    }
                }
            }
            if lo[0].is_finite() {
                Some((lo, hi))
            } else {
                Some(([point[0] - 1e3, point[1] - 1e3, point[2] - tol], [point[0] + 1e3, point[1] + 1e3, point[2] + tol]))
            }
        }
        GeomSelector::Region { name } => {
            let rid = asset.region_index(Some(name))?;
            outcome.regions_3d.iter().find(|(r, _)| *r == rid).map(|(_, s)| {
                let bb = s.bbox();
                (bb.lo, bb.hi)
            })
        }
        GeomSelector::CadFace { face, .. } => {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for (t, &fid) in outcome.preview.tris.iter().zip(&outcome.preview.face_ids) {
                if fid == *face {
                    for &vi in t {
                        let v = outcome.preview.verts[vi as usize];
                        for k in 0..3 {
                            lo[k] = lo[k].min(v[k] - pad);
                            hi[k] = hi[k].max(v[k] + pad);
                        }
                    }
                }
            }
            lo[0].is_finite().then_some((lo, hi))
        }
        GeomSelector::CadVertex { vertex, .. } => outcome.preview.vertices.get(*vertex as usize).map(|v| (
            [v[0] - pad, v[1] - pad, v[2] - pad],
            [v[0] + pad, v[1] + pad, v[2] + pad],
        )),
        GeomSelector::All => Some(([-1e9; 3], [1e9; 3])),
        _ => None,
    }
}

fn resolve_geom_iface_anchor(
    iface: &crate::geom::GeomInterfaceDef,
    preview: Option<&crate::geom::PreviewMesh>,
) -> Option<([f64; 3], Option<[f64; 3]>)> {
    use crate::geom::GeomSelector;
    let sel = iface.selectors.first()?;
    match sel {
        GeomSelector::Nearest { point } | GeomSelector::Tangent { seed: point, .. } => Some((*point, iface.frame_axis)),
        GeomSelector::Sphere { center, .. } => Some((*center, iface.frame_axis)),
        GeomSelector::Paint { pts, .. } if !pts.is_empty() => {
            let acc = pts.iter().fold([0.0; 3], |a, &p| add(a, p));
            Some((scale(acc, 1.0 / pts.len() as f64), iface.frame_axis))
        }
        GeomSelector::Box { min, max } => Some((
            [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1]), 0.5 * (min[2] + max[2])],
            iface.frame_axis,
        )),
        GeomSelector::Plane { point, normal, tol } => {
            let pos = if let Some(prev) = preview {
                let l = norm(*normal);
                let n = if l > 1e-12 { scale(*normal, 1.0 / l) } else { [0.0, 0.0, 1.0] };
                let mut acc = [0.0; 3];
                let mut cnt = 0usize;
                for &v in &prev.verts {
                    if dot3(sub(v, *point), n).abs() <= *tol {
                        acc = add(acc, v);
                        cnt += 1;
                    }
                }
                if cnt > 0 { scale(acc, 1.0 / cnt as f64) } else { *point }
            } else {
                *point
            };
            Some((pos, iface.frame_axis.or(Some(*normal))))
        }
        GeomSelector::CadVertex { vertex, .. } => preview
            .and_then(|p| p.vertices.get(*vertex as usize).copied())
            .map(|pt| (pt, iface.frame_axis)),
        GeomSelector::CadEdge { edge, .. } => {
            let prev = preview?;
            let mut acc = [0.0; 3];
            let mut cnt = 0usize;
            for (seg, &eid) in prev.edge_segs.iter().zip(&prev.edge_ids) {
                if eid == *edge {
                    acc = add(acc, scale(add(prev.edge_pts[seg[0] as usize], prev.edge_pts[seg[1] as usize]), 0.5));
                    cnt += 1;
                }
            }
            (cnt > 0).then(|| (scale(acc, 1.0 / cnt as f64), iface.frame_axis))
        }
        GeomSelector::CadFace { face, .. } => {
            let prev = preview?;
            let mut area_sum = 0.0;
            let mut cen_acc = [0.0; 3];
            let mut nrm_acc = [0.0; 3];
            for (t, &fid) in prev.tris.iter().zip(&prev.face_ids) {
                if fid == *face {
                    let a = prev.verts[t[0] as usize];
                    let b = prev.verts[t[1] as usize];
                    let c = prev.verts[t[2] as usize];
                    let cr = cross(sub(b, a), sub(c, a));
                    let da = 0.5 * norm(cr);
                    let tri_c = scale(add(add(a, b), c), 1.0 / 3.0);
                    cen_acc = add(cen_acc, scale(tri_c, da));
                    nrm_acc = add(nrm_acc, scale(cr, 0.5));
                    area_sum += da;
                }
            }
            if area_sum > 1e-18 {
                let nlen = norm(nrm_acc);
                let ax = iface.frame_axis.or_else(|| (nlen > 1e-12).then(|| scale(nrm_acc, 1.0 / nlen)));
                Some((scale(cen_acc, 1.0 / area_sum), ax))
            } else {
                None
            }
        }
        GeomSelector::All => preview.map(|p| (p.props.centroid, iface.frame_axis)),
        _ => None,
    }
}

/// Evaluates the fill bounding box `[lo, hi]` and cached evaluation bundle
/// from a component's bound `GeometryAsset`, falling back to `(default_lo, default_hi)` if unbound.
fn geom_fill_bounds(
    project: &Project,
    comp: &crate::model::Component,
    case: usize,
    default_lo: [f64; 3],
    default_hi: [f64; 3],
) -> Result<([f64; 3], [f64; 3], Option<Arc<crate::geom::eval::EvalOutcome>>), String> {
    let Some(gr) = &comp.geom else {
        return Ok((default_lo, default_hi, None));
    };
    let asset = project
        .geometry(gr.asset_id)
        .ok_or_else(|| format!("{}: references missing Geometry Asset #{}", comp.name, gr.asset_id))?;
    let env = crate::geom::eval::case_env(&project.cases, case);
    let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&project.geometries))?;
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in &outcome.preview.verts {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    if !lo[0].is_finite() {
        for (_, s) in &outcome.regions_3d {
            let bb = s.bbox();
            if bb.is_valid() {
                for k in 0..3 {
                    lo[k] = lo[k].min(bb.lo[k]);
                    hi[k] = hi[k].max(bb.hi[k]);
                }
            }
        }
    }
    if !lo[0].is_finite() {
        lo = default_lo;
        hi = default_hi;
    }
    Ok((lo, hi, Some(outcome)))
}

fn filter_centers_by_geom(centers: &mut Vec<[f64; 3]>, regions: &[(u32, crate::fe::geom::Solid)]) {
    if !regions.is_empty() {
        centers.retain(|&pt| regions.iter().any(|(_, s)| s.sdf(pt) <= 0.0));
    }
}

/// Generates non-overlapping sphere centers (radius `r`) for a `particle_cloud` strictly inside
/// its bound geometry (or fallback axis-aligned box `[lo, hi]`), up to `max_n` particles.
///
/// For a single oriented box, the lattice is generated in the box's local frame and transformed
/// into world coordinates so the particle cloud matches the box's tilt and every sphere stays
/// completely inside `[-h, +h]`. For general 3D solids, candidate centers inside `[lo + r, hi - r]`
/// are filtered with `sdf(pt) <= -r` so spheres do not protrude past the geometry bounds.
pub fn particle_cloud_centers(
    lo: [f64; 3],
    hi: [f64; 3],
    regions: &[(u32, crate::fe::geom::Solid)],
    r: f64,
    max_n: usize,
    seed: u64,
) -> Vec<[f64; 3]> {
    if max_n == 0 || !(r > 0.0) {
        return vec![];
    }
    let h_step = 2.1 * r;
    let jit = 0.03 * r;
    let mut state = seed.wrapping_mul(2654435761).wrapping_add(12345);
    let mut rnd = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5
    };
    let mut fill_local = |b_lo: [f64; 3], b_hi: [f64; 3], limit: usize| -> Vec<[f64; 3]> {
        let mut starts = [0.0; 3];
        let mut counts = [0usize; 3];
        for k in 0..3 {
            let span = b_hi[k] - b_lo[k] - 2.0 * r;
            if span < -1e-9 {
                return vec![];
            }
            let span = span.max(0.0);
            let c = (span / h_step).floor() as usize + 1;
            let used = (c - 1) as f64 * h_step;
            starts[k] = b_lo[k] + r + 0.5 * (span - used);
            counts[k] = c;
        }
        let cap = counts[0].saturating_mul(counts[1]).saturating_mul(counts[2]).min(limit);
        let mut out = Vec::with_capacity(cap);
        for iz in 0..counts[2] {
            for iy in 0..counts[1] {
                for ix in 0..counts[0] {
                    if out.len() >= limit {
                        return out;
                    }
                    let px = (starts[0] + ix as f64 * h_step + jit * rnd()).clamp(b_lo[0] + r, b_hi[0] - r);
                    let py = (starts[1] + iy as f64 * h_step + jit * rnd()).clamp(b_lo[1] + r, b_hi[1] - r);
                    let pz = (starts[2] + iz as f64 * h_step).clamp(b_lo[2] + r, b_hi[2] - r);
                    out.push([px, py, pz]);
                }
            }
        }
        out
    };

    if regions.len() == 1
        && let Some((center, half, rot_w2l)) = regions[0].1.single_oriented_box()
    {
        let local_pts = fill_local([-half[0], -half[1], -half[2]], half, max_n);
        return local_pts
            .into_iter()
            .map(|q| crate::fe::geom::add(center, crate::fe::geom::mat_t_vec(rot_w2l, q)))
            .collect();
    }

    if !regions.is_empty() {
        let candidates = fill_local(lo, hi, usize::MAX);
        return candidates
            .into_iter()
            .filter(|&pt| regions.iter().any(|(_, s)| s.sdf(pt) <= -r + 1e-9))
            .take(max_n)
            .collect();
    }

    fill_local(lo, hi, max_n)
}

/// Sphere centers of a granular bed: a lattice of spacing 2.02 r filling the box [lo, hi] layer
/// by layer from the bottom (at most `layers` layers, 0 = no limit), with small deterministic
/// random offsets (as Chrono's utils::Generator) so the spheres do not stack symmetrically.
pub fn granular_centers(lo: [f64; 3], hi: [f64; 3], r: f64, layers: usize, seed: u64) -> Vec<[f64; 3]> {
    let d = 2.02 * r;
    let count = |a: f64, b: f64| if b - a >= 2.0 * r { ((b - a - 2.0 * r) / d).floor() as usize + 1 } else { 0 };
    let (nx, ny) = (count(lo[0], hi[0]), count(lo[1], hi[1]));
    let mut nz = count(lo[2], hi[2]);
    if layers > 0 {
        nz = nz.min(layers);
    }
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut rnd = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5
    };
    let mut out = Vec::with_capacity(nx * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let jit = 0.005 * r;
                out.push([lo[0] + r + i as f64 * d + jit * rnd(), lo[1] + r + j as f64 * d + jit * rnd(), lo[2] + r + k as f64 * d]);
            }
        }
    }
    out
}

/// Kinds of components a Chrono::Multicore system handles (rigid bodies, contact, kinematic
/// joints, speed motors, probes).
const MULTICORE_KINDS: &[&str] = &[
    "ground", "floor", "heightfield", "body", "granular", "fixed_joint", "revolute", "spherical", "prismatic", "cylindrical", "universal", "motor_rot", "motor_lin", "point_probe", "relative_probe", "energy_probe",
];

/// Whether any joint of the project has its limits (end stops) switched on.
pub fn has_joint_limits(project: &Project) -> bool {
    project.components.iter().any(joint_limited)
}

/// Why the transient study must use the linearized Euler rule, if it must: one-sided constraints
/// (joint end stops, non-smooth NSC contacts). The Newton integrators (Euler implicit, HHT, Newmark)
/// iterate on multiplier increments, whose sign says nothing about a one-sided constraint: NSC
/// contacts then pull or explode.
pub fn needs_linearized_euler(project: &Project) -> Option<&'static str> {
    if has_joint_limits(project) {
        return Some("joint limits");
    }
    if project.study.contact_method == crate::model::ContactMethod::Nsc && project.components.iter().any(crate::scope::has_contact) {
        return Some("NSC contact");
    }
    // Wheeled vehicles are not in this list: Chrono::Vehicle couples engine, transmission and driveline
    // by overwriting shaft speeds (ChShaft::SetPosDt) before every step, and the Newton integrators
    // (Euler implicit, HHT, Newmark) remove that mismatch on constraints without a position residual
    // (ChShaftsGearbox, ChShaftBodyRotation) with the velocity prediction at the start of each step.
    // Tracked vehicles: HHT integrates them with the iterative solver of their track contacts (each HHT
    // step starts its Newton iteration from zero multipliers, so the inexact solutions do not accumulate),
    // about eight times slower than the linearized rule. Euler implicit (Newton) and Newmark still diverge
    // on the track contacts (M113: not-a-number within 0.1 s) and stay on the linearized rule.
    if project.study.integrator != crate::model::Integrator::Hht && project.components.iter().any(|c| c.kind == "vehicle_tracked") {
        return Some("a tracked vehicle (Euler implicit and Newmark diverge on the track contacts; HHT works)");
    }
    // Electrostatics parts with conduction are first-order in time (C_r dV/dt + C V = I): the second-order
    // integrators HHT and Newmark do not apply to them
    if matches!(project.study.integrator, crate::model::Integrator::Hht | crate::model::Integrator::Newmark)
        && project.components.iter().any(|c| c.kind == "fe_solid" && matches!(c.params.get("physics"), Some(crate::model::Value::Choice(s)) if s.contains("electro"))) {
        return Some("electrostatics parts (first-order field equation)");
    }
    // Implicit bond-based peridynamics: its compliant bond constraints assume one solve per step for the
    // total impulses with c = 1/h (Chrono ChMatterPeriBBimplicit); the Newton integrators make the bonds rigid
    if project.components.iter().any(|c| c.kind == "peri_solid" && matches!(c.params.get("material"), Some(crate::model::Value::Choice(s)) if s == PERI_MATERIALS[1])) {
        return Some("implicit bond-based peridynamics (its compliant bonds assume one linearized solve per step)");
    }
    // Matrix-free peridynamics (explicit bond-based, state-based linear elastic, springs, liquid):
    // none of these models assemble K/R tangent stiffness matrices, so multi-iteration EulerImplicit
    // reduces to undamped Picard iteration with contraction factor (h·ω_max)², which diverges for
    // h·ω_max > 1 even inside the single-step CFL bound h·ω_max < 2.
    if project.study.integrator == crate::model::Integrator::EulerImplicit
        && project.components.iter().any(|c| {
            c.kind == "peri_solid"
                && !matches!(c.params.get("material"), Some(crate::model::Value::Choice(s)) if s == PERI_MATERIALS[1])
        })
    {
        return Some("matrix-free peridynamics (no tangent stiffness matrix; Euler implicit Picard iteration diverges)");
    }
    None
}

fn joint_limited(c: &crate::model::Component) -> bool {
    c.kind == "clearance_joint"
        || (matches!(c.kind.as_str(), "revolute" | "prismatic") && matches!(c.params.get("limits"), Some(crate::model::Value::Bool(true))))
}

/// Whether the project can run on a Chrono::Multicore system: Ok(number of colliding bodies) or
/// the reason it cannot.
pub fn multicore_compatible(project: &Project) -> Result<usize, String> {
    if project.study.kind != crate::model::StudyKind::Transient {
        return Err("Chrono::Multicore only integrates transient studies".into());
    }
    let mut colliders = 0usize;
    for c in &project.components {
        if !MULTICORE_KINDS.contains(&c.kind.as_str()) {
            let n = library::def(&c.kind).map(|d| d.name).unwrap_or(c.kind.as_str());
            return Err(format!("{} ({n}) is not supported by Chrono::Multicore (rigid bodies, contact, kinematic joints and speed motors only)", c.name));
        }
        let choice = |k: &str| match c.params.get(k) {
            Some(crate::model::Value::Choice(s)) => s.clone(),
            _ => library::def(&c.kind).and_then(|d| d.param(k)).map(|p| p.default.display()).unwrap_or_default(),
        };
        if matches!(c.kind.as_str(), "motor_rot" | "motor_lin") && choice("mode") != "Speed" {
            return Err(format!("{}: Chrono::Multicore drives motors in speed mode only", c.name));
        }
        if joint_limited(c) {
            return Err(format!("{}: Chrono::Multicore does not enforce joint limits", c.name));
        }
        match c.kind.as_str() {
            "floor" | "heightfield" => colliders += 1,
            "body" if matches!(c.params.get("collide"), Some(crate::model::Value::Bool(true))) => colliders += 1,
            "granular" => {
                let num = |k: &str, d: f64| match c.params.get(k) {
                    Some(crate::model::Value::Num(v)) => *v,
                    _ => d,
                };
                let layers = match c.params.get("layers") {
                    Some(crate::model::Value::Int(i)) => (*i).max(0) as usize,
                    _ => 8,
                };
                let (lo, hi, outcome) = geom_fill_bounds(project, c, 0, [-0.2, -0.2, 0.0], [0.2, 0.2, 0.4])
                    .unwrap_or(([-0.2, -0.2, 0.0], [0.2, 0.2, 0.4], None));
                let mut centers = granular_centers(lo, hi, num("radius", 0.02), layers, 1);
                if let Some(ref o) = outcome {
                    filter_centers_by_geom(&mut centers, &o.regions_3d);
                }
                colliders += centers.len();
            }
            _ => {}
        }
    }
    Ok(colliders)
}

/// Minimum number of colliding bodies for which `MulticoreMode::Auto` picks Chrono::Multicore.
pub const MULTICORE_AUTO_BODIES: usize = 64;

/// Whether a project requires a live Chrono C++ system (`Sim::new_ex`).
///
/// Conservative allowlist: returns `false` only when the study kind does not require a Chrono
/// mechanical/eigen/buckling/arc-length solve, every component belongs to a verified non-Chrono
/// subsystem (circuits, lumped thermal/DELPHI/S2S, control/PLC/life, gas, hydraulics,
/// refrigeration, magnetics, acoustics/WBM, thermal ROM, pure CFD/SPH/MPM, or standalone
/// analyses), and no connection couples a mechanical, shaft, or vehicle interface.
pub fn needs_chrono(project: &Project) -> bool {
    use crate::model::{StaticContinuation, StudyKind};
    match project.study.kind {
        StudyKind::Modal | StudyKind::Buckling => return true,
        StudyKind::Static if project.study.static_continuation == StaticContinuation::ArcLength => return true,
        _ => {}
    }
    if project.components.is_empty() {
        return false;
    }
    let is_non_chrono_kind = |k: &str| -> bool {
        crate::circuit::is_circuit(k)
            || (crate::thermal_net::is_thermal(k) && k != "th_pump")
            || crate::delphi_dc::is_delphi(k)
            || crate::radiation::is_s2s(k)
            || crate::control::is_control(k)
            || crate::control_blocks::is_block_kind(k)
            || crate::plc::is_plc(k)
            || crate::life::is_life(k)
            || crate::gas::is_gas(k)
            || crate::hyd::is_hyd(k)
            || crate::refrig::is_refrig(k)
            || crate::mag::is_magnetic(k)
            || crate::wbm_link::is_wbm(k)
            || crate::wbm_link::is_acoustic(k)
            || crate::acoustics1d::is_acoustics1d(k)
            || crate::pde::vibroacoustic_cavity::is_cavity(k)
            || crate::rom::couple::is_rom_thermal(k)
            || crate::chem::is_chem(k)
            || crate::cfd::is_cfd(k)
            || crate::sph::is_sph(k)
            || crate::mpm::is_mpm(k)
            || crate::pde::field2d::is_pde(k)
            || crate::pde::fvm::model::is_fvm(k)
            || crate::pde::fvm::twofluid_model::is_twofluid(k)
            || crate::pde::solid::model::is_solid(k)
            || crate::pde::rf_topopt_comps::is_rf_topopt(k)
            || crate::topopt::comps::is_topopt_comp(k)
            || crate::electrochem::comps::is_echem(k)
            || crate::mhd::comps::is_mhd(k)
            || crate::soft::cavity_link::is_soft(k)
            || crate::am::is_am(k)
    };
    for c in &project.components {
        if c.sub.is_some() || !is_non_chrono_kind(&c.kind) {
            return true;
        }
    }
    // Even if every component belongs to a non-Chrono family, wiring two shaft/mech/vehicle
    // interfaces together (e.g. `el_dc_motor:shaft` <-> `hyd_pump:shaft` without an explicit
    // `shaft` component) causes assembly to create an implicit Chrono `ChShaft` or frame.
    let mut iface_domain: HashMap<(u32, String), Domain> = HashMap::new();
    for c in &project.components {
        for p in library::interfaces_of(c) {
            iface_domain.insert((c.id, p.name), p.domain);
        }
    }
    for con in &project.connections {
        let da = iface_domain.get(&(con.a.comp, con.a.interface.clone()));
        let db = iface_domain.get(&(con.b.comp, con.b.interface.clone()));
        if matches!(da, Some(Domain::Mech | Domain::Shaft | Domain::Vehicle))
            || matches!(db, Some(Domain::Mech | Domain::Shaft | Domain::Vehicle))
        {
            return true;
        }
    }
    false
}

/// Whether the project runs on a Chrono::Multicore system (study setting, compatibility, build).
pub fn use_multicore(project: &Project) -> bool {
    use crate::model::MulticoreMode;
    if project.study.multicore == MulticoreMode::Off || !needs_chrono(project) {
        return false;
    }
    if !crate::chrono::multicore_available() {
        return false;
    }
    match (project.study.multicore, multicore_compatible(project)) {
        (MulticoreMode::Off, _) | (_, Err(_)) => false,
        (MulticoreMode::On, Ok(_)) => true,
        (MulticoreMode::Auto, Ok(n)) => n >= MULTICORE_AUTO_BODIES,
    }
}

/// True when curved collision shapes can touch the boxes of the model (a collide-enabled body that is not a box, FE contact
/// surfaces, particles, vehicles): slender boxes then collide as compounds of short segments (single-precision GJK against
/// curved shapes loses accuracy on long shapes; box-box contact is exact at any aspect ratio and needs no split).
fn curved_contacts(project: &Project, case: usize) -> bool {
    project.components.iter().any(|c| match c.kind.as_str() {
        "heightfield" => true,
        "body" => {
            let on = matches!(c.params.get("collide"), Some(Value::Bool(true)));
            let builtin_curved = matches!(c.params.get("shape"), Some(Value::Choice(s)) if matches!(s.as_str(), "Capsule" | "Cone"));
            on && (builtin_curved || (c.geom.is_some() && !is_single_origin_box(project, c, case)))
        }
        "particle_cloud" | "granular" | "peri_solid" => true,
        k if crate::vehicle::is_vehicle(k) => true,
        k if k.starts_with("fe_") => matches!(c.params.get("contact"), Some(Value::Choice(s)) if s != "None"),
        _ => false,
    })
}

/// Selects Chrono's OpenMP thread count from estimated mechanical complexity and the active case
/// [`crate::run::thread_budget`], eliminating OpenMP fork-join barrier thrash on small rigid/shaft
/// systems while never oversubscribing outer-parallel studies (multi-case, Opt, MC).
///
/// * Explicit `project.study.threads > 0` always overrides automatic sizing (capped to `budget`).
/// * Chrono::Multicore uses one thread per 250 colliding bodies in `2..=8` (capped to `budget`).
/// * Standard Chrono systems without FEA/peridynamics/DEM clouds scale with body/DOF complexity:
///   - `n_bodies < 8 && est_dofs < 60`: 1 thread;
///   - `est_dofs < 250`: `budget.min(2)` threads;
///   - otherwise: full `budget`.
fn auto_chrono_threads(project: &Project, multicore: bool, budget: usize) -> usize {
    let budget = budget.max(1);
    if project.study.threads > 0 {
        return project.study.threads.min(budget).max(1);
    }
    if multicore {
        return (multicore_compatible(project).unwrap_or(0) / 250).clamp(2, 8).min(budget).max(1);
    }
    let mut has_fe = false;
    let mut has_dem = false;
    let mut n_bodies: usize = 0;
    let mut est_dofs: usize = 0;
    for c in &project.components {
        if c.sub.is_some() {
            est_dofs = est_dofs.saturating_add(250);
            continue;
        }
        let k = c.kind.as_str();
        if k.starts_with("fe_") || k == "peri_solid" {
            has_fe = true;
        } else if matches!(k, "granular" | "particle_cloud") {
            has_dem = true;
        } else if k == "vehicle_tracked" {
            n_bodies = n_bodies.saturating_add(120);
            est_dofs = est_dofs.saturating_add(720);
        } else if crate::vehicle::is_vehicle(k) {
            n_bodies = n_bodies.saturating_add(24);
            est_dofs = est_dofs.saturating_add(144);
        } else if matches!(k, "body" | "hydro_body") {
            n_bodies = n_bodies.saturating_add(1);
            est_dofs = est_dofs.saturating_add(6);
        } else if k == "shaft" {
            est_dofs = est_dofs.saturating_add(1);
        }
    }
    if !has_fe && !has_dem && n_bodies < 8 && est_dofs < 60 {
        1
    } else if !has_fe && !has_dem && est_dofs < 250 {
        budget.min(2).max(1)
    } else {
        budget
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

/// Returns the linear solver recommended for a real-time fast run of `project`.
///
/// Selects [`LinearSolver::PardisoMkl`] (backed by Apple Accelerate `LDL^T`/`LU` on macOS) when
/// available and when `project` contains at least one FEA part (`fe_line`, `fe_shell`, `fe_solid`),
/// uses a default direct solver (`SparseLU` or `SparseQR`), has no active topopt, and requires no
/// VI / NSC contact solver (`clutch`, `brake`, `freewheel`, `peri_solid`, or NSC contact).
/// Otherwise preserves `project.study.effective_solver()`.
pub fn recommended_rt_fe_solver(project: &Project) -> LinearSolver {
    let base = project.study.effective_solver();
    if !LinearSolver::PardisoMkl.available()
        || crate::topopt::map_extract::has_any_topopt_comp(project)
        || !matches!(base, LinearSolver::SparseLU | LinearSolver::SparseQR)
    {
        return base;
    }
    let has_fe = project
        .components
        .iter()
        .any(|c| matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid"));
    if !has_fe {
        return base;
    }
    let has_vi = project.components.iter().any(|c| {
        matches!(
            c.kind.as_str(),
            "clutch" | "brake" | "freewheel" | "peri_solid"
        )
    });
    let has_nsc_contact = project.study.contact_method == ContactMethod::Nsc
        && project.components.iter().any(crate::scope::has_contact);
    if has_vi || has_nsc_contact {
        base
    } else {
        LinearSolver::PardisoMkl
    }
}

/// Returns `true` if `project` contains any linear 6-DOF structural beam/shell FE part
/// (`fe_line` or `fe_shell`, element code `0..=3 | 20`) with a bound Geometry Asset and at least
/// one interface connection that is currently unreduced (`reduce == false`), contact-free, and
/// non-plastic — meaning Craig-Bampton modal reduction is safe to enable in real-time fast profiles.
pub fn has_unreduced_linear_fea(project: &Project) -> bool {
    for comp in &project.components {
        if !matches!(comp.kind.as_str(), "fe_line" | "fe_shell") || comp.geom.is_none() {
            continue;
        }
        let connected = project
            .connections
            .iter()
            .any(|c| c.a.comp == comp.id || c.b.comp == comp.id);
        if !connected {
            continue;
        }
        let p = P { comp, project, case: 0 };
        if matches!(p.get_opt("reduce"), Some(Value::Bool(true))) {
            continue;
        }
        if matches!(p.get_opt("contact"), Some(Value::Choice(ref s)) if s != "None" && !s.is_empty()) {
            continue;
        }
        let Some(Value::Choice(elem_label)) = p.get_opt("element") else {
            continue;
        };
        let Some(info) = fe::elem_info(&elem_label) else {
            continue;
        };
        if !matches!(info.code, 0..=3 | 20) {
            continue;
        }
        if comp.kind == "fe_line" {
            if matches!(p.get_opt("plastic"), Some(Value::Bool(true))) {
                continue;
            }
            if matches!(p.get_opt("vel"), Some(Value::Vec3(v)) if v != [0.0; 3]) {
                continue;
            }
        }
        return true;
    }
    false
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

fn assemble_impl(
    project: &Project,
    case: usize,
    interactive: bool,
    cancel: Option<&AtomicBool>,
    opts: AssemblyOptions,
) -> Result<Built, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(crate::run::STOPPED.into());
    }
    let use_chrono = needs_chrono(project);
    // One Chrono assembly at a time (see run::assembly_lock): Chrono keeps the default collision envelope and margin as
    // process-wide values that every system constructor resets and every new collision shape reads, so two models
    // assembled at the same time (cases or tests running in parallel threads) could take each other's settings.
    let _one_at_a_time = use_chrono.then(crate::run::assembly_lock::enter);
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(crate::run::STOPPED.into());
    }
    let mut init_log: Option<String> = None;
    let sim = if use_chrono {
        let nsc = project.study.contact_method == crate::model::ContactMethod::Nsc;
        let multicore = use_multicore(project);
        let budget = crate::run::thread_budget();
        let threads = auto_chrono_threads(project, multicore, budget);
        let mut sim = Sim::new_ex(nsc, multicore, threads)?;
        // Store collision envelope and margin per-Sim (not in Chrono's global defaults) so concurrent assemblies
        // cannot overwrite each other's settings.
        sim.set_collision_envelope(project.study.collision_envelope, project.study.collision_margin);
        sim.set_collision_split(curved_contacts(project, case));
        if project.study.newmark_gamma.is_some() || project.study.newmark_beta.is_some() {
            let g = project.study.newmark_gamma.unwrap_or(0.6);
            let b = project.study.newmark_beta.unwrap_or_else(|| {
                if project.study.newmark_gamma.is_some() {
                    0.25 * (g + 0.5).powi(2)
                } else {
                    0.32
                }
            });
            sim.set_newmark_params(g, b);
        }
        if multicore {
            // SMC: no envelope; NSC: a small one so contacts are found before they penetrate
            let env = if project.study.collision_envelope > 0.0 { project.study.collision_envelope } else if nsc { 0.005 } else { 0.0 };
            sim.set_multicore_envelope(env);
        }
        sim.set_gravity(project.study.gravity);
        let solver = if opts.rt_auto_accel_solver {
            recommended_rt_fe_solver(project)
        } else {
            project.study.effective_solver()
        };
        sim.set_solver(solver.code());
        init_log = Some(if multicore {
            format!("Chrono::Multicore system ({}), {threads} OpenMP threads", if nsc { "ChSystemMulticoreNSC" } else { "ChSystemMulticoreSMC" })
        } else {
            format!("Chrono system {} with {threads} OpenMP threads", if nsc { "ChSystemNSC" } else { "ChSystemSMC" })
        });
        sim
    } else {
        Sim::inert()
    };
    let mut cx = Ctx {
        sim,
        channels: vec![],
        visuals: vec![],
        arrows: vec![],
        clouds: vec![],
        terrains: vec![],
        vehicle_viz: vec![],
        log: vec![],
        fn_cache: HashMap::new(),
        driven: HashMap::new(),
        ground_shaft: None,
        frame_interfaces: HashMap::new(),
        reaction_shafts: HashMap::new(),
        reaction_shafts_trans: HashMap::new(),
        max_body: -1,
        mp_solids: vec![],
        stress_parts: vec![],
        modal_node_ranges: vec![],
        plastic_parts: vec![],
        beam_parts: vec![],
        has_field: false,
        electro: vec![],
        electro_posts: vec![],
        pts: vec![],
        body_half: HashMap::new(),
        body_shape: HashMap::new(),
        body_iface_anchors: HashMap::new(),
        connector_anchors: HashMap::new(),
        aux: HashMap::new(),
        resolved: vec![],
        analyses: vec![],
        vehicles: vec![],
        interactive,
        live_vehicles: vec![],
        live_controls: vec![],
        shared_fe_meshes: HashMap::new(),
        has_real_mech_items: false,
        opts,
    };
    let mut targets: HashMap<(u32, String), Target> = HashMap::new();
    if let Some(msg) = init_log {
        cx.log.push(msg);
    }

    // ------------------------------------------------------------------ pass 1: owners
    for comp in &project.components {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(crate::run::STOPPED.into());
        }
        let Some(def) = library::def(&comp.kind) else {
            return Err(format!("{}: unknown component type '{}'", comp.name, comp.kind));
        };
        let p = P { comp, project, case };
        let name = comp.name.as_str();
        let mut out: Vec<(String, Target)> = vec![];
        match def.kind {
            "shaft" => {
                let id = cx.sim.shaft_add(p.num("inertia")?, p.num("angle0")?, p.num("speed0")?, false)?;
                cx.has_real_mech_items = true;
                out.push(("shaft".into(), Target::Shaft(id)));
                cx.ch(name, "angle", "rad", Probe::Shaft(id, 0));
                cx.ch(name, "speed", "rad/s", Probe::Shaft(id, 1));
                cx.ch(name, "speed (rpm)", "rpm", Probe::Shaft(id, 3));
                cx.ch(name, "acceleration", "rad/s²", Probe::Shaft(id, 2));
            }
            "shaft_ground" => {
                out.push(("shaft".into(), Target::ShaftGround));
                // torque the ground shaft exerts on the drive train (reaction of the couplings wired to it)
                let g = cx.ground_shaft()?;
                let mon = cx.sim.monitor_add(3, g, &[])?;
                cx.ch(name, "reaction torque", "N·m", Probe::Monitor(mon, 0));
            }
            "ground" => out.push(("frame".into(), Target::Ground)),
            "floor" => {
                let (friction, restitution, young, rolling_friction, spinning_friction) = (
                    p.num("friction")?,
                    p.num("restitution")?,
                    p.num("young")?,
                    p.num("rolling_friction")?,
                    p.num("spinning_friction")?,
                );
                let mut spec = BodySpec {
                    fixed: true,
                    collide: true,
                    friction,
                    restitution,
                    young,
                    rolling_friction,
                    spinning_friction,
                    ..Default::default()
                };
                let mut floor_vis: Option<Visual> = None;
                let mut mesh_vis: Option<(Arc<TriSurf>, [f64; 3])> = None;
                let mut extra_ifaces: Vec<(String, ([f64; 3], Option<[f64; 3]>))> = Vec::new();
                let mut asset_iface_names: Vec<String> = Vec::new();

                if let Some(gr) = &comp.geom {
                    let asset = p
                        .project
                        .geometry(gr.asset_id)
                        .ok_or_else(|| format!("{name}: references missing Geometry Asset #{}", gr.asset_id))?;
                    let env = crate::geom::eval::case_env(&p.project.cases, p.case);
                    let mut fast_box = None;
                    if asset.dim == crate::geom::GeomDim::D3
                        && let Some(crate::geom::eval::EvaluatedPrimitive::Box { center, size, rot_deg }) = asset.single_primitive(&env)?
                        && norm(rot_deg) < 1e-12
                    {
                        fast_box = Some((center, size));
                    }
                    let mut preview_opt = None;
                    if let Some((ctr, sz)) = fast_box {
                        spec.shape = 0;
                        spec.dims = sz;
                        spec.pos = ctr;
                        floor_vis = Some(Visual::Floor {
                            height: ctr[2] + 0.5 * sz[2],
                            size: 0.5 * sz[0].max(sz[1]),
                        });
                    } else {
                        let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&p.project.geometries))?;
                        let prev = &outcome.preview;
                        let mut lo = [f64::INFINITY; 3];
                        let mut hi = [f64::NEG_INFINITY; 3];
                        for v in &prev.verts {
                            for k in 0..3 {
                                lo[k] = lo[k].min(v[k]);
                                hi[k] = hi[k].max(v[k]);
                            }
                        }
                        if asset.dim == crate::geom::GeomDim::D2 || prev.tris.is_empty() {
                            if !lo[0].is_finite() {
                                lo = [-5.0, -5.0, -0.2];
                                hi = [5.0, 5.0, 0.0];
                            }
                            let wx = (hi[0] - lo[0]).max(0.1);
                            let wy = (hi[1] - lo[1]).max(0.1);
                            spec.shape = 0;
                            spec.dims = [wx, wy, 0.2];
                            spec.pos = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), hi[2] - 0.1];
                            floor_vis = Some(Visual::Floor {
                                height: hi[2],
                                size: 0.5 * wx.max(wy),
                            });
                        } else {
                            let obj_path = match outcome.brep_obj_path.clone() {
                                Some(path) => path,
                                None => crate::geom::eval::write_cached_obj(&prev.verts, &prev.tris, &prev.face_ids)?,
                            };
                            spec.shape = 5;
                            spec.path = obj_path;
                            spec.dims = [1.0, 0.0, 0.0];
                            spec.pos = [0.0; 3];
                            let ext = prev.verts.iter().flat_map(|q| q.iter()).fold(0.0f64, |m, x| m.max(x.abs()));
                            let surf = Arc::new(TriSurf {
                                verts: prev.verts.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]).collect(),
                                tris: prev.tris.clone(),
                            });
                            mesh_vis = Some((surf, [ext * 0.6, 0.0, 0.0]));
                        }
                        preview_opt = Some(outcome.preview.clone());
                    }
                    for iface in &asset.interfaces {
                        asset_iface_names.push(iface.name.clone());
                        if iface.name != "frame" {
                            if preview_opt.is_none()
                                && iface.selectors.iter().any(|s| matches!(
                                    s,
                                    crate::geom::GeomSelector::CadFace { .. }
                                        | crate::geom::GeomSelector::CadEdge { .. }
                                        | crate::geom::GeomSelector::CadVertex { .. }
                                        | crate::geom::GeomSelector::Plane { .. }
                                        | crate::geom::GeomSelector::All
                                ))
                            {
                                preview_opt = crate::geom::eval::eval_preview(asset, &env, Some(&p.project.geometries)).ok();
                            }
                            if let Some(anc) = resolve_geom_iface_anchor(iface, preview_opt.as_ref()) {
                                let local_anc = sub(anc.0, spec.pos);
                                extra_ifaces.push((iface.name.clone(), (local_anc, anc.1)));
                            }
                        }
                    }
                } else {
                    spec.shape = 0;
                    spec.dims = [10.0, 10.0, 0.2];
                    spec.pos = [0.0, 0.0, -0.1];
                    floor_vis = Some(Visual::Floor { height: 0.0, size: 5.0 });
                }

                let id = cx.sim.body_add(&spec)?;
                cx.note_body(id);
                out.push(("frame".into(), Target::Body(id)));
                for iname in asset_iface_names {
                    if iname != "frame" {
                        out.push((iname, Target::Body(id)));
                    }
                }
                for (iname, anc) in extra_ifaces {
                    cx.body_iface_anchors.insert((comp.id, iname), anc);
                }
                if let Some(fv) = floor_vis {
                    cx.visuals.push(fv);
                } else if let Some((surf, vdims)) = mesh_vis {
                    cx.visuals.push(Visual::Body {
                        id,
                        comp: comp.id,
                        shape: 4,
                        dims: vdims,
                        offset: [0.0; 3],
                        color: [190, 194, 200],
                        name: name.into(),
                        surf: Some(surf),
                    });
                }
                // contact force the bodies resting on the floor exert on it
                for (k, l) in ["x", "y", "z"].iter().enumerate() {
                    cx.ch(name, &format!("contact force {l}"), "N", Probe::BodyExt(id, 3 + k));
                }
                cx.ch(name, "contact force |F|", "N", Probe::BodyExt(id, 20));
            }
            "heightfield" => {
                let preset = p.choice("preset");
                let lx = p.num("lx")?;
                let ly = p.num("ly")?;
                let amp = p.num("amplitude")?;
                let wl = p.num("wavelength")?;
                let pos = p.vec3("pos")?;
                let quat = euler_quat(p.vec3("rot")?);
                let fixed = p.boolean("fixed");
                let mass = p.num("mass")?;
                let swept_radius = p.num("swept_radius")?;
                let (friction, restitution, young, rolling_friction, spinning_friction) = (
                    p.num("friction")?,
                    p.num("restitution")?,
                    p.num("young")?,
                    p.num("rolling_friction")?,
                    p.num("spinning_friction")?,
                );
                let (nx, ny, heights) = if preset == "CSV Grid" {
                    let path = p.text("csv_file");
                    let raw = std::fs::read_to_string(&path).map_err(|e| format!("{name}: cannot read heightfield CSV '{path}': {e}"))?;
                    let mut rows: Vec<Vec<f64>> = Vec::new();
                    for line in raw.lines() {
                        let t = line.trim();
                        if t.is_empty() || t.starts_with('#') {
                            continue;
                        }
                        let vals: Result<Vec<f64>, _> = t.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(|s| s.parse::<f64>()).collect();
                        let row = vals.map_err(|e| format!("{name}: invalid number in heightfield CSV: {e}"))?;
                        if !row.is_empty() {
                            rows.push(row);
                        }
                    }
                    let ny = rows.len();
                    let nx = rows.first().map(|r| r.len()).unwrap_or(0);
                    if nx < 2 || ny < 2 || rows.iter().any(|r| r.len() != nx) {
                        return Err(format!("{name}: CSV grid must be a rectangular matrix with at least 2x2 elevations"));
                    }
                    (nx, ny, rows.into_iter().flatten().collect::<Vec<f64>>())
                } else {
                    let nx = (p.int("nx")?.max(2)) as usize;
                    let ny = (p.int("ny")?.max(2)) as usize;
                    let mut h = Vec::with_capacity(nx * ny);
                    let k = std::f64::consts::TAU / wl.max(1e-9);
                    for iy in 0..ny {
                        let y = -0.5 * ly + ly * (iy as f64) / ((ny - 1) as f64);
                        for ix in 0..nx {
                            let x = -0.5 * lx + lx * (ix as f64) / ((nx - 1) as f64);
                            let z = match preset.as_str() {
                                "Flat" => 0.0,
                                "Sinusoidal" => amp * (k * x).sin() * (k * y).cos(),
                                "Ridged" => amp * (1.0 - (k * x).sin().abs()) * (1.0 - (k * y).sin().abs()),
                                "Bowl" => {
                                    let rx = (2.0 * x / lx).clamp(-1.0, 1.0);
                                    let ry = (2.0 * y / ly).clamp(-1.0, 1.0);
                                    amp * (rx * rx + ry * ry)
                                }
                                "Ramp" => amp * (x / lx + 0.5),
                                _ => 0.0,
                            };
                            h.push(z);
                        }
                    }
                    (nx, ny, h)
                };
                let id = cx.sim.body_add_heightfield(&crate::chrono::HeightfieldSpec {
                    nx, ny, lx, ly, heights: heights.clone(), pos, quat, fixed, mass, swept_radius,
                    friction, restitution, young, rolling_friction, spinning_friction,
                }).map_err(|e| format!("{name}: {e}"))?;
                cx.note_body(id);
                out.push(("frame".into(), Target::Body(id)));
                let mut verts = Vec::with_capacity(nx * ny);
                for iy in 0..ny {
                    let y = -0.5 * ly + ly * (iy as f64) / ((ny - 1) as f64);
                    for ix in 0..nx {
                        let x = -0.5 * lx + lx * (ix as f64) / ((nx - 1) as f64);
                        verts.push([x as f32, y as f32, heights[iy * nx + ix] as f32]);
                    }
                }
                let mut tris = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
                for iy in 0..(ny - 1) {
                    for ix in 0..(nx - 1) {
                        let v00 = (iy * nx + ix) as u32;
                        let v10 = v00 + 1;
                        let v01 = v00 + nx as u32;
                        let v11 = v01 + 1;
                        tris.push([v00, v10, v11]);
                        tris.push([v00, v11, v01]);
                    }
                }
                let surf = Arc::new(TriSurf { verts, tris });
                let ext = lx.max(ly);
                cx.visuals.push(Visual::Body {
                    id, comp: comp.id, shape: 4, dims: [ext * 0.6, 0.0, 0.0], offset: [0.0; 3],
                    color: [164, 174, 156], name: name.into(), surf: Some(surf),
                });
                for (k, l) in ["x", "y", "z"].iter().enumerate() {
                    cx.ch(name, &format!("contact force {l}"), "N", Probe::BodyExt(id, 3 + k));
                }
                cx.ch(name, "contact force |F|", "N", Probe::BodyExt(id, 20));
                if !fixed {
                    cx.body_channels(name, id);
                }
            }
            "peri_solid" => {
                cx.has_real_mech_items = true;
                let mat = PERI_MATERIALS.iter().position(|m| *m == p.choice("material")).unwrap_or(0) as i32;
                let pos = p.vec3("pos")?;
                let quat = euler_quat(p.vec3("rot")?);
                let mp = [p.num("E")?, p.num("damping")?, p.num("max_stretch")?, p.num("nu")?, p.num("k")?, p.num("r")?, p.num("viscosity")?, p.num("pstiff")?];
                let spacing = p.num("spacing")?;

                let (shape, size, world_pos, world_quat, fix) = if let Some(gr) = &comp.geom {
                    let asset = p
                        .project
                        .geometry(gr.asset_id)
                        .ok_or_else(|| format!("{name}: references missing Geometry Asset #{}", gr.asset_id))?;
                    let env = crate::geom::eval::case_env(&p.project.cases, p.case);
                    let mut outcome_opt: Option<Arc<crate::geom::eval::EvalOutcome>> = None;
                    let (sh, sz, local_c, local_q) = match asset.single_primitive(&env)? {
                        Some(crate::geom::eval::EvaluatedPrimitive::Sphere { center, radius }) => {
                            (1, [radius, 0.0, 0.0], center, [1.0, 0.0, 0.0, 0.0])
                        }
                        Some(crate::geom::eval::EvaluatedPrimitive::Box { center, size, rot_deg }) => {
                            (0, size, center, euler_quat(rot_deg))
                        }
                        _ => {
                            let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&p.project.geometries))?;
                            let (lo, hi) = outcome_bbox(&outcome, [-1.5, -0.75, -1.5], [1.5, 0.75, 1.5]);
                            outcome_opt = Some(outcome);
                            cx.log.push(format!("{name}: Chrono::Peridynamics currently seeds box/sphere domains; using Geometry Asset bounding box"));
                            (0, [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]], scale(add(lo, hi), 0.5), [1.0, 0.0, 0.0, 0.0])
                        }
                    };

                    // Resolve any Fixed Support wired to a Geometry Interface on `peri_solid`
                    let fixed_ifaces: Vec<String> = project
                        .connections
                        .iter()
                        .filter_map(|c| {
                            let (iname, other) = if c.a.comp == comp.id {
                                (c.a.interface.clone(), c.b.comp)
                            } else if c.b.comp == comp.id {
                                (c.b.interface.clone(), c.a.comp)
                            } else {
                                return None;
                            };
                            project.comp(other).filter(|o| o.kind == "fixed_support").map(|_| iname)
                        })
                        .collect();
                    let mut fix_box: Option<([f64; 3], [f64; 3])> = None;
                    for iname in fixed_ifaces {
                        if let Some(iface) = asset.interfaces.iter().find(|i| i.name == iname) {
                            for sel in &iface.selectors {
                                if outcome_opt.is_none() {
                                    outcome_opt = Some(crate::geom::eval::eval_asset_cached(asset, &env, Some(&p.project.geometries))?);
                                }
                                if let Some((slo, shi)) = selector_bbox_local(sel, asset, outcome_opt.as_ref().unwrap(), spacing) {
                                    let (wlo, whi) = transform_aabb(slo, shi, pos, quat);
                                    fix_box = Some(match fix_box {
                                        None => (wlo, whi),
                                        Some((alo, ahi)) => (
                                            [alo[0].min(wlo[0]), alo[1].min(wlo[1]), alo[2].min(wlo[2])],
                                            [ahi[0].max(whi[0]), ahi[1].max(whi[1]), ahi[2].max(whi[2])],
                                        ),
                                    });
                                }
                            }
                        }
                    }
                    (sh, sz, add(pos, qrot(quat, local_c)), qmul(quat, local_q), fix_box)
                } else {
                    (0, [3.0, 1.5, 3.0], pos, quat, None)
                };

                let id = cx.sim.peri_add(mat, &mp, shape, size, world_pos, world_quat, spacing, p.num("density")?, p.num("horizon")?, p.num("collision")?, fix, p.vec3("vel")?, p.num("friction")?, p.num("young")?, p.boolean("gravity"))?;
                let n = cx.sim.peri_nodes(id).len();
                cx.log.push(format!("{name}: {n} peridynamic nodes (spacing {spacing} m)"));
                cx.clouds.push((-(id + 1), n));
                let ext = if shape == 1 { [size[0]; 3] } else { [size[0] / 2.0, size[1] / 2.0, size[2] / 2.0] };
                cx.pts.push([world_pos[0] - ext[0], world_pos[1] - ext[1], world_pos[2] - ext[2]]);
                cx.pts.push([world_pos[0] + ext[0], world_pos[1] + ext[1], world_pos[2] + ext[2]]);
                cx.visuals.push(Visual::Particles { comp: comp.id, cloud: cx.clouds.len() - 1, radius: spacing * 0.45, color: palette(comp.id as usize), name: name.into() });
                for (k, (l, u)) in [("nodes", "-"), ("bonds", "-"), ("broken bonds", "-"), ("mean node speed", "m/s"), ("max. node speed", "m/s"), ("broken bond fraction", "-")].iter().enumerate() {
                    cx.ch(name, l, u, Probe::Peri(id, k));
                }
            }
            "particle_cloud" => {
                let n = p.int("n")?.clamp(1, 100_000) as usize;
                let r = p.num("radius")?;
                if r <= 0.0 {
                    return Err(format!("{name}: the particle radius must be positive"));
                }
                let (lo, hi, outcome) = geom_fill_bounds(project, comp, case, [-0.2, -0.2, 0.3], [0.2, 0.2, 0.8])?;
                let regions = outcome.as_ref().map(|o| o.regions_3d.as_slice()).unwrap_or(&[]);
                let centers = particle_cloud_centers(lo, hi, regions, r, n, p.int("seed")? as u64);
                if centers.is_empty() {
                    return Err(format!("{name}: the fill volume is smaller than one particle (diameter {:.4} m)", 2.0 * r));
                }
                if centers.len() < n {
                    cx.log.push(format!("{name}: placed {} of {n} requested particles (volume fits at most {} non-overlapping spheres of radius {r} m)", centers.len(), centers.len()));
                }
                let cloud = cx.sim.particles_add_positions(&centers, r, p.num("density")?, p.num("friction")?, p.num("young")?, p.num("rolling_friction")?, p.num("spinning_friction")?)?;
                cx.clouds.push((cloud, centers.len()));
                cx.pts.push(lo);
                cx.pts.push(hi);
                cx.visuals.push(Visual::Particles { comp: comp.id, cloud: cx.clouds.len() - 1, radius: r, color: palette(comp.id as usize), name: name.into() });
            }
            "granular" => {
                let r = p.num("radius")?;
                if r <= 0.0 {
                    return Err(format!("{name}: the sphere radius must be positive"));
                }
                let (lo, hi, outcome) = geom_fill_bounds(project, comp, case, [-0.2, -0.2, 0.0], [0.2, 0.2, 0.4])?;
                let (friction, restitution, young) = (p.num("friction")?, p.num("restitution")?, p.num("young")?);
                let (rolling_friction, spinning_friction) = (p.num("rolling_friction")?, p.num("spinning_friction")?);
                let mut centers = granular_centers(lo, hi, r, p.int("layers")?.max(0) as usize, p.int("seed")? as u64);
                if let Some(ref o) = outcome {
                    filter_centers_by_geom(&mut centers, &o.regions_3d);
                }
                if centers.is_empty() {
                    return Err(format!("{name}: the fill volume is smaller than one sphere"));
                }
                if p.boolean("bin") {
                    // floor below the fill box and four walls around it (fixed, contact enabled)
                    let (t, hgt) = (2.0 * r, p.num("bin_height")?.max(hi[2] - lo[2]));
                    let (cx_, cy_) = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]));
                    let (wx, wy) = (hi[0] - lo[0], hi[1] - lo[1]);
                    let walls = [
                        ([cx_, cy_, lo[2] - 0.5 * t], [wx + 2.0 * t, wy + 2.0 * t, t]),
                        ([lo[0] - 0.5 * t, cy_, lo[2] + 0.5 * hgt], [t, wy + 2.0 * t, hgt]),
                        ([hi[0] + 0.5 * t, cy_, lo[2] + 0.5 * hgt], [t, wy + 2.0 * t, hgt]),
                        ([cx_, lo[1] - 0.5 * t, lo[2] + 0.5 * hgt], [wx, t, hgt]),
                        ([cx_, hi[1] + 0.5 * t, lo[2] + 0.5 * hgt], [wx, t, hgt]),
                    ];
                    for (k, (c, d)) in walls.iter().enumerate() {
                        let id = cx.sim.body_add(&BodySpec { shape: 0, dims: *d, pos: *c, fixed: true, collide: true, friction, restitution, young, rolling_friction, spinning_friction, ..Default::default() })?;
                        cx.note_body(id);
                        // the floor is drawn; the walls stay transparent so the bed is visible
                        if k == 0 {
                            cx.visuals.push(Visual::Body { id, comp: comp.id, shape: 0, dims: *d, offset: [0.0; 3], color: [120, 120, 130], name: format!("{name} bin"), surf: None });
                        }
                    }
                }
                let mut ids = Vec::with_capacity(centers.len());
                for c in &centers {
                    let id = cx.sim.body_add(&BodySpec { shape: 1, dims: [r, 0.0, 0.0], pos: *c, density: p.num("density")?, collide: true, friction, restitution, young, rolling_friction, spinning_friction, ..Default::default() })?;
                    cx.note_body(id);
                    cx.visuals.push(Visual::Body { id, comp: comp.id, shape: 1, dims: [r, 0.0, 0.0], offset: [0.0; 3], color: palette(comp.id as usize), name: name.into(), surf: None });
                    ids.push(id);
                }
                cx.pts.push(lo);
                cx.pts.push(hi);
                cx.log.push(format!("{name}: {} spheres", ids.len()));
                let set = Arc::new(ids);
                for (k, (l, u)) in [("bed mean height", "m"), ("bed max. height", "m"), ("max. speed", "m/s"), ("kinetic energy", "J"), ("mean speed", "m/s")].iter().enumerate() {
                    cx.ch(name, l, u, Probe::Bodies(set.clone(), k));
                }
            }
            "conveyor" => {
                cx.has_real_mech_items = true;
                let pos = p.vec3("pos")?;
                let q = euler_quat(p.vec3("rot")?);
                let (lo, hi, _) = geom_fill_bounds(project, comp, case, [-1.0, -0.025, -0.25], [1.0, 0.025, 0.25])?;
                let (lx, ly, lz) = ((hi[0] - lo[0]).max(1e-6), (hi[1] - lo[1]).max(1e-6), (hi[2] - lo[2]).max(1e-6));
                let local_c = scale(add(lo, hi), 0.5);
                let world_pos = add(pos, qrot(q, local_c));
                cx.sim.conveyor_add(world_pos, q, lx, ly, lz, p.num("speed")?, p.num("friction")?)?;
                cx.ch(name, "belt speed", "m/s", Probe::Value(p.num("speed")?));
                // the belt itself is fixed: wiring to it is like wiring to ground
                out.push(("frame".into(), Target::Ground));
                if let Some(gr) = &comp.geom
                    && let Some(asset) = p.project.geometry(gr.asset_id)
                {
                    for iface in &asset.interfaces {
                        if iface.name != "frame" {
                            out.push((iface.name.clone(), Target::Ground));
                        }
                    }
                }
                let id = cx.sim.body_add(&BodySpec { shape: 0, dims: [lx, ly, lz], pos: world_pos, quat: q, fixed: true, ..Default::default() })?;
                cx.note_body(id);
                cx.visuals.push(Visual::Body { id, comp: comp.id, shape: 0, dims: [lx, ly, lz], offset: [0.0; 3], color: [90, 90, 100], name: name.into(), surf: None });
            }
            "body" => {
                let pos = p.vec3("pos")?;
                let quat = euler_quat(p.vec3("rot")?);
                let mass_mode_str = p.choice("mass_mode");
                let mut spec = BodySpec {
                    pos,
                    quat,
                    vel: p.vec3("vel")?,
                    angvel: p.vec3("angvel")?,
                    collide: p.boolean("collide"),
                    friction: p.num("friction")?,
                    restitution: p.num("restitution")?,
                    young: p.num("young")?,
                    rolling_friction: p.num("rolling_friction")?,
                    spinning_friction: p.num("spinning_friction")?,
                    fixed: p.boolean("fixed"),
                    ..Default::default()
                };
                let (mut vshape, mut vdims, mut half): (u8, [f64; 3], [f64; 3]);
                let mut surf = None;
                let mut set_com: Option<[f64; 3]> = None;
                let mut extra_ifaces: Vec<(String, ([f64; 3], Option<[f64; 3]>))> = Vec::new();
                let mut asset_iface_names: Vec<String> = Vec::new();

                let shape_choice = p.choice("shape");
                if matches!(shape_choice.as_str(), "Capsule" | "Cone") && mass_mode_str != "Point mass" {
                    let r = p.num("radius")?;
                    let h = p.num("height")?;
                    let ax = match p.choice("axis").as_str() { "X" => 0.0, "Y" => 1.0, _ => 2.0 };
                    spec.shape = if shape_choice == "Capsule" { 7 } else { 8 };
                    spec.dims = [r, h, ax];
                    spec.mass_mode = match mass_mode_str.as_str() {
                        "Given mass (scaled inertia)" => 1,
                        "Given mass and inertia" | "Given mass, COM and inertia" => 2,
                        _ => 0,
                    };
                    spec.density = p.num("density")?;
                    spec.mass = p.num("mass")?;
                    let i1 = p.vec3("inertia")?;
                    let i2 = p.vec3("inertia_xy")?;
                    spec.inertia = [i1[0], i1[1], i1[2], i2[0], i2[1], i2[2]];
                    let half_len = if spec.shape == 7 { 0.5 * h + r } else { 0.5 * h };
                    half = [r; 3];
                    half[ax as usize] = half_len;
                    surf = Some(Arc::new(tessellate_capsule_or_cone(spec.shape == 7, r, h, ax as usize)));
                    (vshape, vdims) = (4, [r.max(half_len), 0.0, 0.0]);
                } else {
                match comp.geom.as_ref().filter(|_| mass_mode_str != "Point mass") {
                    None => {
                        if comp.geom.is_none() && matches!(mass_mode_str.as_str(), "From density" | "Given mass (scaled inertia)") {
                            return Err(format!("{name}: mass mode '{mass_mode_str}' requires a bound 3D Geometry Asset"));
                        }
                        spec.shape = 6;
                        spec.mass_mode = 2;
                        spec.mass = p.num("mass")?;
                        if mass_mode_str == "Point mass" {
                            spec.inertia = [1e-3, 1e-3, 1e-3, 0.0, 0.0, 0.0];
                        } else {
                            let i1 = p.vec3("inertia")?;
                            let i2 = p.vec3("inertia_xy")?;
                            spec.inertia = [i1[0], i1[1], i1[2], i2[0], i2[1], i2[2]];
                        }
                        (vshape, vdims, half) = (5, [0.02, 0.0, 0.0], [0.0; 3]);
                        if let Some(gr) = &comp.geom
                            && let Some(asset) = p.project.geometry(gr.asset_id)
                        {
                            for iface in &asset.interfaces {
                                asset_iface_names.push(iface.name.clone());
                            }
                        }
                    }
                    Some(gr) => {
                        let asset = p
                        .project
                        .geometry(gr.asset_id)
                        .ok_or_else(|| format!("{name}: references missing Geometry Asset #{}", gr.asset_id))?;
                    if asset.dim != crate::geom::GeomDim::D3 {
                        return Err(format!("{name}: Geometry Asset '{}' must be 3D", asset.name));
                    }
                    let env = crate::geom::eval::case_env(&p.project.cases, p.case);
                    if !asset.features.iter().any(|f| f.enabled) {
                        return Err(format!("{name}: Geometry Asset '{}' has no enabled features", asset.name));
                    }

                    let custom_com = if mass_mode_str == "Given mass, COM and inertia" {
                        Some(p.vec3("com")?)
                    } else {
                        None
                    };
                    let allow_primitive = custom_com.is_none_or(|c| norm(c) < 1e-12);
                    let mut matched_primitive = false;
                    let mut preview_opt: Option<crate::geom::PreviewMesh> = None;
                    (vshape, vdims, half) = (0, [0.0; 3], [0.0; 3]);

                    if allow_primitive
                        && let Some(prim) = asset.single_primitive(&env)?
                    {
                        match prim {
                            crate::geom::eval::EvaluatedPrimitive::PointsCsv { path } => {
                                let pts = fe::io::read_points(&path)?;
                                let mut h = [0.0f64; 3];
                                for q in &pts {
                                    for k in 0..3 {
                                        h[k] = h[k].max(q[k].abs());
                                    }
                                }
                                let ext = h[0].max(h[1]).max(h[2]);
                                spec.shape = 4;
                                spec.pts = pts.into_iter().flat_map(|q| q).collect();
                                (vshape, vdims, half) = (1, [ext * 0.6, 0.0, 0.0], h);
                                matched_primitive = true;
                            }
                            crate::geom::eval::EvaluatedPrimitive::Box { center, size, rot_deg } => {
                                if norm(center) < 1e-12 && norm(rot_deg) < 1e-12 {
                                    spec.shape = 0;
                                    spec.dims = size;
                                    (vshape, vdims, half) = (0, size, scale(size, 0.5));
                                    matched_primitive = true;
                                }
                            }
                            crate::geom::eval::EvaluatedPrimitive::Sphere { center, radius } => {
                                if norm(center) < 1e-12 {
                                    spec.shape = 1;
                                    spec.dims = [radius, 0.0, 0.0];
                                    (vshape, vdims, half) = (1, [radius, 0.0, 0.0], [radius; 3]);
                                    matched_primitive = true;
                                }
                            }
                            crate::geom::eval::EvaluatedPrimitive::Cylinder { a, b, radius } => {
                                let mid = scale(add(a, b), 0.5);
                                let d = sub(b, a);
                                let len = norm(d);
                                if norm(mid) < 1e-12 && len > 1e-12 {
                                    let ax = if (d[0].abs() / len) > 1.0 - 1e-9 {
                                        Some(0.0)
                                    } else if (d[1].abs() / len) > 1.0 - 1e-9 {
                                        Some(1.0)
                                    } else if (d[2].abs() / len) > 1.0 - 1e-9 {
                                        Some(2.0)
                                    } else {
                                        None
                                    };
                                    if let Some(ax) = ax {
                                        spec.shape = 2;
                                        spec.dims = [radius, len, ax];
                                        let mut h = [radius; 3];
                                        h[ax as usize] = 0.5 * len;
                                        (vshape, vdims, half) = (2, [radius, len, ax], h);
                                        matched_primitive = true;
                                    }
                                }
                            }
                            crate::geom::eval::EvaluatedPrimitive::Ellipsoid { center, semi, rot_deg } => {
                                if norm(center) < 1e-12 && norm(rot_deg) < 1e-12 {
                                    spec.shape = 3;
                                    spec.dims = semi;
                                    (vshape, vdims, half) = (3, semi, semi);
                                    matched_primitive = true;
                                }
                            }
                            _ => {}
                        }
                    }

                    if matched_primitive {
                        spec.mass_mode = match mass_mode_str.as_str() {
                            "Given mass (scaled inertia)" => 1,
                            "Given mass and inertia" | "Given mass, COM and inertia" => 2,
                            _ => 0,
                        };
                        spec.density = p.num("density")?;
                        spec.mass = p.num("mass")?;
                        let i1 = p.vec3("inertia")?;
                        let i2 = p.vec3("inertia_xy")?;
                        spec.inertia = [i1[0], i1[1], i1[2], i2[0], i2[1], i2[2]];
                    } else {
                        let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&p.project.geometries))?;
                        let prev = &outcome.preview;
                        if prev.verts.is_empty() || prev.tris.is_empty() {
                            return Err(format!("{name}: Geometry Asset '{}' produced an empty surface mesh", asset.name));
                        }
                        let derived_unit_mp = if !spec.collide && mass_mode_str == "Given mass (scaled inertia)" {
                            crate::geom::sync::derive_mass_props(prev, 1.0)
                        } else {
                            None
                        };
                        let needs_chrono_obj = spec.collide
                            || (!spec.fixed
                                && match mass_mode_str.as_str() {
                                    "Given mass and inertia" | "Given mass, COM and inertia" => false,
                                    "Given mass (scaled inertia)" => derived_unit_mp.is_none(),
                                    _ => true,
                                });
                        let obj_path = if needs_chrono_obj {
                            match outcome.brep_obj_path.clone() {
                                Some(path) => path,
                                None => crate::geom::eval::write_cached_obj(&prev.verts, &prev.tris, &prev.face_ids)?,
                            }
                        } else {
                            String::new()
                        };
                        spec.shape = 5;
                        spec.path = obj_path;
                        spec.dims = [1.0, 0.0, 0.0];
                        let mut h = [0.0f64; 3];
                        for q in &prev.verts {
                            for k in 0..3 {
                                h[k] = h[k].max(q[k].abs());
                            }
                        }
                        let ext = h[0].max(h[1]).max(h[2]);
                        surf = Some(Arc::new(TriSurf {
                            verts: prev.verts.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]).collect(),
                            tris: prev.tris.clone(),
                        }));
                        (vshape, vdims, half) = (4, [ext * 0.6, 0.0, 0.0], h);

                        spec.density = p.num("density")?;
                        spec.mass = p.num("mass")?;
                        let i1 = p.vec3("inertia")?;
                        let i2 = p.vec3("inertia_xy")?;
                        spec.inertia = [i1[0], i1[1], i1[2], i2[0], i2[1], i2[2]];
                        match mass_mode_str.as_str() {
                            "Given mass (scaled inertia)" => {
                                if let Some(mp) = crate::geom::sync::derive_mass_props(prev, 1.0) {
                                    let sc = spec.mass / mp.volume;
                                    spec.mass_mode = 2;
                                    spec.inertia = mp.inertia.map(|v| v * sc);
                                    set_com = Some(mp.centroid);
                                } else {
                                    spec.mass_mode = 1;
                                }
                            }
                            "Given mass and inertia" => {
                                spec.mass_mode = 2;
                                // center of mass at the centroid of the asset, inertia axes parallel to the reference
                                // frame (not the principal axes the mesh body computes)
                                set_com = Some(crate::geom::sync::derive_mass_props(prev, 1.0).map(|mp| mp.centroid).unwrap_or([0.0; 3]));
                            }
                            "Given mass, COM and inertia" => {
                                spec.mass_mode = 3;
                                set_com = custom_com;
                            }
                            _ => {
                                if let Some(mp) = crate::geom::sync::derive_mass_props(prev, spec.density) {
                                    spec.mass_mode = 2;
                                    spec.mass = mp.mass;
                                    spec.inertia = mp.inertia;
                                    set_com = Some(mp.centroid);
                                } else {
                                    spec.mass_mode = 0;
                                }
                            }
                        }
                        preview_opt = Some(outcome.preview.clone());
                    }

                    for iface in &asset.interfaces {
                        asset_iface_names.push(iface.name.clone());
                        if iface.name != "frame" {
                            if preview_opt.is_none()
                                && iface.selectors.iter().any(|s| matches!(
                                    s,
                                    crate::geom::GeomSelector::CadFace { .. }
                                        | crate::geom::GeomSelector::CadEdge { .. }
                                        | crate::geom::GeomSelector::CadVertex { .. }
                                        | crate::geom::GeomSelector::Plane { .. }
                                        | crate::geom::GeomSelector::All
                                ))
                            {
                                preview_opt = crate::geom::eval::eval_preview(asset, &env, Some(&p.project.geometries)).ok();
                            }
                            if let Some(anc) = resolve_geom_iface_anchor(iface, preview_opt.as_ref()) {
                                extra_ifaces.push((iface.name.clone(), anc));
                            }
                        }
                    }
                    }
                }
                }

                let id = cx.sim.body_add(&spec).map_err(|e| format!("{name}: {e}"))?;
                if let Some(com) = set_com
                    && spec.shape == 5
                {
                    cx.sim.body_set_com(id, com).map_err(|e| format!("{name}: {e}"))?;
                }
                cx.note_body(id);
                cx.pts.push(pos);
                cx.body_half.insert(id, half);
                cx.body_shape.insert(id, (vshape, vdims));
                out.push(("frame".into(), Target::Body(id)));
                for iname in asset_iface_names {
                    if iname != "frame" {
                        out.push((iname, Target::Body(id)));
                    }
                }
                for (iname, anc) in extra_ifaces {
                    cx.body_iface_anchors.insert((comp.id, iname), anc);
                }
                let color = comp
                    .material
                    .as_deref()
                    .and_then(|mid| crate::materials::find_material(&p.project.materials, mid))
                    .map(|m| [m.color[0], m.color[1], m.color[2]])
                    .unwrap_or_else(|| palette(comp.id as usize));
                cx.visuals.push(Visual::Body { id, comp: comp.id, shape: vshape, dims: vdims, offset: [0.0; 3], color, name: name.into(), surf });
                cx.body_channels(name, id);
            }
            "fe_line" | "fe_shell" | "fe_solid" => {
                // Hybrid AM/welding models (e.g. FabKit rigid fixtures + weld_process/am_lpbf/am_quench):
                // skip Chrono FE assembly for the workpiece solved by the dedicated AM solver.
                if crate::validate::analysis_map::is_wired_to_am_analysis(project, comp.id) {
                    continue;
                }
                out = fe_part(&mut cx, comp, &p, cancel).map_err(|e| {
                    if e == crate::run::STOPPED { e } else { format!("{name}: {e}") }
                })?;
            }
            k if crate::vehicle::is_vehicle(k) => {
                out = crate::vehicle::build_vehicle(&mut cx, comp, &p).map_err(|e| format!("{name}: {e}"))?;
            }
            _ => {}
        }
        for (interface, t) in out {
            targets.insert((comp.id, interface), t);
        }
    }

    // ------------------------------------------------------------------ resolve network
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(crate::run::STOPPED.into());
    }
    let mut all_interfaces: Vec<(u32, String, Domain)> = vec![];
    for c in &project.components {
        for p in library::interfaces_of(c) {
            all_interfaces.push((c.id, p.name.clone(), p.domain));
        }
    }
    let index: HashMap<(u32, String), usize> = all_interfaces.iter().enumerate().map(|(i, k)| ((k.0, k.1.clone()), i)).collect();
    let mut parent: Vec<usize> = (0..all_interfaces.len()).collect();
    fn find(p: &mut [usize], i: usize) -> usize {
        let mut r = i;
        while p[r] != r {
            r = p[r];
        }
        let mut j = i;
        while p[j] != r {
            let n = p[j];
            p[j] = r;
            j = n;
        }
        r
    }
    let plabel = |k: &(u32, String, Domain)| project.comp(k.0).map(|c| format!("{}:{}", c.name, k.1)).unwrap_or_default();
    for con in &project.connections {
        let (Some(&ia), Some(&ib)) = (index.get(&(con.a.comp, con.a.interface.clone())), index.get(&(con.b.comp, con.b.interface.clone()))) else {
            cx.log.push(format!("ignored a connection to a missing interface ({} / {})", con.a.interface, con.b.interface));
            continue;
        };
        if all_interfaces[ia].2 != all_interfaces[ib].2 {
            // heat interfaces wired to painted FE surfaces are coupled by the thermal network
            if all_interfaces[ia].2 == Domain::Heat || all_interfaces[ib].2 == Domain::Heat {
                continue;
            }
            return Err(format!("connection {} ↔ {} joins incompatible domains", plabel(&all_interfaces[ia]), plabel(&all_interfaces[ib])));
        }
        let (ra, rb) = (find(&mut parent, ia), find(&mut parent, ib));
        parent[ra] = rb;
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..all_interfaces.len() {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    let mut refs: HashMap<(u32, String), Ref> = HashMap::new();
    let mut group_list: Vec<Vec<usize>> = groups.into_values().collect();
    group_list.sort();
    let key = |i: usize| (all_interfaces[i].0, all_interfaces[i].1.clone());
    for g in group_list {
        let dom = all_interfaces[g[0]].2;
        let owners: Vec<(usize, Target)> = g.iter().filter_map(|i| targets.get(&key(*i)).cloned().map(|t| (*i, t))).collect();
        let connectors: Vec<usize> = g.iter().copied().filter(|i| !targets.contains_key(&key(*i))).collect();
        let label = |i: usize| plabel(&all_interfaces[i]);
        match dom {
            // acoustic models are not Chrono items: they are read by the WBM analysis
            Domain::Acoustic | Domain::Electric | Domain::Magnetic | Domain::Signal | Domain::Heat | Domain::Gas | Domain::Fluid | Domain::Refrigerant | Domain::Valvetrain | Domain::Liquid | Domain::Duct => {}
            Domain::Mech => {
                let primary = owners
                    .iter()
                    .find(|(_, t)| matches!(t, Target::Body(_) | Target::Ground))
                    .or_else(|| owners.iter().find(|(_, t)| matches!(t, Target::Node(_, true))))
                    .or_else(|| owners.iter().find(|(_, t)| matches!(t, Target::Node(_, false))))
                    .cloned();
                let any_set = owners.iter().any(|(_, t)| matches!(t, Target::Set(_)));
                let r: Ref = match &primary {
                    Some((pi, Target::Body(b))) => {
                        for (i, t) in &owners {
                            if i != pi {
                                attach(&mut cx, FrameRef::Body(*b), t).map_err(|e| format!("{}: {e}", label(*i)))?;
                            }
                        }
                        Ref::Frame(FrameRef::Body(*b))
                    }
                    Some((pi, Target::Ground)) => {
                        for (i, t) in &owners {
                            if i != pi {
                                attach(&mut cx, FrameRef::Ground, t).map_err(|e| format!("{}: {e}", label(*i)))?;
                            }
                        }
                        Ref::Frame(FrameRef::Ground)
                    }
                    Some((pi, Target::Node(n, rot))) if !any_set => {
                        for (i, t) in &owners {
                            if i != pi
                                && let Target::Node(m, _) = t {
                                    cx.sim.node_weld(*n, *m).map_err(|e| format!("{}: {e}", label(*i)))?;
                                }
                        }
                        if *rot { Ref::Frame(FrameRef::Node(*n)) } else { Ref::NodeXyz(*n) }
                    }
                    _ if owners.len() == 1 => match &owners[0].1 {
                        Target::Set(s) => Ref::Set(s.clone()),
                        _ => Ref::Frame(FrameRef::Ground),
                    },
                    _ if owners.len() > 1 => {
                        // several distributed owners: tie them to a rigid spider at their centroid
                        let mut c = [0.0; 3];
                        let mut n = 0.0;
                        for (_, t) in &owners {
                            match t {
                                Target::Set(s) => {
                                    c = add(c, scale(s.center, s.nodes.len() as f64));
                                    n += s.nodes.len() as f64;
                                }
                                Target::Node(id, _) => {
                                    let q = cx.sim.node_get(*id);
                                    c = add(c, [q[0], q[1], q[2]]);
                                    n += 1.0;
                                }
                                _ => {}
                            }
                        }
                        let b = cx.aux_body(scale(c, 1.0 / n.max(1.0)))?;
                        for (i, t) in &owners {
                            attach(&mut cx, FrameRef::Body(b), t).map_err(|e| format!("{}: {e}", label(*i)))?;
                        }
                        cx.log.push(format!("{}: tied together through a rigid connector frame", owners.iter().map(|(i, _)| label(*i)).collect::<Vec<_>>().join(", ")));
                        Ref::Frame(FrameRef::Body(b))
                    }
                    _ => Ref::Frame(FrameRef::Ground),
                };
                for i in connectors {
                    refs.insert(key(i), r.clone());
                }
                if let Some((_, Target::Body(b))) = &primary {
                    let mut owner_world_anchor: Option<([f64; 3], Option<[f64; 3]>)> = None;
                    for (oi, _) in &owners {
                        let ok = key(*oi);
                        if let Some((lpos, lax)) = cx.body_iface_anchors.get(&ok).copied() {
                            let s = cx.sim.body_get(*b);
                            let bpos = [s[0], s[1], s[2]];
                            let bquat = [s[3], s[4], s[5], s[6]];
                            owner_world_anchor = Some((add(bpos, qrot(bquat, lpos)), lax.map(|ax| qrot(bquat, ax))));
                            break;
                        }
                    }
                    if let Some(anc) = owner_world_anchor {
                        for i in &g {
                            if !targets.contains_key(&key(*i)) {
                                cx.connector_anchors.insert(key(*i), anc);
                            }
                        }
                    }
                }
            }
            Domain::Shaft => {
                let primary = owners.iter().find(|(_, t)| matches!(t, Target::Shaft(_))).or_else(|| owners.first()).cloned();
                let sid = match &primary {
                    Some((_, Target::Shaft(s))) => *s,
                    Some(_) => cx.ground_shaft()?,
                    None => {
                        if connectors.len() > 1 {
                            cx.log.push(format!(
                                "{}: connected without an inertia — added a light implicit shaft (1e-3 kg·m²)",
                                connectors.iter().map(|i| label(*i)).collect::<Vec<_>>().join(", ")
                            ));
                            cx.has_real_mech_items = true;
                            cx.sim.shaft_add(1e-3, 0.0, 0.0, false)?
                        } else {
                            cx.ground_shaft()?
                        }
                    }
                };
                for (i, t) in &owners {
                    if Some(*i) == primary.as_ref().map(|p| p.0) {
                        continue;
                    }
                    let other = match t {
                        Target::Shaft(s) => *s,
                        _ => cx.ground_shaft()?,
                    };
                    if other != sid {
                        cx.sim.shaft_couple_add(1, sid, other, -1, &[1.0], -1, -1)?;
                    }
                }
                for i in connectors {
                    refs.insert(key(i), Ref::Shaft(sid));
                }
            }
            Domain::Vehicle => {
                if let Some((_, Target::Vehicle(v))) = owners.first() {
                    for i in connectors {
                        refs.insert(key(i), Ref::Vehicle(*v));
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ pass 2: connectors
    let mut vehicles_with_terrain: Vec<i32> = vec![];
    for comp in &project.components {
        let def = library::def(&comp.kind)
            .ok_or_else(|| format!("{}: unknown component kind '{}'", comp.name, comp.kind))?;
        let p = P { comp, project, case };
        let name = comp.name.as_str();
        let rf = |interface: &str| -> Option<Ref> { refs.get(&(comp.id, interface.to_string())).cloned() };
        let r = connector(&mut cx, comp, def, &p, &rf, &mut vehicles_with_terrain).map_err(|e| if e.starts_with(name) { e } else { format!("{name}: {e}") });
        r?;
    }
    crate::vehicle::finish(&mut cx, &vehicles_with_terrain)?;
    // electrostatics parts: materials, electrodes, charges, initial field and result channels, once all their components are known
    for eb in std::mem::take(&mut cx.electro) {
        let fin = eb.finish(&mut cx.sim, &project.study)?;
        cx.log.extend(fin.log);
        for c in fin.channels {
            cx.ch(&c.comp, &c.name, c.unit, Probe::Electro(fin.post.clone(), c.q));
        }
        cx.electro_posts.push(fin.post);
    }
    // electrical circuit (el_* components), coupled to the shafts of the power-train
    let shaft_interfaces: HashMap<(u32, String), i32> = refs.iter().filter_map(|(k, r)| if let Ref::Shaft(s) = r { Some((k.clone(), *s)) } else { None }).collect();
    cx.frame_interfaces = refs.iter().filter_map(|(k, r)| if let Ref::Frame(f) = r { Some((k.clone(), *f)) } else { None }).collect();
    // Snapshot whether any real mechanical Chrono entity exists before 0D domain builders run
    // (pure-0D circuit/thermal/gas builders may add a legacy dummy clock shaft if they think
    // Chrono must keep time, which we bypass below for pure-0D transient studies).
    let has_chrono_mech = cx.max_body >= 0
        || cx.has_real_mech_items
        || cx.sim.node_count() > 0
        || !cx.mp_solids.is_empty()
        || !cx.clouds.is_empty()
        || !cx.vehicles.is_empty()
        || cx.ground_shaft.is_some()
        || !cx.reaction_shafts.is_empty()
        || !cx.reaction_shafts_trans.is_empty()
        || !shaft_interfaces.is_empty();
    let mut circuit = crate::circuit::link::build(&mut cx, project, case, &shaft_interfaces)?;
    // If a hybrid AM/welding model wires lumped thermal or magnetic items exclusively to an AM
    // analysis component, strip those AM-owned items before building live Chrono thermal/mag networks.
    let am_stripped: Option<Project> = if crate::am::has_standalone_am(project)
        && project.components.iter().any(|c| {
            crate::validate::analysis_map::is_wired_to_am_analysis(project, c.id)
                && (crate::thermal_net::is_thermal(&c.kind) || crate::mag::is_magnetic(&c.kind))
        })
    {
        let mut stripped = project.clone();
        let drop_ids: std::collections::HashSet<u32> = project
            .components
            .iter()
            .filter(|c| {
                crate::validate::analysis_map::is_am_analysis_comp(&c.kind)
                    || crate::validate::analysis_map::is_wired_to_am_analysis(project, c.id)
            })
            .map(|c| c.id)
            .collect();
        stripped.components.retain(|c| !drop_ids.contains(&c.id));
        stripped
            .connections
            .retain(|con| !drop_ids.contains(&con.a.comp) && !drop_ids.contains(&con.b.comp));
        Some(stripped)
    } else {
        None
    };
    let net_project = am_stripped.as_ref().unwrap_or(project);
    // lumped heat transfer network, coupled to the circuit losses and to painted FE surfaces
    let mut thermal = crate::thermal_net::build(&mut cx, net_project, case, &targets, &mut circuit, &shaft_interfaces)?;
    // gas dynamics network, coupled to the shafts and the bodies of its mechanical interfaces
    let mech_interfaces: HashMap<(u32, String), FrameRef> = refs.iter().filter_map(|(k, r)| if let Ref::Frame(f) = r { Some((k.clone(), *f)) } else { None }).collect();
    let mut gas = crate::gas::link::build(&mut cx, project, case, &shaft_interfaces, &mech_interfaces, &mut thermal)?;
    // valvetrains (cams, followers, springs, valves), coupled to the camshaft shafts and the valves of the engine cylinders
    let mut valvetrain = crate::valvetrain::link::build(&mut cx, project, case, &shaft_interfaces)?;
    if let (Some(v), Some(g)) = (valvetrain.as_mut(), gas.as_mut()) {
        v.link_gas(g, project)?;
    }
    // CFD domains (omp-lbm), coupled to the bodies and shafts of their interfaces and to the thermal network
    let set_interfaces: HashMap<(u32, String), Arc<NodeSet>> = refs.iter().filter_map(|(k, r)| if let Ref::Set(s) = r { Some((k.clone(), s.clone())) } else { None }).collect();
    let cfd = crate::cfd::link::build(&mut cx, project, case, &shaft_interfaces, &mech_interfaces, &set_interfaces, &mut thermal)?;
    // Lagrangian SPH fluid domains (pure-Rust DFSPH / δ-WCSPH), coupled to Chrono bodies and the thermal network
    let sph = crate::sph::link::SphRt::build(&mut cx, project, case, &mech_interfaces, &mut thermal)?;
    // MLS-MPM continuum domains (omp-mpm CubeCL GPU / Rayon CPU fallback), coupled two-way to Chrono bodies
    let mpm = crate::mpm::link::build(&mut cx, project, case, &mech_interfaces, &targets)?;
    if let Some(ref m) = mpm {
        let mpm_cloud_base = cx.clouds.len();
        cx.visuals.extend(m.visuals(mpm_cloud_base));
    }
    // refrigerant loops, coupled to the thermal network (heat exchanger and sensor interfaces) and the compressor shafts
    let refrig = crate::refrig::link::build(&mut cx, project, case, &shaft_interfaces, &mut thermal)?;
    // liquid hydraulic and coolant networks, coupled to the thermal network, the pump / motor shafts and the cylinder bodies
    let hyd = crate::hyd::link::build(&mut cx, project, case, &shaft_interfaces, &mech_interfaces, &mut thermal)?;
    // reduced-order models on heat interfaces (implicit in the thermal network) and on Chrono shafts
    let rom = crate::rom::couple::build(&mut cx, project, case, &shaft_interfaces, &mut thermal)?;
    // magnetics solver (0D reluctance + 2D/axi/3D FEA), coupled to circuits, Chrono shafts/bodies/FEA, and thermal
    let mut mag = crate::mag::link::build(
        &mut cx,
        net_project,
        case,
        &shaft_interfaces,
        &mech_interfaces,
        &set_interfaces,
        &mut thermal,
        &circuit,
        circuit.as_ref().map(|r| r.mag_ports.as_slice()).unwrap_or(&[]),
    )?;
    if let Some(m) = mag.as_mut() {
        m.push_forces_to_chrono(&mut cx.sim)?;
    }
    // wave hydrodynamics (TDPF) of floating bodies and body sensors
    let hydro = crate::hydro::link::build(&mut cx, project, case, &mech_interfaces)?;
    let sensors = crate::sensors::link::build(&mut cx, project, case, &mech_interfaces, &targets)?;
    let mut tendon = crate::tendon::link::build(&mut cx, project, case, &shaft_interfaces, &mech_interfaces, &targets)?;
    if let Some(td) = tendon.as_mut() {
        td.pre_step(&mut cx.sim, 0.0)?;
    }
    let mut hydroelastic = crate::hydroelastic::link::build(&mut cx, project, case, &targets)?;
    if let Some(he) = hydroelastic.as_mut() {
        he.pre_step(&mut cx.sim, 0.0)?;
    }
    let mut vbd = crate::vbd::link::build(&mut cx, project, case, &targets)?;
    let mut mp_next = cx.mp_solids.len();
    if let Some(vb) = vbd.as_mut() {
        vb.pre_step(&mut cx.sim, 0.0)?;
        vb.set_mp_base(mp_next);
        cx.visuals.extend(vb.visuals(mp_next));
        mp_next += vb.mesh_count();
    }
    if let Some(td) = tendon.as_mut() {
        td.set_mp_base(mp_next);
        cx.visuals.extend(td.visuals(mp_next));
    }
    // control blocks (PID) across the solvers
    let control = crate::control::build(&mut cx, project, case)?;
    if cx.interactive {
        register_domain_live_controls(
            &mut cx,
            project,
            case,
            circuit.as_ref(),
            control.as_ref(),
            gas.as_ref(),
            thermal.as_ref(),
            refrig.as_ref(),
            valvetrain.as_ref(),
            cfd.as_ref(),
            sph.as_ref(),
        );
    }
    let has_non_0d_domain = cfd.is_some()
        || sph.is_some()
        || mpm.is_some()
        || valvetrain.is_some()
        || mag.is_some()
        || hydro.is_some()
        || sensors.is_some()
        || tendon.is_some()
        || hydroelastic.is_some()
        || vbd.is_some();
    let has_0d_domain = circuit.is_some()
        || thermal.is_some()
        || gas.is_some()
        || refrig.is_some()
        || hyd.is_some()
        || control.is_some()
        || rom.is_some();
    let pure_0d_clock = cx.sim.is_inert()
        || (project.study.kind == crate::model::StudyKind::Transient
            && !has_chrono_mech
            && !has_non_0d_domain
            && has_0d_domain);
    if pure_0d_clock {
        // Pure non-Chrono / 0D study with zero real mechanical DOFs: advance time with the pure-Rust
        // clock and bypass dummy Chrono shaft creation and per-step `DoStepDynamics`.
        cx.sim.set_pure_clock(true);
    } else if (has_non_0d_domain || refrig.is_some() || hyd.is_some() || control.is_some()) && cx.max_body < 0 {
        // keeps the Chrono clock running for a model without bodies
        cx.sim.shaft_add(1.0, 0.0, 0.0, false)?;
    }

    // characteristic size
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for a in &cx.pts {
        for k in 0..3 {
            lo[k] = lo[k].min(a[k]);
            hi[k] = hi[k].max(a[k]);
        }
    }
    let mut size: f64 = if lo[0].is_finite() { norm(sub(hi, lo)) } else { 0.0 };
    for v in &cx.visuals {
        if let Visual::Body { dims, shape, .. } = v {
            let d = if *shape == 0 || *shape == 3 { dims[0].max(dims[1]).max(dims[2]) } else { dims[0].max(dims[1]) };
            size = size.max(d * 2.0);
        }
    }
    if !project.study.substeps.is_default() {
        let s = &project.study.substeps;
        let parts: Vec<String> = [
            ("mech", s.mech_dt),
            ("cfd", s.cfd_dt),
            ("thermal", s.thermal_dt),
            ("gas", s.gas_dt),
            ("hyd", s.hyd_dt),
            ("refrig", s.refrig_dt),
            ("mag", s.mag_dt),
            ("control", s.control_dt),
        ]
        .into_iter()
        .filter(|(_, v)| *v > 0.0)
        .map(|(k, v)| format!("{k} = {} s", crate::model::fmt_num(v)))
        .collect();
        if !parts.is_empty() {
            cx.log.push(format!("multi-rate time steps: {}", parts.join(", ")));
        }
    }
    if !pure_0d_clock {
        // Enable modified-Newton JacobianUpdate::AUTOMATIC by default for constant-dt HHT, Newmark,
        // and EulerImplicit even in SteppingMode::Fixed (dt stays fixed; Chrono auto-refactors if
        // Newton convergence degrades).
        cx.sim.set_auto_jacobian(true);
        if project.study.substeps.use_adaptive_mech() && hydro.is_none() {
            cx.sim.set_step_control(true);
            cx.sim.set_sleeping(true, 1e-3, 1e-3, 0.25);
        }
    }
    // Always expose relevant solver convergence indicators as plottable channels under "Solver".
    {
        let solver_comp = "Solver";
        if !pure_0d_clock {
            cx.ch(solver_comp, "Newton iterations", "-", Probe::Conv(0));
            cx.ch(solver_comp, "linear solver iterations", "-", Probe::Conv(1));
            cx.ch(solver_comp, "linear solver residual", "-", Probe::Conv(2));
            cx.ch(solver_comp, "max. constraint violation", "m", Probe::Conv(3));
            cx.ch(solver_comp, "Newton non-converged steps", "-", Probe::Conv(4));
            cx.ch(solver_comp, "wall time per step", "s", Probe::Conv(5));
            cx.ch(solver_comp, "real-time factor", "-", Probe::Conv(6));
            cx.ch(solver_comp, "mechanics step size", "s", Probe::Conv(7));
        }
        if (!pure_0d_clock && (cfd.is_some() || thermal.is_some() || circuit.is_some())) || project.study.substeps.use_power_bond() {
            cx.ch(solver_comp, "power-bond energy residual", "-", Probe::Conv(8));
        }
        if thermal.is_some() {
            cx.ch(solver_comp, "thermal step size", "s", Probe::Conv(9));
        }
        if circuit.is_some() {
            cx.ch(solver_comp, "circuit Newton iterations / step", "-", Probe::Conv(10));
            cx.ch(solver_comp, "circuit rejected steps", "-", Probe::Conv(11));
            cx.ch(solver_comp, "circuit unconverged steps", "-", Probe::Conv(12));
        }
        if let Some(ref cfd_rt) = cfd {
            cx.ch(solver_comp, "CFD max. lattice velocity", "-", Probe::Conv(13));
            if cfd_rt.has_strong_coupling() {
                cx.ch(solver_comp, "CFD coupling iterations", "-", Probe::Conv(14));
                cx.ch(solver_comp, "CFD coupling residual", "-", Probe::Conv(15));
            }
        }
    }
    Ok(Built {
        n_bodies: (cx.max_body + 1).max(0) as usize,
        sim: cx.sim,
        channels: cx.channels,
        visuals: cx.visuals,
        mp_solids: cx.mp_solids,
        stress_parts: cx.stress_parts,
        plastic_parts: cx.plastic_parts,
        has_field: cx.has_field,
        electro: cx.electro_posts,
        log: cx.log,
        size: if size > 0.0 { size } else { 1.0 },
        resolved: cx.resolved,
        analyses: cx.analyses,
        arrows: cx.arrows,
        clouds: cx.clouds,
        terrains: cx.terrains,
        soil: vec![],
        vehicle_viz: cx.vehicle_viz,
        circuit,
        thermal,
        gas,
        cfd,
        sph,
        mpm,
        refrig,
        hyd,
        rom,
        hydro,
        sensors,
        tendon,
        hydroelastic,
        vbd,
        mag,
        valvetrain,
        control,
        live_vehicles: cx.live_vehicles,
        live_controls: cx.live_controls,
        substeps: project.study.substeps.clone(),
        mr: MultiRateState::default(),
        study_dt: project.study.dt.max(crate::scope::min_dt_for(project)),
        initial_gravity: project.study.gravity,
        interactive,
        initial_state: None,
        initial_checkpoint_attempted: false,
    })
}

fn node_set(label: String, nodes: Vec<i32>, pos: Vec<[f64; 3]>, mp: Option<i32>, rot: bool, scalar: bool, thermal: bool) -> NodeSet {
    let mut c = [0.0; 3];
    for q in &pos {
        c = add(c, *q);
    }
    let center = scale(c, 1.0 / pos.len().max(1) as f64);
    let n = nodes.len();
    NodeSet { label, nodes, pos, mp, rot, scalar, facets: vec![], facet_elems: vec![], elems: vec![], node_vol: vec![0.0; n], thermal, center, part_dim: 0, segs: vec![], section: None }
}

// ------------------------------------------------------------------ FE parts

/// Builds a finite element part and returns its interfaces.
/// Stress channels of a part in `Ctx::stress_parts[si]` (solids at the element centres, shells at the critical surface).
fn stress_channels(cx: &mut Ctx, name: &str, si: usize) {
    let (pid, ne) = cx.stress_parts[si];
    cx.ch(name, "von Mises stress max", "Pa", Probe::Stress(pid, ne, 0));
    cx.ch(name, "von Mises stress mean", "Pa", Probe::Stress(pid, ne, 1));
    cx.ch(name, "max principal stress", "Pa", Probe::StressKind(pid, ne, 1));
    cx.ch(name, "min principal stress", "Pa", Probe::StressKind(pid, ne, 2));
    cx.ch(name, "hydrostatic stress (peak)", "Pa", Probe::StressKind(pid, ne, 3));
}

/// Section resultant channels of a line part (signed peak over the part, `Probe::Section`). Euler / Timoshenko beams and
/// cables evaluate them in the elements (ends and middle); IGA and ANCF beams recover them by equilibrium from the
/// assembled internal nodal forces of the beam on one side of each cut (`omp_fe_part_section`). Beams: all six resultants,
/// cables N and bending moments, bars N and axial stress, springs the spring force. `code`: element code (`fe::ELEMENTS`).
fn section_channels(cx: &mut Ctx, name: &str, pid: i32, code: i32) {
    let all: [(usize, &str, &str); 7] = [
        (0, "section axial force N (peak)", "N"),
        (1, "section shear force Vy (peak)", "N"),
        (2, "section shear force Vz (peak)", "N"),
        (3, "section torque T (peak)", "N·m"),
        (4, "section bending moment My (peak)", "N·m"),
        (5, "section bending moment Mz (peak)", "N·m"),
        (6, "axial stress (peak)", "Pa"),
    ];
    let keep: &[usize] = match code {
        0..=5 => &[0, 1, 2, 3, 4, 5],
        6 => &[0, 4, 5],
        7 => &[0, 6],
        _ => &[],
    };
    if code == 8 {
        cx.ch(name, "spring force (peak)", "N", Probe::Section(pid, 0));
    }
    for (k, l, u) in all.iter().filter(|c| keep.contains(&c.0)) {
        cx.ch(name, l, u, Probe::Section(pid, *k));
    }
}

fn fe_part(cx: &mut Ctx, comp: &crate::model::Component, p: &P, cancel: Option<&AtomicBool>) -> Result<Vec<(String, Target)>, String> {
    let name = comp.name.as_str();
    let gr = comp.geom.as_ref().ok_or("the part has no bound Geometry Asset")?;
    let asset = p
        .project
        .geometry(gr.asset_id)
        .ok_or_else(|| format!("references missing Geometry Asset #{}", gr.asset_id))?;
    let expected_dim = match comp.kind.as_str() {
        "fe_line" => crate::geom::GeomDim::D1,
        "fe_shell" => crate::geom::GeomDim::D2,
        _ => crate::geom::GeomDim::D3,
    };
    if asset.dim != expected_dim {
        return Err(format!("Geometry Asset '{}' is {} which does not match {}", asset.name, asset.dim.name(), comp.kind));
    }
    let part_dim = asset.dim.to_part_dim();

    let label = p.choice("element");
    let info = fe::elem_info(&label).ok_or_else(|| format!("unknown element type '{label}'"))?;
    if info.dim != part_dim {
        return Err(format!("element type '{label}' does not match the part dimension"));
    }
    let physics = if part_dim == PartDim::Solid { p.choice("physics") } else { "Elastic (corotational / ANCF)".into() };
    let mp_mode = match physics.as_str() {
        "Thermal (multiphysics)" => Some(0),
        "Thermo-elastic (multiphysics)" => Some(1),
        "Hyperelastic Neo-Hookean (multiphysics)" => Some(3),
        "Elastoplastic J2 (multiphysics)" | "Hyperelastic Mooney-Rivlin (multiphysics)" | "Hyperelastic Ogden (multiphysics)" => Some(2),
        _ => None,
    };
    let scalar = physics.starts_with("Scalar field");
    let mut shape = info.shape;
    let mut code = info.code;
    if mp_mode.is_some() && !(shape == ElemShape::Tet4 || shape == ElemShape::Hex8) || mp_mode.is_some() && code > 42 {
        return Err(format!("{physics} uses the multiphysics field elements: choose 'Tetra 4 (corotational)' or 'Hexa 8 (corotational)' as element shape"));
    }
    if scalar && code != 47 {
        cx.log.push(format!("{name}: {physics} needs Tetra 4_P elements; using them instead of '{label}'"));
        code = 47;
        shape = ElemShape::Tet4;
    }
    if !scalar && code == 47 {
        return Err("Tetra 4_P is a scalar-field element: choose a 'Scalar field' physics".into());
    }

    let env = crate::geom::eval::case_env(&p.project.cases, p.case);
    let mut spec = asset.effective_mesh_spec();
    if !spec.enabled {
        return Err(format!("meshing is disabled on Geometry Asset '{}'", asset.name));
    }
    let target_shape = if mp_mode.is_some() || scalar { shape.linear() } else { shape };
    if let Some(orig) = &asset.mesh_spec
        && orig.shape != target_shape
    {
        // A graded tetrahedral MeshSpec stores the coarse interior size in `size` and the
        // feature-resolving surface size in `min_size`. Uniform hexahedral meshing ignores
        // `min_size`, so switching from graded tetrahedra to hexahedra (e.g. across parameterized
        // cases) starts from `min_size` instead of the coarse interior size.
        if orig.shape.linear() == ElemShape::Tet4
            && target_shape.linear() == ElemShape::Hex8
            && spec.preset.is_none()
            && spec.min_size > 0.0
            && spec.min_size < spec.size
        {
            cx.log.push(format!(
                "{name}: Geometry Asset '{}' MeshSpec is graded {:?} (size {}, min_size {}); meshing uniform {:?} with element size {} m",
                asset.name,
                orig.shape,
                crate::model::fmt_num(spec.size),
                crate::model::fmt_num(spec.min_size),
                target_shape,
                crate::model::fmt_num(spec.min_size)
            ));
            spec.size = spec.min_size;
        } else {
            cx.log.push(format!(
                "{name}: Geometry Asset '{}' MeshSpec shape ({:?}) differs from component element '{label}' ({:?}); meshing with {:?}",
                asset.name, orig.shape, target_shape, target_shape
            ));
        }
    }
    spec.shape = target_shape;

    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(crate::run::STOPPED.into());
    }
    // Geometry evaluation and FE meshing create no Chrono collision shapes: release `assembly_lock`
    // so parallel cases mesh concurrently and cannot stall each other behind a slow mesher.
    let (full_mesh, mut resolved) = {
        let _assembly_open = crate::run::assembly_lock::release();
        let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&p.project.geometries))?;
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(crate::run::STOPPED.into());
        }
        let full_mesh = crate::geom::mesh::mesh_asset_with_spec_cancel(
            asset,
            &spec,
            &env,
            Some(&p.project.geometries),
            cancel,
        )
        .map_err(|e| if e == fe::CANCELLED { crate::run::STOPPED.into() } else { e })?;
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(crate::run::STOPPED.into());
        }
        // hexahedra that are invalid at a Gauss point (det J ≤ 0) would give a wrong stiffness and mass: stop (the model check reports
        // the same from the latest mesh)
        if let Some(w) = full_mesh.warnings.iter().find(|w| w.starts_with("invalid hexahedra")) {
            return Err(format!("{name}: mesh: {w}"));
        }
        let resolved = crate::geom::mesh::resolve_interfaces(
            &full_mesh,
            asset,
            Some(&outcome.preview),
        )?;
        (full_mesh, resolved)
    };
    // Restore this system's collision defaults after re-acquiring `assembly_lock` so Chrono's
    // FEA ChContactSurfaceMesh sees this study's envelope/margin even if another thread assembled
    // a different ChSystemNSC/SMC while FE meshing ran.
    cx.sim.set_collision_envelope(
        p.project.study.collision_envelope,
        p.project.study.collision_margin,
    );
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(crate::run::STOPPED.into());
    }

    let mut mesh = full_mesh;
    if let Some(ref reg_name) = gr.region
        && !reg_name.trim().is_empty()
    {
        let rid = asset
            .region_index(Some(reg_name))
            .ok_or_else(|| format!("region '{}' not found on Geometry Asset '{}'", reg_name, asset.name))?;
        let needs_filter = mesh.regions_present().len() > 1
            || (0..mesh.elems.len()).any(|ei| mesh.elem_region_of(ei) != rid);
        if needs_filter {
            let mut old_to_new = vec![u32::MAX; mesh.nodes.len()];
            let mut new_nodes = Vec::new();
            let mut new_elems = Vec::new();
            for (ei, e) in mesh.elems.iter().enumerate() {
                if mesh.elem_region_of(ei) == rid {
                    let mut ne = Vec::with_capacity(e.len());
                    for &n in e {
                        let ni = n as usize;
                        if old_to_new[ni] == u32::MAX {
                            old_to_new[ni] = new_nodes.len() as u32;
                            new_nodes.push(mesh.nodes[ni]);
                        }
                        ne.push(old_to_new[ni]);
                    }
                    new_elems.push(ne);
                }
            }
            if new_elems.is_empty() {
                return Err(format!("region '{}' contains no elements", reg_name));
            }
            let n_elems = new_elems.len();
            let mut sub = fe::Mesh {
                nodes: new_nodes,
                elems: new_elems,
                shape: mesh.shape,
                elem_region: vec![rid; n_elems],
                warnings: mesh.warnings.clone(),
                ..Default::default()
            };
            sub.finalize();
            let nc = sub.shape.linear().faces().first().map(|f| f.len()).unwrap_or(1).max(1);
            for ri in &mut resolved {
                let mut mapped_nodes: Vec<u32> = ri
                    .nodes
                    .iter()
                    .filter_map(|&n| old_to_new.get(n as usize).copied().filter(|&x| x != u32::MAX))
                    .collect();
                mapped_nodes.sort_unstable();
                mapped_nodes.dedup();
                let nset: std::collections::HashSet<u32> = mapped_nodes.iter().copied().collect();
                let mut mapped_facets = Vec::new();
                for (fi, f) in sub.bfaces.iter().enumerate() {
                    if f.nodes[..nc].iter().all(|n| nset.contains(n)) {
                        mapped_facets.push(fi);
                    }
                }
                ri.nodes = mapped_nodes;
                ri.facets = mapped_facets;
            }
            mesh = Arc::new(sub);
        }
    }

    if code == 24 {
        let mut m = (*mesh).clone();
        if bst_parallel_diagonals(&mut m) > 0 {
            m.finalize_keep_patches();
            mesh = Arc::new(m);
        }
    }
    for w in &mesh.warnings {
        cx.log.push(format!("{name}: {w}"));
    }
    cx.log.push(format!("{name}: mesh {}", mesh.stats()));
    let bb = mesh.bbox();
    cx.pts.push(bb.lo);
    cx.pts.push(bb.hi);
    let xyz: Vec<f64> = mesh.nodes.iter().flat_map(|q| *q).collect();
    let dirs: Vec<f64> = mesh.normals.iter().flat_map(|q| *q).collect();
    let npe = if code == 24 { 6 } else { shape.n_nodes() };
    let mut conn: Vec<i32> = Vec::with_capacity(mesh.elems.len() * npe);
    if code == 24 {
        // BST: corners plus the node opposite each edge in the neighbouring triangle
        let mut edge: HashMap<(u32, u32), Vec<(usize, u32)>> = HashMap::new();
        for (ei, e) in mesh.elems.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (e[k], e[(k + 1) % 3]);
                edge.entry((a.min(b), a.max(b))).or_default().push((ei, e[(k + 2) % 3]));
            }
        }
        for (ei, e) in mesh.elems.iter().enumerate() {
            conn.extend(e.iter().map(|x| *x as i32));
            // node3 opposite edge 1-2, node4 opposite edge 2-0, node5 opposite edge 0-1
            for (a, b) in [(e[1], e[2]), (e[2], e[0]), (e[0], e[1])] {
                let o = edge.get(&(a.min(b), a.max(b))).and_then(|v| v.iter().find(|(j, _)| *j != ei)).map(|(_, n)| *n as i32).unwrap_or(-1);
                conn.push(o);
            }
        }
    } else {
        for e in &mesh.elems {
            conn.extend(e.iter().map(|x| *x as i32));
        }
    }
    // geometry interfaces (nodes and boundary/region-interface facets)
    let rb_facets = mesh.region_boundary_facets();
    for ri in &resolved {
        for w in &ri.unmapped_overrides {
            cx.log.push(format!("{name}: interface '{}': {w}", ri.name));
        }
        if ri.nodes.is_empty() {
            cx.log.push(format!("{name}: geometry interface '{}' contains no nodes", ri.name));
        }
    }
    let user_reduce = p.boolean("reduce") && mp_mode.is_none() && !scalar;
    // ChModalAssembly assumes 6 velocity coordinates per node (ChNodeFEAxyzrot): Euler / IGA / Timoshenko beams, Reissner shell
    if user_reduce && !matches!(code, 0..=3 | 20) {
        return Err(format!("{name}: modal reduction needs elements with 6-DOF nodes (Euler, IGA or Timoshenko beams, Reissner shell), not '{label}'"));
    }
    let gravity = p.boolean("gravity");
    let mut boundary = vec![0i32; mesh.nodes.len()];
    for ri in &resolved {
        for &n in &ri.nodes {
            boundary[n as usize] = 1;
        }
    }
    let ct_opt = p.choice("contact");
    let has_contact_opt = ct_opt != "None" && !ct_opt.is_empty();
    let is_plastic_line = part_dim == PartDim::Line && p.boolean("plastic");
    let has_nonzero_vel = part_dim == PartDim::Line && p.vec3("vel").unwrap_or([0.0; 3]) != [0.0; 3];
    let n_boundary = boundary.iter().filter(|&&b| b != 0).count();
    let n_internal = mesh.nodes.len().saturating_sub(n_boundary);
    let can_auto_reduce = cx.opts.rt_auto_reduce_fea
        && !user_reduce
        && mp_mode.is_none()
        && !scalar
        && !has_contact_opt
        && !is_plastic_line
        && !has_nonzero_vel
        && matches!(code, 0..=3 | 20)
        && n_boundary > 0
        && n_internal >= 4;
    let reduce = user_reduce || can_auto_reduce;
    // material vector
    let mat: Vec<f64> = match part_dim {
        PartDim::Line => {
            let y = p.vec3("ydir")?;
            if label.starts_with("ANCF beam") && p.choice("section") == "Circular" {
                cx.log.push(format!("{name}: ANCF beams have rectangular sections: the circular section is modelled as the square of equal bending stiffness (side 0.877·d, area 2 % smaller)"));
            }
            vec![
                p.num("E")?,
                p.num("nu")?,
                p.num("rho")?,
                if p.choice("section") == "Circular" { 1.0 } else { 0.0 },
                p.num("wy")?,
                p.num("wz")?,
                p.num("alpha")?,
                p.num("beta")?,
                y[0],
                y[1],
                y[2],
                p.num("order")?,
                p.num("damping")?,
                p.num("d")?,
                p.num("k")?,
                p.num("c")?,
                if p.boolean("plastic") { 1.0 } else { 0.0 },
                p.num("yield_n")?,
                p.num("yield_m")?,
                p.num("hardening")?,
                if p.boolean("rayleigh") {
                    1.0
                } else if p.project.study.kind == crate::model::StudyKind::Transient
                    && matches!(
                        p.project.study.integrator,
                        crate::model::Integrator::EulerExplicitII
                            | crate::model::Integrator::EulerSemiImplicit
                            | crate::model::Integrator::Leapfrog
                    )
                {
                    2.0
                } else {
                    0.0
                },
            ]
        }
        PartDim::Shell => {
            let ancf = (21..=23).contains(&code);
            vec![
                p.num("t")?,
                if p.choice("material") == "Orthotropic" { 1.0 } else { 0.0 },
                p.num("E")?,
                p.num("nu")?,
                p.num("Ex")?,
                p.num("Ey")?,
                p.num("nuxy")?,
                p.num("Gxy")?,
                p.num("Gxz")?,
                p.num("Gyz")?,
                p.num("rho")?,
                if ancf { p.num("damping")? } else { p.num("beta")? },
                p.num("fiber")?,
            ]
        }
        PartDim::Solid => {
            if scalar {
                vec![if physics.contains("electro") { 1.0 } else { 0.0 }, p.num("k")?, p.num("rho")?, p.num("cp")?, p.num("eps")?, if physics.contains("electro") { 0.0 } else { p.num("T0")? }]
            } else {
                let plast = match p.choice("plasticity").as_str() {
                    "J2 (von Mises)" => 1.0,
                    "Drucker-Prager" => 2.0,
                    "Drucker-Prager cap" => 3.0,
                    _ => 0.0,
                };
                let mut v = vec![p.num("E")?, p.num("nu")?, p.num("rho")?, p.num("beta")?, plast, p.num("yield")?, p.num("hardening_slope")?, p.num("friction_angle")?, p.num("dilatancy")?, p.num("ray_alpha")?];
                if plast >= 2.0 {
                    // v[10] cone match (1 tension, 2 compression, 3 shear), v[11] cap ratio (0: 0.5·tan φ), v[12] table length,
                    // then the cap hardening pairs (α, p_b)
                    v.push(match p.choice("dp_match").as_str() {
                        "Tension" => 1.0,
                        "Compression" => 2.0,
                        _ => 3.0,
                    });
                    v.push(p.num("cap_beta")?);
                    let table = if plast >= 3.0 { parse_cap_hardening(&p.text("cap_hardening")).map_err(|e| format!("{name}: cap hardening table: {e}"))? } else { vec![] };
                    v.push(table.len() as f64);
                    for (alpha, pb) in table {
                        v.push(alpha);
                        v.push(pb);
                    }
                }
                v
            }
        }
    };
    // create the Chrono objects; `gid` maps mesh nodes to bridge node ids
    let mut section_part: Option<i32> = None;
    let section_code = code;
    let (gid, mp, stress, efield_idx): (Vec<i32>, Option<i32>, Option<usize>, Option<usize>) = if let Some(mode) = mp_mode {
        let etype = if shape == ElemShape::Tet4 { 0 } else { 1 };
        let m8 = [p.num("rho")?, p.num("E")?, p.num("nu")?, p.num("k")?, p.num("cp")?, p.num("alpha")?, p.num("T0")?, gravity as i32 as f64];
        let solid = cx.sim.mp_part_add(mode, etype, &xyz, &conn, m8)?;
        match physics.as_str() {
            "Elastoplastic J2 (multiphysics)" => {
                cx.sim.mp_material_set(solid, 0, &[p.num("rho")?, p.num("E")?, p.num("nu")?, p.num("sy")?, p.num("h_iso")?, p.num("sigma_inf")?, p.num("voce_delta")?, p.num("h_kin")?])?;
                cx.ch(name, "equivalent plastic strain max", "-", Probe::MpPlastic(solid, mesh.elems.len(), 0));
                cx.ch(name, "equivalent plastic strain mean", "-", Probe::MpPlastic(solid, mesh.elems.len(), 1));
            }
            "Hyperelastic Mooney-Rivlin (multiphysics)" => cx.sim.mp_material_set(solid, 1, &[p.num("rho")?, p.num("c10")?, p.num("c01")?, p.num("kappa")?])?,
            "Hyperelastic Ogden (multiphysics)" => {
                let mut v = vec![p.num("rho")?, p.num("kappa")?];
                for k in 1..=3 {
                    let mu = p.num(&format!("ogden_mu{k}"))?;
                    if mu != 0.0 {
                        v.push(mu);
                        v.push(p.num(&format!("ogden_a{k}"))?);
                    }
                }
                cx.sim.mp_material_set(solid, 2, &v)?;
            }
            _ => {}
        }
        cx.mp_solids.push(solid);
        let ct = p.choice("contact");
        if ct != "None" && !ct.is_empty() {
            let ty = if ct.starts_with("Node") { 0 } else { 1 };
            cx.sim.mp_contact(solid, ty, p.num("contact_radius")?, p.num("contact_friction")?, p.num("contact_young")?, p.num("contact_restitution")?, p.num("contact_rolling_friction")?, p.num("contact_spinning_friction")?)?;
        }
        // stress of deforming parts: the multiphysics solid as stress part −solid − 1 (`omp_fe_part_stress_kind`)
        let stress = (mode != 0).then(|| {
            cx.stress_parts.push((-solid - 1, mesh.elems.len()));
            cx.stress_parts.len() - 1
        });
        if physics == "Elastoplastic J2 (multiphysics)" && let Some(si) = stress {
            cx.plastic_parts.push((si, solid, mesh.elems.len()));
        }
        ((0..mesh.nodes.len() as i32).collect(), Some(solid), stress, None)
    } else {
        let ct = p.choice("contact");
        let has_contact = ct != "None" && !ct.is_empty();
        let mesh_id = if reduce {
            let method = if user_reduce && p.choice("reduction") == "Herting" { 1 } else { 0 };
            if resolved.iter().all(|ri| ri.nodes.is_empty()) {
                return Err("modal reduction needs at least one geometry interface (boundary nodes)".into());
            }
            let req_modes = if user_reduce {
                p.int("n_modes")?
            } else {
                let target = if cx.opts.rt_modal_modes > 0 { cx.opts.rt_modal_modes } else { 8 };
                let max_cb_modes = ((n_internal * 6).saturating_sub(2) / 2).max(1) as i32;
                target.clamp(1, max_cb_modes)
            };
            let red_label = if method == 1 { "Herting" } else { "Craig-Bampton" };
            let tag = if user_reduce { "" } else { ", RT auto-reduced" };
            cx.log.push(format!("{name}: reduced with Chrono::Modal ({req_modes} modes, {red_label}{tag})"));
            cx.sim.mesh_add_modal(gravity, req_modes, method, 0.0, if part_dim == PartDim::Solid { p.num("beta")? } else { 0.0 })?
        } else if has_contact {
            // Contact surfaces (AddAllNodes/AddAllSegments/AddFacesFromBoundary) bind to an entire ChMesh,
            // so contacting FE parts keep a dedicated ChMesh.
            cx.sim.mesh_add(gravity)?
        } else if let Some(&id) = cx.shared_fe_meshes.get(&(gravity, scalar)) {
            id
        } else {
            let id = cx.sim.mesh_add(gravity)?;
            cx.shared_fe_meshes.insert((gravity, scalar), id);
            id
        };
        let layup = if part_dim == PartDim::Shell { crate::materials::parse_layup(&p.text("layup")).map_err(|e| format!("{name}: layup: {e}"))? } else { vec![] };
        let (first, n, pid) = if layup.is_empty() {
            cx.sim.fe_part_add(mesh_id, code, &xyz, Some(&dirs), if reduce { Some(&boundary) } else { None }, &conn, npe, &mat)?
        } else {
            cx.log.push(format!("{name}: laminate of {} plies, h = {:.4e} m", layup.len(), crate::materials::layup_thickness(&layup)));
            let plies = crate::materials::layup_ply_table(&layup, mat[11]);
            cx.sim.fe_shell_laminate_add(mesh_id, code, &xyz, Some(&dirs), if reduce { Some(&boundary) } else { None }, &conn, npe, &plies, crate::materials::LAYUP_STRIDE, None)?
        };
        if reduce {
            cx.modal_node_ranges.push((first, n));
        }
        if part_dim == PartDim::Line {
            let v0 = p.vec3("vel")?;
            if v0 != [0.0; 3] {
                cx.sim.nodes_set_vel(first, n, v0)?;
            }
        }
        if has_contact {
            let ty = if ct.starts_with("Node") { 0 } else if ct.starts_with("Segments") { 2 } else { 1 };
            cx.sim.fe_contact_restitution(mesh_id, ty, p.num("contact_radius")?, p.num("contact_friction")?, p.num("contact_young")?, p.num("contact_restitution")?, p.num("contact_rolling_friction")?, p.num("contact_spinning_friction")?)?;
        }
        let gid: Vec<i32> = if n as usize == mesh.nodes.len() {
            (first..first + n).collect()
        } else {
            // IGA control points: map every mesh node to the nearest created node
            let created: Vec<[f64; 3]> = (first..first + n).map(|i| {
                let q = cx.sim.node_get(i);
                [q[0], q[1], q[2]]
            }).collect();
            mesh.nodes
                .iter()
                .map(|q| {
                    let (k, _) = created.iter().enumerate().min_by(|a, b| norm(sub(*a.1, *q)).partial_cmp(&norm(sub(*b.1, *q))).unwrap()).unwrap();
                    first + k as i32
                })
                .collect()
        };
        let stress = if (40..=43).contains(&code) || code == 20 || code == 24 {
            cx.stress_parts.push((pid, mesh.elems.len()));
            Some(cx.stress_parts.len() - 1)
        } else {
            None
        };
        let mut efield_idx = None;
        if scalar {
            cx.has_field = true;
            if physics.contains("electro") {
                efield_idx = Some(cx.electro.len());
                let eb = crate::fe::electro::Builder::new(name, pid, first, &mesh, p.num("eps")?, p.num("sigma")?)?;
                cx.electro.push(eb);
            }
        }
        if matches!(code, 0..=8) {
            section_part = Some(pid);
        }
        if code == 1 {
            // stress recovery data of the Beam Stress Monitor: the section's own, unless overridden
            let (wy, wz) = (p.num("wy")?, p.num("wz")?);
            let (c0, a0, i0) = if p.choice("section") == "Circular" {
                (0.5 * wy, std::f64::consts::PI * wy * wy / 4.0, std::f64::consts::PI * wy.powi(4) / 64.0)
            } else {
                (0.5 * wy, wy * wz, wz * wy.powi(3) / 12.0)
            };
            let pick = |k: &str, d: f64| p.num(k).map(|v| if v > 0.0 { v } else { d });
            cx.beam_parts.push((pid, pick("stress_c", c0)?, pick("stress_area", a0)?, pick("stress_inertia", i0)?));
        }
        (gid, None, stress, efield_idx)
    };
    let rot = matches!(code, 0..=3 | 20);
    let thermal = mp_mode.map(|m| m <= 1).unwrap_or(false) || (scalar && !physics.contains("electro"));
    // per-node volume shares (scalar heat sources)
    let mut node_vol = vec![0.0; mesh.nodes.len()];
    if part_dim == PartDim::Solid {
        for e in &mesh.elems {
            let q = |k: usize| mesh.nodes[e[k] as usize];
            let v = match shape.linear() {
                ElemShape::Tet4 => fe::tet_volume(q(0), q(1), q(2), q(3)).abs(),
                _ => {
                    let d = sub(q(6), q(0));
                    (d[0] * d[1] * d[2]).abs()
                }
            };
            for k in e {
                node_vol[*k as usize] += v / e.len() as f64;
            }
        }
    }
    let mut out = vec![];
    for ri in &resolved {
        let ids: Vec<i32> = ri.nodes.iter().map(|n| gid[*n as usize]).collect();
        if ids.len() == 1 && mp.is_none() && !scalar {
            out.push((ri.name.clone(), Target::Node(ids[0], rot)));
            continue;
        }
        let pos: Vec<[f64; 3]> = ri.nodes.iter().map(|n| mesh.nodes[*n as usize]).collect();
        let mut s = node_set(format!("{name}:{}", ri.name), ids, pos, mp, rot, scalar, thermal);
        s.node_vol = ri.nodes.iter().map(|n| node_vol[*n as usize]).collect();
        s.part_dim = match part_dim {
            PartDim::Line => 1,
            PartDim::Shell => 2,
            PartDim::Solid => 3,
        };
        let set: std::collections::HashSet<u32> = ri.nodes.iter().copied().collect();
        match part_dim {
            PartDim::Solid => {
                for f in ri.facets.iter().filter_map(|i| rb_facets.get(*i)) {
                    s.facets.push((f.nodes.iter().map(|n| gid[*n as usize]).collect(), mesh.facet_area(f)));
                    let nc = if shape.linear() == ElemShape::Tet4 { 3 } else { 4 };
                    s.facet_elems.push((f.elem as i32, f.nodes[..nc].iter().map(|n| *n as i32).collect()));
                }
                for (ei, e) in mesh.elems.iter().enumerate() {
                    if e.iter().all(|n| set.contains(n)) {
                        s.elems.push(ei as i32);
                    }
                }
            }
            PartDim::Shell => {
                s.section = Some((false, p.num("t")?, 0.0, [0.0; 3]));
                for (ei, e) in mesh.elems.iter().enumerate() {
                    if e.iter().all(|n| set.contains(n)) {
                        let a = mesh.elem_area(ei);
                        let nn = mesh.normals[e[0] as usize];
                        s.facets.push((e.iter().map(|n| gid[*n as usize]).collect(), scale(nn, a)));
                    }
                }
            }
            PartDim::Line => {
                // line elements (end nodes: the first two of Chrono's node order) and the section for fluid loads
                for e in &mesh.elems {
                    if e.len() >= 2 && e.iter().all(|n| set.contains(n)) {
                        s.segs.push([gid[e[0] as usize], gid[e[1] as usize]]);
                    }
                }
                s.segs.retain(|g| g[0] != g[1]);
                s.section = match label.as_str() {
                    "Spring-damper" => None,
                    "ANCF cable" | "Truss bar" => Some((true, p.num("d")?, p.num("d")?, [0.0, 1.0, 0.0])),
                    _ => Some((p.choice("section") == "Circular", p.num("wy")?, p.num("wz")?, p.vec3("ydir")?)),
                };
            }
        }
        out.push((ri.name.clone(), Target::Set(Arc::new(s))));
    }
    // visual
    let mut tri_elem = vec![];
    match part_dim {
        PartDim::Solid => {
            for f in &mesh.bfaces {
                let k = if shape.linear() == ElemShape::Tet4 { 1 } else { 2 };
                for _ in 0..k {
                    tri_elem.push(f.elem);
                }
            }
        }
        PartDim::Shell => {
            for (ei, _) in mesh.elems.iter().enumerate() {
                let k = if shape.linear() == ElemShape::Tri3 { 1 } else { 2 };
                for _ in 0..k {
                    tri_elem.push(ei as u32);
                }
            }
        }
        PartDim::Line => {}
    }
    let color = match part_dim {
        PartDim::Line => [90, 200, 110],
        PartDim::Shell => [150, 180, 210],
        PartDim::Solid => [170, 170, 200],
    };
    let src = match mp {
        Some(_) => NodeSrc::Mp(cx.mp_solids.len() - 1),
        None => NodeSrc::Global,
    };
    let line_radius = if matches!(part_dim, PartDim::Line) {
        match label.as_str() {
            "Spring-damper" => 0.0,
            "ANCF cable" | "Truss bar" => 0.5 * p.num("d").unwrap_or(0.0),
            _ => {
                let wy = p.num("wy").unwrap_or(0.0);
                if p.choice("section") == "Circular" { 0.5 * wy } else { 0.5 * wy.max(p.num("wz").unwrap_or(0.0)) }
            }
        }
    } else {
        0.0
    };
    cx.visuals.push(Visual::Mesh {
        comp: comp.id,
        src,
        nodes: Arc::new(gid.clone()),
        tris: Arc::new(mesh.tris.clone()),
        tri_elem: Arc::new(tri_elem),
        lines: Arc::new(mesh.lines.clone()),
        color,
        name: name.into(),
        stress,
        scalar,
        efield: efield_idx,
        line_radius: line_radius as f32,
    });
    // channels
    let whole = node_set(format!("{name}:all"), gid.clone(), mesh.nodes.clone(), mp, rot, scalar, thermal);
    cx.set_channels(name, "part", &whole);
    if let Some(si) = stress {
        stress_channels(cx, name, si);
    }
    if let Some(pid) = section_part {
        section_channels(cx, name, pid, section_code);
    }
    for (interface, t) in &out {
        match t {
            Target::Set(s) => cx.set_channels(name, interface, s),
            Target::Node(n, _) => cx.node_disp_channels(name, interface, *n),
            _ => {}
        }
    }
    Ok(out)
}

/// Rigidly joins owner `t` to the primary frame of its connection node.
fn attach(cx: &mut Ctx, primary: FrameRef, t: &Target) -> Result<(), String> {
    match (primary, t) {
        (FrameRef::Ground, Target::Ground) => {}
        (FrameRef::Ground | FrameRef::Body(_), Target::Body(_)) | (FrameRef::Body(_), Target::Ground) => {
            let (a, bb) = match (primary, t) {
                (FrameRef::Body(x), Target::Ground) => (FrameRef::Ground, FrameRef::Body(x)),
                (_, Target::Body(y)) => (primary, FrameRef::Body(*y)),
                _ => unreachable!(),
            };
            let pos = match bb {
                FrameRef::Body(i) => {
                    let s = cx.sim.body_get(i);
                    [s[0], s[1], s[2]]
                }
                _ => [0.0; 3],
            };
            cx.sim.joint_add(5, a, bb, pos, [0.0, 0.0, 1.0], pos)?;
        }
        (FrameRef::Ground, Target::Node(n, _)) => cx.sim.node_fix(*n, true),
        (FrameRef::Body(b), Target::Node(n, _)) => {
            cx.sim.node_attach(*n, b)?;
        }
        (FrameRef::Node(n), Target::Node(m, _)) => {
            cx.sim.node_weld(n, *m)?;
        }
        (FrameRef::Ground | FrameRef::Body(_), Target::Set(s)) => {
            if s.scalar {
                return Err("scalar-field parts (Tetra 4_P) have no displacements and cannot be supported or attached".into());
            }
            if let Some(m) = s.mp {
                match primary {
                    FrameRef::Ground => cx.sim.mp_nodes_bc(m, &s.nodes, 0, 0.0, -1)?,
                    FrameRef::Body(b) => cx.sim.mp_nodes_bc(m, &s.nodes, 2, b as f64, -1)?,
                    _ => {}
                }
            } else {
                for n in &s.nodes {
                    match primary {
                        FrameRef::Ground => cx.sim.node_fix(*n, true),
                        FrameRef::Body(b) => {
                            cx.sim.node_attach(*n, b)?;
                        }
                        _ => {}
                    }
                }
            }
        }
        _ => return Err("these two parts (finite element nodes, node sets or a body in this combination) cannot be welded directly: add a rigid body and wire both parts to its frame interface".into()),
    }
    Ok(())
}

/// Location (and axis) of a joint-like connector between frames a and b.
fn resolve_location(cx: &mut Ctx, p: &P, iface_a: &str, iface_b: &str, a: FrameRef, b: FrameRef, default_axis: [f64; 3]) -> Result<([f64; 3], [f64; 3]), String> {
    let ea = cx.extent(a);
    let eb = cx.extent(b);
    let mode = p.choice("loc_mode");
    let anc_a = cx.connector_anchors.get(&(p.comp.id, iface_a.to_string())).copied();
    let anc_b = cx.connector_anchors.get(&(p.comp.id, iface_b.to_string())).copied();
    let pos = match mode.as_str() {
        "Absolute" => p.vec3("pos")?,
        "Relative to A" => add(ea.pos, qrot(ea.quat, p.vec3("offset")?)),
        "Relative to B" => add(eb.pos, qrot(eb.quat, p.vec3("offset")?)),
        "Interface" => match (anc_a, anc_b) {
            (Some((pa, _)), Some((pb, _))) => scale(add(pa, pb), 0.5),
            (Some((pa, _)), None) => pa,
            (None, Some((pb, _))) => pb,
            (None, None) => auto_location(a, b, &ea, &eb),
        },
        _ => match (anc_a, anc_b) {
            (Some((pa, _)), Some((pb, _))) => scale(add(pa, pb), 0.5),
            (Some((pa, _)), None) => pa,
            (None, Some((pb, _))) => pb,
            (None, None) => auto_location(a, b, &ea, &eb),
        },
    };
    let axis = if p.comp.params.contains_key("axis") || library::def(&p.comp.kind).and_then(|d| d.param("axis")).is_some() {
        let ax = p.vec3("axis")?;
        let axis_mode = match p.get_opt("axis_mode") {
            Some(Value::Choice(s) | Value::Text(s)) => s,
            Some(Value::Param(name)) => p
                .project
                .cases
                .choice_value(name.trim(), p.case)
                .map(|s| s.to_string())
                .unwrap_or_default(),
            _ => String::new(),
        };
        match axis_mode.as_str() {
            "In A frame" => qrot(ea.quat, ax),
            "In B frame" => qrot(eb.quat, ax),
            _ => ax,
        }
    } else {
        anc_a.and_then(|(_, ax)| ax).or_else(|| anc_b.and_then(|(_, ax)| ax)).unwrap_or(default_axis)
    };
    Ok((pos, axis))
}

/// Smart default location of a joint between two parts.
fn auto_location(a: FrameRef, b: FrameRef, ea: &Extent, eb: &Extent) -> [f64; 3] {
    match (a, b) {
        (FrameRef::Node(_), _) => ea.pos,
        (_, FrameRef::Node(_)) => eb.pos,
        (FrameRef::Ground, FrameRef::Ground) => [0.0; 3],
        (FrameRef::Ground, _) => eb.pos,
        (_, FrameRef::Ground) => ea.pos,
        _ => {
            // center of the overlap of the two bounding boxes, or the midpoint of their closest points
            let mut p = [0.0; 3];
            for k in 0..3 {
                let lo = ea.lo[k].max(eb.lo[k]);
                let hi = ea.hi[k].min(eb.hi[k]);
                p[k] = if lo <= hi {
                    0.5 * (lo + hi)
                } else if ea.hi[k] < eb.lo[k] {
                    0.5 * (ea.hi[k] + eb.lo[k])
                } else {
                    0.5 * (eb.hi[k] + ea.lo[k])
                };
            }
            p
        }
    }
}

/// Two-point connectors (springs, rods, actuators).
fn two_points(cx: &mut Ctx, p: &P, a: FrameRef, b: FrameRef) -> Result<([f64; 3], [f64; 3]), String> {
    let ea = cx.extent(a);
    let eb = cx.extent(b);
    Ok(match p.choice("pt_mode").as_str() {
        "Relative to parts" => (add(ea.pos, qrot(ea.quat, p.vec3("pa")?)), add(eb.pos, qrot(eb.quat, p.vec3("pb")?))),
        "Part origins" => (ea.pos, eb.pos),
        _ => (p.vec3("pa")?, p.vec3("pb")?),
    })
}

type RefFn<'a> = dyn Fn(&str) -> Option<Ref> + 'a;

fn connector(cx: &mut Ctx, comp: &crate::model::Component, def: &library::CompDef, p: &P, rf: &RefFn, veh_terrain: &mut Vec<i32>) -> Result<(), String> {
    let name = comp.name.as_str();
    let frame = |cx: &mut Ctx, interface: &str| -> Result<FrameRef, String> {
        match rf(interface) {
            Some(r) => cx.frame_of(&r),
            None => Ok(FrameRef::Ground),
        }
    };
    let body = |cx: &mut Ctx, interface: &str| -> Result<i32, String> {
        let f = frame(cx, interface)?;
        match f {
            FrameRef::Node(n) => {
                // joints of rotational nodes on body-only items go through a spider body
                let q = cx.sim.node_get(n);
                let b = cx.aux_body([q[0], q[1], q[2]])?;
                cx.sim.node_attach(n, b)?;
                Ok(b)
            }
            f => Ok(f.body_id().unwrap()),
        }
    };
    let shaft = |interface: &str| -> Option<i32> {
        match rf(interface) {
            Some(Ref::Shaft(s)) => Some(s),
            _ => None,
        }
    };
    // further Chrono classes (lock links, driveline motors, feeder, inertia loads)
    match def.kind {
        "slope_clamp" => {
            let nodes = match rf("to") {
                Some(Ref::NodeXyz(n)) | Some(Ref::Frame(FrameRef::Node(n))) => vec![n],
                Some(Ref::Set(s)) => s.nodes.clone(),
                _ => return Err("connect 'to' to an ANCF beam / cable end or shell connection area".into()),
            };
            let body = match rf("frame") {
                Some(Ref::Frame(FrameRef::Body(b))) => b,
                _ => -1,
            };
            let dir = if p.choice("dir_mode").starts_with("Direction") { Some(p.vec3("dir")?) } else { None };
            let k = cx.sim.node_slope_add(&nodes, body, dir)?;
            cx.log.push(format!("{name}: {k} slope constraint(s)"));
            let q = cx.sim.node_get(nodes[0]);
            cx.visuals.push(Visual::Marker { at: Anchor { body: -1, local: [q[0], q[1], q[2]] }, comp: comp.id, name: name.into(), kind: '⊾' });
            return Ok(());
        }
        "node_face_tie" => {
            let nodes = match rf("nodes") {
                Some(Ref::NodeXyz(n)) | Some(Ref::Frame(FrameRef::Node(n))) => vec![n],
                Some(Ref::Set(s)) => s.nodes.clone(),
                _ => return Err("connect 'nodes' to an FE connection area".into()),
            };
            let faces = match rf("faces") {
                Some(Ref::Set(s)) if !s.facets.is_empty() => s,
                _ => return Err("connect 'faces' to a surface connection area of a solid or shell part".into()),
            };
            let pos = |cx: &mut Ctx, n: i32| {
                let q = cx.sim.node_get(n);
                [q[0], q[1], q[2]]
            };
            let tris: Vec<[i32; 3]> = faces.facets.iter().flat_map(|(f, _)| if f.len() >= 4 { vec![[f[0], f[1], f[2]], [f[0], f[2], f[3]]] } else if f.len() == 3 { vec![[f[0], f[1], f[2]]] } else { vec![] }).collect();
            let tri_pos: Vec<[[f64; 3]; 3]> = tris.iter().map(|t| [pos(cx, t[0]), pos(cx, t[1]), pos(cx, t[2])]).collect();
            let gap = p.num("max_gap")?;
            let mut tied = 0;
            for n in nodes {
                let x = pos(cx, n);
                let best = tri_pos.iter().enumerate().filter(|(i, _)| !tris[*i].contains(&n)).map(|(i, t)| (i, point_tri_dist(x, t))).min_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                if let Some((i, d)) = best
                    && d <= gap {
                        cx.sim.node_face_tie(n, tris[i])?;
                        tied += 1;
                    }
            }
            if tied == 0 {
                return Err(format!("no node is within {gap} m of the other surface"));
            }
            cx.log.push(format!("{name}: {tied} node(s) tied to faces"));
            return Ok(());
        }
        "beam_sleeve" => {
            let nodes = match rf("beam") {
                Some(Ref::NodeXyz(n)) | Some(Ref::Frame(FrameRef::Node(n))) => vec![n],
                Some(Ref::Set(s)) => s.nodes.clone(),
                _ => return Err("connect 'beam' to an IGA beam part (e.g. its 'all nodes' area)".into()),
            };
            let body = match rf("body") {
                Some(Ref::Frame(FrameRef::Body(b))) => b,
                _ => -1,
            };
            let pos = p.vec3("pos")?;
            let id = cx.sim.beam_sleeve_add(&nodes, body, pos)?;
            cx.reaction_channels(name, id, true);
            let an = if body >= 0 { cx.anchor(FrameRef::Body(body), pos) } else { Some(Anchor { body: -1, local: pos }) };
            if let Some(an) = an {
                cx.visuals.push(Visual::Joint { at: an, axis: [1.0, 0.0, 0.0], comp: comp.id, name: name.into() });
                cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: an, src: ArrowSrc::Item(id) });
            }
            return Ok(());
        }
        "joint_brake" | "clearance_joint" => {
            let (a, b) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pos, axis) = resolve_location(cx, p, "A", "B", a, b, [0.0, 0.0, 1.0])?;
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            let id = if def.kind == "joint_brake" {
                let f = cx.func_live(p.project, comp.id, name, def.kind, "modulation", "Brake", "-", 0.0, 1.0, false, &p.func("modulation"))?;
                cx.sim.lock_link_add(0, ia, ib, pos, pos, axis, &[p.num("tmax")?, p.num("stick")?], f, &[])?
            } else {
                cx.sim.lock_link_add(1, ia, ib, pos, pos, axis, &[p.num("clearance")?, p.num("diameter")?, p.num("friction")?, p.num("restitution")?], -1, &[])?
            };
            cx.reaction_channels(name, id, true);
            cx.resolved.push((comp.id, "joint location".into(), pos));
            if let Some(an) = cx.anchor(FrameRef::Body(ib), pos).or_else(|| cx.anchor(FrameRef::Body(ia), pos)) {
                cx.visuals.push(Visual::Joint { at: an, axis, comp: comp.id, name: name.into() });
                cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: an, src: ArrowSrc::Item(id) });
            }
            return Ok(());
        }
        "lin_actuator" => {
            let (fa, fb) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pa, pb) = two_points(cx, p, fa, fb)?;
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            let f = cx.func_live(p.project, comp.id, name, def.kind, "fn", "Displacement", "m", -1.0, 1.0, true, &p.func("fn"))?;
            let id = cx.sim.lock_link_add(2, ia, ib, pa, pb, [0.0, 0.0, 1.0], &[p.num("offset")?], f, &[])?;
            cx.reaction_channels(name, id, true);
            if let (Some(a), Some(b)) = (cx.anchor(FrameRef::Body(ia), pa), cx.anchor(FrameRef::Body(ib), pb)) {
                cx.visuals.push(Visual::Link { a, b, style: LinkStyle::Actuator, comp: comp.id, l0: 0.0, r: 0.0 });
                cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: b, src: ArrowSrc::Item(id) });
            }
            return Ok(());
        }
        "point_spline" | "trajectory" => {
            let pts = parse_points(&p.text("points"));
            if pts.len() < 2 {
                return Err("the curve needs at least two points".into());
            }
            let (ia, ib) = (body(cx, "A (follower)")?, body(cx, "B (curve)")?);
            let pa = p.vec3("pa")?;
            let (ty, f) = if def.kind == "point_spline" {
                (3, -1)
            } else {
                (4, cx.func_live(p.project, comp.id, name, def.kind, "fn", "Trajectory s(t)", "-", 0.0, 1.0, true, &p.func("fn"))?)
            };
            let id = cx.sim.lock_link_add(ty, ia, ib, pa, pa, [0.0, 0.0, 1.0], &[], f, &pts)?;
            cx.reaction_channels(name, id, true);
            for w in pts.windows(2) {
                if let (Some(a), Some(b)) = (cx.anchor(FrameRef::Body(ib), w[0]), cx.anchor(FrameRef::Body(ib), w[1])) {
                    cx.visuals.push(Visual::Link { a, b, style: LinkStyle::Rod, comp: comp.id, l0: 0.0, r: 0.0 });
                }
            }
            if let Some(an) = cx.anchor(FrameRef::Body(ia), pa) {
                cx.visuals.push(Visual::Joint { at: an, axis: [0.0, 0.0, 1.0], comp: comp.id, name: name.into() });
                cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: an, src: ArrowSrc::Item(id) });
            }
            for q in &pts {
                cx.add_point(*q);
            }
            return Ok(());
        }
        "motor_driveline" | "motor_driveline_lin" => {
            let lin = def.kind == "motor_driveline_lin";
            let (pa, pb) = if lin { ("slider", "guide") } else { ("rotor", "stator") };
            let (a, b) = (frame(cx, pa)?, frame(cx, pb)?);
            let (pos, axis) = resolve_location(cx, p, pa, pb, a, b, if lin { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] })?;
            let (s1, s2, s3) = if lin {
                (shaft("slider shaft").unwrap_or(-1), shaft("guide shaft").unwrap_or(-1), shaft("guide rot. shaft").unwrap_or(-1))
            } else {
                (shaft("rotor shaft").unwrap_or(-1), shaft("stator shaft").unwrap_or(-1), -1)
            };
            let id = cx.sim.motor_driveline_add(lin, a, b, pos, axis, s1, s2, s3)?;
            let (q, v, t) = if lin { (("position", "m"), ("speed", "m/s"), ("force", "N")) } else { (("angle", "rad"), ("speed", "rad/s"), ("torque", "N·m")) };
            cx.ch(name, q.0, q.1, Probe::Item(id, 0));
            cx.ch(name, v.0, v.1, Probe::Item(id, 1));
            cx.ch(name, t.0, t.1, Probe::Item(id, 2));
            cx.resolved.push((comp.id, "motor location".into(), pos));
            if let Some(an) = cx.anchor(b, pos).or_else(|| cx.anchor(a, pos)) {
                cx.visuals.push(Visual::Joint { at: an, axis, comp: comp.id, name: name.into() });
                cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: an, src: ArrowSrc::Item(id) });
            }
            return Ok(());
        }
        "feeder" => {
            cx.has_real_mech_items = true;
            let b = body(cx, "body")?;
            let (v, w) = (p.vec3("v")?, p.vec3("w")?);
            cx.sim.feeder_add(b, p.vec3("pos")?, [v[0], v[1], v[2], w[0], w[1], w[2]])?;
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                cx.ch(name, &format!("vibration velocity {l}"), "m/s", Probe::Value(v[k]));
            }
            cx.ch(name, "vibration speed |v|", "m/s", Probe::Value(norm(v)));
            cx.ch(name, "vibration angular speed |ω|", "rad/s", Probe::Value(norm(w)));
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                cx.ch(name, &format!("contact force {l}"), "N", Probe::BodyExt(b, 3 + k));
            }
            cx.ch(name, "contact force |F|", "N", Probe::BodyExt(b, 20));
            if let Some(an) = cx.anchor(FrameRef::Body(b), p.vec3("pos")?) {
                cx.visuals.push(Visual::Marker { at: an, comp: comp.id, name: name.into(), kind: '≋' });
            }
            return Ok(());
        }
        "added_inertia" => {
            let b = body(cx, "body")?;
            cx.sim.body_inertia_add(b, p.vec3("offset")?, p.num("mass")?, p.vec3("ixx")?, p.vec3("ixy")?)?;
            // the added mass and the inertia force it adds (−m·a of the body)
            let m = p.num("mass")?;
            cx.ch(name, "added mass", "kg", Probe::Value(m));
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                cx.ch(name, &format!("inertia force {l}"), "N", Probe::Scaled(Arc::new(Probe::Body(b, 13 + k)), -m));
            }
            return Ok(());
        }
        "hydro_added_mass" => {
            let b = body(cx, "body")?;
            let (m, j) = (p.vec3("m")?, p.vec3("j")?);
            cx.sim.added_mass_add(b, [m[0], m[1], m[2], j[0], j[1], j[2]], p.choice("frame") == "Body")?;
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                cx.ch(name, &format!("added mass {l}"), "kg", Probe::Value(m[k]));
            }
            if p.choice("frame") != "Body" {
                for (k, l) in ["x", "y", "z"].iter().enumerate() {
                    cx.ch(name, &format!("added-mass force {l}"), "N", Probe::Scaled(Arc::new(Probe::Body(b, 13 + k)), -m[k]));
                }
            }
            return Ok(());
        }
        _ => {}
    }
    let joint_type = match def.kind {
        "revolute" => Some(if p.boolean("limits") { 17 } else { 0 }),
        "spherical" => Some(1),
        "prismatic" => Some(if p.boolean("limits") { 18 } else { 2 }),
        "cylindrical" => Some(3),
        "universal" => Some(4),
        "fixed_joint" => Some(5),
        "planar" => Some(7),
        "parallel" => Some(8),
        "orthogonal" => Some(9),
        "distance_z" => Some(10),
        "point_line" => Some(11),
        "point_plane" => Some(12),
        "oldham" => Some(13),
        "rev_prismatic" => Some(14),
        "align" => Some(15),
        "generic_joint" => Some(16),
        _ => None,
    };
    if let Some(jt) = joint_type {
        let (a, b) = (frame(cx, "A")?, frame(cx, "B")?);
        let (pos, axis) = resolve_location(cx, p, "A", "B", a, b, [0.0, 0.0, 1.0])?;
        let extra: Vec<f64> = match jt {
            10 => vec![p.num("distance")?],
            16 => ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|k| p.boolean(k) as i32 as f64).collect(),
            // universal joint: shaft direction of B (absolute; zero = both cross arms normal to the axis)
            4 => p.vec3("axis_b")?.to_vec(),
            17 | 18 => {
                let (lo, hi) = (p.num("lim_min")?, p.num("lim_max")?);
                if lo > hi {
                    return Err(format!("{name}: the lower limit is above the upper limit"));
                }
                vec![lo, hi]
            }
            _ => vec![],
        };
        let id = cx.sim.joint_add_x(jt, a, b, pos, axis, pos, &extra)?;
        cx.reaction_channels(name, id, true);
        cx.resolved.push((comp.id, "joint location".into(), pos));
        if let Some(an) = cx.anchor(b, pos).or_else(|| cx.anchor(a, pos)) {
            let first = cx.anchor(a, pos);
            cx.visuals.push(match (crate::mechviz::glyph::GlyphKind::of(def.kind), first) {
                (Some(gk), Some(first)) => Visual::Glyph { at: an, first, glyph: crate::mechviz::glyph::Glyph::joint(gk, axis), comp: comp.id, name: name.into() },
                _ => Visual::Joint { at: an, axis, comp: comp.id, name: name.into() },
            });
            cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: an, src: ArrowSrc::Item(id) });
        }
        return Ok(());
    }
    match def.kind {
        "distance" | "rev_sph" | "rev_trans" => {
            let (a, b) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pa, pb) = two_points(cx, p, a, b)?;
            let (ty, axis, extra) = match def.kind {
                "distance" => (6, [0.0, 0.0, 1.0], vec![]),
                "rev_sph" => (19, p.vec3("axis")?, vec![]),
                _ => (20, p.vec3("axis")?, p.vec3("dir_x")?.to_vec()),
            };
            let id = cx.sim.joint_add_x(ty, a, b, pa, axis, pb, &extra)?;
            cx.reaction_channels(name, id, false);
            if ty == 6 {
                cx.ch(name, "distance", "m", Probe::Item(id, 6));
            }
            cx.resolved.push((comp.id, "point A".into(), pa));
            cx.resolved.push((comp.id, "point B".into(), pb));
            if let (Some(x), Some(y)) = (cx.anchor(a, pa), cx.anchor(b, pb)) {
                cx.visuals.push(Visual::Link { a: x, b: y, style: LinkStyle::Rod, comp: comp.id, l0: 0.0, r: 0.0 });
            }
        }
        "tsda" => {
            let (fa, fb) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pa, pb) = two_points(cx, p, fa, fb)?;
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            let f = p.func("force");
            let fid = if f != (FnSpec::Const { v: 0.0 }) || crate::control::drives(p.project, name, "force") {
                cx.func_live(p.project, comp.id, name, def.kind, "force", "Actuator force", "N", -100.0, 100.0, false, &f)?
            } else {
                cx.func_or(&f, 0.0)?
            };
            let fd = if p.choice("law") == "Nonlinear table" { cx.func(&p.func("f_defl"))? } else { -1 };
            let id = cx.sim.tsda_add(ia, ib, pa, pb, p.num("k")?, p.num("c")?, p.num("l0")?, fid, fd)?;
            cx.ch(name, "length", "m", Probe::Item(id, 0));
            cx.ch(name, "length rate", "m/s", Probe::Item(id, 1));
            cx.ch(name, "force", "N", Probe::Item(id, 2));
            cx.ch(name, "deflection", "m", Probe::Item(id, 3));
            cx.resolved.push((comp.id, "point A".into(), pa));
            cx.resolved.push((comp.id, "point B".into(), pb));
            let x = Anchor { body: ia, local: anchor_local(cx, ia, pa) };
            let y = Anchor { body: ib, local: anchor_local(cx, ib, pb) };
            cx.visuals.push(Visual::Link { a: x, b: y, style: LinkStyle::Spring, comp: comp.id, l0: p.num("l0").unwrap_or(0.0).max(0.0), r: 0.0 });
        }
        "bearing_rolling" | "bearing_journal" => {
            let (fa, fb) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pos, axis) = resolve_location(cx, p, "A", "B", fa, fb, [1.0, 0.0, 0.0])?;
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            cx.resolved.push((comp.id, "location".into(), pos));
            let law = crate::bearing::law_from_params(def.kind, p)?;
            let chans = law.channels();
            let id = cx.sim.bodybody_law_add(ia, ib, pos, axis, law)?;
            for (k, (cname, unit)) in chans.iter().enumerate() {
                cx.ch(name, cname, unit, Probe::Item(id, k));
            }
            use crate::mechviz::glyph::{Glyph, GlyphKind};
            let (at, first) = (Anchor { body: ib, local: anchor_local(cx, ib, pos) }, Anchor { body: ia, local: anchor_local(cx, ia, pos) });
            cx.visuals.push(Visual::Glyph { at, first, glyph: Glyph::joint(GlyphKind::Bushing, axis), comp: comp.id, name: name.into() });
        }
        "fe_rbe3" => {
            let set = match rf("nodes") {
                Some(Ref::Set(s)) if s.mp.is_none() && !s.scalar => s,
                Some(Ref::Set(_)) => return Err("RBE3 needs translational FE nodes: use a corotational / ANCF solid ('Elastic' physics)".into()),
                _ => return Err("wire 'nodes' to a face or connection area of an FE part".into()),
            };
            let body = match frame(cx, "ref")? {
                FrameRef::Body(b) => b,
                _ => return Err("wire 'ref' to a rigid body (the reference point of the coupling)".into()),
            };
            let id = cx.sim.rbe3_add(&set.nodes, &[], body)?;
            cx.reaction_channels(name, id, false);
        }
        "fe_rbe2" => {
            let set = match rf("nodes") {
                Some(Ref::Set(s)) if s.mp.is_none() && !s.scalar => s,
                Some(Ref::Set(_)) => return Err("RBE2 needs FE nodes with positions: use a corotational / ANCF solid, a shell or a beam ('Elastic' physics)".into()),
                _ => return Err("wire 'nodes' to a face, edge or connection area of an FE part".into()),
            };
            let body = match frame(cx, "ref")? {
                FrameRef::Body(b) => b,
                _ => return Err("wire 'ref' to a rigid body (the reference point of the coupling)".into()),
            };
            let cm = p.text("cm");
            let mask: [bool; 6] = std::array::from_fn(|k| cm.contains(char::from(b'1' + k as u8)));
            let id = cx.sim.rbe2_add(&set.nodes, Some(mask), body)?;
            cx.reaction_channels(name, id, false);
        }
        "bolt_pretension" => {
            let (sa, sb) = match (rf("a"), rf("b")) {
                (Some(Ref::Set(a)), Some(Ref::Set(b))) if a.mp.is_none() && b.mp.is_none() => (a, b),
                _ => return Err("wire 'a' and 'b' to the two cut faces of corotational / ANCF solid parts".into()),
            };
            let fid = cx.func_live(p.project, comp.id, name, def.kind, "fn", "Preload", "-", 0.0, 1.0, false, &p.func("fn"))?;
            let id = cx.sim.bolt_pretension_add(&sa.nodes, &sb.nodes, p.vec3("axis")?, p.num("force")?, fid, p.num("t_lock")?, p.num("ref_mass")?)?;
            cx.ch(name, "section closure", "m", Probe::Item(id, 0));
            cx.ch(name, "bolt force", "N", Probe::Item(id, 2));
        }
        "rsda" | "bushing" | "screw" => {
            let (fa, fb) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pos, axis) = resolve_location(cx, p, "A", "B", fa, fb, [0.0, 0.0, 1.0])?;
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            cx.resolved.push((comp.id, "location".into(), pos));
            match def.kind {
                "rsda" => {
                    let f = p.func("torque");
                    let fid = if f != (FnSpec::Const { v: 0.0 }) || crate::control::drives(p.project, name, "torque") {
                        cx.func_live(p.project, comp.id, name, def.kind, "torque", "Actuator torque", "N·m", -50.0, 50.0, false, &f)?
                    } else {
                        cx.func_or(&f, 0.0)?
                    };
                    let id = cx.sim.rsda_add(ia, ib, pos, axis, p.num("k")?, p.num("c")?, p.num("angle0")?, fid)?;
                    cx.ch(name, "angle", "rad", Probe::Item(id, 0));
                    cx.ch(name, "angular rate", "rad/s", Probe::Item(id, 1));
                    cx.ch(name, "torque", "N·m", Probe::Item(id, 2));
                }
                "bushing" => {
                    let tname = p.choice("type");
                    let ty = if tname.starts_with("Spherical") { 1 } else if tname.starts_with("Plastic") { 2 } else if tname.starts_with("Mate") { 3 } else { 0 };
                    let (kt, ct, kr, cr) = (p.vec3("kt")?, p.vec3("ct")?, p.vec3("kr")?, p.vec3("cr")?);
                    // the plastic bushing takes the yield forces in place of the rotational stiffness
                    let kr = if ty == 2 { p.vec3("yield")? } else { kr };
                    let id = cx.sim.bushing_add(ty, ia, ib, pos, axis, [kt[0], kt[1], kt[2], kr[0], kr[1], kr[2]], [ct[0], ct[1], ct[2], cr[0], cr[1], cr[2]])?;
                    for (k, l) in ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"].iter().enumerate() {
                        cx.ch(name, &format!("bushing {l} (local)"), if k < 3 { "N" } else { "N·m" }, Probe::Item(id, k));
                    }
                }
                _ => {
                    let id = cx.sim.coupling3d_add(2, ia, ib, pos, axis, &[p.num("pitch")?])?;
                    cx.reaction_channels(name, id, true);
                }
            }
            // drawn as a glyph between the two anchors: the viewer winds the spring, deflects the rubber and turns the nut from
            // the relative motion of the bodies
            {
                use crate::mechviz::glyph::{Glyph, GlyphKind};
                let glyph = match def.kind {
                    "rsda" => Glyph::joint(GlyphKind::Rsda, axis),
                    "bushing" => Glyph::joint(GlyphKind::Bushing, axis),
                    _ => Glyph::screw(axis, p.num("pitch")?),
                };
                let (at, first) = (Anchor { body: ib, local: anchor_local(cx, ib, pos) }, Anchor { body: ia, local: anchor_local(cx, ia, pos) });
                cx.visuals.push(Visual::Glyph { at, first, glyph, comp: comp.id, name: name.into() });
            }
        }
        "gear_3d" | "pulley" | "rack_pinion" => {
            let (pa, pb) = if def.kind == "rack_pinion" { ("pinion", "rack") } else { ("A", "B") };
            let (ia, ib) = (body(cx, pa)?, body(cx, pb)?);
            // pitch radii: as given, or with tooth counts r_b = r_a z_b / z_a (common module)
            let (ra, rb, teeth) = if def.kind == "rack_pinion" {
                (0.0, 0.0, [0u32; 2])
            } else {
                let (za, zb) = (p.int("teeth_a")?, p.int("teeth_b")?);
                let [ra, rb] = crate::mechviz::teeth::pair_radii(p.num("ra")?, p.num("rb")?, za as i64, zb as i64).map_err(|e| format!("{name}: {e}"))?;
                (ra, rb, [za.max(0) as u32, zb.max(0) as u32])
            };
            let id = match def.kind {
                "gear_3d" => cx.sim.coupling3d_add(0, ia, ib, [0.0; 3], p.vec3("axis")?, &[ra, rb, p.boolean("epicyclic") as i32 as f64, p.num("alpha")?, p.num("beta")?])?,
                "pulley" => cx.sim.coupling3d_add(1, ia, ib, [0.0; 3], p.vec3("axis")?, &[ra, rb])?,
                _ => {
                    let d = p.vec3("rack_dir")?;
                    cx.sim.coupling3d_add(3, ia, ib, p.vec3("pinion_pos")?, p.vec3("pinion_axis")?, &[p.num("radius")?, p.num("alpha")?, d[0], d[1], d[2]])?
                }
            };
            cx.reaction_channels(name, id, false);
            if def.kind != "rack_pinion" {
                use crate::mechviz::glyph::{Glyph, GlyphKind};
                let kind = if def.kind == "pulley" { GlyphKind::Pulley } else { GlyphKind::Gear };
                let internal = def.kind == "gear_3d" && p.boolean("epicyclic");
                // drawn on the body origins; the shaft axis is given in the frame of body A
                cx.visuals.push(Visual::Glyph {
                    at: Anchor { body: ib, local: [0.0; 3] },
                    first: Anchor { body: ia, local: [0.0; 3] },
                    glyph: Glyph::coupling(kind, p.vec3("axis")?, [ra, rb], teeth, internal),
                    comp: comp.id,
                    name: name.into(),
                });
            }
        }
        "motor_rot" | "motor_lin" => {
            let rot = def.kind == "motor_rot";
            let mode = match p.choice("mode").as_str() {
                "Angle" | "Position" => 0,
                "Speed" => 1,
                _ => 2,
            };
            let (lbl, unit, dmin, dmax, is_pos) = match (rot, mode) {
                (true, 0) => ("Angle", "rad", -std::f64::consts::PI, std::f64::consts::PI, true),
                (true, 1) => ("Speed", "rad/s", -10.0, 10.0, false),
                (true, _) => ("Torque", "N·m", -50.0, 50.0, false),
                (false, 0) => ("Position", "m", -1.0, 1.0, true),
                (false, 1) => ("Speed", "m/s", -2.0, 2.0, false),
                (false, _) => ("Force", "N", -100.0, 100.0, false),
            };
            let fid = cx.func_live(p.project, comp.id, name, def.kind, "fn", lbl, unit, dmin, dmax, is_pos, &p.func("fn"))?;
            let (pa, pb) = if rot { ("rotor", "stator") } else { ("slider", "guide") };
            let (a, b) = (frame(cx, pa)?, frame(cx, pb)?);
            let (pos, axis) = resolve_location(cx, p, pa, pb, a, b, [0.0, 0.0, 1.0])?;
            let guide = match p.choice("guide").as_str() {
                "Cylindrical" => 1,
                "Free" => if rot { 2 } else { 1 },
                _ => 0,
            };
            let id = if rot { cx.sim.motor_rot_add(mode, a, b, pos, axis, fid, guide) } else { cx.sim.motor_lin_add(mode, a, b, pos, axis, fid, guide) }?;
            if rot {
                cx.ch(name, "angle", "rad", Probe::Item(id, 0));
                cx.ch(name, "speed", "rad/s", Probe::Item(id, 1));
                cx.ch(name, "torque", "N·m", Probe::Item(id, 2));
                cx.ch(name, "angular acceleration", "rad/s²", Probe::Item(id, 4));
            } else {
                cx.ch(name, "position", "m", Probe::Item(id, 0));
                cx.ch(name, "speed", "m/s", Probe::Item(id, 1));
                cx.ch(name, "force", "N", Probe::Item(id, 2));
                cx.ch(name, "acceleration", "m/s²", Probe::Item(id, 4));
            }
            cx.ch(name, "power", "W", Probe::Item(id, 3));
            cx.resolved.push((comp.id, "motor location".into(), pos));
            if let Some(an) = cx.anchor(b, pos).or_else(|| cx.anchor(a, pos)) {
                let first = cx.anchor(a, pos);
                cx.visuals.push(match (crate::mechviz::glyph::GlyphKind::of(def.kind), first) {
                    (Some(gk), Some(first)) => Visual::Glyph { at: an, first, glyph: crate::mechviz::glyph::Glyph::joint(gk, axis), comp: comp.id, name: name.into() },
                    _ => Visual::Joint { at: an, axis, comp: comp.id, name: name.into() },
                });
                cx.arrows.push(ArrowMeta { comp: comp.id, name: name.into(), at: an, src: ArrowSrc::Item(id) });
            }
        }
        "hydraulic_actuator" => {
            let (fa, fb) = (frame(cx, "A")?, frame(cx, "B")?);
            let (pa, pb) = two_points(cx, p, fa, fb)?;
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            let fid = cx.func_live(p.project, comp.id, name, def.kind, "input", "Valve command", "-", -1.0, 1.0, false, &p.func("input"))?;
            let prm = [p.num("p_pump")?, p.num("p_tank")?, p.num("l1")?, p.num("l2")?, p.num("p1")?, p.num("p2")?, p.num("f0")?, p.num("piston_d")?, p.num("rod_d")?];
            if prm[7] <= 0.0 || prm[8] < 0.0 || prm[8] >= prm[7] {
                return Err(format!("{name}: the rod diameter must be smaller than the piston diameter (both positive)"));
            }
            let id = cx.sim.hydraulic_add(ia, ib, pa, pb, fid, prm)?;
            cx.ch(name, "actuator force", "N", Probe::Item(id, 0));
            cx.ch(name, "chamber pressure 1", "Pa", Probe::Item(id, 1));
            cx.ch(name, "chamber pressure 2", "Pa", Probe::Item(id, 2));
            cx.ch(name, "valve spool position", "-", Probe::Item(id, 3));
            cx.ch(name, "valve command", "-", Probe::Item(id, 4));
            let x = Anchor { body: ia, local: anchor_local(cx, ia, pa) };
            let y = Anchor { body: ib, local: anchor_local(cx, ib, pb) };
            cx.visuals.push(Visual::Link { a: x, b: y, style: LinkStyle::Actuator, comp: comp.id, l0: prm[2] + prm[3], r: 0.0 });
        }
        "shaft_body" | "shaft_body_trans" => {
            let s = shaft("shaft").ok_or("shaft interface is not connected")?;
            let b = body(cx, "body")?;
            let ty = if def.kind == "shaft_body" { 0 } else { 1 };
            let pos = if ty == 1 { p.vec3("pos")? } else { [0.0; 3] };
            let id = cx.sim.shaft_body_add(ty, s, b, p.vec3("axis")?, pos)?;
            cx.ch(name, if ty == 0 { "reaction torque on shaft" } else { "reaction force on shaft" }, if ty == 0 { "N·m" } else { "N" }, Probe::Item(id, 0));
        }
        "gearbox" => {
            let gs = cx.ground_shaft()?;
            let (a, b) = (shaft("in").unwrap_or(gs), shaft("out").unwrap_or(gs));
            let h = body(cx, "housing")?;
            let ty = if p.choice("type").starts_with("Angled") { 1 } else { 0 };
            let (d1, d2) = if ty == 0 { (p.vec3("dir")?, [0.0, 1.0, 0.0]) } else { (p.vec3("dir1")?, p.vec3("dir2")?) };
            let ratio = crate::mechviz::teeth::speed_ratio(p.num("ratio")?, p.int("teeth_in")? as i64, p.int("teeth_out")? as i64).map_err(|e| format!("{name}: {e}"))?;
            let id = cx.sim.shaft_gearbox_add(ty, a, b, h, ratio, d1, d2)?;
            cx.ch(name, "torque on input", "N·m", Probe::Item(id, 0));
            cx.ch(name, "torque on output", "N·m", Probe::Item(id, 1));
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                cx.ch(name, &format!("reaction torque on housing {l}"), "N·m", Probe::Item(id, 2 + k));
            }
        }
        k @ ("torsion_spring" | "gear" | "clutch" | "brake" | "motor_speed" | "motor_angle" | "torque_source" | "engine" | "planetary" | "torque_converter" | "elastic_gear" | "freewheel" | "applied_torque") => {
            let gs = cx.ground_shaft()?;
            let sh = |interface: &str| shaft(interface).unwrap_or(gs);
            match k {
                "torsion_spring" => {
                    let id = cx.sim.shaft_couple_add(0, sh("A"), sh("B"), -1, &[p.num("k")?, p.num("c")?, p.num("phase")?], -1, -1)?;
                    cx.ch(name, "torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "twist angle", "rad", Probe::Item(id, 1));
                    cx.ch(name, "twist rate", "rad/s", Probe::Item(id, 2));
                    cx.ch(name, "elastic energy", "J", Probe::Item(id, 3));
                }
                "elastic_gear" => {
                    let [ra, rb] = crate::mechviz::teeth::pair_radii(p.num("ra")?, p.num("rb")?, p.int("teeth_a")? as i64, p.int("teeth_b")? as i64).map_err(|e| format!("{name}: {e}"))?;
                    let id = cx.sim.shaft_couple_add(9, sh("A"), sh("B"), -1, &[ra, rb, p.boolean("internal") as i32 as f64, p.num("k")?, p.num("c")?], -1, -1)?;
                    cx.ch(name, "contact force", "N", Probe::Item(id, 0));
                }
                "freewheel" => {
                    let id = cx.sim.shaft_couple_add(10, sh("A"), sh("B"), -1, &[if p.choice("mode") == "Ratcheting" { 1.0 } else { 0.0 }, p.num("teeth")?, p.boolean("reverse") as i32 as f64], -1, -1)?;
                    cx.ch(name, "transmitted torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "relative speed", "rad/s", Probe::Item(id, 1));
                }
                "applied_torque" => {
                    let f = cx.func_live(p.project, comp.id, name, k, "torque", "Applied torque", "N·m", -50.0, 50.0, false, &p.func("torque"))?;
                    let id = cx.sim.shaft_couple_add(11, sh("shaft"), gs, -1, &[], f, -1)?;
                    cx.ch(name, "applied torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "shaft speed", "rad/s", Probe::Shaft(sh("shaft"), 1));
                    cx.ch(name, "power", "W", Probe::Prod(Arc::new(Probe::Item(id, 0)), Arc::new(Probe::Shaft(sh("shaft"), 1))));
                }
                "gear" => {
                    let ratio = crate::mechviz::teeth::speed_ratio(p.num("ratio")?, p.int("teeth_in")? as i64, p.int("teeth_out")? as i64).map_err(|e| format!("{name}: {e}"))?;
                    let id = cx.sim.shaft_couple_add(1, sh("in"), sh("out"), -1, &[ratio], -1, -1)?;
                    cx.ch(name, "torque on input", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "torque on output", "N·m", Probe::Item(id, 1));
                }
                "clutch" | "brake" => {
                    let lbl = if k == "clutch" { "Clutch" } else { "Brake" };
                    let f = cx.func_live(p.project, comp.id, name, k, "modulation", lbl, "-", 0.0, 1.0, false, &p.func("modulation"))?;
                    let (a, b) = if k == "clutch" { (sh("A"), sh("B")) } else { (sh("shaft"), gs) };
                    let id = cx.sim.shaft_couple_add(2, a, b, -1, &[p.num("tmax")?], f, -1)?;
                    cx.ch(name, "transmitted torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "slip speed", "rad/s", Probe::Item(id, 1));
                    cx.ch(name, "engagement", "-", Probe::Item(id, 2));
                    cx.ch(name, "dissipated power", "W", Probe::Item(id, 3));
                }
                "motor_speed" | "motor_angle" | "torque_source" => {
                    let (ty, key, lbl, unit, dmin, dmax, is_pos) = match k {
                        "motor_speed" => (3, "speed", "Speed", "rad/s", -50.0, 50.0, false),
                        "motor_angle" => (4, "angle", "Angle", "rad", -std::f64::consts::PI, std::f64::consts::PI, true),
                        _ => (5, "torque", "Torque", "N·m", -50.0, 50.0, false),
                    };
                    let f = cx.func_live(p.project, comp.id, name, k, key, lbl, unit, dmin, dmax, is_pos, &p.func(key))?;
                    let id = cx.sim.shaft_couple_add(ty, sh("out"), sh("stator"), -1, &[], f, -1)?;
                    cx.ch(name, "motor torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "relative angle", "rad", Probe::Item(id, 1));
                    cx.ch(name, "relative speed", "rad/s", Probe::Item(id, 2));
                    cx.ch(name, "power", "W", Probe::Item(id, 3));
                }
                "engine" => {
                    let f1 = cx.func(&p.func("curve"))?;
                    let f2 = cx.func_live(p.project, comp.id, name, k, "throttle", "Throttle", "-", 0.0, 1.0, false, &p.func("throttle"))?;
                    let id = cx.sim.shaft_couple_add(6, sh("crank"), sh("block"), -1, &[], f1, f2)?;
                    cx.ch(name, "engine torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "engine speed", "rad/s", Probe::Item(id, 1));
                    cx.ch(name, "throttle", "-", Probe::Item(id, 2));
                    cx.ch(name, "power", "W", Probe::Item(id, 3));
                }
                "planetary" => {
                    let t0 = crate::mechviz::teeth::willis_t0(p.num("t0")?, p.int("teeth_sun")? as i64, p.int("teeth_ring")? as i64).map_err(|e| format!("{name}: {e}"))?;
                    let id = cx.sim.shaft_couple_add(7, sh("carrier"), sh("ring"), sh("sun"), &[t0], -1, -1)?;
                    cx.ch(name, "torque on carrier", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "torque on ring", "N·m", Probe::Item(id, 1));
                    cx.ch(name, "torque on sun", "N·m", Probe::Item(id, 2));
                }
                _ => {
                    let f1 = cx.func(&p.func("capacity"))?;
                    let f2 = cx.func(&p.func("torque_ratio"))?;
                    let id = cx.sim.shaft_couple_add(8, sh("impeller"), sh("turbine"), sh("stator"), &[], f1, f2)?;
                    cx.ch(name, "impeller torque", "N·m", Probe::Item(id, 0));
                    cx.ch(name, "turbine torque", "N·m", Probe::Item(id, 1));
                    cx.ch(name, "speed ratio", "-", Probe::Item(id, 2));
                }
            }
        }
        // ---------------------------------------------------------------- boundary conditions
        "fixed_support" | "prescribed_motion" | "force" | "pressure" | "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc" | "heat_source" | "heat_source_moving" | "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region" => {
            if crate::validate::analysis_map::is_wired_to_am_analysis(p.project, comp.id) {
                return Ok(());
            }
            let interface = &def.interfaces[0].name;
            // supports of peridynamic regions are applied when the matter is created
            let on_peri = p.project.connections.iter().any(|c| {
                let o = if c.a.comp == comp.id { Some((c.b.comp, &c.b.interface)) } else if c.b.comp == comp.id { Some((c.a.comp, &c.a.interface)) } else { None };
                o.map(|(id, pt)| pt == "region" && p.project.comp(id).map(|x| x.kind == "peri_solid").unwrap_or(false)).unwrap_or(false)
            });
            if on_peri {
                if def.kind != "fixed_support" {
                    return Err("only a Fixed Support can be wired to a peridynamic region".into());
                }
                return Ok(());
            }
            let Some(r) = rf(interface) else { return Err("is not connected to anything: wire its interface to the body, node or connection area it acts on".into()) };
            boundary_condition(cx, comp, def.kind, p, &r)?;
        }
        "point_probe" => {
            let Some(r) = rf("at") else { return Err("is not connected to anything: wire its 'at' interface to the body or connection area it measures".into()) };
            match r {
                Ref::Frame(FrameRef::Body(b)) => {
                    let lp = p.vec3("point")?;
                    let s = cx.sim.body_get(b);
                    let w0 = add([s[0], s[1], s[2]], qrot([s[3], s[4], s[5], s[6]], lp));
                    let labels = ["position x", "position y", "position z", "velocity x", "velocity y", "velocity z", "acceleration x", "acceleration y", "acceleration z", "speed |v|", "displacement x", "displacement y", "displacement z"];
                    let units = ["m", "m", "m", "m/s", "m/s", "m/s", "m/s²", "m/s²", "m/s²", "m/s", "m", "m", "m"];
                    for k in 0..13 {
                        cx.ch(name, labels[k], units[k], Probe::Point(b, lp, k, w0));
                    }
                    cx.visuals.push(Visual::Marker { at: Anchor { body: b, local: lp }, comp: comp.id, name: name.into(), kind: '⌖' });
                }
                Ref::Frame(FrameRef::Node(n)) | Ref::NodeXyz(n) => cx.node_disp_channels(name, "node", n),
                Ref::Set(s) => {
                    let s = s.clone();
                    cx.set_channels(name, "area", &s);
                    cx.visuals.push(Visual::Marker { at: Anchor { body: -1, local: s.center }, comp: comp.id, name: name.into(), kind: '⌖' });
                }
                _ => return Err("must be connected to a body, node or connection area".into()),
            }
        }
        "relative_probe" => {
            let (ia, ib) = (body(cx, "A")?, body(cx, "B")?);
            let (pa, pb) = (p.vec3("pa")?, p.vec3("pb")?);
            let labels = ["distance", "distance rate", "relative position x", "relative position y", "relative position z", "relative velocity x", "relative velocity y", "relative velocity z"];
            let units = ["m", "m/s", "m", "m", "m", "m/s", "m/s", "m/s"];
            for k in 0..8 {
                cx.ch(name, labels[k], units[k], Probe::Relative(ia, pa, ib, pb, k));
            }
        }
        "beam_stress" => {
            let parts = Arc::new(cx.beam_parts.clone());
            if parts.is_empty() {
                return Err("needs at least one FE Line Part with IGA beam elements".into());
            }
            cx.ch(name, "max. beam stress (axial + bending)", "Pa", Probe::BeamStress(parts, p.num("t_skip")?));
        }
        "energy_probe" => {
            for (k, (l, u)) in [("kinetic energy (bodies)", "J"), ("kinetic energy (shafts)", "J"), ("potential energy (gravity)", "J"), ("number of contacts", "-"), ("total mechanical energy", "J"), ("elastic energy (springs)", "J")].iter().enumerate() {
                cx.ch(name, l, u, Probe::Energy(k));
            }
            // solver diagnostics, constraint drift and contact statistics of the whole model
            let diag = [
                ("Newton iterations per step", "-"),
                ("linear solver iterations", "-"),
                ("linear solver residual", "-"),
                ("wall time per step", "s"),
                ("real-time factor (wall time / simulated time)", "-"),
                ("max. constraint violation (all links)", "m"),
                ("max. contact penetration depth", "m"),
                ("max. normal contact force", "N"),
                ("total normal contact force", "N"),
            ];
            for (k, (l, u)) in diag.iter().enumerate() {
                cx.ch(name, l, u, Probe::SysStat(k));
            }
        }
        // consumed when the assembled vehicle is built / evaluated after the run
        k if crate::vehicle::is_subsystem(k) || k == "vehicle_metrics" || crate::wbm_link::is_acoustic(k) => {}
        k if crate::vehicle::is_vehicle_connector(k) => {
            let v = match rf("vehicle") {
                Some(Ref::Vehicle(v)) => v,
                _ => return Err("is not connected to a vehicle".into()),
            };
            crate::vehicle::connect(cx, def.kind, p, v, veh_terrain)?;
        }
        k if crate::wbm_link::is_wbm(k) || crate::acoustics1d::is_rayleigh(k) || crate::pde::vibroacoustic_cavity::is_cavity(k) => {
            // the part wired to the 'body' interface: a rigid body, or an FE solid or shell part (any of its areas)
            let fe_part = p
                .project
                .connections
                .iter()
                .filter_map(|c| if c.a.comp == comp.id && c.a.interface == "body" { Some(c.b.comp) } else if c.b.comp == comp.id && c.b.interface == "body" { Some(c.a.comp) } else { None })
                .find(|id| p.project.comp(*id).map(|c| c.kind == "fe_solid" || c.kind == "fe_shell").unwrap_or(false));
            let body = match rf("body") {
                Some(Ref::Frame(FrameRef::Body(b))) => Some(b),
                Some(Ref::Frame(FrameRef::Ground)) | None => None,
                Some(_) if fe_part.is_some() => None,
                Some(_) => return Err("the body interface must be connected to a rigid body or to an FE Solid or Shell Part".into()),
            };
            let info = body.map(|b| {
                let (sh, d) = cx.body_shape.get(&b).copied().unwrap_or((0, [0.2; 3]));
                (b, sh, d)
            });
            cx.analyses.push(AnalysisReq { comp: comp.id, body: info, fe: fe_part });
        }
        _ => {}
    }
    Ok(())
}

fn anchor_local(cx: &mut Ctx, body: i32, world: [f64; 3]) -> [f64; 3] {
    if body < 0 {
        return world;
    }
    let s = cx.sim.body_get(body);
    qrot([s[3], -s[4], -s[5], -s[6]], sub(world, [s[0], s[1], s[2]]))
}

fn boundary_condition(cx: &mut Ctx, comp: &crate::model::Component, kind: &str, p: &P, r: &Ref) -> Result<(), String> {
    let name = comp.name.as_str();
    let marker_at = |cx: &mut Ctx, r: &Ref| -> Anchor {
        match r {
            Ref::Frame(FrameRef::Body(b)) => Anchor { body: *b, local: [0.0; 3] },
            Ref::Frame(FrameRef::Node(n)) | Ref::NodeXyz(n) => {
                let q = cx.sim.node_get(*n);
                Anchor { body: -1, local: [q[0], q[1], q[2]] }
            }
            Ref::Set(s) => Anchor { body: -1, local: s.center },
            _ => Anchor { body: -1, local: [0.0; 3] },
        }
    };
    let glyph = match kind {
        "fixed_support" => '⊓',
        "prescribed_motion" => '⇝',
        "force" => 'F',
        "pressure" => 'P',
        "temperature_bc" => 'T',
        "heat_flux_bc" => 'q',
        "convection_bc" => 'h',
        "radiation_bc" => '☀',
        "heat_source" | "heat_source_moving" => '♨',
        _ => 'V',
    };
    let at = marker_at(cx, r);
    cx.visuals.push(Visual::Marker { at, comp: comp.id, name: name.into(), kind: glyph });
    let thermal_only = |what: &str| format!("{what} needs a thermal part (multiphysics thermal / thermo-elastic or scalar heat conduction); it is connected to {}", describe(r));
    match kind {
        "fixed_support" => {
            let mask: [f64; 6] = ["cx", "cy", "cz", "crx", "cry", "crz"].map(|k| p.boolean(k) as i32 as f64);
            let all = mask.iter().all(|m| *m > 0.5);
            match r {
                Ref::Frame(FrameRef::Ground) => cx.log.push(format!("{name}: connected to ground only — nothing to support")),
                // a boundary node of a modally reduced part keeps the constraint: the reduction needs its DOFs
                Ref::Frame(FrameRef::Node(n)) if all && !cx.modal_node_ranges.iter().any(|&(f, c)| (f..f + c).contains(n)) => {
                    // fully fixed single node (rotational FE node, e.g. a beam end): exact, like the node-set path, instead
                    // of a penalty / Lagrange constraint (which is stiffness-limited with diagonal lumping and explicit steps)
                    cx.sim.node_fix(*n, true);
                    cx.support_channels(name, &[], &[*n], None, true)?;
                }
                Ref::Frame(f @ (FrameRef::Body(_) | FrameRef::Node(_))) => {
                    let id = cx.sim.support_add(*f, mask)?;
                    cx.reaction_channels(name, id, false);
                }
                Ref::NodeXyz(n) => {
                    let (mut items, mut fixed) = (vec![], vec![]);
                    let rot_mask = [mask[3], mask[4], mask[5]];
                    let any_trans = mask[..3].iter().any(|m| *m > 0.5);
                    let any_rot = rot_mask.iter().any(|m| *m > 0.5);
                    if all {
                        cx.sim.node_fix(*n, true);
                        fixed.push(*n);
                    } else {
                        if mask[..3].iter().all(|m| *m > 0.5) {
                            if let Some(id) = cx.sim.node_fix_pos(*n)? {
                                items.push(id);
                            } else {
                                fixed.push(*n);
                            }
                        } else if any_trans {
                            items.push(cx.sim.node_support_add(*n, [mask[0], mask[1], mask[2]])?);
                        }
                        if any_rot {
                            cx.sim.node_slope_support_add(*n, rot_mask)?;
                        }
                    }
                    cx.support_channels(name, &items, &fixed, None, false)?;
                }
                Ref::Set(s) => {
                    if s.scalar {
                        return Err("scalar-field parts have no displacements to support".into());
                    }
                    if let Some(m) = s.mp {
                        if !mask[..3].iter().all(|m| *m > 0.5) {
                            cx.log.push(format!("{name}: multiphysics parts support only fully fixed nodes; all translations fixed"));
                        }
                        cx.sim.mp_nodes_bc(m, &s.nodes, 0, 0.0, -1)?;
                        cx.support_channels(name, &[], &s.nodes, Some(m), false)?;
                    } else {
                        let (mut items, mut fixed) = (vec![], vec![]);
                        // boundary nodes of a modally reduced part keep a constraint link (as in the single-node case above): nodes
                        // fixed in the full state drop out of the degrees of freedom the reduction works on, and the reduced part
                        // then moves as a free body
                        let reduced = s.rot && s.nodes.first().is_some_and(|n| cx.modal_node_ranges.iter().any(|&(f, c)| (f..f + c).contains(n)));
                        let rot_mask = [mask[3], mask[4], mask[5]];
                        let any_trans = mask[..3].iter().any(|m| *m > 0.5);
                        let any_rot = rot_mask.iter().any(|m| *m > 0.5);
                        for n in &s.nodes {
                            if all && !reduced {
                                cx.sim.node_fix(*n, true);
                                fixed.push(*n);
                            } else if s.rot {
                                items.push(cx.sim.support_add(FrameRef::Node(*n), mask)?);
                            } else {
                                if mask[..3].iter().all(|m| *m > 0.5) {
                                    if let Some(id) = cx.sim.node_fix_pos(*n)? {
                                        items.push(id);
                                    } else {
                                        fixed.push(*n);
                                    }
                                } else if any_trans {
                                    items.push(cx.sim.node_support_add(*n, [mask[0], mask[1], mask[2]])?);
                                }
                                if any_rot {
                                    cx.sim.node_slope_support_add(*n, rot_mask)?;
                                }
                            }
                        }
                        // BST shells have no rotational node coordinates: fixed rotations clamp the boundary edges
                        if !s.rot && s.part_dim == 2 && mask[3..].iter().all(|m| *m > 0.5) {
                            let k = cx.sim.bst_clamp_edges(&s.nodes)?;
                            if k > 0 {
                                cx.log.push(format!("{name}: {k} boundary edges of BST shells clamped"));
                            }
                        }
                        cx.support_channels(name, &items, &fixed, None, s.rot)?;
                    }
                }
                _ => return Err(format!("cannot support {}", describe(r))),
            }
        }
        "prescribed_motion" => {
            let (spec_x, spec_y, spec_z, spec_a) = (p.func("x"), p.func("y"), p.func("z"), p.func("angle"));
            let all_zero = spec_x == (FnSpec::Const { v: 0.0 })
                && spec_y == (FnSpec::Const { v: 0.0 })
                && spec_z == (FnSpec::Const { v: 0.0 })
                && spec_a == (FnSpec::Const { v: 0.0 });
            let mut motion_fn = |key: &str, lbl: &str, unit: &str, dmin: f64, dmax: f64, spec: &FnSpec| -> Result<i32, String> {
                if !cx.interactive {
                    return cx.func_or(spec, 0.0);
                }
                if all_zero || *spec != (FnSpec::Const { v: 0.0 }) {
                    cx.func_live(p.project, comp.id, name, kind, key, lbl, unit, dmin, dmax, true, spec)
                } else {
                    Ok(-1)
                }
            };
            let fx = motion_fn("x", "Displacement X", "m", -1.0, 1.0, &spec_x)?;
            let fy = motion_fn("y", "Displacement Y", "m", -1.0, 1.0, &spec_y)?;
            let fz = motion_fn("z", "Displacement Z", "m", -1.0, 1.0, &spec_z)?;
            let fa = motion_fn("angle", "Rotation angle", "rad", -std::f64::consts::PI, std::f64::consts::PI, &spec_a)?;
            let b = match r {
                Ref::Frame(FrameRef::Body(b)) => *b,
                Ref::Frame(FrameRef::Ground) => return Err("is connected to ground only: wire it to a body or FE part (a support or load on ground does nothing)".into()),
                other => match other {
                    Ref::Set(s) if s.mp.is_some() => {
                        let b = cx.aux_body(s.center)?;
                        cx.sim.mp_nodes_bc(s.mp.unwrap(), &s.nodes, 2, b as f64, -1)?;
                        b
                    }
                    _ => match cx.frame_of(other)? {
                        FrameRef::Body(b) => b,
                        FrameRef::Node(n) => {
                            let q = cx.sim.node_get(n);
                            let b = cx.aux_body([q[0], q[1], q[2]])?;
                            cx.sim.node_attach(n, b)?;
                            b
                        }
                        FrameRef::Ground => return Err("is connected to ground only: wire it to a body or FE part (a support or load on ground does nothing)".into()),
                    },
                },
            };
            let id = cx.sim.motion_add(b, fx, fy, fz, p.vec3("axis")?, fa)?;
            // imposed displacement / rotation and their rates, then the reaction of the imposed motion
            for ((l, key), fid) in [("x", "x"), ("y", "y"), ("z", "z")].iter().zip([fx, fy, fz]) {
                let f = if fid >= 0 { fid } else { cx.func(&p.func(key))? };
                cx.ch(name, &format!("imposed displacement {l}"), "m", Probe::Func(f, 1.0));
                cx.ch(name, &format!("imposed velocity {l}"), "m/s", Probe::FuncDer(f, 1.0));
            }
            let fa_ch = if fa >= 0 { fa } else { cx.func(&spec_a)? };
            cx.ch(name, "imposed rotation angle", "rad", Probe::Func(fa_ch, 1.0));
            cx.ch(name, "imposed angular velocity", "rad/s", Probe::FuncDer(fa_ch, 1.0));
            cx.reaction_channels(name, id, false);
        }
        "force" => {
            let torque = p.choice("type") == "Moment";
            let comp_mode = p.choice("mode").starts_with("Components");
            let comps: Vec<([f64; 3], FnSpec, &str)> = if comp_mode {
                vec![([1.0, 0.0, 0.0], p.func("fx"), "fx"), ([0.0, 1.0, 0.0], p.func("fy"), "fy"), ([0.0, 0.0, 1.0], p.func("fz"), "fz")]
            } else {
                vec![(p.vec3("dir")?, p.func("fn"), "fn")]
            };
            let unit = if torque { "N·m" } else { "N" };
            let (dmin, dmax) = if torque { (-50.0, 50.0) } else { (-100.0, 100.0) };
            for (k, (d, f, key)) in comps.iter().enumerate() {
                if *f == (FnSpec::Const { v: 0.0 }) && comps.len() > 1 {
                    continue;
                }
                let ctrl_lbl = if comps.len() > 1 {
                    format!("{} {}", if torque { "Moment" } else { "Force" }, ["X", "Y", "Z"][k])
                } else {
                    if torque { "Moment" } else { "Force" }.to_string()
                };
                let fid = cx.func_live(p.project, comp.id, name, kind, key, &ctrl_lbl, unit, dmin, dmax, false, f)?;
                let mag = norm(*d);
                let lbl = if comps.len() > 1 { format!("applied {} {}", if torque { "moment" } else { "force" }, ["x", "y", "z"][k]) } else { format!("applied {}", if torque { "moment" } else { "force" }) };
                cx.ch(name, &lbl, unit, Probe::Func(fid, mag));
                if comps.len() == 1 && d.iter().filter(|c| c.abs() > 1e-12).count() > 1 {
                    // direction × f(t): the components of the vector as well
                    for (j, ax) in ["x", "y", "z"].iter().enumerate() {
                        cx.ch(name, &format!("{lbl} {ax}{}", if p.boolean("local") { " (body frame)" } else { "" }), unit, Probe::Func(fid, d[j]));
                    }
                }
                match r {
                    Ref::Frame(FrameRef::Body(b)) => {
                        let pt_in = p.vec3("point")?;
                        let (pt, mode) = if p.boolean("local") {
                            (pt_in, 1)
                        } else if torque {
                            (pt_in, 0)
                        } else if p.boolean("point_local") {
                            (pt_in, 2)
                        } else if p.boolean("point_space_fixed") {
                            (pt_in, 0)
                        } else {
                            // Default: `point` is given in world coordinates at t = 0 and attached
                            // to that material point on the body (mode 2) so translating bodies do
                            // not accumulate a spurious (-Δx) × F torque while the force keeps its
                            // global direction.
                            let st = cx.sim.body_get(*b);
                            let p_ref0 = [st[0], st[1], st[2]];
                            let q_ref0 = [st[3], st[4], st[5], st[6]];
                            (quat_rotate_back(q_ref0, sub(pt_in, p_ref0)), 2)
                        };
                        cx.sim.body_load_ex(*b, torque, pt, *d, mode, fid)?;
                    }
                    Ref::Frame(FrameRef::Node(n)) | Ref::NodeXyz(n) if !torque => {
                        cx.sim.node_load(*n, *d, fid)?;
                    }
                    Ref::Set(s) if !torque => {
                        if s.scalar {
                            return Err("forces cannot act on a scalar-field part".into());
                        }
                        let per_node = p.choice("distribute").starts_with("Per");
                        // total force on a surface: shared like a uniform traction (consistent nodal
                        // loads over the faces); otherwise, or per node, equal shares
                        let mut shares: Vec<(i32, f64)> = vec![];
                        if !per_node && !s.facets.is_empty() {
                            let pos_map: HashMap<i32, [f64; 3]> = s.nodes.iter().copied().zip(s.pos.iter().copied()).collect();
                            let mut acc: HashMap<i32, f64> = HashMap::new();
                            let mut area = 0.0;
                            for (nodes, a) in &s.facets {
                                let fa = norm(*a);
                                area += fa;
                                if (nodes.len() == 6 || nodes.len() == 8) && fa > 0.0 && nodes.iter().all(|n| pos_map.contains_key(n)) {
                                    let pts: Vec<[f64; 3]> = nodes.iter().map(|n| pos_map[n]).collect();
                                    let mut na = crate::fe::curved_facet_nodal_areas(&pts);
                                    let na_sum = na.iter().fold([0.0; 3], |s0, v| add(s0, *v));
                                    if dot3(na_sum, *a) < 0.0 {
                                        for v in &mut na {
                                            *v = scale(*v, -1.0);
                                        }
                                    }
                                    let n_hat = scale(*a, 1.0 / fa);
                                    for (n, av) in nodes.iter().zip(&na) {
                                        *acc.entry(*n).or_insert(0.0) += dot3(*av, n_hat);
                                    }
                                } else {
                                    for (n, w) in nodes.iter().zip(facet_weights(nodes.len())) {
                                        *acc.entry(*n).or_insert(0.0) += w * fa;
                                    }
                                }
                            }
                            if area > 0.0 {
                                let mut v: Vec<(i32, f64)> = acc.into_iter().map(|(n, w)| (n, w / area)).collect();
                                v.sort_by_key(|x| x.0);
                                shares = v;
                            }
                        }
                        if shares.is_empty() {
                            let per = if per_node { 1.0 } else { 1.0 / s.nodes.len().max(1) as f64 };
                            shares = s.nodes.iter().map(|n| (*n, per)).collect();
                        }
                        for (n, w) in shares {
                            match s.mp {
                                Some(m) => cx.sim.mp_node_load(m, n, scale(*d, w), fid)?,
                                None => {
                                    cx.sim.node_load(n, scale(*d, w), fid)?;
                                }
                            }
                        }
                    }
                    Ref::Frame(FrameRef::Ground) => return Err("is connected to ground only: wire it to a body or FE part (a support or load on ground does nothing)".into()),
                    other => {
                        // moments on nodes / node sets act through a rigid spider frame (a rotational
                        // node gets a small auxiliary body welded to it)
                        let b = match other {
                            Ref::Frame(FrameRef::Node(n)) => {
                                let key = 1_000_000_000 + *n as usize;
                                match cx.aux.get(&key) {
                                    Some(b) => *b,
                                    None => {
                                        let q = cx.sim.node_get(*n);
                                        let b = cx.aux_body([q[0], q[1], q[2]])?;
                                        cx.sim.node_attach(*n, b)?;
                                        cx.aux.insert(key, b);
                                        b
                                    }
                                }
                            }
                            _ => cx.frame_of(other)?.body_id().unwrap_or(-1),
                        };
                        cx.sim.body_load(b, torque, [0.0; 3], *d, false, fid)?;
                    }
                }
            }
        }
        "pressure" => {
            let Ref::Set(s) = r else { return Err(format!("needs a surface (shell part, plate surface or solid connection area), not {}", describe(r))) };
            if s.facets.is_empty() {
                return Err(format!("{} has no boundary faces / shell elements to load", s.label));
            }
            let fid = cx.func_live(p.project, comp.id, name, kind, "fn", "Pressure scale", "-", 0.0, 2.0, false, &p.func("fn"))?;
            let pr = p.num("p")? * if p.boolean("flip") { -1.0 } else { 1.0 };
            let pos_map: HashMap<i32, [f64; 3]> = s.nodes.iter().copied().zip(s.pos.iter().copied()).collect();
            let mut total = [0.0; 3];
            let mut acc: HashMap<i32, [f64; 3]> = HashMap::new();
            for (nodes, a) in &s.facets {
                // Consistent nodal loads of a uniform pressure:
                //   f_a = -\int_{\Gamma_e} p N_a(\xi,\eta) (x_{,\xi} \times x_{,\eta}) d\xi d\eta
                // Evaluated directly via surface Gauss quadrature on curved quadratic Tri6/Quad8
                // (and warped Quad4) facets; falls back to linear facet_weights when node coords
                // are unavailable.
                if matches!(nodes.len(), 4 | 6 | 8) && nodes.iter().all(|n| pos_map.contains_key(n)) {
                    let pts: Vec<[f64; 3]> = nodes.iter().map(|n| pos_map[n]).collect();
                    let mut na = crate::fe::curved_facet_nodal_areas(&pts);
                    let na_sum = na.iter().fold([0.0; 3], |s0, v| add(s0, *v));
                    if dot3(na_sum, *a) < 0.0 {
                        for v in &mut na {
                            *v = scale(*v, -1.0);
                        }
                    }
                    for (n, av) in nodes.iter().zip(&na) {
                        let f = scale(*av, -pr);
                        let e = acc.entry(*n).or_insert([0.0; 3]);
                        *e = add(*e, f);
                        total = add(total, f);
                    }
                } else {
                    for (n, w) in nodes.iter().zip(facet_weights(nodes.len())) {
                        let f = scale(*a, -pr * w);
                        let e = acc.entry(*n).or_insert([0.0; 3]);
                        *e = add(*e, f);
                    }
                    total = add(total, scale(*a, -pr));
                }
            }
            for (n, f) in acc {
                match s.mp {
                    Some(m) => cx.sim.mp_node_load(m, n, f, fid)?,
                    None => {
                        cx.sim.node_load(n, f, fid)?;
                    }
                }
            }
            cx.ch(name, "applied pressure", "Pa", Probe::Func(fid, pr));
            for (k, l) in ["x", "y", "z"].iter().enumerate() {
                cx.ch(name, &format!("resultant force {l}"), "N", Probe::Func(fid, total[k]));
            }
            cx.ch(name, "resultant force |F|", "N", Probe::Func(fid, norm(total)));
        }
        "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc" | "heat_source" | "heat_source_moving" | "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region" => {
            let Ref::Set(s) = r else { return Err(thermal_only("this boundary condition")) };
            if matches!(kind, "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region") {
                // electrostatics: collected on the part's builder, set up in Chrono once the part is complete
                if !s.scalar || s.thermal {
                    return Err("needs an electrostatics part (Scalar field: electrostatics)".into());
                }
                let Some(eb) = cx.electro.iter_mut().find(|e| s.nodes.first().map(|n| e.owns(*n)).unwrap_or(false)) else {
                    return Err("is not on an electrostatics part".into());
                };
                match kind {
                    "voltage_bc" => {
                        let wired = p.project.connections.iter().any(|c| (c.a.comp == comp.id && c.a.interface == "pin") || (c.b.comp == comp.id && c.b.interface == "pin"));
                        eb.add_electrode(comp.id, name, &s.nodes, p.func("V"), wired)?;
                    }
                    "space_charge" => eb.add_volume_charge(name, &s.elems, p.func("rho"))?,
                    "surface_charge" => eb.add_surface_charge(name, &s.facets, p.func("sigma_s"))?,
                    _ => {
                        let vol = eb.set_region(name, &s.elems, p.num("eps")?, p.num("sigma")?)?;
                        cx.ch(name, "region volume", "m³", Probe::Value(vol));
                    }
                }
                return Ok(());
            }
            if !s.thermal {
                return Err(thermal_only("this thermal boundary condition"));
            }
            match (kind, s.mp, s.scalar) {
                ("temperature_bc", Some(m), _) => {
                    let f = cx.func_live(p.project, comp.id, name, kind, "T", "Temperature", "K", 200.0, 500.0, false, &p.func("T"))?;
                    cx.sim.mp_nodes_bc(m, &s.nodes, 1, 1.0, f)?;
                    // imposed temperature, resulting surface temperature and the heat flow the boundary feeds into the part
                    cx.ch(name, "imposed temperature", "K", Probe::Func(f, 1.0));
                    let sr = Arc::new(SetRef { nodes: s.nodes.clone(), mp: s.mp, reference: s.pos.clone() });
                    cx.ch(name, "surface temperature (mean)", "K", Probe::SetTemp(sr, 2));
                    let mon = cx.sim.monitor_add(0, m, &s.nodes)?;
                    cx.ch(name, "heat flow into part", "W", Probe::Monitor(mon, 0));
                }
                ("temperature_bc", None, true) => {
                    let f = cx.func_live(p.project, comp.id, name, kind, "T", "Temperature", "K", 200.0, 500.0, false, &p.func("T"))?;
                    for n in &s.nodes {
                        cx.sim.node_scalar_bc(*n, true, 1.0, f)?;
                    }
                    cx.ch(name, "imposed temperature", "K", Probe::Func(f, 1.0));
                    cx.ch(name, "surface temperature (mean)", "K", Probe::Field(Arc::new(s.nodes.clone()), 2));
                }
                ("heat_flux_bc" | "convection_bc" | "radiation_bc", Some(m), _) => {
                    let (ty, key, lbl, unit, dmin, dmax, par) = match kind {
                        "heat_flux_bc" => (2, "q", "Heat flux", "W/m²", -10_000.0, 10_000.0, vec![]),
                        "convection_bc" => (3, "Tinf", "Fluid temperature", "K", 200.0, 500.0, vec![p.num("h")?]),
                        _ => (5, "Tenv", "Environment temp", "K", 200.0, 500.0, vec![p.num("emissivity")?]),
                    };
                    let f = cx.func_live(p.project, comp.id, name, kind, key, lbl, unit, dmin, dmax, false, &p.func(key))?;
                    if s.facet_elems.is_empty() {
                        return Err(format!("{} has no boundary faces", s.label));
                    }
                    let nc = s.facet_elems[0].1.len();
                    let elems: Vec<i32> = s.facet_elems.iter().map(|x| x.0).collect();
                    let corners: Vec<i32> = s.facet_elems.iter().flat_map(|x| x.1.clone()).collect();
                    cx.sim.mp_faces_bc(m, &elems, &corners, nc, ty, &par, f)?;
                    // applied flux / fluid or environment temperature, surface temperature and the heat flow into the part
                    let area: f64 = s.facets.iter().map(|(_, a)| norm(*a)).sum();
                    cx.ch(name, "loaded area", "m²", Probe::Value(area));
                    let sr = Arc::new(SetRef { nodes: s.nodes.clone(), mp: s.mp, reference: s.pos.clone() });
                    match kind {
                        "heat_flux_bc" => {
                            cx.ch(name, "applied heat flux", "W/m²", Probe::Func(f, 1.0));
                            cx.ch(name, "heat flow into part", "W", Probe::Func(f, area));
                        }
                        _ => {
                            let rad = kind == "radiation_bc";
                            let coef = if rad { p.num("emissivity")? * 5.670374419e-8 * area } else { p.num("h")? * area };
                            cx.ch(name, if rad { "environment temperature" } else { "fluid temperature" }, "K", Probe::SurfHeat { set: sr.clone(), fid: f, coef, rad, what: 1 });
                            cx.ch(name, "surface temperature (mean)", "K", Probe::SetTemp(sr.clone(), 2));
                            cx.ch(name, "heat flow into part", "W", Probe::SurfHeat { set: sr, fid: f, coef, rad, what: 0 });
                        }
                    }
                }
                ("heat_flux_bc", None, true) => {
                    // lumped nodal heat input q·A/n
                    let f = cx.func_live(p.project, comp.id, name, kind, "q", "Heat flux", "W/m²", -10_000.0, 10_000.0, false, &p.func("q"))?;
                    let mut acc: HashMap<i32, f64> = HashMap::new();
                    for (nodes, a) in &s.facets {
                        for n in nodes {
                            *acc.entry(*n).or_insert(0.0) += norm(*a) / nodes.len() as f64;
                        }
                    }
                    let area: f64 = acc.values().sum();
                    for (n, w) in acc {
                        cx.sim.node_scalar_bc(n, false, w, f)?;
                    }
                    cx.ch(name, "applied heat flux", "W/m²", Probe::Func(f, 1.0));
                    cx.ch(name, "heat flow into part", "W", Probe::Func(f, area));
                    cx.ch(name, "surface temperature (mean)", "K", Probe::Field(Arc::new(s.nodes.clone()), 2));
                }
                ("heat_source", Some(m), _) => {
                    let f = cx.func_live(p.project, comp.id, name, kind, "q", "Heat generation", "W/m³", 0.0, 1e6, false, &p.func("q"))?;
                    cx.sim.mp_volume_bc(m, &s.elems, f)?;
                    let vol = cx.sim.mp_volume(m, &s.elems);
                    cx.ch(name, "applied heat generation", "W/m³", Probe::Func(f, 1.0));
                    cx.ch(name, "heat power", "W", Probe::Func(f, vol));
                    cx.ch(name, "heated volume", "m³", Probe::Value(vol));
                }
                ("heat_source", None, true) => {
                    let f = cx.func_live(p.project, comp.id, name, kind, "q", "Heat generation", "W/m³", 0.0, 1e6, false, &p.func("q"))?;
                    for (n, v) in s.nodes.iter().zip(&s.node_vol) {
                        cx.sim.node_scalar_bc(*n, false, *v, f)?;
                    }
                    let vol: f64 = s.node_vol.iter().sum();
                    cx.ch(name, "applied heat generation", "W/m³", Probe::Func(f, 1.0));
                    cx.ch(name, "heat power", "W", Probe::Func(f, vol));
                    cx.ch(name, "heated volume", "m³", Probe::Value(vol));
                }
                ("heat_source_moving", Some(m), _) => {
                    let src = crate::am::heat_source_from_component(&p, p.project.study.t_end)?;
                    let (src_kind, params) = match src.kind {
                        crate::am::WeldHeatSourceKind::GoldakDoubleEllipsoid {
                            a_front_m,
                            a_rear_m,
                            b_half_m,
                            c_depth_m,
                            f_front,
                        } => {
                            let ff = f_front.unwrap_or_else(|| 2.0 * a_front_m / (a_front_m + a_rear_m).max(1e-12));
                            (0i32, vec![a_front_m, a_rear_m, b_half_m, c_depth_m, ff, 2.0 - ff, src.efficiency, 1.0])
                        }
                        crate::am::WeldHeatSourceKind::GaussianSurface { radius_m } => {
                            (1i32, vec![radius_m, (radius_m * 0.5).max(1e-4), src.efficiency, 1.0])
                        }
                    };
                    let mut wps = Vec::with_capacity(src.waypoints.len() * 8);
                    for w in &src.waypoints {
                        wps.extend_from_slice(&[w.t_s, w.pos_m[0], w.pos_m[1], w.pos_m[2], w.up[0], w.up[1], w.up[2], w.power_w]);
                    }
                    cx.sim.mp_moving_heat_source_add(m, &s.elems, src_kind, &params, &wps, 3)?;
                    let vol = cx.sim.mp_volume(m, &s.elems);
                    let p_pts: Vec<[f64; 2]> = src.waypoints.iter().map(|w| [w.t_s, w.power_w * src.efficiency]).collect();
                    let f_p = cx.func_live(p.project, comp.id, name, kind, "power", "Effective heat power", "W", 0.0, 1e6, false, &FnSpec::Table { pts: p_pts })?;
                    cx.ch(name, "heat power", "W", Probe::Func(f_p, 1.0));
                    cx.ch(name, "heated volume", "m³", Probe::Value(vol));
                }
                ("heat_source_moving", None, true) => {
                    let src = crate::am::heat_source_from_component(&p, p.project.study.t_end)?;
                    let t_end = src
                        .waypoints
                        .last()
                        .map(|w| w.t_s)
                        .unwrap_or(p.project.study.t_end)
                        .max(p.project.study.t_end)
                        .max(1e-3);
                    let n_samp = 81usize;
                    let vol: f64 = s.node_vol.iter().sum();
                    let mut step_p = vec![0.0; n_samp];
                    for ((&node_id, &node_v), &pos) in s.nodes.iter().zip(&s.node_vol).zip(&s.pos) {
                        let mut npts = Vec::with_capacity(n_samp);
                        for k in 0..n_samp {
                            let t = t_end * k as f64 / (n_samp - 1) as f64;
                            let st = src.evaluate_at(t);
                            let qv = match src.kind {
                                crate::am::WeldHeatSourceKind::GoldakDoubleEllipsoid { .. } => {
                                    src.goldak_density(&st, pos)
                                }
                                crate::am::WeldHeatSourceKind::GaussianSurface { radius_m } => {
                                    src.gaussian_surface_flux(&st, pos, st.e_up) / radius_m.max(1e-5)
                                }
                            };
                            step_p[k] += qv * node_v;
                            npts.push([t, qv]);
                        }
                        let fn_id = cx.func(&FnSpec::Table { pts: npts })?;
                        cx.sim.node_scalar_bc(node_id, false, node_v, fn_id)?;
                    }
                    let p_tot_pts: Vec<[f64; 2]> = (0..n_samp)
                        .map(|k| [t_end * k as f64 / (n_samp - 1) as f64, step_p[k]])
                        .collect();
                    let f_tot = cx.func_live(p.project, comp.id, name, kind, "power", "Heat power", "W", 0.0, 1e5, false, &FnSpec::Table { pts: p_tot_pts })?;
                    cx.ch(name, "heat power", "W", Probe::Func(f_tot, 1.0));
                    cx.ch(name, "heated volume", "m³", Probe::Value(vol));
                }
                _ => return Err(format!("{kind} is not available for scalar heat-conduction parts; use a multiphysics thermal part")),
            }
        }
        _ => {}
    }
    Ok(())
}

/// Shares of a uniform surface load taken by the nodes of a facet (corners first, then mid-edge
/// nodes), i.e. the integrals of the shape functions over the face divided by its area: 3- and
/// 4-node faces equal shares, 6-node triangles 0 at the corners and 1/3 at the mid nodes, 8-node
/// (serendipity) quadrilaterals −1/12 at the corners and 1/3 at the mid nodes.
/// Splits the nearly rectangular lattice cells of a triangle mesh (pairs of triangles forming a cell) along parallel
/// diagonals; returns the number of flipped cells. BST shells recover the curvature of an element from its six
/// patch nodes, which has soft modes on lattices with alternating ("union jack") diagonals: a simply supported
/// square plate deflects about 1.7× the plate-theory value there, and does not converge with mesh refinement.
fn bst_parallel_diagonals(mesh: &mut fe::Mesh) -> usize {
    if mesh.shape != ElemShape::Tri3 {
        return 0;
    }
    // a generic direction: of the two diagonals of every cell of a lattice, the one closer to it is kept
    let u = [0.802, 0.535, 0.267];
    let p = |i: u32| mesh.nodes[i as usize];
    let len = |a: [f64; 3]| norm(a);
    let mut edge: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (ei, e) in mesh.elems.iter().enumerate() {
        for k in 0..3 {
            edge.entry((e[k].min(e[(k + 1) % 3]), e[k].max(e[(k + 1) % 3]))).or_default().push(ei);
        }
    }
    let mut used = vec![false; mesh.elems.len()];
    let mut flips: Vec<(usize, usize, [u32; 3], [u32; 3])> = vec![];
    for ei in 0..mesh.elems.len() {
        for k in 0..3 {
            if used[ei] {
                break;
            }
            let e = &mesh.elems[ei];
            let (a, b, c) = (e[k], e[(k + 1) % 3], e[(k + 2) % 3]);
            let Some(&ej) = edge[&(a.min(b), a.max(b))].iter().find(|j| **j != ei) else { continue };
            if used[ej] {
                continue;
            }
            let Some(&d) = mesh.elems[ej].iter().find(|n| **n != a && **n != b) else { continue };
            let (ab, cd) = (sub(p(b), p(a)), sub(p(d), p(c)));
            let l = len(ab);
            let mid = sub(add(p(a), p(b)), add(p(c), p(d)));
            // a lattice cell, also after the mesher has moved its nodes (by up to ~0.3 element sizes):
            // diagonals of similar length that cross near their midpoints
            if (len(ab) - len(cd)).abs() > 0.3 * l || 0.5 * len(mid) > 0.3 * l {
                continue;
            }
            let dot = |v: [f64; 3]| (v[0] * u[0] + v[1] * u[1] + v[2] * u[2]).abs();
            if dot(cd) <= dot(ab) + 1e-6 * l {
                continue;
            }
            // only flips that keep the orientation of both triangles and do not make their smallest angle worse
            let nrm = cross(ab, sub(p(c), p(a)));
            let oriented = |x: u32, y: u32, z: u32| {
                let w = cross(sub(p(y), p(x)), sub(p(z), p(x)));
                w[0] * nrm[0] + w[1] * nrm[1] + w[2] * nrm[2] > 0.0
            };
            let min_angle = |x: u32, y: u32, z: u32| {
                [(x, y, z), (y, z, x), (z, x, y)]
                    .iter()
                    .map(|&(o, s, t)| {
                        let (e1, e2) = (sub(p(s), p(o)), sub(p(t), p(o)));
                        ((e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]) / (len(e1) * len(e2))).clamp(-1.0, 1.0).acos()
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            if !oriented(a, d, c) || !oriented(d, b, c) || min_angle(a, d, c).min(min_angle(d, b, c)) < 0.7 * min_angle(a, b, c).min(min_angle(b, a, d)) {
                continue;
            }
            // a-b-c and b-a-d become a-d-c and d-b-c (same orientation)
            flips.push((ei, ej, [a, d, c], [d, b, c]));
            used[ei] = true;
            used[ej] = true;
        }
    }
    for (ei, ej, ti, tj) in &flips {
        mesh.elems[*ei] = ti.to_vec();
        mesh.elems[*ej] = tj.to_vec();
    }
    flips.len()
}

fn quat_rotate_back(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let (w, x, y, z) = (q[0], -q[1], -q[2], -q[3]);
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

fn facet_weights(n: usize) -> Vec<f64> {
    match n {
        6 => vec![0.0, 0.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        8 => vec![-1.0 / 12.0, -1.0 / 12.0, -1.0 / 12.0, -1.0 / 12.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        _ => vec![1.0 / n.max(1) as f64; n],
    }
}

fn describe(r: &Ref) -> String {
    match r {
        Ref::Frame(FrameRef::Ground) => "ground".into(),
        Ref::Frame(FrameRef::Body(_)) => "a rigid body".into(),
        Ref::Frame(FrameRef::Node(_)) | Ref::NodeXyz(_) => "a single FEA node".into(),
        Ref::Set(s) => format!("node set {}", s.label),
        Ref::Shaft(_) => "a shaft".into(),
        Ref::Vehicle(_) => "a vehicle".into(),
    }
}

pub fn palette(i: usize) -> [u8; 3] {
    const P: [[u8; 3]; 8] = [
        [94, 156, 236],
        [236, 132, 84],
        [120, 200, 120],
        [210, 110, 200],
        [230, 200, 80],
        [90, 200, 200],
        [200, 90, 100],
        [160, 160, 230],
    ];
    P[i % P.len()]
}

/// Per-sample snapshot of solver convergence indicators sampled from `Built` domains.
#[derive(Clone, Copy, Debug, Default)]
pub struct SolverConvSnap {
    pub newton_terminated: f64,
    pub step_size: f64,
    pub power_bond_eps: f64,
    pub thermal_step_size: f64,
    pub circuit_iters_per_step: f64,
    pub circuit_rejected_steps: f64,
    pub circuit_unconverged_steps: f64,
    pub cfd_max_lattice_vel: f64,
    pub cfd_coupling_iters: f64,
    pub cfd_coupling_residual: f64,
}

/// Per-sample cache of bulk queries and borrowed domain output slices.
#[derive(Default)]
pub struct EvalCache<'a> {
    /// circuit outputs of the sample (borrowed from `Built::circuit`)
    pub circuit: &'a [f64],
    /// thermal network outputs of the sample (borrowed from `Built::thermal`)
    pub thermal: &'a [f64],
    /// gas network outputs of the sample (borrowed from `Built::gas`)
    pub gas: &'a [f64],
    /// CFD outputs of the sample (borrowed from `Built::cfd`)
    pub cfd: &'a [f64],
    /// SPH outputs of the sample (borrowed from `Built::sph`)
    pub sph: &'a [f64],
    /// refrigerant loop outputs of the sample (borrowed from `Built::refrig`)
    pub refrig: &'a [f64],
    /// liquid hydraulic network outputs of the sample (borrowed from `Built::hyd`)
    pub hyd: &'a [f64],
    /// magnetics solver outputs of the sample (borrowed from `Built::mag`)
    pub mag: &'a [f64],
    /// solver convergence indicators sampled for the current output frame
    pub conv: SolverConvSnap,
    pub(crate) bodies: HashMap<i32, [f64; 16]>,
    pub(crate) bodies_ext: HashMap<i32, [f64; 12]>,
    pub(crate) shafts: HashMap<i32, [f64; 3]>,
    pub(crate) mp: HashMap<i32, Vec<f64>>,
    pub(crate) stress: HashMap<i32, Vec<f64>>,
    pub(crate) energy: Option<[f64; 4]>,
    pub(crate) solver: Option<[f64; 5]>,
    pub(crate) contacts: Option<[f64; 5]>,
    pub(crate) veh: HashMap<i32, Vec<f64>>,
    /// per-element stress scalars by (part, kind) (`Sim::fe_part_stress_kind`)
    pub(crate) stress_kind: HashMap<(i32, usize), Vec<f64>>,
    /// section resultants of line parts (`Sim::fe_part_section`)
    pub(crate) section: HashMap<i32, [f64; 7]>,
}

impl<'a> EvalCache<'a> {
    #[inline]
    pub fn body(&mut self, sim: &mut Sim, id: i32) -> [f64; 16] {
        *self.bodies.entry(id).or_insert_with(|| sim.body_get(id))
    }

    #[inline]
    pub fn body_ext(&mut self, sim: &mut Sim, id: i32) -> [f64; 12] {
        *self.bodies_ext.entry(id).or_insert_with(|| sim.body_get_ext(id))
    }

    #[inline]
    pub fn shaft(&mut self, sim: &mut Sim, id: i32) -> [f64; 3] {
        *self.shafts.entry(id).or_insert_with(|| sim.shaft_get(id))
    }
}

fn set_pos(sim: &mut Sim, cache: &mut EvalCache<'_>, s: &SetRef, i: usize) -> [f64; 3] {
    match s.mp {
        Some(m) => {
            let v = cache.mp.entry(m).or_insert_with(|| sim.mp_nodes(m));
            let n = s.nodes[i] as usize;
            if 4 * n + 2 < v.len() { [v[4 * n], v[4 * n + 1], v[4 * n + 2]] } else { s.reference[i] }
        }
        None => {
            let q = sim.node_get(s.nodes[i]);
            [q[0], q[1], q[2]]
        }
    }
}

/// Evaluates a probe on the current Chrono state.
pub fn eval_probe(sim: &mut Sim, cache: &mut EvalCache<'_>, p: &Probe) -> f64 {
    match p {
        Probe::Value(v) => *v,
        Probe::Scaled(q, k) => k * eval_probe(sim, cache, q),
        Probe::Sum(v) => v.iter().map(|q| eval_probe(sim, cache, q)).sum(),
        Probe::Norm(v) => v.iter().map(|q| eval_probe(sim, cache, q).powi(2)).sum::<f64>().sqrt(),
        Probe::Prod(a, b) => eval_probe(sim, cache, a) * eval_probe(sim, cache, b),
        Probe::FuncDer(f, k) => {
            let t = sim.time();
            k * sim.function_der(*f, t)
        }
        Probe::ItemSum(ids, k) => ids.iter().map(|i| sim.item_get(*i).get(*k).copied().unwrap_or(0.0)).sum(),
        Probe::Monitor(m, k) => {
            let v = sim.monitor_get(*m);
            if *k == 100 { v.iter().map(|x| x * x).sum::<f64>().sqrt() } else { v.get(*k).copied().unwrap_or(f64::NAN) }
        }
        Probe::SurfHeat { set, fid, coef, rad, what } => {
            let t = sim.time();
            let t_env = sim.function_eval(*fid, t);
            if *what == 1 {
                return t_env;
            }
            let ts = eval_probe(sim, cache, &Probe::SetTemp(set.clone(), 2));
            if *rad { coef * (t_env.powi(4) - ts.powi(4)) } else { coef * (t_env - ts) }
        }
        Probe::Circuit(i) => cache.circuit.get(*i).copied().unwrap_or(0.0),
        Probe::Thermal(i) => cache.thermal.get(*i).copied().unwrap_or(0.0),
        Probe::Gas(i) => cache.gas.get(*i).copied().unwrap_or(0.0),
        Probe::Cfd(i) => cache.cfd.get(*i).copied().unwrap_or(0.0),
        Probe::Sph(i) => cache.sph.get(*i).copied().unwrap_or(0.0),
        Probe::Refrig(i) => cache.refrig.get(*i).copied().unwrap_or(0.0),
        Probe::Hyd(i) => cache.hyd.get(*i).copied().unwrap_or(0.0),
        Probe::Mag(i) => cache.mag.get(*i).copied().unwrap_or(0.0),
        Probe::Vt(buf, i) => buf.lock().map(|b| b.get(*i).copied().unwrap_or(0.0)).unwrap_or(0.0),
        Probe::Body(id, k) => {
            let s = cache.body(sim, *id);
            match *k {
                100 => (s[7] * s[7] + s[8] * s[8] + s[9] * s[9]).sqrt(),
                101..=103 => quat_euler([s[3], s[4], s[5], s[6]])[k - 101],
                104 => (s[10] * s[10] + s[11] * s[11] + s[12] * s[12]).sqrt(),
                _ => s[*k],
            }
        }
        Probe::Bodies(ids, k) => {
            let n = ids.len().max(1) as f64;
            match *k {
                0 => ids.iter().map(|i| cache.body(sim, *i)[2]).sum::<f64>() / n,
                1 => ids.iter().map(|i| cache.body(sim, *i)[2]).fold(f64::NEG_INFINITY, f64::max),
                2 => ids.iter().map(|i| { let s = cache.body(sim, *i); norm([s[7], s[8], s[9]]) }).fold(0.0, f64::max),
                3 => ids.iter().map(|i| cache.body_ext(sim, *i)[9]).sum(),
                _ => ids.iter().map(|i| { let s = cache.body(sim, *i); norm([s[7], s[8], s[9]]) }).sum::<f64>() / n,
            }
        }
        Probe::BodyExt(id, k) => {
            let e = cache.body_ext(sim, *id);
            if *k == 20 { norm([e[3], e[4], e[5]]) } else { e[*k] }
        }
        Probe::Point(id, lp, k, w0) => {
            let s = cache.body(sim, *id);
            let e = cache.body_ext(sim, *id);
            let q = [s[3], s[4], s[5], s[6]];
            let r = qrot(q, *lp);
            let w = [s[10], s[11], s[12]];
            let pos = add([s[0], s[1], s[2]], r);
            let vel = add([s[7], s[8], s[9]], cross(w, r));
            let acc = add(add([s[13], s[14], s[15]], cross([e[0], e[1], e[2]], r)), cross(w, cross(w, r)));
            match *k {
                0..=2 => pos[*k],
                3..=5 => vel[k - 3],
                6..=8 => acc[k - 6],
                9 => norm(vel),
                _ => pos[k - 10] - w0[k - 10],
            }
        }
        Probe::Relative(a, pa, b, pb, k) => {
            let pt = |sim: &mut Sim, cache: &mut EvalCache<'_>, id: i32, lp: [f64; 3]| -> ([f64; 3], [f64; 3]) {
                if id < 0 {
                    return (lp, [0.0; 3]);
                }
                let s = cache.body(sim, id);
                let r = qrot([s[3], s[4], s[5], s[6]], lp);
                (add([s[0], s[1], s[2]], r), add([s[7], s[8], s[9]], cross([s[10], s[11], s[12]], r)))
            };
            let (xa, va) = pt(sim, cache, *a, *pa);
            let (xb, vb) = pt(sim, cache, *b, *pb);
            let d = sub(xb, xa);
            let v = sub(vb, va);
            let l = norm(d);
            match *k {
                0 => l,
                1 => {
                    if l > 1e-12 {
                        (d[0] * v[0] + d[1] * v[1] + d[2] * v[2]) / l
                    } else {
                        0.0
                    }
                }
                2..=4 => d[k - 2],
                _ => v[k - 5],
            }
        }
        Probe::Shaft(id, k) => {
            let s = cache.shaft(sim, *id);
            if *k == 3 { s[1] * 60.0 / (2.0 * std::f64::consts::PI) } else { s[*k] }
        }
        Probe::Item(id, k) => {
            let v = sim.item_get(*id);
            match *k {
                100 if v.len() >= 3 => norm([v[0], v[1], v[2]]),
                101 if v.len() >= 6 => norm([v[3], v[4], v[5]]),
                _ => v.get(*k).copied().unwrap_or(f64::NAN),
            }
        }
        Probe::NodeDisp(n, k, r) => {
            let s = sim.node_get(*n);
            let d = [s[0] - r[0], s[1] - r[1], s[2] - r[2]];
            if *k == 3 { norm(d) } else { d[*k] }
        }
        Probe::SetDisp(s, k) => {
            let n = s.nodes.len().max(1) as f64;
            let mut mean = [0.0; 3];
            let mut mx: f64 = 0.0;
            for i in 0..s.nodes.len() {
                let x = set_pos(sim, cache, s, i);
                let d = sub(x, s.reference[i]);
                mean = add(mean, d);
                mx = mx.max(norm(d));
            }
            let mean = scale(mean, 1.0 / n);
            match *k {
                0..=2 => mean[*k],
                3 => norm(mean),
                _ => mx,
            }
        }
        Probe::SetTemp(s, k) => {
            let Some(m) = s.mp else { return f64::NAN };
            let v = cache.mp.entry(m).or_insert_with(|| sim.mp_nodes(m));
            let t: Vec<f64> = s.nodes.iter().filter_map(|n| v.get(4 * *n as usize + 3).copied()).collect();
            match k {
                0 => t.iter().cloned().fold(f64::INFINITY, f64::min),
                1 => t.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                _ => t.iter().sum::<f64>() / t.len().max(1) as f64,
            }
        }
        Probe::Electro(post, q) => post.eval(sim, *q),
        Probe::Field(nodes, k) => {
            let vals: Vec<f64> = nodes.iter().map(|n| sim.nodes_field(*n, 1)[0]).collect();
            match k {
                0 => vals.iter().cloned().fold(f64::INFINITY, f64::min),
                1 => vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                _ => vals.iter().sum::<f64>() / vals.len().max(1) as f64,
            }
        }
        Probe::MpPlastic(m, n, what) => {
            let v = sim.mp_plastic_strain(*m, *n);
            if *what == 0 { v.iter().cloned().fold(0.0, f64::max) } else { v.iter().sum::<f64>() / v.len().max(1) as f64 }
        }
        Probe::Stress(part, ne, k) => {
            let v = cache.stress.entry(*part).or_insert_with(|| sim.fe_part_stress(*part, *ne));
            if *k == 0 { v.iter().cloned().fold(0.0, f64::max) } else { v.iter().sum::<f64>() / v.len().max(1) as f64 }
        }
        Probe::StressKind(part, ne, k) => {
            let v = cache.stress_kind.entry((*part, *k)).or_insert_with(|| sim.fe_part_stress_kind(*part, *k as i32, *ne));
            match *k {
                1 => v.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                2 => v.iter().cloned().fold(f64::INFINITY, f64::min),
                _ => v.iter().cloned().fold(0.0, |a: f64, x| if x.abs() > a.abs() { x } else { a }),
            }
        }
        Probe::Section(part, k) => {
            let v = cache.section.entry(*part).or_insert_with(|| sim.fe_part_section(*part));
            v.get(*k).copied().unwrap_or(f64::NAN)
        }
        Probe::NodeKin(n, k) => {
            let s = sim.node_kin(*n);
            match *k {
                0..=2 => s[*k],
                3 => norm([s[0], s[1], s[2]]),
                4..=6 => s[*k - 1],
                _ => norm([s[3], s[4], s[5]]),
            }
        }
        Probe::BeamStress(parts, t_skip) => {
            if sim.time() < *t_skip {
                return 0.0;
            }
            parts.iter().map(|(p, c, a, i)| sim.beam_stress(*p, *c, *a, *i)).filter(|v| v.is_finite()).fold(0.0, f64::max)
        }
        Probe::Func(f, scale) => {
            let t = sim.time();
            sim.function_eval(*f, t) * scale
        }
        Probe::Energy(k) => {
            let e = *cache.energy.get_or_insert_with(|| sim.energy());
            match *k {
                // kinetic + gravitational + elastic energy of the springs
                4 => e[0] + e[1] + e[2] + sim.elastic_energy(),
                5 => sim.elastic_energy(),
                _ => e[*k],
            }
        }
        Probe::SysStat(k) => match *k {
            0..=4 => cache.solver.get_or_insert_with(|| sim.solver_stats())[*k],
            5 => sim.max_violation(),
            _ => cache.contacts.get_or_insert_with(|| sim.contact_stats(-1))[*k - 5],
        },
        Probe::Conv(k) => match *k {
            0 => cache.solver.get_or_insert_with(|| sim.solver_stats())[0],
            1 => cache.solver.get_or_insert_with(|| sim.solver_stats())[1],
            2 => cache.solver.get_or_insert_with(|| sim.solver_stats())[2],
            3 => sim.max_violation(),
            4 => cache.conv.newton_terminated,
            5 => cache.solver.get_or_insert_with(|| sim.solver_stats())[3],
            6 => cache.solver.get_or_insert_with(|| sim.solver_stats())[4],
            7 => cache.conv.step_size,
            8 => cache.conv.power_bond_eps,
            9 => cache.conv.thermal_step_size,
            10 => cache.conv.circuit_iters_per_step,
            11 => cache.conv.circuit_rejected_steps,
            12 => cache.conv.circuit_unconverged_steps,
            13 => cache.conv.cfd_max_lattice_vel,
            14 => cache.conv.cfd_coupling_iters,
            _ => cache.conv.cfd_coupling_residual,
        },
        Probe::BodyContacts(id) => sim.contact_stats(*id)[4],
        Probe::Vehicle(v, k) => {
            let d = cache.veh.entry(*v).or_insert_with(|| sim.vehicle_get(*v));
            d.get(*k).copied().unwrap_or(f64::NAN)
        }
        Probe::Peri(i, k) => {
            let d = sim.peri_get(*i);
            if *k == 5 { if d[1] > 0.0 && d[2] >= 0.0 { d[2] / d[1] } else { 0.0 } } else { d[*k] }
        }
    }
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

/// Points written as "x y z; x y z; …".
pub fn parse_points(t: &str) -> Vec<[f64; 3]> {
    t.split(';')
        .filter_map(|s| {
            let v: Vec<f64> = s.split(|c: char| c == ',' || c.is_whitespace()).filter(|x| !x.is_empty()).filter_map(|x| x.parse().ok()).collect();
            (v.len() >= 3).then(|| [v[0], v[1], v[2]])
        })
        .collect()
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

/// Distance from point `x` to triangle `t`.
fn point_tri_dist(x: [f64; 3], t: &[[f64; 3]; 3]) -> f64 {
    let (a, b, c) = (t[0], t[1], t[2]);
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(x, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    let (d00, d01, d11) = (dot3(ab, ab), dot3(ab, ac), dot3(ac, ac));
    let den = d00 * d11 - d01 * d01;
    if den.abs() < 1e-30 {
        return norm(ap);
    }
    // barycentric coordinates of the projection, clamped to the triangle
    let mut v = (d11 * d1 - d01 * d2) / den;
    let mut w = (d00 * d2 - d01 * d1) / den;
    v = v.clamp(0.0, 1.0);
    w = w.clamp(0.0, 1.0 - v);
    let q = [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w];
    norm(sub(x, q))
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Computes `(initial, min, max)` slider bounds for a live-controllable `FnSpec` by sampling
/// across `0..=t_end` and inspecting analytic function extrema (`Table`, `Step`, `Sine`, `Pulse`, etc.).
fn fn_live_bounds(f: &FnSpec, t_end: f64, default_min: f64, default_max: f64) -> (f64, f64, f64) {
    let initial = {
        let v = f.eval(0.0);
        if v.is_finite() { v } else { 0.0 }
    };
    let mut lo = initial;
    let mut hi = initial;
    let mut note = |v: f64| {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    };
    let span_t = if t_end.is_finite() && t_end > 0.0 { t_end } else { 1.0 };
    for i in 0..=64 {
        note(f.eval(span_t * (i as f64) / 64.0));
    }
    match f {
        FnSpec::Const { v } => note(*v),
        FnSpec::Ramp { y0, slope } => {
            note(*y0);
            note(y0 + slope * span_t);
        }
        FnSpec::Sine { amp, offset, .. } => {
            note(offset - amp.abs());
            note(offset + amp.abs());
        }
        FnSpec::Step { y0, y1, .. } => {
            note(*y0);
            note(*y1);
        }
        FnSpec::Pulse { value, .. } => {
            note(0.0);
            note(*value);
        }
        FnSpec::Table { pts } => {
            for pt in pts {
                note(pt[1]);
            }
        }
        FnSpec::File { pts, scale, .. } => {
            for pt in pts {
                note(pt[1] * scale);
            }
        }
        FnSpec::Poly { .. } => {}
    }
    scale_live_bounds(initial, lo, hi, default_min, default_max)
}

fn wave_live_bounds(w: &crate::circuit::waveform::Waveform, t_end: f64, default_min: f64, default_max: f64) -> (f64, f64, f64) {
    use crate::circuit::waveform::Waveform;
    match w {
        Waveform::Func(f) => fn_live_bounds(f, t_end, default_min, default_max),
        Waveform::Dc(v) => scale_live_bounds(*v, *v, *v, default_min, default_max),
        Waveform::Sine { amp, offset, .. } => {
            let init = w.eval(0.0);
            scale_live_bounds(init, offset - amp.abs(), offset + amp.abs(), default_min, default_max)
        }
        Waveform::Pulse { v1, v2, .. } => scale_live_bounds(*v1, v1.min(*v2), v1.max(*v2), default_min, default_max),
        Waveform::Pwm { lo, hi, .. } => scale_live_bounds(*lo, lo.min(*hi), lo.max(*hi), default_min, default_max),
    }
}

fn scale_live_bounds(initial: f64, lo: f64, hi: f64, default_min: f64, default_max: f64) -> (f64, f64, f64) {
    let initial = if initial.is_finite() { initial } else { 0.0 };
    let lo = if lo.is_finite() { lo } else { initial };
    let hi = if hi.is_finite() { hi } else { initial };
    let (mut min, mut max) = (default_min, default_max);
    let is_bounded = (default_min == 0.0 && (default_max == 1.0 || default_max == 100.0 || default_max == 5.0 || default_max == 2.0))
        || (default_min == -1.0 && default_max == 1.0);
    if is_bounded {
        min = min.min(lo);
        max = max.max(hi);
    } else {
        let peak = lo.abs().max(hi.abs());
        if peak > 1e-12 {
            let span = (2.0 * peak).max(default_max.abs());
            if default_min < 0.0 {
                min = min.min(-span);
                max = max.max(span);
            } else {
                min = min.min(lo);
                max = max.max(span);
            }
        }
    }
    min = min.min(initial);
    max = max.max(initial);
    if max <= min {
        max = min + 1.0;
    }
    (initial, min, max)
}

/// Registers real-time interactive [`crate::realtime::LiveControl`] entries for all controllable
/// non-Chrono domain components (electrical drives, converters, sources, standalone machines,
/// PID controllers, gas/ECU elements, thermal networks, refrigeration loops, valvetrains, and CFD).
#[allow(clippy::too_many_arguments)]
fn register_domain_live_controls(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    circuit: Option<&crate::circuit::link::Runtime>,
    control: Option<&crate::control::CtlRt>,
    gas: Option<&crate::gas::link::GasRt>,
    thermal: Option<&crate::thermal_net::Runtime>,
    refrig: Option<&crate::refrig::link::RefRt>,
    valvetrain: Option<&crate::valvetrain::link::VtRt>,
    cfd: Option<&crate::cfd::link::CfdRt>,
    sph: Option<&crate::sph::link::SphRt>,
) {
    use crate::circuit::control::CtrlKind;
    use crate::circuit::engine::Kind as CircuitKind;
    use crate::gas::net::FlowKind;
    use crate::realtime::ControlTarget;

    let t_end = project.study.t_end;

    // 1. Electrical drive & converter controllers (highest priority in electromechanical systems like hoists/drives)
    if let Some(rt) = circuit {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "el_foc" => {
                    if let Some(ctrl) = rt.circuit.ctrls.iter().find(|k| k.comp == c.name) {
                        if let CtrlKind::Foc(f) = &ctrl.kind {
                            let (lbl, unit, dmin, dmax) = if f.torque_mode {
                                ("Torque reference", "N·m", -50.0, 50.0)
                            } else {
                                ("Speed reference", "rpm", -1500.0, 1500.0)
                            };
                            let (init, min, max) = fn_live_bounds(&f.speed_ref, t_end, dmin, dmax);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                lbl,
                                unit,
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "ref".into() },
                                false,
                            );
                            let en_fn = p.func("enable");
                            let (init, min, max) = fn_live_bounds(&en_fn, t_end, 0.0, 1.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Drive enable",
                                "-",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "enable".into() },
                                false,
                            );
                        }
                    }
                }
                "el_dc_ctrl" => {
                    if let Some(ctrl) = rt.circuit.ctrls.iter().find(|k| k.comp == c.name) {
                        if let CtrlKind::Dc(d) = &ctrl.kind {
                            let (init, min, max) = fn_live_bounds(&d.speed_ref, t_end, -1500.0, 1500.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Speed reference",
                                "rpm",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "ref".into() },
                                false,
                            );
                            let en_fn = p.func("enable");
                            let (init, min, max) = fn_live_bounds(&en_fn, t_end, 0.0, 1.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Drive enable",
                                "-",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "enable".into() },
                                false,
                            );
                        }
                    }
                }
                "el_vhz" => {
                    if let Some(ctrl) = rt.circuit.ctrls.iter().find(|k| k.comp == c.name) {
                        if let CtrlKind::Vhz(v) = &ctrl.kind {
                            let (init, min, max) = fn_live_bounds(&v.f_ref, t_end, -100.0, 100.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Frequency reference",
                                "Hz",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "f_ref".into() },
                                false,
                            );
                            let en_fn = p.func("enable");
                            let (init, min, max) = fn_live_bounds(&en_fn, t_end, 0.0, 1.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Drive enable",
                                "-",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "enable".into() },
                                false,
                            );
                        }
                    }
                }
                "el_afe_ctrl" => {
                    if let Some(ctrl) = rt.circuit.ctrls.iter().find(|k| k.comp == c.name) {
                        if let CtrlKind::Afe(a) = &ctrl.kind {
                            let (init, min, max) = fn_live_bounds(&a.vdc_ref, t_end, 0.0, 1000.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "DC link reference",
                                "V",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "ref".into() },
                                false,
                            );
                        }
                    }
                }
                "el_dab_ctrl" => {
                    if let Some(ctrl) = rt.circuit.ctrls.iter().find(|k| k.comp == c.name) {
                        if let CtrlKind::Dab(d) = &ctrl.kind {
                            let (init, min, max) = fn_live_bounds(&d.vref, t_end, 0.0, 1000.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Output voltage ref",
                                "V",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitCtrl { comp: c.name.clone(), field: "ref".into() },
                                false,
                            );
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // 2. PID controller setpoints
    if let Some(ctl) = control {
        for c in project.components.iter().filter(|c| c.kind == "ctl_pid") {
            let p = P { comp: c, project, case };
            let unit = ctl.meas_unit(&cx.channels, &c.name);
            let (init, min, max) = fn_live_bounds(&p.func("sp"), t_end, -100.0, 100.0);
            cx.push_live_control(
                c.id,
                &c.name,
                &c.kind,
                "Setpoint",
                &unit,
                min,
                max,
                init,
                ControlTarget::PidSetpoint { comp: c.name.clone() },
                false,
            );
        }
    }

    // 3. Gas dynamics & IC engine controls
    if let Some(g) = gas {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "gas_ecu" => {
                    if let Some(e) = g.net.ecus.iter().find(|e| e.comp == c.name) {
                        let (init, min, max) = fn_live_bounds(&e.pedal, t_end, 0.0, 100.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Accelerator pedal",
                            "%",
                            min,
                            max,
                            init,
                            ControlTarget::Gas { comp: c.name.clone(), key: "pedal".into() },
                            false,
                        );
                    }
                }
                "gas_throttle" => {
                    if let Some(FlowKind::Throttle(th)) = g.net.flows.iter().find(|f| f.comp == c.name).map(|f| &f.kind) {
                        if let Some(pos) = &th.pos {
                            let (init, min, max) = fn_live_bounds(pos, t_end, 0.0, 100.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Throttle position",
                                "%",
                                min,
                                max,
                                init,
                                ControlTarget::Gas { comp: c.name.clone(), key: "pos".into() },
                                false,
                            );
                        }
                    }
                }
                "gas_valve" => {
                    if let Some(FlowKind::Valve { f, cam: None, .. }) = g.net.flows.iter().find(|f| f.comp == c.name).map(|f| &f.kind) {
                        let (init, min, max) = fn_live_bounds(f, t_end, 0.0, 1.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Valve opening",
                            "-",
                            min,
                            max,
                            init,
                            ControlTarget::Gas { comp: c.name.clone(), key: "f".into() },
                            false,
                        );
                    }
                }
                "gas_orifice" => {
                    if let Some(FlowKind::Orifice { open, .. }) = g.net.flows.iter().find(|f| f.comp == c.name).map(|f| &f.kind) {
                        let (init, min, max) = fn_live_bounds(open, t_end, 0.0, 1.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Orifice opening",
                            "-",
                            min,
                            max,
                            init,
                            ControlTarget::Gas { comp: c.name.clone(), key: "open".into() },
                            false,
                        );
                    }
                }
                "gas_injector" => {
                    if let Some(FlowKind::Injector { flow, .. }) = g.net.flows.iter().find(|f| f.comp == c.name).map(|f| &f.kind) {
                        let (init, min, max) = fn_live_bounds(flow, t_end, 0.0, 0.1);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Injection flow",
                            "kg/s",
                            min,
                            max,
                            init,
                            ControlTarget::Gas { comp: c.name.clone(), key: "flow".into() },
                            false,
                        );
                    }
                }
                "gas_source" => {
                    if let Some(FlowKind::Source { q }) = g.net.flows.iter().find(|f| f.comp == c.name).map(|f| &f.kind) {
                        let _ = p;
                        let (init, min, max) = fn_live_bounds(q, t_end, -0.1, 0.1);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Source flow",
                            "m³/s",
                            min,
                            max,
                            init,
                            ControlTarget::Gas { comp: c.name.clone(), key: "q".into() },
                            false,
                        );
                    }
                }
                _ => {}
            }
        }
    }

    // 4. Refrigeration loop controls
    if let Some(r) = refrig {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "ref_compressor" if r.has_live_input(&c.name, "rpm") => {
                    let (init, min, max) = fn_live_bounds(&p.func("rpm"), t_end, 0.0, 6000.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Compressor speed",
                        "rpm",
                        min,
                        max,
                        init,
                        ControlTarget::Refrig { comp: c.name.clone(), key: "rpm".into() },
                        false,
                    );
                }
                "ref_valve" if r.has_live_input(&c.name, "opening") => {
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Valve opening",
                        "-",
                        0.0,
                        5.0,
                        1.0,
                        ControlTarget::Refrig { comp: c.name.clone(), key: "opening".into() },
                        false,
                    );
                }
                "ref_evaporator" | "ref_condenser" if r.has_live_input(&c.name, "fan") => {
                    let (init, min, max) = fn_live_bounds(&p.func("fan"), t_end, 0.0, 1.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Fan speed",
                        "-",
                        min,
                        max,
                        init,
                        ControlTarget::Refrig { comp: c.name.clone(), key: "fan".into() },
                        false,
                    );
                }
                _ => {}
            }
        }
    }

    // 5. Lumped thermal network controls
    if let Some(th) = thermal {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "th_heat_source" if th.has_live_input(&c.name, "P") => {
                    let (init, min, max) = fn_live_bounds(&p.func("P"), t_end, -1000.0, 1000.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Heat flow",
                        "W",
                        min,
                        max,
                        init,
                        ControlTarget::Thermal { comp: c.name.clone(), key: "P".into() },
                        false,
                    );
                }
                "th_flow" if th.has_live_input(&c.name, "speed") => {
                    let (init, min, max) = fn_live_bounds(&p.func("speed"), t_end, 0.0, 1.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Pump / fan speed",
                        "-",
                        min,
                        max,
                        init,
                        ControlTarget::Thermal { comp: c.name.clone(), key: "speed".into() },
                        false,
                    );
                }
                "th_temperature" if th.has_live_input(&c.name, "T") => {
                    let (init, min, max) = fn_live_bounds(&p.func("T"), t_end, 200.0, 500.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Temperature",
                        "K",
                        min,
                        max,
                        init,
                        ControlTarget::Thermal { comp: c.name.clone(), key: "T".into() },
                        false,
                    );
                }
                "th_convection" if th.has_live_input(&c.name, "h") => {
                    let h0 = p.num("h").unwrap_or(10.0);
                    let (init, min, max) = scale_live_bounds(h0, h0, h0, 0.0, 500.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Convection h",
                        "W/(m²·K)",
                        min,
                        max,
                        init,
                        ControlTarget::Thermal { comp: c.name.clone(), key: "h".into() },
                        false,
                    );
                }
                _ => {}
            }
        }
    }

    // 6. Electrical sources, open-loop converters, standalone machine loads & PV panels
    if let Some(rt) = circuit {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "el_vsource" => {
                    if let Some(CircuitKind::V(s)) = rt.circuit.elems.iter().find(|e| e.comp == c.name).map(|e| &e.kind) {
                        let (init, min, max) = wave_live_bounds(&s.wave, t_end, -100.0, 100.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Voltage",
                            "V",
                            min,
                            max,
                            init,
                            ControlTarget::CircuitSource { comp: c.name.clone() },
                            false,
                        );
                    }
                }
                "el_isource" => {
                    if let Some(CircuitKind::I(s)) = rt.circuit.elems.iter().find(|e| e.comp == c.name).map(|e| &e.kind) {
                        let (init, min, max) = wave_live_bounds(&s.wave, t_end, -10.0, 10.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Current",
                            "A",
                            min,
                            max,
                            init,
                            ControlTarget::CircuitSource { comp: c.name.clone() },
                            false,
                        );
                    }
                }
                "el_pwm" => {
                    if rt.circuit.elems.iter().any(|e| e.comp == c.name) {
                        let (init, min, max) = fn_live_bounds(&p.func("duty"), t_end, 0.0, 1.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "PWM duty",
                            "-",
                            min,
                            max,
                            init,
                            ControlTarget::CircuitPwmDuty { comp: c.name.clone() },
                            false,
                        );
                    }
                }
                "el_half_bridge" => {
                    if rt.conv_legs.contains_key(&c.name) {
                        let (init, min, max) = fn_live_bounds(&p.func("duty"), t_end, 0.0, 1.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Duty ratio",
                            "-",
                            min,
                            max,
                            init,
                            ControlTarget::CircuitConv { comp: c.name.clone(), field: "duty".into() },
                            false,
                        );
                    }
                }
                "el_hbridge" => {
                    if let Some(leg_ids) = rt.conv_legs.get(&c.name) {
                        let is_phase = leg_ids.first().is_some_and(|&li| rt.circuit.legs[li].phase_fn.is_some());
                        if is_phase {
                            let (init, min, max) = fn_live_bounds(&p.func("shift"), t_end, -180.0, 180.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Phase shift",
                                "deg",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitConv { comp: c.name.clone(), field: "shift".into() },
                                false,
                            );
                        } else {
                            let (init, min, max) = fn_live_bounds(&p.func("duty"), t_end, 0.0, 1.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                "Duty ratio",
                                "-",
                                min,
                                max,
                                init,
                                ControlTarget::CircuitConv { comp: c.name.clone(), field: "duty".into() },
                                false,
                            );
                        }
                    }
                }
                "el_inverter3" => {
                    if rt.conv_legs.contains_key(&c.name) {
                        let f0 = p.num("f_out").unwrap_or(50.0);
                        let (init, min, max) = scale_live_bounds(f0, f0, f0, -200.0, 200.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Output frequency",
                            "Hz",
                            min,
                            max,
                            init,
                            ControlTarget::CircuitConv { comp: c.name.clone(), field: "f_out".into() },
                            false,
                        );
                        let m0 = p.num("m").unwrap_or(0.8).clamp(0.0, 1.15);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Modulation index",
                            "-",
                            0.0,
                            1.15,
                            m0,
                            ControlTarget::CircuitConv { comp: c.name.clone(), field: "m".into() },
                            false,
                        );
                    }
                }
                "el_pmsm" | "el_induction" | "el_dc_motor" | "el_voice_coil" => {
                    if let Some(elem) = rt.circuit.elems.iter().find(|e| e.comp == c.name) {
                        let mech_load = match &elem.kind {
                            CircuitKind::Pmsm(m) if !m.mech.ext => Some((&m.mech.load, "Load torque", "N·m")),
                            CircuitKind::Im(m) if !m.mech.ext => Some((&m.mech.load, "Load torque", "N·m")),
                            CircuitKind::Dcm(m) if !m.mech.ext => Some((
                                &m.mech.load,
                                if m.linear { "External force" } else { "Load torque" },
                                if m.linear { "N" } else { "N·m" },
                            )),
                            _ => None,
                        };
                        if let Some((load, lbl, unit)) = mech_load {
                            let (init, min, max) = fn_live_bounds(load, t_end, -50.0, 50.0);
                            cx.push_live_control(
                                c.id,
                                &c.name,
                                &c.kind,
                                lbl,
                                unit,
                                min,
                                max,
                                init,
                                ControlTarget::CircuitLoad { comp: c.name.clone() },
                                false,
                            );
                        }
                    }
                }
                "el_pv" => {
                    if let Some(CircuitKind::Pv(pv)) = rt.circuit.elems.iter().find(|e| e.comp == c.name).map(|e| &e.kind) {
                        let (init, min, max) = fn_live_bounds(&pv.irr, t_end, 0.0, 1200.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Irradiance",
                            "W/m²",
                            min,
                            max,
                            init,
                            ControlTarget::CircuitLoad { comp: c.name.clone() },
                            false,
                        );
                    }
                }
                _ => {}
            }
        }
    }

    // 7. Valvetrain speed-function drives
    if let Some(vt) = valvetrain {
        for c in project.components.iter().filter(|c| matches!(c.kind.as_str(), "vt_cam" | "vt_actuator")) {
            if vt.has_live_rpm(&c.name) {
                let p = P { comp: c, project, case };
                let (init, min, max) = fn_live_bounds(&p.func("rpm"), t_end, 0.0, 8000.0);
                cx.push_live_control(
                    c.id,
                    &c.name,
                    &c.kind,
                    "Speed",
                    "rpm",
                    min,
                    max,
                    init,
                    ControlTarget::Valvetrain { comp: c.name.clone() },
                    false,
                );
            }
        }
    }

    // 8. CFD domain / rotor / inlet controls
    if let Some(cfd) = cfd {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "cfd_domain" if cfd.has_live_input(&c.name, "u_inf") => {
                    let (init, min, max) = fn_live_bounds(&p.func("u_inf"), t_end, 0.0, 50.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Free-stream speed",
                        "m/s",
                        min,
                        max,
                        init,
                        ControlTarget::Cfd { comp: c.name.clone(), key: "u_inf".into() },
                        false,
                    );
                }
                "cfd_rotor" if cfd.has_live_input(&c.name, "rpm") => {
                    let (init, min, max) = fn_live_bounds(&p.func("rpm"), t_end, -6000.0, 6000.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Rotor speed",
                        "rpm",
                        min,
                        max,
                        init,
                        ControlTarget::Cfd { comp: c.name.clone(), key: "rpm".into() },
                        false,
                    );
                }
                "cfd_inlet" if cfd.has_live_input(&c.name, "flow") => {
                    let (init, min, max) = fn_live_bounds(&p.func("flow"), t_end, 0.0, 1.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Inlet flow",
                        "kg/s",
                        min,
                        max,
                        init,
                        ControlTarget::Cfd { comp: c.name.clone(), key: "flow".into() },
                        false,
                    );
                }
                _ => {}
            }
        }
    }

    // 9. SPH emitter & heated immersed-body wall temperature controls
    if let Some(sph) = sph {
        for c in &project.components {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "sph_inlet" => {
                    if sph.has_live_input(&c.name, "speed") {
                        let (init, min, max) = fn_live_bounds(&p.func("speed"), t_end, 0.0, 20.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Jet speed",
                            "m/s",
                            min,
                            max,
                            init,
                            ControlTarget::Sph { comp: c.name.clone(), key: "speed".into() },
                            false,
                        );
                    }
                    if sph.has_live_input(&c.name, "T") {
                        let (init, min, max) = fn_live_bounds(&p.func("T"), t_end, 250.0, 500.0);
                        cx.push_live_control(
                            c.id,
                            &c.name,
                            &c.kind,
                            "Inflow temperature",
                            "K",
                            min,
                            max,
                            init,
                            ControlTarget::Sph { comp: c.name.clone(), key: "T".into() },
                            false,
                        );
                    }
                }
                "sph_body" if sph.has_live_input(&c.name, "T_wall") => {
                    let (init, min, max) = fn_live_bounds(&p.func("T_wall"), t_end, 250.0, 600.0);
                    cx.push_live_control(
                        c.id,
                        &c.name,
                        &c.kind,
                        "Wall temperature",
                        "K",
                        min,
                        max,
                        init,
                        ControlTarget::Sph { comp: c.name.clone(), key: "T_wall".into() },
                        false,
                    );
                }
                _ => {}
            }
        }
    }
}

fn tessellate_capsule_or_cone(is_capsule: bool, r: f64, h: f64, ax: usize) -> TriSurf {
    let orient = |p: [f64; 3]| -> [f32; 3] {
        match ax {
            0 => [p[2] as f32, p[1] as f32, -p[0] as f32],
            1 => [p[0] as f32, p[2] as f32, -p[1] as f32],
            _ => [p[0] as f32, p[1] as f32, p[2] as f32],
        }
    };
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let hh = 0.5 * h;
    if is_capsule {
        let (nu, nh) = (24usize, 6usize);
        let nrings = 2 * nh + 1;
        for j in 0..=nrings {
            let (ph, zoff) = if j <= nh {
                (std::f64::consts::FRAC_PI_2 * j as f64 / nh as f64, hh)
            } else {
                (std::f64::consts::FRAC_PI_2 * (1.0 + (j - nh - 1) as f64 / nh as f64), -hh)
            };
            let (sr, cz) = (r * ph.sin(), zoff + r * ph.cos());
            for i in 0..=nu {
                let th = std::f64::consts::TAU * i as f64 / nu as f64;
                verts.push(orient([sr * th.cos(), sr * th.sin(), cz]));
            }
        }
        for j in 0..nrings {
            for i in 0..nu {
                let a = (j * (nu + 1) + i) as u32;
                let b = a + (nu + 1) as u32;
                tris.push([a, b, b + 1]);
                tris.push([a, b + 1, a + 1]);
            }
        }
    } else {
        let n = 32usize;
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            verts.push(orient([r * a.cos(), r * a.sin(), -hh]));
        }
        let apex = n as u32;
        let bctr = (n + 1) as u32;
        verts.push(orient([0.0, 0.0, hh]));
        verts.push(orient([0.0, 0.0, -hh]));
        for i in 0..n {
            let a0 = i as u32;
            let b0 = ((i + 1) % n) as u32;
            tris.push([a0, b0, apex]);
            tris.push([bctr, b0, a0]);
        }
    }
    TriSurf { verts, tris }
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn needs_chrono_classifies_non_mechanical_and_mechanical_projects() {
        // Pure circuit + DELPHI thermal + life reliability demo needs no Chrono C++ subsystem.
        let buck = (crate::demos::demos()
            .into_iter()
            .find(|d| d.id == "pcb_buck_hot_loop_thermal")
            .expect("buck demo")
            .build)();
        assert!(!needs_chrono(&buck));

        // Adding a rigid body or switching to Modal/Buckling/ArcLength requires Chrono.
        let mut with_body = buck.clone();
        with_body.add("body", [0.0, 0.0]);
        assert!(needs_chrono(&with_body));

        let mut modal = buck.clone();
        modal.study.kind = crate::model::StudyKind::Modal;
        assert!(needs_chrono(&modal));

        let mut buckling = buck.clone();
        buckling.study.kind = crate::model::StudyKind::Buckling;
        assert!(needs_chrono(&buckling));

        let mut arc = buck.clone();
        arc.study.kind = crate::model::StudyKind::Static;
        arc.study.static_continuation = crate::model::StaticContinuation::ArcLength;
        assert!(needs_chrono(&arc));

        // Two non-Chrono components wired directly on a Shaft interface require an implicit Chrono shaft.
        let mut shaft_coupled = Project::default();
        let m1 = shaft_coupled.add("el_dc_motor", [0.0, 0.0]);
        let p1 = shaft_coupled.add("hyd_pump", [100.0, 0.0]);
        assert!(!needs_chrono(&shaft_coupled));
        assert!(shaft_coupled.connect((m1, "shaft"), (p1, "shaft")));
        assert!(needs_chrono(&shaft_coupled));
    }

    #[test]
    fn rt_fe_solver_and_unreduced_fea_classification() {
        assert_eq!(AssemblyOptions::default(), AssemblyOptions {
            rt_auto_accel_solver: false,
            rt_auto_reduce_fea: false,
            rt_modal_modes: 0,
        });

        let plate = (crate::demos::demos()
            .into_iter()
            .find(|d| d.id == "th_fe_heatsink_plate")
            .expect("plate demo")
            .build)();
        // Solid Hex8 heat plate does not qualify for Craig-Bampton 6-DOF modal reduction.
        assert!(!has_unreduced_linear_fea(&plate));
        if LinearSolver::PardisoMkl.available() {
            assert_eq!(recommended_rt_fe_solver(&plate), LinearSolver::PardisoMkl);
        }

        let modal_demo = (crate::demos::demos()
            .into_iter()
            .find(|d| d.id == "modal_reduction")
            .expect("modal_reduction demo")
            .build)();
        // Part in modal_reduction already has reduce = true, so unreduced check is false.
        let already_reduced = has_unreduced_linear_fea(&modal_demo);
        assert!(!already_reduced);

        // Clearing reduce = false on that connected shell/beam makes it eligible for RT Craig-Bampton.
        let mut unreduced = modal_demo.clone();
        for c in &mut unreduced.components {
            if matches!(c.kind.as_str(), "fe_line" | "fe_shell") {
                c.params.insert("reduce".into(), Value::Bool(false));
            }
        }
        assert!(has_unreduced_linear_fea(&unreduced));

        // Enabling plasticity disqualifies auto modal reduction.
        for c in &mut unreduced.components {
            if c.kind == "fe_line" {
                c.params.insert("plastic".into(), Value::Bool(true));
            }
        }
        if unreduced.components.iter().all(|c| c.kind == "fe_line" || c.kind != "fe_shell") {
            assert!(!has_unreduced_linear_fea(&unreduced));
        }

        // Adding a slipping clutch forces VI solver retention over PardisoMkl.
        let mut with_clutch = plate.clone();
        with_clutch.add("clutch", [0.0, 0.0]);
        assert_ne!(recommended_rt_fe_solver(&with_clutch), LinearSolver::PardisoMkl);
    }
}
