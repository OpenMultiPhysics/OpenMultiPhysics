//! Pure visual, anchor, mesh, node-set, and multi-rate co-simulation state primitives shared
//! between assembly, domain links, exporters, and viewers.
//!
//! Pure `kernel` layer: zero dependencies on other `omp-core` modules.

/// Nodes with reference positions, in the global FEA node numbering or (`mp = Some`) the
/// local numbering of a multiphysics part.
#[derive(Clone, Debug)]
pub struct SetRef {
    pub nodes: Vec<i32>,
    pub mp: Option<i32>,
    pub reference: Vec<[f64; 3]>,
    /// nodal weights of volume means (lumped nodal volumes of a linear solid part); empty: plain node mean
    pub weights: Vec<f64>,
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

/// Request for an analysis run after the Chrono study (e.g. WBM acoustics).
#[derive(Clone, Debug)]
pub struct AnalysisReq {
    pub comp: u32,
    /// connected rigid body, its shape (as in `Visual::Body`) and dimensions
    pub body: Option<(i32, u8, [f64; 3])>,
    /// connected flexible FE solid part (component id): its surface radiates
    pub fe: Option<u32>,
}

/// A deformable terrain, sampled in tiles (see `result::TerrainTile`) within `reach` of a vehicle
/// body.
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
    /// Number of steps on which the Sadjina power-bond residual exceeded 5× tolerance.
    pub power_bond_warn_count: u64,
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
            power_bond_warn_count: 0,
            last_dt: 0.0,
            circ_prev_steps: 0,
            circ_prev_iters: 0,
            lu_fact_saved: 0,
            async_cfd_steps: 0,
            last_contacts: 0,
        }
    }
}

/// Identity rigid body pose `[x, y, z, qw, qx, qy, qz]` for static scenery visuals.
const IDENTITY_BODY_POSE: [f64; 7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

fn role_scenery_color(role: omp_cad::PhysicsRole) -> [u8; 3] {
    match role {
        omp_cad::PhysicsRole::RigidBody => [156, 164, 176],
        omp_cad::PhysicsRole::FeSolid | omp_cad::PhysicsRole::FeShell => [124, 148, 176],
        omp_cad::PhysicsRole::ThermalSolid => [198, 148, 108],
        omp_cad::PhysicsRole::CfdSolid => [118, 124, 134],
        omp_cad::PhysicsRole::CfdFluid => [102, 166, 198],
        omp_cad::PhysicsRole::Ignore => [140, 140, 140],
    }
}

/// Collects transformed triangle surfaces for all static CAD / procedural [`Project::assemblies`]
/// instances not already represented in `bound_names`.
pub fn static_assembly_surfs(
    project: &crate::model::Project,
    bound_names: &std::collections::HashSet<String>,
) -> Vec<(String, [f64; 3], [u8; 3], TriSurf)> {
    let mut out = Vec::new();
    for asm in &project.assemblies {
        for inst in &asm.instances {
            if inst.physics_role == omp_cad::PhysicsRole::Ignore {
                continue;
            }
            if bound_names.contains(&inst.name) || bound_names.contains(&inst.id) {
                continue;
            }
            let Some(part) = asm.part(&inst.part_id) else {
                continue;
            };
            if bound_names.contains(&part.name) || part.mesh_verts.is_empty() || part.mesh_tris.is_empty() {
                continue;
            }
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            let mut verts = Vec::with_capacity(part.mesh_verts.len());
            for &v in &part.mesh_verts {
                let w = inst.transform.transform_point(v);
                for k in 0..3 {
                    lo[k] = lo[k].min(w[k]);
                    hi[k] = hi[k].max(w[k]);
                }
                verts.push([w[0] as f32, w[1] as f32, w[2] as f32]);
            }
            let dims = [
                (hi[0] - lo[0]).max(1e-6),
                (hi[1] - lo[1]).max(1e-6),
                (hi[2] - lo[2]).max(1e-6),
            ];
            let color = role_scenery_color(inst.physics_role);
            let label = if inst.name.is_empty() {
                format!("{}:{}", asm.name, part.name)
            } else {
                format!("{}:{}", asm.name, inst.name)
            };
            out.push((label, dims, color, TriSurf { verts, tris: part.mesh_tris.clone() }));
        }
    }
    out
}

/// Tessellates static CAD / procedural [`crate::model::Project::assemblies`] instances that are
/// not bound to an existing Chrono body visual into static [`crate::assemble::Visual::Body`]
/// scenery anchored at a shared ground identity pose slot in `res.frames`.
///
/// Returns the number of static assembly visuals appended.
pub fn append_static_assembly_visuals(
    project: &crate::model::Project,
    res: &mut crate::run::CaseResult,
) -> usize {
    if project.assemblies.is_empty() {
        return 0;
    }
    // Skip mutating frames if snapshots are paged out to an external ResultStore.
    if res.frames.is_empty() && res.store.is_some() {
        return 0;
    }
    let mut bound: std::collections::HashSet<String> = std::collections::HashSet::new();
    for v in &res.visuals {
        match v {
            crate::assemble::Visual::Body { name, comp, .. }
            | crate::assemble::Visual::Mesh { name, comp, .. } => {
                if !name.is_empty() {
                    bound.insert(name.clone());
                }
                if let Some(c) = project.comp(*comp) {
                    bound.insert(c.name.clone());
                    if let Some(link) = &c.cad_link
                        && let Some(iid) = &link.instance_id
                    {
                        bound.insert(iid.clone());
                    }
                }
            }
            _ => {}
        }
    }
    let surfs = static_assembly_surfs(project, &bound);
    if surfs.is_empty() {
        return 0;
    }
    if res.frames.is_empty() {
        res.frames.push(crate::result::Snapshot {
            t: 0.0,
            bodies: vec![IDENTITY_BODY_POSE],
            ..Default::default()
        });
    }
    let static_id = res.frames.iter().map(|f| f.bodies.len()).max().unwrap_or(0);
    for f in &mut res.frames {
        while f.bodies.len() <= static_id {
            f.bodies.push(IDENTITY_BODY_POSE);
        }
    }
    let count = surfs.len();
    for (name, dims, color, surf) in surfs {
        res.visuals.push(crate::assemble::Visual::Body {
            id: static_id as i32,
            comp: 0,
            shape: 4,
            dims,
            offset: [0.0; 3],
            color,
            name,
            surf: Some(std::sync::Arc::new(surf)),
        });
    }
    count
}
