//! Assembly Joints & Mate-to-Chrono Migration Wizard (`omp-cad`).
//!
//! Maps CAD assembly joints and mates across all 17 OMP/Chrono constraint families, computes
//! spatial **Grübler–Kutzbach mobility**, and diagnoses over-constrained loops, redundant/duplicate
//! mates, and unconstrained free-floating bodies.
//!
//! Governing equation (spatial Grübler–Kutzbach criterion):
//! $$M = 6\,N_{\text{moving}} - \sum_{j=1}^{J} (6 - f_j) = 6\,N_{\text{moving}} - \sum_{j=1}^{J} c_j$$
//! where $N_{\text{moving}}$ is the count of non-fixed rigid/flexible moving bodies and $c_j \in [0, 6]$
//! is the number of scalar kinematic constraints imposed by joint $j$.

use crate::assembly::{AssemblyAsset, PhysicsRole};
use crate::mesh_types::{EvaluatedSolid, PartEvalCache, add3, cross3, dot3, len3, norm3, ortho_basis, scale3, sub3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

/// All 17 OMP/Chrono kinematic joint & mate constraint families.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum JointKind {
    Fixed,
    Revolute,
    Prismatic,
    Cylindrical,
    Spherical,
    Planar,
    RevPrismatic,
    /// A pin of B in a slot of A: B turns about the axis and slides along `axis_b`, the slot.
    PinSlot,
    PointOnLine,
    PointOnPlane,
    Parallel,
    Orthogonal,
    Distance {
        /// Prescribed separation along the joint Z axis (`m`).
        distance: f64,
    },
    Universal,
    Screw {
        /// Thread lead / pitch per full revolution (`m/rev`).
        pitch: f64,
    },
    Gear {
        /// Kinematic ratio $\omega_A / \omega_B = r_B / r_A$.
        ratio: f64,
        /// Optional primitive radius of gear A (`m`).
        radius_a: Option<f64>,
        /// Optional primitive radius of gear B (`m`).
        radius_b: Option<f64>,
    },
    RackPinion {
        /// Pinion pitch radius (`m`).
        radius: f64,
    },
    /// The coordinate of joint `slave` follows that of joint `master` (both with one degree of freedom).
    Mimic {
        /// Joint IDs.
        master: String,
        slave: String,
        /// Slave motion per master motion (`rad` and `m`).
        ratio: f64,
    },
    Generic6Dof {
        /// Translational lock flags `[cx, cy, cz]`.
        lock_t: [bool; 3],
        /// Rotational lock flags `[crx, cry, crz]`.
        lock_r: [bool; 3],
    },
}

impl JointKind {
    /// Number of scalar kinematic constraints $c_j = 6 - f_j$ removed by this joint.
    pub fn dof_removed(&self) -> i32 {
        match self {
            JointKind::Fixed => 6,
            JointKind::Revolute => 5,
            JointKind::Prismatic => 5,
            JointKind::Cylindrical => 4,
            JointKind::Spherical => 3,
            JointKind::Planar => 3,
            JointKind::RevPrismatic => 4,
            JointKind::PinSlot => 4,
            JointKind::PointOnLine => 2,
            JointKind::PointOnPlane => 1,
            JointKind::Parallel => 2,
            JointKind::Orthogonal => 1,
            JointKind::Distance { .. } => 1,
            JointKind::Universal => 4,
            JointKind::Screw { .. } => 5,
            JointKind::Gear { .. } => 1,
            JointKind::RackPinion { .. } => 1,
            JointKind::Mimic { .. } => 1,
            JointKind::Generic6Dof { lock_t, lock_r } => {
                lock_t.iter().chain(lock_r.iter()).filter(|&&b| b).count() as i32
            }
        }
    }

    /// Corresponding OMP component `kind` identifier (`omp/src/library.rs`).
    pub fn omp_kind(&self) -> &'static str {
        match self {
            JointKind::Fixed => "fixed_joint",
            JointKind::Revolute => "revolute",
            JointKind::Prismatic => "prismatic",
            JointKind::Cylindrical => "cylindrical",
            JointKind::Spherical => "spherical",
            JointKind::Planar => "planar",
            JointKind::RevPrismatic => "rev_prismatic",
            JointKind::PinSlot => "rev_trans",
            JointKind::PointOnLine => "point_line",
            JointKind::PointOnPlane => "point_plane",
            JointKind::Parallel => "parallel",
            JointKind::Orthogonal => "orthogonal",
            JointKind::Distance { .. } => "distance_z",
            JointKind::Universal => "universal",
            JointKind::Screw { .. } => "screw",
            JointKind::Gear { .. } => "gear_3d",
            JointKind::RackPinion { .. } => "rack_pinion",
            JointKind::Mimic { .. } => "mimic_joint",
            JointKind::Generic6Dof { .. } => "generic_joint",
        }
    }
}

/// Actuation domain for an optional joint motor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JointMotorKind {
    Rotational,
    Linear,
}

/// Optional motor attached to an [`AssemblyJoint`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointMotorSpec {
    pub kind: JointMotorKind,
    /// Control mode: `"Angle" | "Speed" | "Torque"` (rotational) or `"Position" | "Speed" | "Force"` (linear).
    pub mode: String,
    /// Constant command value (`rad`, `rad/s`, `N·m` or `m`, `m/s`, `N`).
    pub value: f64,
}

/// Kinematic joint connecting two part instances (or ground and a part instance).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssemblyJoint {
    pub id: String,
    pub name: String,
    pub kind: JointKind,
    /// The part the joint is based on. `None` means attached to world ground.
    pub part_a: Option<String>,
    /// Target child/moving part instance ID.
    pub part_b: String,
    /// World-space joint frame origin (`m`).
    pub frame_origin: [f64; 3],
    /// Primary joint axis direction (world space, unit vector).
    pub axis: [f64; 3],
    /// Optional secondary axis (e.g., Cardan shaft B for `Universal`, rack dir for `RackPinion`).
    pub axis_b: Option<[f64; 3]>,
    /// A point of the shaft of gear B (world space, `m`); `None`: the shafts go through the body origins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shaft_b: Option<[f64; 3]>,
    /// `part_a` is the part that moves and `part_b` the one it moves on (normally the other way round).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub flipped: bool,
    /// Optional lower/upper motion limits (`rad` for rotational, `m` for translational).
    pub limits: Option<[f64; 2]>,
    /// Optional motor actuation attached to the joint coordinate.
    pub motor: Option<JointMotorSpec>,
    /// Optional named parameter driving the joint initial offset.
    pub offset_param: Option<String>,
    /// Provenance string describing the originating CAD mate or URDF joint type.
    pub source_mate: String,
}

/// Migrated OMP/Chrono joint configuration for one [`AssemblyJoint`].
#[derive(Clone, Debug, Serialize)]
pub struct OmpJointMapping {
    pub joint_id: String,
    pub omp_kind: &'static str,
    pub extra_motor_kind: Option<&'static str>,
    pub params: BTreeMap<String, Value>,
    pub motor_params: Option<BTreeMap<String, Value>>,
    pub warnings: Vec<String>,
    pub dof_removed: i32,
}

/// Actionable auto-fix suggestion produced by the Mate Migration Wizard.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MateSuggestion {
    pub joint_ids: Vec<String>,
    pub issue: String,
    pub suggestion: String,
}

/// Full Mate Migration & Grübler–Kutzbach Mobility Report for an [`AssemblyAsset`].
#[derive(Clone, Debug, Serialize)]
pub struct MateMigrationReport {
    pub mappings: Vec<OmpJointMapping>,
    pub moving_bodies: usize,
    pub fixed_bodies: usize,
    pub total_constraints: i32,
    pub grubler_dof: i32,
    pub over_constrained: bool,
    pub free_floating_parts: Vec<String>,
    pub duplicate_pairs: Vec<(String, String, Vec<String>)>,
    pub suggestions: Vec<MateSuggestion>,
    pub warnings: Vec<String>,
}

/// Migrate all assembly joints to OMP/Chrono component definitions and run Grübler mobility analysis.
pub fn migrate_joints(asm: &AssemblyAsset) -> MateMigrationReport {
    let mut fixed_ids: HashSet<String> = HashSet::new();
    let mut moving_ids: HashSet<String> = HashSet::new();
    let mut all_ids: HashSet<String> = HashSet::new();

    for inst in &asm.instances {
        all_ids.insert(inst.id.clone());
        if inst.fixed {
            fixed_ids.insert(inst.id.clone());
        } else {
            moving_ids.insert(inst.id.clone());
        }
    }

    let mut mappings = Vec::with_capacity(asm.joints.len());
    let mut warnings = Vec::new();
    let mut suggestions = Vec::new();
    let mut total_constraints = 0i32;

    // Pair tracking for duplicate/redundant mate detection.
    let mut pair_joints: BTreeMap<(String, String), Vec<&AssemblyJoint>> = BTreeMap::new();
    // Connectivity graph for ground-reachability check.
    let mut adj: HashMap<String, Vec<String>> = HashMap::new();

    for j in &asm.joints {
        let mut j_warnings = Vec::new();
        if let Some(pa) = &j.part_a
            && !all_ids.contains(pa)
        {
            j_warnings.push(format!("joint '{}': unknown part_a '{pa}'", j.name));
        }
        if !all_ids.contains(&j.part_b) {
            j_warnings.push(format!("joint '{}': unknown part_b '{}'", j.name, j.part_b));
        }
        if j.part_a.as_deref() == Some(j.part_b.as_str()) {
            j_warnings.push(format!("joint '{}' connects '{}' to itself", j.name, j.part_b));
        }

        let ax = norm3(j.axis);
        let mut params = BTreeMap::new();
        let omp_kind = j.kind.omp_kind();
        let dof_removed = j.kind.dof_removed();

        // Populate exact OMP placement and kind-specific parameter keys (`omp/src/library.rs`).
        match &j.kind {
            JointKind::Gear { ratio, radius_a, radius_b } => {
                let ra = radius_a.unwrap_or(0.1);
                let rb = radius_b.unwrap_or_else(|| (ra * ratio.abs()).max(1e-4));
                params.insert("sizing".into(), json!("Pitch radii"));
                params.insert("ra".into(), json!(ra));
                params.insert("rb".into(), json!(rb));
                params.insert("axis".into(), json!(ax));
                params.insert("epicyclic".into(), json!(*ratio < 0.0));
                if let Some(other) = j.shaft_b {
                    params.insert("shafts".into(), json!("Absolute points"));
                    params.insert("pos_a".into(), json!(j.frame_origin));
                    params.insert("pos_b".into(), json!(other));
                }
            }
            JointKind::Mimic { ratio, .. } => {
                // the two joints and the stiffness are set once the model has their components
                params.insert("ratio".into(), json!(*ratio));
            }
            JointKind::PinSlot => {
                let dir = j.axis_b.map(norm3).unwrap_or_else(|| ortho_basis(ax).0);
                params.insert("pt_mode".into(), json!("Absolute"));
                params.insert("pa".into(), json!(j.frame_origin));
                params.insert("pb".into(), json!(j.frame_origin));
                params.insert("axis".into(), json!(ax));
                params.insert("dir_x".into(), json!(dir));
            }
            JointKind::RackPinion { radius } => {
                let rack_dir = j.axis_b.map(norm3).unwrap_or_else(|| {
                    let (u, _) = ortho_basis(ax);
                    u
                });
                params.insert("sizing".into(), json!("Pitch radius"));
                params.insert("radius".into(), json!(*radius));
                params.insert("pinion_pos".into(), json!(j.frame_origin));
                params.insert("pinion_axis".into(), json!(ax));
                params.insert("rack_dir".into(), json!(rack_dir));
            }
            _ => {
                params.insert("loc_mode".into(), json!("Absolute"));
                params.insert("pos".into(), json!(j.frame_origin));
                if !matches!(j.kind, JointKind::Fixed | JointKind::Spherical) {
                    params.insert("axis_mode".into(), json!("Absolute"));
                    params.insert("axis".into(), json!(ax));
                }
                match &j.kind {
                    JointKind::Distance { distance } => {
                        params.insert("distance".into(), json!(*distance));
                    }
                    JointKind::Universal | JointKind::Orthogonal => {
                        if let Some(ab) = j.axis_b {
                            params.insert("axis_b".into(), json!(norm3(ab)));
                        }
                    }
                    JointKind::Screw { pitch } => {
                        params.insert("pitch".into(), json!(*pitch));
                    }
                    JointKind::Generic6Dof { lock_t, lock_r } => {
                        params.insert("cx".into(), json!(lock_t[0]));
                        params.insert("cy".into(), json!(lock_t[1]));
                        params.insert("cz".into(), json!(lock_t[2]));
                        params.insert("crx".into(), json!(lock_r[0]));
                        params.insert("cry".into(), json!(lock_r[1]));
                        params.insert("crz".into(), json!(lock_r[2]));
                    }
                    _ => {}
                }
            }
        }

        // Limits supported natively on revolute & prismatic joints in OMP/Chrono.
        if let Some([lo, hi]) = j.limits {
            if matches!(j.kind, JointKind::Revolute | JointKind::Prismatic) {
                params.insert("limits".into(), json!(true));
                params.insert("lim_min".into(), json!(lo));
                params.insert("lim_max".into(), json!(hi));
            } else {
                j_warnings.push(format!(
                    "joint '{}': limits [{lo}, {hi}] are not directly supported on '{omp_kind}'",
                    j.name
                ));
            }
        }

        // Optional paired motor (`motor_rot` / `motor_lin` with guide="Free" so joint carries constraints).
        let (extra_motor_kind, motor_params) = if let Some(m) = &j.motor {
            let m_kind = match m.kind {
                JointMotorKind::Rotational => "motor_rot",
                JointMotorKind::Linear => "motor_lin",
            };
            let mut mp = BTreeMap::new();
            mp.insert("loc_mode".into(), json!("Absolute"));
            mp.insert("pos".into(), json!(j.frame_origin));
            mp.insert("axis_mode".into(), json!("Absolute"));
            mp.insert("axis".into(), json!(ax));
            mp.insert("mode".into(), json!(m.mode));
            mp.insert("guide".into(), json!("Free"));
            mp.insert("fn".into(), json!({ "Const": { "v": m.value } }));
            (Some(m_kind), Some(mp))
        } else {
            (None, None)
        };

        // Check whether joint connects two already-fixed bodies (always redundant).
        let a_fixed = j.part_a.as_ref().is_none_or(|id| fixed_ids.contains(id));
        let b_fixed = fixed_ids.contains(&j.part_b);
        if a_fixed && b_fixed {
            j_warnings
                .push(format!("joint '{}' connects two fixed/ground bodies and adds redundant constraints", j.name));
            suggestions.push(MateSuggestion {
                joint_ids: vec![j.id.clone()],
                issue: "Joint between two fixed bodies".into(),
                suggestion: format!("Remove joint '{}' or unfix '{}'", j.name, j.part_b),
            });
        }

        total_constraints += dof_removed;

        // A coupling between joints is no joint between the bodies.
        if matches!(j.kind, JointKind::Mimic { .. } | JointKind::Gear { .. } | JointKind::RackPinion { .. }) {
            warnings.extend(j_warnings.iter().cloned());
            mappings.push(OmpJointMapping {
                joint_id: j.id.clone(),
                omp_kind,
                extra_motor_kind,
                params,
                motor_params,
                warnings: j_warnings,
                dof_removed,
            });
            continue;
        }

        // Track unordered body pairs for duplicate-mate detection.
        let ka = j.part_a.clone().unwrap_or_else(|| "__ground__".into());
        let kb = j.part_b.clone();
        let pair_key = if ka <= kb { (ka.clone(), kb.clone()) } else { (kb.clone(), ka.clone()) };
        pair_joints.entry(pair_key).or_default().push(j);

        adj.entry(ka.clone()).or_default().push(kb.clone());
        adj.entry(kb).or_default().push(ka);

        warnings.extend(j_warnings.iter().cloned());
        mappings.push(OmpJointMapping {
            joint_id: j.id.clone(),
            omp_kind,
            extra_motor_kind,
            params,
            motor_params,
            warnings: j_warnings,
            dof_removed,
        });
    }

    // 1. Duplicate / redundant mates between the same pair of bodies.
    let mut duplicate_pairs = Vec::new();
    for ((a, b), jlist) in &pair_joints {
        if jlist.len() > 1 {
            let ids: Vec<String> = jlist.iter().map(|j| j.id.clone()).collect();
            let total_pair_c: i32 = jlist.iter().map(|j| j.kind.dof_removed()).sum();
            let has_fixed = jlist.iter().any(|j| matches!(j.kind, JointKind::Fixed));
            duplicate_pairs.push((a.clone(), b.clone(), ids.clone()));

            if has_fixed || total_pair_c > 6 {
                let msg =
                    format!("Bodies '{a}' and '{b}' share {} joints ({total_pair_c} scalar constraints)", jlist.len());
                warnings.push(msg.clone());
                suggestions.push(MateSuggestion {
                    joint_ids: ids,
                    issue: msg,
                    suggestion: if has_fixed {
                        "Replace duplicate mates between this pair with a single Fixed joint".into()
                    } else {
                        "Consolidate redundant mates between this pair into a single Generic6Dof or Fixed joint".into()
                    },
                });
            }
        }
    }

    // 2. Reachability from ground / fixed bodies to detect free-floating parts.
    let mut visited: HashSet<String> = HashSet::new();
    let mut q: VecDeque<String> = VecDeque::new();
    visited.insert("__ground__".into());
    q.push_back("__ground__".into());
    for fid in &fixed_ids {
        if visited.insert(fid.clone()) {
            q.push_back(fid.clone());
        }
    }
    while let Some(u) = q.pop_front() {
        if let Some(nbrs) = adj.get(&u) {
            for v in nbrs {
                if visited.insert(v.clone()) {
                    q.push_back(v.clone());
                }
            }
        }
    }
    let mut free_floating_parts: Vec<String> = moving_ids.iter().filter(|id| !visited.contains(*id)).cloned().collect();
    free_floating_parts.sort();
    for ff in &free_floating_parts {
        let msg = format!("Moving body '{ff}' has no kinematic path to ground/fixed base");
        warnings.push(msg.clone());
        suggestions.push(MateSuggestion {
            joint_ids: Vec::new(),
            issue: msg,
            suggestion: format!("Add a joint connecting '{ff}' to ground/parent or mark it fixed"),
        });
    }

    // 3. Grübler–Kutzbach spatial mobility and planar-loop over-constraint detection.
    let moving_bodies = moving_ids.len();
    let fixed_bodies = fixed_ids.len();
    let grubler_dof = 6 * (moving_bodies as i32) - total_constraints;
    let over_constrained = grubler_dof < 0 || !duplicate_pairs.is_empty();

    if grubler_dof < 0 {
        let rev_joints: Vec<&AssemblyJoint> =
            asm.joints.iter().filter(|j| matches!(j.kind, JointKind::Revolute)).collect();
        // Check if revolute axes are mutually parallel (planar linkage loop).
        let parallel_revs = rev_joints.len() >= 4
            && rev_joints.iter().skip(1).all(|j| {
                let c = cross3(norm3(rev_joints[0].axis), norm3(j.axis));
                (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt() < 1e-3
            });

        let msg = format!(
            "Assembly is spatially over-constrained (Grübler M = {grubler_dof} < 0; N_moving = {moving_bodies}, sum c_j = {total_constraints})"
        );
        warnings.push(msg.clone());
        if parallel_revs {
            let ids: Vec<String> = rev_joints.iter().map(|j| j.id.clone()).collect();
            suggestions.push(MateSuggestion {
                joint_ids: ids,
                issue: msg,
                suggestion: "Planar closed revolute loop detected (e.g., 4-bar linkage): downgrade one Revolute joint to Spherical (c=3) and/or Cylindrical (c=4) to relieve out-of-plane over-constraint while preserving 1-DOF motion".into(),
            });
        } else {
            suggestions.push(MateSuggestion {
                joint_ids: asm.joints.iter().map(|j| j.id.clone()).collect(),
                issue: msg,
                suggestion: "Inspect closed kinematic loops and relax redundant rotational/axial constraints to Cylindrical, Spherical, or Universal joints".into(),
            });
        }
    }

    MateMigrationReport {
        mappings,
        moving_bodies,
        fixed_bodies,
        total_constraints,
        grubler_dof,
        over_constrained,
        free_floating_parts,
        duplicate_pairs,
        suggestions,
        warnings,
    }
}

// =========================================================================
// Auto-Contact & Auto-Mate Detection
// =========================================================================

/// Geometric relation automatically inferred between two touching or coaxial assembly instances.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RelationKind {
    BondedContact,
    WeldSeam,
    RevoluteJoint,
    CylindricalJoint,
    BoltedFlange,
}

/// One detected contact, weld seam, or kinematic mate candidate between two part instances.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DetectedRelation {
    pub instance_a: String,
    pub instance_b: String,
    pub kind: RelationKind,
    /// Representative world-space frame origin (`m`).
    pub origin_m: [f64; 3],
    /// Unit normal (contact/flange) or axis direction (revolute/cylindrical/seam) in world space.
    pub axis: [f64; 3],
    /// Estimated touching contact area (`m^2`; `0.0` for purely cylindrical joints).
    pub contact_area_m2: f64,
    /// Estimated weld/contact perimeter or seam length (`m`).
    pub seam_length_m: f64,
    /// Surface-to-surface normal or radial clearance gap (`m`).
    pub gap_m: f64,
    /// Detection confidence score in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Human-readable engineering description of the detected relation.
    pub summary: String,
}

#[derive(Clone, Debug)]
struct PlanarFaceWorld {
    centroid: [f64; 3],
    normal: [f64; 3],
    area: f64,
    bbox: ([f64; 3], [f64; 3]),
    sample_pts: Vec<[f64; 3]>,
}

#[derive(Clone, Debug)]
struct CylFaceWorld {
    axis_origin: [f64; 3],
    axis_dir: [f64; 3],
    radius: f64,
    z_min: f64,
    z_max: f64,
    is_outer: bool,
    #[allow(dead_code)]
    area: f64,
    fit_rms: f64,
}

struct InstanceGeomWorld {
    inst_id: String,
    bbox: ([f64; 3], [f64; 3]),
    planar: Vec<PlanarFaceWorld>,
    cyl: Vec<CylFaceWorld>,
}

/// Automatically detects touching planar contacts (`BondedContact`, `WeldSeam`) and coaxial
/// cylindrical interfaces (`RevoluteJoint`, `CylindricalJoint`, `BoltedFlange`) across all
/// non-`Ignore` part instances of an [`AssemblyAsset`] within `tolerance_m` (`m`).
///
/// # Geometric Formulations (SI units)
/// - **Planar face contact**: two planar faces with anti-parallel unit normals
///   ($\hat{\mathbf{n}}_a \cdot \hat{\mathbf{n}}_b \le -0.985$), plane separation
///   $|(\mathbf{c}_b - \mathbf{c}_a) \cdot \hat{\mathbf{n}}_a| \le \tau$, and positive 2D
///   projected overlap $[u_{\text{lo}}, u_{\text{hi}}] \times [v_{\text{lo}}, v_{\text{hi}}]$.
///   Narrow edge-to-face contacts (aspect ratio $\ge 4$ and width $\le 25\text{ mm}$, or face
///   area ratio $\ge 4$ with width $\le 25\text{ mm}$) are classified as [`RelationKind::WeldSeam`];
///   broader overlaps are classified as [`RelationKind::BondedContact`].
/// - **Cylindrical face axis fit**: for a non-planar cylindrical patch, outward triangle normals
///   lie perpendicular to the cylinder axis $\hat{\mathbf{a}}$, so $\hat{\mathbf{a}}$ is the
///   minimum-eigenvalue eigenvector of the area-weighted normal covariance
///   $\mathbf{M} = \sum_t A_t \hat{\mathbf{n}}_t \hat{\mathbf{n}}_t^T$, followed by a 2D Kåsa
///   algebraic circle fit in the orthogonal plane.
/// - **Coaxial mates**: parallel axes ($|\hat{\mathbf{a}}_a \cdot \hat{\mathbf{a}}_b| \ge 0.995$),
///   axis-to-axis offset and radial difference within $\max(\tau, 0.05 R_{\max})$, and overlapping
///   or touching axial spans classify into [`RelationKind::BoltedFlange`] (aligned bores on
///   touching flanges), [`RelationKind::RevoluteJoint`] (shaft-in-bore with axial thrust shoulder
///   or matched axial span), or [`RelationKind::CylindricalJoint`] (unconstrained axial slide).
pub fn detect_assembly_relations(asm: &AssemblyAsset, tolerance_m: f64) -> Vec<DetectedRelation> {
    let tol = tolerance_m.abs().max(1e-6);
    let mut cache = PartEvalCache::new();
    let empty_ov = BTreeMap::new();
    let mut solids: HashMap<String, Arc<EvaluatedSolid>> = HashMap::new();
    for part in &asm.parts {
        if let Ok(solid) = cache.eval_cached(part, &empty_ov) {
            solids.insert(part.id.clone(), solid);
        }
    }

    let mut inst_geoms: Vec<InstanceGeomWorld> = Vec::new();
    for inst in &asm.instances {
        if inst.physics_role == PhysicsRole::Ignore {
            continue;
        }
        let Some(solid) = solids.get(&inst.part_id) else {
            continue;
        };
        if solid.verts.is_empty() || solid.tris.is_empty() {
            continue;
        }
        let world_verts: Vec<[f64; 3]> = solid.verts.iter().map(|&v| inst.transform.transform_point(v)).collect();
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for &v in &world_verts {
            for k in 0..3 {
                bmin[k] = bmin[k].min(v[k]);
                bmax[k] = bmax[k].max(v[k]);
            }
        }

        let mut planar = Vec::new();
        let mut cyl = Vec::new();
        for face in &solid.faces {
            if face.tris.is_empty() || face.area <= 1e-12 {
                continue;
            }
            if let Some(pf) = classify_planar_face(&world_verts, &solid.tris, &face.tris) {
                planar.push(pf);
            } else if let Some(cf) = classify_cylindrical_face(&world_verts, &solid.tris, &face.tris) {
                cyl.push(cf);
            }
        }

        inst_geoms.push(InstanceGeomWorld { inst_id: inst.id.clone(), bbox: (bmin, bmax), planar, cyl });
    }

    let mut relations: Vec<DetectedRelation> = Vec::new();
    for i in 0..inst_geoms.len() {
        for j in (i + 1)..inst_geoms.len() {
            let ga = &inst_geoms[i];
            let gb = &inst_geoms[j];
            if rel_aabb_distance(ga.bbox, gb.bbox) > tol * 4.0 {
                continue;
            }

            // 1. Collect planar touching face pairs first (also informs axial stop & bolted flange).
            let mut planar_contacts: Vec<DetectedRelation> = Vec::new();
            for pfa in &ga.planar {
                for pfb in &gb.planar {
                    if rel_aabb_distance(pfa.bbox, pfb.bbox) > tol * 2.0 {
                        continue;
                    }
                    if dot3(pfa.normal, pfb.normal) > -0.985 {
                        continue;
                    }
                    let d_plane = dot3(sub3(pfb.centroid, pfa.centroid), pfa.normal);
                    if d_plane.abs() > tol {
                        continue;
                    }
                    let (u_ax, v_ax) = ortho_basis(pfa.normal);
                    let (ua_lo, ua_hi, va_lo, va_hi) = project_pts_2d(&pfa.sample_pts, pfa.centroid, u_ax, v_ax);
                    let (ub_lo, ub_hi, vb_lo, vb_hi) = project_pts_2d(&pfb.sample_pts, pfa.centroid, u_ax, v_ax);
                    let ov_u_lo = ua_lo.max(ub_lo);
                    let ov_u_hi = ua_hi.min(ub_hi);
                    let ov_v_lo = va_lo.max(vb_lo);
                    let ov_v_hi = va_hi.min(vb_hi);
                    let du = ov_u_hi - ov_u_lo;
                    let dv = ov_v_hi - ov_v_lo;
                    if du <= 1e-6 || dv <= 1e-6 {
                        continue;
                    }
                    // Guard disjoint concave/L-shaped faces whose 2D AABBs overlap without proximity.
                    let min_pt_d = min_point_set_distance(&pfa.sample_pts, &pfb.sample_pts);
                    let char_dim = du.max(dv);
                    if min_pt_d > (tol * 2.0 + char_dim * 0.55) {
                        continue;
                    }
                    let overlap_area = (du * dv).min(pfa.area.min(pfb.area));
                    if overlap_area <= 1e-10 {
                        continue;
                    }
                    let uc = 0.5 * (ov_u_lo + ov_u_hi);
                    let vc = 0.5 * (ov_v_lo + ov_v_hi);
                    let origin_m = add3(
                        add3(pfa.centroid, scale3(pfa.normal, 0.5 * d_plane)),
                        add3(scale3(u_ax, uc), scale3(v_ax, vc)),
                    );
                    let long_side = du.max(dv);
                    let short_side = du.min(dv);
                    let aspect = long_side / short_side.max(1e-9);
                    let area_ratio = pfa.area.max(pfb.area) / pfa.area.min(pfb.area).max(1e-12);
                    let is_weld = short_side <= 0.025 && (aspect >= 4.0 || area_ratio >= 4.0);
                    let gap_m = d_plane.abs();
                    let conf = (1.0 - 0.35 * (gap_m / tol).min(1.0)).clamp(0.55, 0.99);
                    let (kind, seam_len, summary) = if is_weld {
                        (
                            RelationKind::WeldSeam,
                            long_side,
                            format!(
                                "Weld seam between '{}' and '{}' (length {:.4} m, width {:.4} m, gap {:.2e} m)",
                                ga.inst_id, gb.inst_id, long_side, short_side, gap_m
                            ),
                        )
                    } else {
                        (
                            RelationKind::BondedContact,
                            2.0 * (du + dv),
                            format!(
                                "Bonded planar contact between '{}' and '{}' (area {:.4e} m^2, gap {:.2e} m)",
                                ga.inst_id, gb.inst_id, overlap_area, gap_m
                            ),
                        )
                    };
                    planar_contacts.push(DetectedRelation {
                        instance_a: ga.inst_id.clone(),
                        instance_b: gb.inst_id.clone(),
                        kind,
                        origin_m,
                        axis: norm3(pfa.normal),
                        contact_area_m2: overlap_area,
                        seam_length_m: seam_len,
                        gap_m,
                        confidence: conf,
                        summary,
                    });
                }
            }

            // 2. Coaxial cylindrical face detection.
            let mut bolt_holes: Vec<([f64; 3], [f64; 3], f64, f64)> = Vec::new();
            let mut cyl_relations: Vec<DetectedRelation> = Vec::new();
            for ca in &ga.cyl {
                for cb in &gb.cyl {
                    let align = dot3(ca.axis_dir, cb.axis_dir).abs();
                    if align < 0.995 {
                        continue;
                    }
                    let ax = norm3(ca.axis_dir);
                    let delta = sub3(cb.axis_origin, ca.axis_origin);
                    let axial_shift = dot3(delta, ax);
                    let perp = sub3(delta, scale3(ax, axial_shift));
                    let axis_offset = len3(perp);
                    let r_max = ca.radius.max(cb.radius);
                    let coax_tol = tol.max(0.05 * r_max);
                    if axis_offset > coax_tol {
                        continue;
                    }
                    let radial_gap = (ca.radius - cb.radius).abs();
                    if radial_gap > coax_tol {
                        continue;
                    }

                    // Project cb's axial interval onto ca's axis line.
                    let sign_b = if dot3(ca.axis_dir, cb.axis_dir) >= 0.0 { 1.0 } else { -1.0 };
                    let zb0 = axial_shift + sign_b * cb.z_min;
                    let zb1 = axial_shift + sign_b * cb.z_max;
                    let (zb_lo, zb_hi) = (zb0.min(zb1), zb0.max(zb1));
                    let ov_lo = ca.z_min.max(zb_lo);
                    let ov_hi = ca.z_max.min(zb_hi);
                    let axial_gap = (ov_lo - ov_hi).max(0.0);
                    if axial_gap > tol * 2.0 {
                        continue;
                    }
                    let z_mid = 0.5 * (ov_lo + ov_hi);
                    let origin_m = add3(ca.axis_origin, scale3(ax, z_mid));

                    let conf = (1.0
                        - 0.3 * (axis_offset / coax_tol).min(1.0)
                        - 0.25 * (radial_gap / coax_tol).min(1.0)
                        - 0.15 * ((ca.fit_rms + cb.fit_rms) / r_max.max(1e-6)).min(1.0))
                    .clamp(0.55, 0.99);

                    if !ca.is_outer && !cb.is_outer {
                        // Two aligned bores: candidate bolted flange connection.
                        bolt_holes.push((origin_m, ax, radial_gap.max(axis_offset), conf));
                    } else if ca.is_outer != cb.is_outer {
                        // Shaft-in-bore: check if a touching planar shoulder perpendicular to axis exists.
                        let has_axial_stop = planar_contacts.iter().any(|pc| dot3(pc.axis, ax).abs() >= 0.95);
                        let len_a = (ca.z_max - ca.z_min).abs();
                        let len_b = (cb.z_max - cb.z_min).abs();
                        let matched_length = (len_a - len_b).abs() <= tol.max(0.1 * len_a.max(len_b));
                        let (kind, desc) = if has_axial_stop || matched_length {
                            (
                                RelationKind::RevoluteJoint,
                                format!(
                                    "Coaxial revolute joint between '{}' and '{}' (R={:.4} m, radial gap {:.2e} m)",
                                    ga.inst_id, gb.inst_id, r_max, radial_gap
                                ),
                            )
                        } else {
                            (
                                RelationKind::CylindricalJoint,
                                format!(
                                    "Coaxial cylindrical joint between '{}' and '{}' (R={:.4} m, radial gap {:.2e} m)",
                                    ga.inst_id, gb.inst_id, r_max, radial_gap
                                ),
                            )
                        };
                        cyl_relations.push(DetectedRelation {
                            instance_a: ga.inst_id.clone(),
                            instance_b: gb.inst_id.clone(),
                            kind,
                            origin_m,
                            axis: ax,
                            contact_area_m2: 0.0,
                            seam_length_m: (ov_hi - ov_lo).max(0.0),
                            gap_m: radial_gap,
                            confidence: conf,
                            summary: desc,
                        });
                    }
                }
            }

            // Consolidate aligned bolt holes + touching flange contact into BoltedFlange.
            if !bolt_holes.is_empty() && !planar_contacts.is_empty() {
                let n = bolt_holes.len() as f64;
                let mut sum_o = [0.0; 3];
                let mut avg_gap = 0.0;
                let mut avg_conf = 0.0;
                let ref_ax = bolt_holes[0].1;
                for &(o, _, g, c) in &bolt_holes {
                    sum_o = add3(sum_o, o);
                    avg_gap += g;
                    avg_conf += c;
                }
                let flange_area: f64 = planar_contacts
                    .iter()
                    .filter(|pc| dot3(pc.axis, ref_ax).abs() >= 0.95)
                    .map(|pc| pc.contact_area_m2)
                    .sum();
                let flange_perim: f64 = planar_contacts
                    .iter()
                    .filter(|pc| dot3(pc.axis, ref_ax).abs() >= 0.95)
                    .map(|pc| pc.seam_length_m)
                    .sum();
                if flange_area > 0.0 {
                    relations.push(DetectedRelation {
                        instance_a: ga.inst_id.clone(),
                        instance_b: gb.inst_id.clone(),
                        kind: RelationKind::BoltedFlange,
                        origin_m: scale3(sum_o, 1.0 / n),
                        axis: ref_ax,
                        contact_area_m2: flange_area,
                        seam_length_m: flange_perim,
                        gap_m: avg_gap / n,
                        confidence: (avg_conf / n).clamp(0.65, 0.99),
                        summary: format!(
                            "Bolted flange between '{}' and '{}' ({} aligned bore(s), contact area {:.4e} m^2)",
                            ga.inst_id,
                            gb.inst_id,
                            bolt_holes.len(),
                            flange_area
                        ),
                    });
                }
            }

            // Keep strongest deduplicated cylindrical relation per (pair, kind, axis).
            for cr in cyl_relations {
                let dup = relations.iter_mut().find(|r| {
                    r.instance_a == cr.instance_a
                        && r.instance_b == cr.instance_b
                        && r.kind == cr.kind
                        && dot3(r.axis, cr.axis).abs() > 0.99
                        && len3(sub3(r.origin_m, cr.origin_m)) <= tol * 10.0 + 1e-3
                });
                if let Some(ex) = dup {
                    if cr.confidence > ex.confidence {
                        *ex = cr;
                    }
                } else {
                    relations.push(cr);
                }
            }

            // Keep deduplicated planar contacts (if not superseded by BoltedFlange on the exact same plane).
            for pc in planar_contacts {
                let dup = relations.iter_mut().find(|r| {
                    r.instance_a == pc.instance_a
                        && r.instance_b == pc.instance_b
                        && r.kind == pc.kind
                        && dot3(r.axis, pc.axis).abs() > 0.99
                        && dot3(sub3(r.origin_m, pc.origin_m), pc.axis).abs() <= tol * 2.0
                });
                if let Some(ex) = dup {
                    ex.contact_area_m2 += pc.contact_area_m2;
                    ex.seam_length_m = ex.seam_length_m.max(pc.seam_length_m);
                    ex.confidence = ex.confidence.max(pc.confidence);
                } else {
                    relations.push(pc);
                }
            }
        }
    }

    relations.sort_by(|a, b| {
        a.instance_a
            .cmp(&b.instance_a)
            .then_with(|| a.instance_b.cmp(&b.instance_b))
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| b.confidence.total_cmp(&a.confidence))
    });
    relations
}

fn rel_aabb_distance(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> f64 {
    let mut sq = 0.0;
    for k in 0..3 {
        if a.1[k] < b.0[k] {
            let d = b.0[k] - a.1[k];
            sq += d * d;
        } else if b.1[k] < a.0[k] {
            let d = a.0[k] - b.1[k];
            sq += d * d;
        }
    }
    sq.sqrt()
}

fn project_pts_2d(pts: &[[f64; 3]], origin: [f64; 3], u_ax: [f64; 3], v_ax: [f64; 3]) -> (f64, f64, f64, f64) {
    let mut u_lo = f64::INFINITY;
    let mut u_hi = f64::NEG_INFINITY;
    let mut v_lo = f64::INFINITY;
    let mut v_hi = f64::NEG_INFINITY;
    for &p in pts {
        let d = sub3(p, origin);
        let u = dot3(d, u_ax);
        let v = dot3(d, v_ax);
        u_lo = u_lo.min(u);
        u_hi = u_hi.max(u);
        v_lo = v_lo.min(v);
        v_hi = v_hi.max(v);
    }
    (u_lo, u_hi, v_lo, v_hi)
}

fn min_point_set_distance(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let mut best = f64::INFINITY;
    for &pa in a.iter().take(64) {
        for &pb in b.iter().take(64) {
            let d = len3(sub3(pa, pb));
            if d < best {
                best = d;
            }
        }
    }
    best
}

fn classify_planar_face(verts: &[[f64; 3]], tris: &[[u32; 3]], tri_indices: &[usize]) -> Option<PlanarFaceWorld> {
    let mut area = 0.0;
    let mut n_sum = [0.0; 3];
    let mut c_sum = [0.0; 3];
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut tri_norms = Vec::with_capacity(tri_indices.len());
    let mut pts: Vec<[f64; 3]> = Vec::new();

    for &ti in tri_indices {
        let [i0, i1, i2] = *tris.get(ti)?;
        let p0 = *verts.get(i0 as usize)?;
        let p1 = *verts.get(i1 as usize)?;
        let p2 = *verts.get(i2 as usize)?;
        let cr = cross3(sub3(p1, p0), sub3(p2, p0));
        let cl = len3(cr);
        if cl <= 1e-18 {
            continue;
        }
        let a = 0.5 * cl;
        area += a;
        n_sum = add3(n_sum, cr);
        let tc = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
        c_sum = add3(c_sum, scale3(tc, a));
        tri_norms.push(scale3(cr, 1.0 / cl));
        for p in [p0, p1, p2] {
            for k in 0..3 {
                bmin[k] = bmin[k].min(p[k]);
                bmax[k] = bmax[k].max(p[k]);
            }
            if pts.len() < 96 {
                pts.push(p);
            }
        }
    }
    if area <= 1e-12 || len3(n_sum) <= 1e-15 {
        return None;
    }
    let normal = norm3(n_sum);
    let centroid = scale3(c_sum, 1.0 / area);
    for &tn in &tri_norms {
        if dot3(tn, normal) < 0.985 {
            return None;
        }
    }
    let diag = len3(sub3(bmax, bmin));
    let plane_tol = (0.02 * diag).max(1e-4);
    for &p in &pts {
        if dot3(sub3(p, centroid), normal).abs() > plane_tol {
            return None;
        }
    }
    pts.push(centroid);
    Some(PlanarFaceWorld { centroid, normal, area, bbox: (bmin, bmax), sample_pts: pts })
}

fn classify_cylindrical_face(verts: &[[f64; 3]], tris: &[[u32; 3]], tri_indices: &[usize]) -> Option<CylFaceWorld> {
    if tri_indices.len() < 6 {
        return None;
    }
    let mut area = 0.0;
    let mut cov = [[0.0_f64; 3]; 3];
    let mut tri_data: Vec<([f64; 3], [f64; 3], f64)> = Vec::with_capacity(tri_indices.len());
    let mut vert_set: Vec<[f64; 3]> = Vec::new();
    let mut seen_v: HashSet<u32> = HashSet::new();

    for &ti in tri_indices {
        let [i0, i1, i2] = *tris.get(ti)?;
        let p0 = *verts.get(i0 as usize)?;
        let p1 = *verts.get(i1 as usize)?;
        let p2 = *verts.get(i2 as usize)?;
        let cr = cross3(sub3(p1, p0), sub3(p2, p0));
        let cl = len3(cr);
        if cl <= 1e-18 {
            continue;
        }
        let a = 0.5 * cl;
        let n = scale3(cr, 1.0 / cl);
        area += a;
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += a * n[r] * n[c];
            }
        }
        let tc = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
        tri_data.push((tc, n, a));
        for (vi, p) in [(i0, p0), (i1, p1), (i2, p2)] {
            if seen_v.insert(vi) {
                vert_set.push(p);
            }
        }
    }
    if area <= 1e-12 || vert_set.len() < 6 {
        return None;
    }
    for r in 0..3 {
        for c in 0..3 {
            cov[r][c] /= area;
        }
    }
    // Smallest eigenvector of area-weighted normal covariance is the cylinder axis.
    let (evals, evecs) = sym3_eig(cov);
    // For a cylinder, lambda_0 ≈ 0 while lambda_1, lambda_2 are significant.
    if evals[0] > 0.03 || evals[1] < 0.05 {
        return None;
    }
    let axis_dir = norm3(evecs[0]);
    let (u_ax, v_ax) = ortho_basis(axis_dir);

    // Kåsa 2D circle fit on vertices projected to the plane orthogonal to axis_dir.
    let ref_pt = vert_set[0];
    let mut pts_2d: Vec<[f64; 2]> = Vec::with_capacity(vert_set.len());
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for &p in &vert_set {
        let d = sub3(p, ref_pt);
        let z = dot3(d, axis_dir);
        z_min = z_min.min(z);
        z_max = z_max.max(z);
        pts_2d.push([dot3(d, u_ax), dot3(d, v_ax)]);
    }
    if (z_max - z_min) < 1e-4 {
        return None;
    }
    let (uc, vc, radius, rms) = kasa_circle_fit(&pts_2d)?;
    if !radius.is_finite() || radius < 1e-4 || rms > (0.08 * radius).max(5e-4) {
        return None;
    }

    let axis_origin = add3(ref_pt, add3(scale3(u_ax, uc), scale3(v_ax, vc)));

    // Verify triangle normals are radial (perpendicular to axis) and determine outer vs inner bore.
    let mut radial_sign = 0.0;
    for &(tc, n, a) in &tri_data {
        if dot3(n, axis_dir).abs() > 0.2 {
            return None;
        }
        let d = sub3(tc, axis_origin);
        let radial = sub3(d, scale3(axis_dir, dot3(d, axis_dir)));
        if len3(radial) > 1e-9 {
            radial_sign += a * dot3(n, norm3(radial));
        }
    }
    let is_outer = radial_sign >= 0.0;

    Some(CylFaceWorld { axis_origin, axis_dir, radius, z_min, z_max, is_outer, area, fit_rms: rms })
}

/// Jacobi eigendecomposition of a 3x3 symmetric matrix, sorted by ascending eigenvalue.
fn sym3_eig(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        for &(i, j) in &[(0, 2), (1, 2)] {
            if a[i][j].abs() > max_off {
                max_off = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t =
            if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for r in 0..3 {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let mut pairs = [
        (a[0][0], [v[0][0], v[1][0], v[2][0]]),
        (a[1][1], [v[0][1], v[1][1], v[2][1]]),
        (a[2][2], [v[0][2], v[1][2], v[2][2]]),
    ];
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    ([pairs[0].0, pairs[1].0, pairs[2].0], [pairs[0].1, pairs[1].1, pairs[2].1])
}

/// 2D Kåsa algebraic circle fit solving `2*uc*x + 2*vc*y + c = x^2 + y^2`.
fn kasa_circle_fit(pts: &[[f64; 2]]) -> Option<(f64, f64, f64, f64)> {
    if pts.len() < 4 {
        return None;
    }
    let mut m = [[0.0_f64; 3]; 3];
    let mut b = [0.0_f64; 3];
    for &[x, y] in pts {
        let r2 = x * x + y * y;
        let row = [2.0 * x, 2.0 * y, 1.0];
        for i in 0..3 {
            b[i] += row[i] * r2;
            for j in 0..3 {
                m[i][j] += row[i] * row[j];
            }
        }
    }
    let sol = solve3x3(m, b)?;
    let uc = sol[0];
    let vc = sol[1];
    let r2 = sol[2] + uc * uc + vc * vc;
    if !r2.is_finite() || r2 <= 0.0 {
        return None;
    }
    let r = r2.sqrt();
    let mut err_sq = 0.0;
    for &[x, y] in pts {
        let dr = (x - uc).hypot(y - vc) - r;
        err_sq += dr * dr;
    }
    let rms = (err_sq / pts.len() as f64).sqrt();
    Some((uc, vc, r, rms))
}

fn solve3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for k in 0..3 {
        let mut piv = k;
        let mut max_v = a[k][k].abs();
        for r in (k + 1)..3 {
            if a[r][k].abs() > max_v {
                max_v = a[r][k].abs();
                piv = r;
            }
        }
        if max_v < 1e-18 {
            return None;
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        for r in (k + 1)..3 {
            let f = a[r][k] / a[k][k];
            for c in k..3 {
                a[r][c] -= f * a[k][c];
            }
            b[r] -= f * b[k];
        }
    }
    let mut x = [0.0; 3];
    for k in (0..3).rev() {
        let mut s = b[k];
        for c in (k + 1)..3 {
            s -= a[k][c] * x[c];
        }
        x[k] = s / a[k][k];
    }
    if x.iter().all(|v| v.is_finite()) { Some(x) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::{AssemblyAsset, PartInstance, PhysicsRole, Transform3D};

    fn make_instance(id: &str, fixed: bool) -> PartInstance {
        PartInstance {
            id: id.into(),
            name: id.into(),
            part_id: id.into(),
            transform: Transform3D::identity(),
            fixed,
            material_override: None,
            physics_role: PhysicsRole::RigidBody,
        }
    }

    fn make_rev(id: &str, a: Option<&str>, b: &str, pos: [f64; 3]) -> AssemblyJoint {
        AssemblyJoint {
            id: id.into(),
            name: id.into(),
            kind: JointKind::Revolute,
            part_a: a.map(String::from),
            part_b: b.into(),
            frame_origin: pos,
            axis: [0.0, 0.0, 1.0],
            axis_b: None,
            shaft_b: None,
            flipped: false,
            limits: Some([-1.5, 1.5]),
            motor: None,
            offset_param: None,
            source_mate: "revolute".into(),
        }
    }

    #[test]
    fn grubler_serial_2dof_robot_arm() {
        let mut asm = AssemblyAsset::new("RobotArm2DOF");
        asm.instances.push(make_instance("base", true));
        asm.instances.push(make_instance("link1", false));
        asm.instances.push(make_instance("link2", false));

        let mut j1 = make_rev("j1", Some("base"), "link1", [0.0, 0.0, 0.0]);
        j1.motor = Some(JointMotorSpec { kind: JointMotorKind::Rotational, mode: "Speed".into(), value: 1.5 });
        let j2 = make_rev("j2", Some("link1"), "link2", [0.5, 0.0, 0.0]);
        asm.joints.push(j1);
        asm.joints.push(j2);

        let rep = migrate_joints(&asm);
        assert_eq!(rep.moving_bodies, 2);
        assert_eq!(rep.fixed_bodies, 1);
        assert_eq!(rep.total_constraints, 10);
        assert_eq!(rep.grubler_dof, 2);
        assert!(!rep.over_constrained);
        assert!(rep.free_floating_parts.is_empty());
        assert_eq!(rep.mappings[0].omp_kind, "revolute");
        assert_eq!(rep.mappings[0].extra_motor_kind, Some("motor_rot"));
        assert_eq!(rep.mappings[0].params.get("limits"), Some(&json!(true)));
    }

    #[test]
    fn grubler_planar_four_bar_overconstraint_detection() {
        let mut asm = AssemblyAsset::new("FourBar");
        asm.instances.push(make_instance("ground_frame", true));
        asm.instances.push(make_instance("crank", false));
        asm.instances.push(make_instance("coupler", false));
        asm.instances.push(make_instance("rocker", false));

        asm.joints.push(make_rev("j1", Some("ground_frame"), "crank", [0.0, 0.0, 0.0]));
        asm.joints.push(make_rev("j2", Some("crank"), "coupler", [0.2, 0.0, 0.0]));
        asm.joints.push(make_rev("j3", Some("coupler"), "rocker", [0.6, 0.2, 0.0]));
        asm.joints.push(make_rev("j4", Some("rocker"), "ground_frame", [0.8, 0.0, 0.0]));

        let rep = migrate_joints(&asm);
        assert_eq!(rep.moving_bodies, 3);
        assert_eq!(rep.grubler_dof, -2);
        assert!(rep.over_constrained);
        assert!(
            rep.suggestions.iter().any(|s| s.suggestion.contains("Spherical") || s.suggestion.contains("Cylindrical"))
        );
    }
}
