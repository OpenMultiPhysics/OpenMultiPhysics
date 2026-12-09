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

use crate::assembly::AssemblyAsset;
use crate::brep::{cross3, norm3, ortho_basis};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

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
            JointKind::PointOnLine => 2,
            JointKind::PointOnPlane => 1,
            JointKind::Parallel => 2,
            JointKind::Orthogonal => 1,
            JointKind::Distance { .. } => 1,
            JointKind::Universal => 4,
            JointKind::Screw { .. } => 5,
            JointKind::Gear { .. } => 1,
            JointKind::RackPinion { .. } => 1,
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
            JointKind::PointOnLine => "point_line",
            JointKind::PointOnPlane => "point_plane",
            JointKind::Parallel => "parallel",
            JointKind::Orthogonal => "orthogonal",
            JointKind::Distance { .. } => "distance_z",
            JointKind::Universal => "universal",
            JointKind::Screw { .. } => "screw",
            JointKind::Gear { .. } => "gear_3d",
            JointKind::RackPinion { .. } => "rack_pinion",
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
    /// `None` means attached to world ground.
    pub part_a: Option<String>,
    /// Target child/moving part instance ID.
    pub part_b: String,
    /// World-space joint frame origin (`m`).
    pub frame_origin: [f64; 3],
    /// Primary joint axis direction (world space, unit vector).
    pub axis: [f64; 3],
    /// Optional secondary axis (e.g., Cardan shaft B for `Universal`, rack dir for `RackPinion`).
    pub axis_b: Option<[f64; 3]>,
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
                params.insert("ra".into(), json!(ra));
                params.insert("rb".into(), json!(rb));
                params.insert("axis".into(), json!(ax));
                params.insert("epicyclic".into(), json!(*ratio < 0.0));
            }
            JointKind::RackPinion { radius } => {
                let rack_dir = j.axis_b.map(norm3).unwrap_or_else(|| {
                    let (u, _) = ortho_basis(ax);
                    u
                });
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
                    JointKind::Universal => {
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
            j_warnings.push(format!(
                "joint '{}' connects two fixed/ground bodies and adds redundant constraints",
                j.name
            ));
            suggestions.push(MateSuggestion {
                joint_ids: vec![j.id.clone()],
                issue: "Joint between two fixed bodies".into(),
                suggestion: format!("Remove joint '{}' or unfix '{}'", j.name, j.part_b),
            });
        }

        total_constraints += dof_removed;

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
                let msg = format!(
                    "Bodies '{a}' and '{b}' share {} joints ({total_pair_c} scalar constraints)",
                    jlist.len()
                );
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
    let mut free_floating_parts: Vec<String> = moving_ids
        .iter()
        .filter(|id| !visited.contains(*id))
        .cloned()
        .collect();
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
        let rev_joints: Vec<&AssemblyJoint> = asm
            .joints
            .iter()
            .filter(|j| matches!(j.kind, JointKind::Revolute))
            .collect();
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
        j1.motor = Some(JointMotorSpec {
            kind: JointMotorKind::Rotational,
            mode: "Speed".into(),
            value: 1.5,
        });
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
            rep.suggestions
                .iter()
                .any(|s| s.suggestion.contains("Spherical") || s.suggestion.contains("Cylindrical"))
        );
    }
}
