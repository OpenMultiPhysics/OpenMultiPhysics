//! Multi-Part `AssemblyAsset`, Neutral CAD I/O (URDF, 3MF, STL, OBJ), and Interference Analysis (`omp-cad`).
//!
//! All parsers and exporters are 100% pure Rust (MIT OR Apache-2.0):
//! - Minimal recursive-descent XML DOM reader for URDF and 3MF.
//! - Minimal ZIP Central-Directory reader backed by `flate2` deflate for 3MF archives.
//! - Binary & ASCII STL and Wavefront OBJ mesh importers.
//! - Exact broad-phase AABB + narrow-phase Möller (1997) triangle-triangle intersection and
//!   Ericson Voronoi minimum surface-to-surface clearance distance.

use crate::brep::{
    CadEntityId, CadFeatureKind, CadPart, EvaluatedSolid, add3, build_evaluated_solid, cross3,
    dot3, len3, norm3, scale3, sub3,
};
use crate::mates::{AssemblyJoint, JointKind};
pub use crate::mates::{DetectedRelation, RelationKind, detect_assembly_relations};
use crate::sketch::DimValue;
use flate2::read::DeflateDecoder;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::Read;

/// Rigid 3D transform represented by translation (`m`) and unit quaternion `[w, x, y, z]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transform3D {
    pub pos: [f64; 3],
    pub quat: [f64; 4],
}

impl Default for Transform3D {
    fn default() -> Self {
        Self::identity()
    }
}

impl Transform3D {
    pub fn identity() -> Self {
        Self { pos: [0.0; 3], quat: [1.0, 0.0, 0.0, 0.0] }
    }

    pub fn from_translation(pos: [f64; 3]) -> Self {
        Self { pos, quat: [1.0, 0.0, 0.0, 0.0] }
    }

    /// Construct from translation and URDF extrinsic XYZ (`roll`, `pitch`, `yaw` in radians).
    pub fn from_pos_rpy(pos: [f64; 3], rpy: [f64; 3]) -> Self {
        let (sr, cr) = (0.5 * rpy[0]).sin_cos();
        let (sp, cp) = (0.5 * rpy[1]).sin_cos();
        let (sy, cy) = (0.5 * rpy[2]).sin_cos();
        let quat = quat_norm([
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]);
        Self { pos, quat }
    }

    /// Extract URDF extrinsic XYZ (`roll`, `pitch`, `yaw` in radians).
    pub fn to_rpy(&self) -> [f64; 3] {
        let [w, x, y, z] = quat_norm(self.quat);
        let sinr_cosp = 2.0 * (w * x + y * z);
        let cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
        let roll = sinr_cosp.atan2(cosr_cosp);

        let sinp = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0);
        let pitch = sinp.asin();

        let siny_cosp = 2.0 * (w * z + x * y);
        let cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
        let yaw = siny_cosp.atan2(cosy_cosp);
        [roll, pitch, yaw]
    }

    /// Construct from a 3MF row-vector 4x3 affine matrix `[m00 m01 m02 m10 m11 m12 m20 m21 m22 m30 m31 m32]`.
    pub fn from_3mf_matrix(m: [f64; 12]) -> Self {
        let c0 = norm3([m[0], m[1], m[2]]);
        let c1 = norm3([m[3], m[4], m[5]]);
        let c2 = norm3([m[6], m[7], m[8]]);
        // Column-major rotation matrix R = [c0 c1 c2].
        let r = [
            [c0[0], c1[0], c2[0]],
            [c0[1], c1[1], c2[1]],
            [c0[2], c1[2], c2[2]],
        ];
        let quat = mat3_to_quat(r);
        Self { pos: [m[9], m[10], m[11]], quat }
    }

    pub fn rotate_dir(&self, v: [f64; 3]) -> [f64; 3] {
        let [w, qx, qy, qz] = quat_norm(self.quat);
        let qv = [qx, qy, qz];
        let t = scale3(cross3(qv, v), 2.0);
        add3(add3(v, scale3(t, w)), cross3(qv, t))
    }

    pub fn transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        add3(self.pos, self.rotate_dir(p))
    }

    pub fn inverse(&self) -> Self {
        let [w, x, y, z] = quat_norm(self.quat);
        let inv_q = [w, -x, -y, -z];
        let inv_t = Transform3D { pos: [0.0; 3], quat: inv_q };
        let neg_p = scale3(self.pos, -1.0);
        Self { pos: inv_t.rotate_dir(neg_p), quat: inv_q }
    }

    pub fn compose(&self, child: &Transform3D) -> Self {
        Self {
            pos: self.transform_point(child.pos),
            quat: quat_mul(self.quat, child.quat),
        }
    }
}

fn quat_norm(q: [f64; 4]) -> [f64; 4] {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-15 {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    quat_norm([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ])
}

fn mat3_to_quat(r: [[f64; 3]; 3]) -> [f64; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        quat_norm([
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        ])
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        quat_norm([
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        ])
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        quat_norm([
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        ])
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        quat_norm([
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        ])
    }
}

/// Target OMP physics domain role assigned to an assembly part instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PhysicsRole {
    #[default]
    RigidBody,
    FeSolid,
    FeShell,
    ThermalSolid,
    CfdSolid,
    CfdFluid,
    Ignore,
}

/// Placed instance of a [`CadPart`] inside an [`AssemblyAsset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartInstance {
    pub id: String,
    pub name: String,
    pub part_id: String,
    pub transform: Transform3D,
    pub fixed: bool,
    pub material_override: Option<String>,
    pub physics_role: PhysicsRole,
}

/// CAD parameter exposed at the assembly level for OMP `CaseSetup` / optimization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExposedCadParam {
    pub name: String,
    pub part_id: String,
    pub param_name: String,
    pub value: f64,
    pub unit: String,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

/// Multi-part parametric CAD assembly with instances, joints, and exposed parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssemblyAsset {
    pub name: String,
    pub parts: Vec<CadPart>,
    pub instances: Vec<PartInstance>,
    pub joints: Vec<AssemblyJoint>,
    pub exposed_params: Vec<ExposedCadParam>,
    /// Optional serialized SolidCraft parametric document JSON backing this assembly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solidcraft_json: Option<String>,
}

impl AssemblyAsset {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            parts: Vec::new(),
            instances: Vec::new(),
            joints: Vec::new(),
            exposed_params: Vec::new(),
            solidcraft_json: None,
        }
    }

    pub fn part(&self, part_id: &str) -> Option<&CadPart> {
        self.parts.iter().find(|p| p.id == part_id)
    }

    pub fn instance(&self, instance_id: &str) -> Option<&PartInstance> {
        self.instances.iter().find(|i| i.id == instance_id)
    }
}

// =========================================================================
// URDF Importer & Exporter
// =========================================================================

/// Import a URDF XML robot/mechanism description into an [`AssemblyAsset`].
pub fn import_urdf(xml: &str) -> Result<AssemblyAsset, String> {
    let root = parse_xml(xml)?;
    let robot = if root.tag == "robot" {
        &root
    } else {
        root.find_child("robot")
            .ok_or_else(|| "URDF missing <robot> root element".to_string())?
    };

    let asm_name = robot
        .attrs
        .get("name")
        .cloned()
        .unwrap_or_else(|| "urdf_robot".into());
    let mut asm = AssemblyAsset::new(asm_name);

    // Parse links.
    let mut link_names: Vec<String> = Vec::new();
    for link_node in robot.children_named("link") {
        let lname = link_node
            .attrs
            .get("name")
            .cloned()
            .ok_or_else(|| "URDF <link> missing name attribute".to_string())?;
        if lname == "world" {
            continue;
        }
        let mut part = CadPart::new(lname.clone(), lname.clone());

        // Prefer <collision> geometry, falling back to <visual>.
        let geom_parent = link_node
            .find_child("collision")
            .or_else(|| link_node.find_child("visual"));
        if let Some(gp) = geom_parent {
            let geom_origin = gp
                .find_child("origin")
                .map(parse_urdf_origin)
                .unwrap_or_else(Transform3D::identity);
            if let Some(geom) = gp.find_child("geometry") {
                if let Some(bx) = geom.find_child("box") {
                    let sz = parse_vec3_attr(bx, "size").unwrap_or([0.1, 0.1, 0.1]);
                    part.add_feature(
                        "urdf_box",
                        CadFeatureKind::PrimitiveBox {
                            center: geom_origin.pos,
                            size: [DimValue::Value(sz[0]), DimValue::Value(sz[1]), DimValue::Value(sz[2])],
                            op: crate::brep::FeatureOp::NewBody,
                        },
                    );
                } else if let Some(cyl) = geom.find_child("cylinder") {
                    let r = parse_f64_attr(cyl, "radius").unwrap_or(0.05);
                    let l = parse_f64_attr(cyl, "length").unwrap_or(0.1);
                    let ax = geom_origin.rotate_dir([0.0, 0.0, 1.0]);
                    part.add_feature(
                        "urdf_cylinder",
                        CadFeatureKind::PrimitiveCylinder {
                            center: geom_origin.pos,
                            axis: ax,
                            radius: DimValue::Value(r),
                            height: DimValue::Value(l),
                            segments: 24,
                            op: crate::brep::FeatureOp::NewBody,
                        },
                    );
                } else if let Some(sph) = geom.find_child("sphere") {
                    let r = parse_f64_attr(sph, "radius").unwrap_or(0.05);
                    part.add_feature(
                        "urdf_sphere",
                        CadFeatureKind::PrimitiveSphere {
                            center: geom_origin.pos,
                            radius: DimValue::Value(r),
                            segments: 24,
                            op: crate::brep::FeatureOp::NewBody,
                        },
                    );
                } else if let Some(msh) = geom.find_child("mesh") {
                    // Store mesh filename metadata as material/part reference; fallback proxy box.
                    let fname = msh.attrs.get("filename").cloned().unwrap_or_default();
                    let scale = parse_vec3_attr(msh, "scale").unwrap_or([1.0, 1.0, 1.0]);
                    part.name = format!("{lname} ({fname})");
                    part.add_feature(
                        "urdf_mesh_proxy",
                        CadFeatureKind::PrimitiveBox {
                            center: geom_origin.pos,
                            size: [
                                DimValue::Value(0.1 * scale[0].abs().max(1e-3)),
                                DimValue::Value(0.1 * scale[1].abs().max(1e-3)),
                                DimValue::Value(0.1 * scale[2].abs().max(1e-3)),
                            ],
                            op: crate::brep::FeatureOp::NewBody,
                        },
                    );
                }
            }
        }

        // Preserve inertial mass as a part parameter if present.
        if let Some(inert) = link_node.find_child("inertial")
            && let Some(m_node) = inert.find_child("mass")
            && let Some(mass_val) = parse_f64_attr(m_node, "value")
        {
            part.add_param(crate::brep::CadParam::new("urdf_mass", mass_val, "kg"));
        }

        asm.parts.push(part);
        link_names.push(lname);
    }

    // Parse raw URDF joints to compute world transforms via forward kinematics.
    struct RawUrdfJoint {
        name: String,
        jtype: String,
        parent: String,
        child: String,
        origin: Transform3D,
        axis: [f64; 3],
        limits: Option<[f64; 2]>,
    }

    let mut raw_joints = Vec::new();
    let mut children_set: HashSet<String> = HashSet::new();
    let mut children_by_parent: HashMap<String, Vec<usize>> = HashMap::new();

    for jnode in robot.children_named("joint") {
        let jname = jnode
            .attrs
            .get("name")
            .cloned()
            .ok_or_else(|| "URDF <joint> missing name".to_string())?;
        let jtype = jnode
            .attrs
            .get("type")
            .cloned()
            .unwrap_or_else(|| "fixed".into());
        let parent = jnode
            .find_child("parent")
            .and_then(|n| n.attrs.get("link"))
            .cloned()
            .ok_or_else(|| format!("URDF joint '{jname}' missing <parent link>"))?;
        let child = jnode
            .find_child("child")
            .and_then(|n| n.attrs.get("link"))
            .cloned()
            .ok_or_else(|| format!("URDF joint '{jname}' missing <child link>"))?;
        let origin = jnode
            .find_child("origin")
            .map(parse_urdf_origin)
            .unwrap_or_else(Transform3D::identity);
        let axis = jnode
            .find_child("axis")
            .and_then(|n| parse_vec3_attr(n, "xyz"))
            .map(norm3)
            .unwrap_or([1.0, 0.0, 0.0]);
        let limits = jnode.find_child("limit").and_then(|lim| {
            let lo = parse_f64_attr(lim, "lower");
            let hi = parse_f64_attr(lim, "upper");
            match (lo, hi) {
                (Some(a), Some(b)) => Some([a, b]),
                _ => None,
            }
        });

        let idx = raw_joints.len();
        children_set.insert(child.clone());
        children_by_parent.entry(parent.clone()).or_default().push(idx);
        raw_joints.push(RawUrdfJoint { name: jname, jtype, parent, child, origin, axis, limits });
    }

    // Forward kinematics BFS from root links (and "world").
    let mut world_tf: HashMap<String, Transform3D> = HashMap::new();
    world_tf.insert("world".into(), Transform3D::identity());
    let mut q: VecDeque<String> = VecDeque::new();
    q.push_back("world".into());

    let mut root_links: HashSet<String> = HashSet::new();
    for lname in &link_names {
        if !children_set.contains(lname) {
            root_links.insert(lname.clone());
            world_tf.insert(lname.clone(), Transform3D::identity());
            q.push_back(lname.clone());
        }
    }

    while let Some(p_name) = q.pop_front() {
        let p_tf = world_tf[&p_name];
        if let Some(j_indices) = children_by_parent.get(&p_name) {
            for &ji in j_indices {
                let rj = &raw_joints[ji];
                let c_tf = p_tf.compose(&rj.origin);
                world_tf.insert(rj.child.clone(), c_tf);
                q.push_back(rj.child.clone());
            }
        }
    }

    for lname in &link_names {
        let tf = world_tf.get(lname).copied().unwrap_or_else(Transform3D::identity);
        let is_fixed = root_links.contains(lname);
        asm.instances.push(PartInstance {
            id: lname.clone(),
            name: lname.clone(),
            part_id: lname.clone(),
            transform: tf,
            fixed: is_fixed,
            material_override: None,
            physics_role: PhysicsRole::RigidBody,
        });
    }

    for rj in raw_joints {
        let kind = match rj.jtype.as_str() {
            "fixed" => JointKind::Fixed,
            "revolute" | "continuous" => JointKind::Revolute,
            "prismatic" => JointKind::Prismatic,
            "planar" => JointKind::Planar,
            "floating" => JointKind::Generic6Dof { lock_t: [false; 3], lock_r: [false; 3] },
            other => {
                return Err(format!("unsupported URDF joint type '{other}' on '{}'", rj.name));
            }
        };
        let child_tf = world_tf
            .get(&rj.child)
            .copied()
            .unwrap_or_else(Transform3D::identity);
        let world_axis = child_tf.rotate_dir(rj.axis);
        let part_a = if rj.parent == "world" { None } else { Some(rj.parent.clone()) };
        let limits = if rj.jtype == "continuous" { None } else { rj.limits };

        asm.joints.push(AssemblyJoint {
            id: rj.name.clone(),
            name: rj.name,
            kind,
            part_a,
            part_b: rj.child,
            frame_origin: child_tf.pos,
            axis: norm3(world_axis),
            axis_b: None,
            limits,
            motor: None,
            offset_param: None,
            source_mate: format!("urdf:{}", rj.jtype),
        });
    }

    Ok(asm)
}

/// Export an [`AssemblyAsset`] to standard URDF XML.
pub fn export_urdf(asm: &AssemblyAsset) -> String {
    let mut s = String::new();
    s.push_str("<?xml version=\"1.0\"?>\n");
    s.push_str(&format!("<robot name=\"{}\">\n", xml_escape(&asm.name)));

    let inst_tf: HashMap<&str, Transform3D> = asm
        .instances
        .iter()
        .map(|i| (i.id.as_str(), i.transform))
        .collect();

    for inst in &asm.instances {
        s.push_str(&format!("  <link name=\"{}\">\n", xml_escape(&inst.id)));
        if let Some(part) = asm.part(&inst.part_id) {
            if let Some(mp) = part.parameters.get("urdf_mass") {
                s.push_str("    <inertial>\n");
                s.push_str(&format!("      <mass value=\"{:.6}\"/>\n", mp.value));
                s.push_str("      <inertia ixx=\"0.001\" ixy=\"0\" ixz=\"0\" iyy=\"0.001\" iyz=\"0\" izz=\"0.001\"/>\n");
                s.push_str("    </inertial>\n");
            }
            if let Some(feat) = part.features.first() {
                let pmap: BTreeMap<String, f64> = part
                    .parameters
                    .iter()
                    .map(|(k, pr)| (k.clone(), pr.value))
                    .collect();
                let geom_xml = match &feat.kind {
                    CadFeatureKind::PrimitiveBox { center, size, .. } => {
                        let sx = size[0].eval(&pmap).unwrap_or(0.1);
                        let sy = size[1].eval(&pmap).unwrap_or(0.1);
                        let sz = size[2].eval(&pmap).unwrap_or(0.1);
                        Some((
                            *center,
                            format!("<box size=\"{sx:.6} {sy:.6} {sz:.6}\"/>"),
                        ))
                    }
                    CadFeatureKind::PrimitiveCylinder { center, radius, height, .. } => {
                        let r = radius.eval(&pmap).unwrap_or(0.05);
                        let h = height.eval(&pmap).unwrap_or(0.1);
                        Some((
                            *center,
                            format!("<cylinder radius=\"{r:.6}\" length=\"{h:.6}\"/>"),
                        ))
                    }
                    CadFeatureKind::PrimitiveSphere { center, radius, .. } => {
                        let r = radius.eval(&pmap).unwrap_or(0.05);
                        Some((*center, format!("<sphere radius=\"{r:.6}\"/>")))
                    }
                    _ => None,
                };
                if let Some((c, gxml)) = geom_xml {
                    for tag in ["visual", "collision"] {
                        s.push_str(&format!("    <{tag}>\n"));
                        s.push_str(&format!(
                            "      <origin xyz=\"{:.6} {:.6} {:.6}\" rpy=\"0 0 0\"/>\n",
                            c[0], c[1], c[2]
                        ));
                        s.push_str(&format!("      <geometry>{gxml}</geometry>\n"));
                        s.push_str(&format!("    </{tag}>\n"));
                    }
                }
            }
        }
        s.push_str("  </link>\n");
    }

    for j in &asm.joints {
        let jtype = match &j.kind {
            JointKind::Fixed => "fixed",
            JointKind::Revolute => {
                if j.limits.is_some() { "revolute" } else { "continuous" }
            }
            JointKind::Prismatic => "prismatic",
            JointKind::Planar => "planar",
            JointKind::Generic6Dof { lock_t, lock_r }
                if !lock_t.iter().any(|&b| b) && !lock_r.iter().any(|&b| b) =>
            {
                "floating"
            }
            _ => "fixed",
        };
        let parent_name = j.part_a.as_deref().unwrap_or("world");
        let p_tf = j
            .part_a
            .as_deref()
            .and_then(|id| inst_tf.get(id).copied())
            .unwrap_or_else(Transform3D::identity);
        let c_tf = inst_tf
            .get(j.part_b.as_str())
            .copied()
            .unwrap_or_else(|| Transform3D::from_translation(j.frame_origin));
        let rel = p_tf.inverse().compose(&c_tf);
        let rpy = rel.to_rpy();
        let local_axis = norm3(c_tf.inverse().rotate_dir(j.axis));

        s.push_str(&format!(
            "  <joint name=\"{}\" type=\"{jtype}\">\n",
            xml_escape(&j.name)
        ));
        s.push_str(&format!("    <parent link=\"{}\"/>\n", xml_escape(parent_name)));
        s.push_str(&format!("    <child link=\"{}\"/>\n", xml_escape(&j.part_b)));
        s.push_str(&format!(
            "    <origin xyz=\"{:.6} {:.6} {:.6}\" rpy=\"{:.6} {:.6} {:.6}\"/>\n",
            rel.pos[0], rel.pos[1], rel.pos[2], rpy[0], rpy[1], rpy[2]
        ));
        if jtype != "fixed" && jtype != "floating" {
            s.push_str(&format!(
                "    <axis xyz=\"{:.6} {:.6} {:.6}\"/>\n",
                local_axis[0], local_axis[1], local_axis[2]
            ));
        }
        if let Some([lo, hi]) = j.limits {
            s.push_str(&format!(
                "    <limit lower=\"{lo:.6}\" upper=\"{hi:.6}\" effort=\"100\" velocity=\"10\"/>\n"
            ));
        }
        s.push_str("  </joint>\n");
    }

    s.push_str("</robot>\n");
    s
}

fn parse_urdf_origin(node: &XmlNode) -> Transform3D {
    let xyz = parse_vec3_attr(node, "xyz").unwrap_or([0.0; 3]);
    let rpy = parse_vec3_attr(node, "rpy").unwrap_or([0.0; 3]);
    Transform3D::from_pos_rpy(xyz, rpy)
}

fn parse_f64_attr(node: &XmlNode, key: &str) -> Option<f64> {
    node.attrs.get(key)?.trim().parse::<f64>().ok()
}

fn parse_vec3_attr(node: &XmlNode, key: &str) -> Option<[f64; 3]> {
    let txt = node.attrs.get(key)?;
    let vals: Vec<f64> = txt
        .split_whitespace()
        .filter_map(|s| s.parse::<f64>().ok())
        .collect();
    if vals.len() >= 3 {
        Some([vals[0], vals[1], vals[2]])
    } else {
        None
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

// =========================================================================
// 3MF Importer (Pure-Rust ZIP + flate2 + XML)
// =========================================================================

/// Import a 3MF ZIP archive (`3D/3dmodel.model`) into an [`AssemblyAsset`].
pub fn import_3mf(bytes: &[u8]) -> Result<AssemblyAsset, String> {
    let entries = read_zip_entries(bytes)?;
    let model_bytes = entries
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("3d/3dmodel.model") || name.to_ascii_lowercase().ends_with(".model"))
        .map(|(_, data)| data)
        .ok_or_else(|| "3MF archive missing 3D/3dmodel.model".to_string())?;
    let xml = std::str::from_utf8(model_bytes)
        .map_err(|e| format!("3MF model XML is not valid UTF-8: {e}"))?;
    let root = parse_xml(xml)?;
    let model = if root.tag == "model" {
        &root
    } else {
        root.find_child("model")
            .ok_or_else(|| "3MF XML missing <model> element".to_string())?
    };

    // Unit scaling to SI meters (3MF default unit is millimeter).
    let unit_scale = match model.attrs.get("unit").map(|s| s.as_str()) {
        Some("micron") => 1e-6,
        Some("millimeter") | None => 1e-3,
        Some("centimeter") => 1e-2,
        Some("inch") => 0.0254,
        Some("foot") => 0.3048,
        Some("meter") => 1.0,
        _ => 1e-3,
    };

    let mut asm = AssemblyAsset::new("3MF Import");
    let mut obj_part_ids: HashMap<String, String> = HashMap::new();

    if let Some(resources) = model.find_child("resources") {
        for obj in resources.children_named("object") {
            let oid = obj
                .attrs
                .get("id")
                .cloned()
                .unwrap_or_else(|| format!("obj_{}", asm.parts.len() + 1));
            let oname = obj
                .attrs
                .get("name")
                .cloned()
                .unwrap_or_else(|| format!("object_{oid}"));

            if let Some(mesh) = obj.find_child("mesh") {
                let mut verts = Vec::new();
                if let Some(vnode) = mesh.find_child("vertices") {
                    for v in vnode.children_named("vertex") {
                        let x = parse_f64_attr(v, "x").unwrap_or(0.0) * unit_scale;
                        let y = parse_f64_attr(v, "y").unwrap_or(0.0) * unit_scale;
                        let z = parse_f64_attr(v, "z").unwrap_or(0.0) * unit_scale;
                        verts.push([x, y, z]);
                    }
                }
                let mut tris = Vec::new();
                if let Some(tnode) = mesh.find_child("triangles") {
                    for t in tnode.children_named("triangle") {
                        let v1 = t.attrs.get("v1").and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                        let v2 = t.attrs.get("v2").and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                        let v3 = t.attrs.get("v3").and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                        if (v1 as usize) < verts.len()
                            && (v2 as usize) < verts.len()
                            && (v3 as usize) < verts.len()
                        {
                            tris.push([v1, v2, v3]);
                        }
                    }
                }
                let pid = format!("part_{oid}");
                let mut part = CadPart::new(pid.clone(), oname);
                part.add_feature(
                    "3mf_mesh",
                    CadFeatureKind::ImportedMesh {
                        verts,
                        tris,
                        tag: "3mf_surface".into(),
                        face_ids: Vec::new(),
                    },
                );
                asm.parts.push(part);
                obj_part_ids.insert(oid, pid);
            }
        }
    }

    if let Some(build) = model.find_child("build") {
        for (idx, item) in build.children_named("item").enumerate() {
            let oid = item.attrs.get("objectid").cloned().unwrap_or_default();
            if let Some(pid) = obj_part_ids.get(&oid) {
                let mut tf = item
                    .attrs
                    .get("transform")
                    .and_then(|s| {
                        let nums: Vec<f64> = s
                            .split_whitespace()
                            .filter_map(|t| t.parse::<f64>().ok())
                            .collect();
                        if nums.len() == 12 {
                            let mut arr = [0.0; 12];
                            arr.copy_from_slice(&nums);
                            arr[9] *= unit_scale;
                            arr[10] *= unit_scale;
                            arr[11] *= unit_scale;
                            Some(Transform3D::from_3mf_matrix(arr))
                        } else {
                            None
                        }
                    })
                    .unwrap_or_else(Transform3D::identity);
                // Guard NaN transforms.
                if !tf.pos[0].is_finite() {
                    tf = Transform3D::identity();
                }
                asm.instances.push(PartInstance {
                    id: format!("item_{}", idx + 1),
                    name: format!("item_{}_{oid}", idx + 1),
                    part_id: pid.clone(),
                    transform: tf,
                    fixed: idx == 0,
                    material_override: None,
                    physics_role: PhysicsRole::RigidBody,
                });
            }
        }
    }

    // If <build> had no items, instantiate every parsed part at identity.
    if asm.instances.is_empty() {
        for (idx, p) in asm.parts.iter().enumerate() {
            asm.instances.push(PartInstance {
                id: format!("inst_{}", idx + 1),
                name: p.name.clone(),
                part_id: p.id.clone(),
                transform: Transform3D::identity(),
                fixed: idx == 0,
                material_override: None,
                physics_role: PhysicsRole::RigidBody,
            });
        }
    }

    if asm.parts.is_empty() {
        return Err("3MF archive contained no mesh objects".into());
    }
    Ok(asm)
}

/// Minimal pure-Rust ZIP reader supporting Stored (0) and Deflate (8) entries.
fn read_zip_entries(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    if bytes.len() < 22 {
        return Err("ZIP buffer too short".into());
    }
    // Locate End of Central Directory (PK\x05\x06).
    let search_start = bytes.len().saturating_sub(65_557);
    let mut eocd = None;
    for i in (search_start..=(bytes.len() - 22)).rev() {
        if bytes[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
            eocd = Some(i);
            break;
        }
    }
    let eocd_pos = eocd.ok_or_else(|| "invalid ZIP: missing EOCD signature".to_string())?;
    let entry_count = u16::from_le_bytes([bytes[eocd_pos + 10], bytes[eocd_pos + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        bytes[eocd_pos + 16],
        bytes[eocd_pos + 17],
        bytes[eocd_pos + 18],
        bytes[eocd_pos + 19],
    ]) as usize;

    let mut pos = cd_offset;
    let mut out = Vec::with_capacity(entry_count);

    for _ in 0..entry_count {
        if pos + 46 > bytes.len() || bytes[pos..pos + 4] != [0x50, 0x4b, 0x01, 0x02] {
            return Err("invalid ZIP central directory entry".into());
        }
        let method = u16::from_le_bytes([bytes[pos + 10], bytes[pos + 11]]);
        let comp_size = u32::from_le_bytes([
            bytes[pos + 20],
            bytes[pos + 21],
            bytes[pos + 22],
            bytes[pos + 23],
        ]) as usize;
        let name_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[pos + 30], bytes[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([bytes[pos + 32], bytes[pos + 33]]) as usize;
        let local_off = u32::from_le_bytes([
            bytes[pos + 42],
            bytes[pos + 43],
            bytes[pos + 44],
            bytes[pos + 45],
        ]) as usize;

        if pos + 46 + name_len > bytes.len() {
            return Err("truncated ZIP filename".into());
        }
        let name = String::from_utf8_lossy(&bytes[pos + 46..pos + 46 + name_len]).into_owned();
        pos += 46 + name_len + extra_len + comment_len;

        if local_off + 30 > bytes.len() || bytes[local_off..local_off + 4] != [0x50, 0x4b, 0x03, 0x04] {
            return Err(format!("invalid ZIP local header for '{name}'"));
        }
        let l_name_len = u16::from_le_bytes([bytes[local_off + 26], bytes[local_off + 27]]) as usize;
        let l_extra_len = u16::from_le_bytes([bytes[local_off + 28], bytes[local_off + 29]]) as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;
        if data_start + comp_size > bytes.len() {
            return Err(format!("truncated ZIP entry data for '{name}'"));
        }
        let raw = &bytes[data_start..data_start + comp_size];

        let data = match method {
            0 => raw.to_vec(),
            8 => {
                let mut dec = DeflateDecoder::new(raw);
                let mut buf = Vec::new();
                dec.read_to_end(&mut buf)
                    .map_err(|e| format!("ZIP deflate error on '{name}': {e}"))?;
                buf
            }
            _ => return Err(format!("unsupported ZIP compression method {method} on '{name}'")),
        };
        out.push((name, data));
    }

    Ok(out)
}

// =========================================================================
// STL (Binary + ASCII) & OBJ Importers
// =========================================================================

/// Import a binary or ASCII STL buffer into an [`EvaluatedSolid`].
pub fn import_stl(bytes: &[u8]) -> Result<EvaluatedSolid, String> {
    if bytes.len() >= 84 {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if 84usize.saturating_add(count.saturating_mul(50)) == bytes.len() && count > 0 {
            return import_stl_binary(bytes, count);
        }
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| "STL buffer is neither valid binary STL nor UTF-8 ASCII STL".to_string())?;
    import_stl_ascii(text)
}

fn import_stl_binary(bytes: &[u8], tri_count: usize) -> Result<EvaluatedSolid, String> {
    let mut verts = Vec::with_capacity(tri_count * 3);
    let mut tris = Vec::with_capacity(tri_count);
    let mut tags = Vec::with_capacity(tri_count);
    let fid = CadEntityId::face(1, "stl_surface");

    for t in 0..tri_count {
        let base = 84 + t * 50 + 12; // skip 12-byte facet normal
        let mut idx = [0u32; 3];
        for k in 0..3 {
            let o = base + k * 12;
            let x = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as f64;
            let y = f32::from_le_bytes([bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]]) as f64;
            let z = f32::from_le_bytes([bytes[o + 8], bytes[o + 9], bytes[o + 10], bytes[o + 11]]) as f64;
            idx[k] = verts.len() as u32;
            verts.push([x, y, z]);
        }
        tris.push(idx);
        tags.push(fid.clone());
    }
    Ok(build_evaluated_solid(verts, tris, tags, 0))
}

fn import_stl_ascii(text: &str) -> Result<EvaluatedSolid, String> {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let mut tags = Vec::new();
    let mut tri_buf: Vec<[f64; 3]> = Vec::with_capacity(3);
    let fid = CadEntityId::face(1, "stl_surface");

    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("vertex") {
            let nums: Vec<f64> = rest
                .split_whitespace()
                .filter_map(|w| w.parse::<f64>().ok())
                .collect();
            if nums.len() >= 3 {
                tri_buf.push([nums[0], nums[1], nums[2]]);
                if tri_buf.len() == 3 {
                    let b = verts.len() as u32;
                    verts.extend_from_slice(&tri_buf);
                    tris.push([b, b + 1, b + 2]);
                    tags.push(fid.clone());
                    tri_buf.clear();
                }
            }
        }
    }
    if tris.is_empty() {
        return Err("ASCII STL contained no triangles".into());
    }
    Ok(build_evaluated_solid(verts, tris, tags, 0))
}

/// Import a Wavefront OBJ string into an [`EvaluatedSolid`].
pub fn import_obj(text: &str) -> Result<EvaluatedSolid, String> {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let mut tags = Vec::new();
    let mut current_group = "obj_surface".to_string();

    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let mut parts = t.split_whitespace();
        match parts.next() {
            Some("v") => {
                let coords: Vec<f64> = parts.filter_map(|s| s.parse::<f64>().ok()).collect();
                if coords.len() >= 3 {
                    verts.push([coords[0], coords[1], coords[2]]);
                }
            }
            Some("g") | Some("o") => {
                if let Some(name) = parts.next() {
                    current_group = name.to_string();
                }
            }
            Some("f") => {
                let mut poly_idx = Vec::new();
                for tok in parts {
                    let v_str = tok.split('/').next().unwrap_or("");
                    if let Ok(raw) = v_str.parse::<isize>() {
                        let resolved = if raw > 0 {
                            (raw - 1) as usize
                        } else if raw < 0 {
                            verts.len().saturating_sub((-raw) as usize)
                        } else {
                            continue;
                        };
                        if resolved < verts.len() {
                            poly_idx.push(resolved as u32);
                        }
                    }
                }
                if poly_idx.len() >= 3 {
                    let fid = CadEntityId::face(1, current_group.clone());
                    for i in 1..(poly_idx.len() - 1) {
                        tris.push([poly_idx[0], poly_idx[i], poly_idx[i + 1]]);
                        tags.push(fid.clone());
                    }
                }
            }
            _ => {}
        }
    }

    if tris.is_empty() {
        return Err("OBJ input contained no faces".into());
    }
    Ok(build_evaluated_solid(verts, tris, tags, 0))
}

// =========================================================================
// Minimal Pure-Rust XML DOM Scanner (for URDF & 3MF)
// =========================================================================

#[derive(Clone, Debug)]
struct XmlNode {
    tag: String,
    attrs: BTreeMap<String, String>,
    children: Vec<XmlNode>,
    #[allow(dead_code)]
    text: String,
}

impl XmlNode {
    fn find_child(&self, name: &str) -> Option<&XmlNode> {
        self.children.iter().find(|c| c.tag == name)
    }

    fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a XmlNode> {
        self.children.iter().filter(move |c| c.tag == name)
    }
}

fn parse_xml(input: &str) -> Result<XmlNode, String> {
    let mut p = XmlParser { bytes: input.as_bytes(), pos: 0 };
    p.skip_prolog();
    p.parse_element()
}

struct XmlParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> XmlParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn starts_with(&self, pat: &[u8]) -> bool {
        self.bytes[self.pos..].starts_with(pat)
    }

    fn skip_prolog(&mut self) {
        loop {
            self.skip_ws();
            if self.starts_with(b"<?") {
                if let Some(end) = find_subslice(&self.bytes[self.pos..], b"?>") {
                    self.pos += end + 2;
                } else {
                    break;
                }
            } else if self.starts_with(b"<!--") {
                if let Some(end) = find_subslice(&self.bytes[self.pos..], b"-->") {
                    self.pos += end + 3;
                } else {
                    break;
                }
            } else if self.starts_with(b"<!DOCTYPE") {
                if let Some(end) = find_subslice(&self.bytes[self.pos..], b">") {
                    self.pos += end + 1;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
    }

    fn parse_name(&mut self) -> Result<String, String> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b':' | b'.') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(format!("expected XML name at byte {}", self.pos));
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        // Strip XML namespace prefix if present (e.g., "m:object" -> "object").
        let local = raw.rsplit(':').next().unwrap_or(raw);
        Ok(local.to_string())
    }

    fn parse_attr_value(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err("unexpected EOF in XML attribute".into());
        }
        let quote = self.bytes[self.pos];
        if quote != b'"' && quote != b'\'' {
            return Err(format!("expected quote for XML attribute at byte {}", self.pos));
        }
        self.pos += 1;
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos] != quote {
            self.pos += 1;
        }
        if self.pos >= self.bytes.len() {
            return Err("unterminated XML attribute value".into());
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        self.pos += 1;
        Ok(raw
            .replace("&quot;", "\"")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&"))
    }

    fn parse_element(&mut self) -> Result<XmlNode, String> {
        self.skip_prolog();
        if !self.starts_with(b"<") || self.starts_with(b"</") {
            return Err(format!("expected '<' at byte {}", self.pos));
        }
        self.pos += 1;
        let tag = self.parse_name()?;
        let mut attrs = BTreeMap::new();

        loop {
            self.skip_ws();
            if self.starts_with(b"/>") {
                self.pos += 2;
                return Ok(XmlNode { tag, attrs, children: Vec::new(), text: String::new() });
            }
            if self.starts_with(b">") {
                self.pos += 1;
                break;
            }
            let k = self.parse_name()?;
            self.skip_ws();
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b'=' {
                self.pos += 1;
                let v = self.parse_attr_value()?;
                attrs.insert(k, v);
            }
        }

        let mut children = Vec::new();
        let mut text = String::new();
        loop {
            if self.pos >= self.bytes.len() {
                return Err(format!("unclosed XML tag <{tag}>"));
            }
            if self.starts_with(b"<!--") {
                if let Some(end) = find_subslice(&self.bytes[self.pos..], b"-->") {
                    self.pos += end + 3;
                    continue;
                }
                return Err("unterminated XML comment".into());
            }
            if self.starts_with(b"</") {
                self.pos += 2;
                let _close = self.parse_name()?;
                self.skip_ws();
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b'>' {
                    self.pos += 1;
                }
                break;
            }
            if self.starts_with(b"<") {
                children.push(self.parse_element()?);
            } else {
                let start = self.pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'<' {
                    self.pos += 1;
                }
                let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| e.to_string())?;
                text.push_str(chunk);
            }
        }

        Ok(XmlNode { tag, attrs, children, text })
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

// =========================================================================
// Exact Interference & Clearance Checker (Broad-Phase AABB + Möller Tri-Tri)
// =========================================================================

/// Pairwise interference and clearance analysis result between two assembly instances.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InterferencePair {
    pub instance_a: String,
    pub instance_b: String,
    pub intersects: bool,
    pub intersecting_tri_pairs: usize,
    /// Minimum surface-to-surface Euclidean clearance (`m`; `0.0` when intersecting).
    pub min_clearance: f64,
    /// Estimated overlap depth along the AABB minimum-overlap axis (`m`; `0.0` when clear).
    pub penetration_depth: f64,
    /// Approximate overlap volume from AABB intersection (`m^3`; `0.0` when clear).
    pub overlap_volume_est: f64,
    /// Representative 3D contact or closest midpoint (`m`).
    pub contact_point: [f64; 3],
}

/// Measure pairwise surface interference and minimum clearance across all evaluated instances.
///
/// `evaluated_solids` maps `part_id` -> [`EvaluatedSolid`].
pub fn measure_interference(
    asm: &AssemblyAsset,
    evaluated_solids: &BTreeMap<String, EvaluatedSolid>,
) -> Vec<InterferencePair> {
    struct WorldMesh {
        inst_id: String,
        verts: Vec<[f64; 3]>,
        tris: Vec<[u32; 3]>,
        tri_bboxes: Vec<([f64; 3], [f64; 3])>,
        bbox: ([f64; 3], [f64; 3]),
    }

    let mut meshes: Vec<WorldMesh> = Vec::new();
    for inst in &asm.instances {
        if inst.physics_role == PhysicsRole::Ignore {
            continue;
        }
        let Some(solid) = evaluated_solids.get(&inst.part_id) else {
            continue;
        };
        if solid.verts.is_empty() || solid.tris.is_empty() {
            continue;
        }
        let verts: Vec<[f64; 3]> = solid
            .verts
            .iter()
            .map(|&v| inst.transform.transform_point(v))
            .collect();
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for &v in &verts {
            for k in 0..3 {
                bmin[k] = bmin[k].min(v[k]);
                bmax[k] = bmax[k].max(v[k]);
            }
        }
        let tri_bboxes: Vec<([f64; 3], [f64; 3])> = solid
            .tris
            .iter()
            .map(|&[i0, i1, i2]| {
                let p0 = verts[i0 as usize];
                let p1 = verts[i1 as usize];
                let p2 = verts[i2 as usize];
                (
                    [
                        p0[0].min(p1[0]).min(p2[0]),
                        p0[1].min(p1[1]).min(p2[1]),
                        p0[2].min(p1[2]).min(p2[2]),
                    ],
                    [
                        p0[0].max(p1[0]).max(p2[0]),
                        p0[1].max(p1[1]).max(p2[1]),
                        p0[2].max(p1[2]).max(p2[2]),
                    ],
                )
            })
            .collect();
        meshes.push(WorldMesh {
            inst_id: inst.id.clone(),
            verts,
            tris: solid.tris.clone(),
            tri_bboxes,
            bbox: (bmin, bmax),
        });
    }

    let mut results = Vec::new();
    for i in 0..meshes.len() {
        for j in (i + 1)..meshes.len() {
            let ma = &meshes[i];
            let mb = &meshes[j];
            let aabb_overlap = aabb_intersects(ma.bbox, mb.bbox);
            let mut hit_count = 0usize;
            let mut contact_sum = [0.0_f64; 3];
            let mut min_dist = f64::INFINITY;
            let mut closest_mid = [0.0_f64; 3];

            for (ta, &[a0, a1, a2]) in ma.tris.iter().enumerate() {
                let ba = ma.tri_bboxes[ta];
                let va = [
                    ma.verts[a0 as usize],
                    ma.verts[a1 as usize],
                    ma.verts[a2 as usize],
                ];
                for (tb, &[b0, b1, b2]) in mb.tris.iter().enumerate() {
                    let bb = mb.tri_bboxes[tb];
                    if aabb_overlap && aabb_intersects(ba, bb) {
                        let vb = [
                            mb.verts[b0 as usize],
                            mb.verts[b1 as usize],
                            mb.verts[b2 as usize],
                        ];
                        if let Some(cp) = moller_tri_tri_intersect(va, vb) {
                            hit_count += 1;
                            contact_sum = add3(contact_sum, cp);
                            min_dist = 0.0;
                            continue;
                        }
                    }
                    if hit_count == 0 {
                        let lb = aabb_distance(ba, bb);
                        if lb < min_dist {
                            let vb = [
                                mb.verts[b0 as usize],
                                mb.verts[b1 as usize],
                                mb.verts[b2 as usize],
                            ];
                            let (d, mid) = tri_tri_distance(va, vb);
                            if d < min_dist {
                                min_dist = d;
                                closest_mid = mid;
                            }
                        }
                    }
                }
            }

            let intersects = hit_count > 0;
            let (penetration_depth, overlap_volume_est, contact_point) = if intersects {
                let ov_min = [
                    ma.bbox.0[0].max(mb.bbox.0[0]),
                    ma.bbox.0[1].max(mb.bbox.0[1]),
                    ma.bbox.0[2].max(mb.bbox.0[2]),
                ];
                let ov_max = [
                    ma.bbox.1[0].min(mb.bbox.1[0]),
                    ma.bbox.1[1].min(mb.bbox.1[1]),
                    ma.bbox.1[2].min(mb.bbox.1[2]),
                ];
                let dx = (ov_max[0] - ov_min[0]).max(0.0);
                let dy = (ov_max[1] - ov_min[1]).max(0.0);
                let dz = (ov_max[2] - ov_min[2]).max(0.0);
                (
                    dx.min(dy).min(dz),
                    dx * dy * dz,
                    scale3(contact_sum, 1.0 / (hit_count as f64)),
                )
            } else {
                (0.0, 0.0, closest_mid)
            };

            results.push(InterferencePair {
                instance_a: ma.inst_id.clone(),
                instance_b: mb.inst_id.clone(),
                intersects,
                intersecting_tri_pairs: hit_count,
                min_clearance: if intersects { 0.0 } else { min_dist },
                penetration_depth,
                overlap_volume_est,
                contact_point,
            });
        }
    }
    results
}

fn aabb_intersects(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> bool {
    a.0[0] <= b.1[0] + 1e-9
        && a.1[0] >= b.0[0] - 1e-9
        && a.0[1] <= b.1[1] + 1e-9
        && a.1[1] >= b.0[1] - 1e-9
        && a.0[2] <= b.1[2] + 1e-9
        && a.1[2] >= b.0[2] - 1e-9
}

fn aabb_distance(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> f64 {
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

/// Möller (1997) exact 3D triangle-triangle intersection test.
/// Returns a representative 3D intersection point when the triangles intersect.
pub fn moller_tri_tri_intersect(t1: [[f64; 3]; 3], t2: [[f64; 3]; 3]) -> Option<[f64; 3]> {
    const EPS: f64 = 1e-9;

    // Plane of t1: N1 . X + d1 = 0
    let n1 = cross3(sub3(t1[1], t1[0]), sub3(t1[2], t1[0]));
    let n1_len = len3(n1);
    if n1_len < 1e-15 {
        return None;
    }
    let n1 = scale3(n1, 1.0 / n1_len);
    let d1 = -dot3(n1, t1[0]);
    let du = [
        dot3(n1, t2[0]) + d1,
        dot3(n1, t2[1]) + d1,
        dot3(n1, t2[2]) + d1,
    ];
    if (du[0] > EPS && du[1] > EPS && du[2] > EPS)
        || (du[0] < -EPS && du[1] < -EPS && du[2] < -EPS)
    {
        return None;
    }

    // Plane of t2: N2 . X + d2 = 0
    let n2 = cross3(sub3(t2[1], t2[0]), sub3(t2[2], t2[0]));
    let n2_len = len3(n2);
    if n2_len < 1e-15 {
        return None;
    }
    let n2 = scale3(n2, 1.0 / n2_len);
    let d2 = -dot3(n2, t2[0]);
    let dv = [
        dot3(n2, t1[0]) + d2,
        dot3(n2, t1[1]) + d2,
        dot3(n2, t1[2]) + d2,
    ];
    if (dv[0] > EPS && dv[1] > EPS && dv[2] > EPS)
        || (dv[0] < -EPS && dv[1] < -EPS && dv[2] < -EPS)
    {
        return None;
    }

    let dir = cross3(n1, n2);
    let dir_len = len3(dir);
    if dir_len < 1e-10 {
        // Coplanar triangles: test 2D projection overlap.
        return coplanar_tri_tri_overlap(t1, t2, n1);
    }
    let dir = scale3(dir, 1.0 / dir_len);

    let (p1_a, p1_b) = tri_plane_interval(t1, dv, dir)?;
    let (p2_a, p2_b) = tri_plane_interval(t2, du, dir)?;

    let s1_a = dot3(p1_a, dir);
    let s1_b = dot3(p1_b, dir);
    let (s1_lo, s1_hi, q1_lo, q1_hi) = if s1_a <= s1_b {
        (s1_a, s1_b, p1_a, p1_b)
    } else {
        (s1_b, s1_a, p1_b, p1_a)
    };

    let s2_a = dot3(p2_a, dir);
    let s2_b = dot3(p2_b, dir);
    let (s2_lo, s2_hi, q2_lo, q2_hi) = if s2_a <= s2_b {
        (s2_a, s2_b, p2_a, p2_b)
    } else {
        (s2_b, s2_a, p2_b, p2_a)
    };

    if s1_hi < s2_lo - EPS || s2_hi < s1_lo - EPS {
        return None;
    }

    let ov_lo = if s1_lo >= s2_lo { q1_lo } else { q2_lo };
    let ov_hi = if s1_hi <= s2_hi { q1_hi } else { q2_hi };
    Some(scale3(add3(ov_lo, ov_hi), 0.5))
}

fn tri_plane_interval(t: [[f64; 3]; 3], d: [f64; 3], dir: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
    let mut pts = Vec::with_capacity(4);
    for i in 0..3 {
        if d[i].abs() <= 1e-9 {
            pts.push(t[i]);
        }
        let j = (i + 1) % 3;
        if (d[i] > 1e-9 && d[j] < -1e-9) || (d[i] < -1e-9 && d[j] > 1e-9) {
            let alpha = d[i] / (d[i] - d[j]);
            pts.push(add3(t[i], scale3(sub3(t[j], t[i]), alpha)));
        }
    }
    if pts.is_empty() {
        return None;
    }
    let mut lo_p = pts[0];
    let mut hi_p = pts[0];
    let mut lo_s = dot3(lo_p, dir);
    let mut hi_s = lo_s;
    for &p in pts.iter().skip(1) {
        let s = dot3(p, dir);
        if s < lo_s {
            lo_s = s;
            lo_p = p;
        }
        if s > hi_s {
            hi_s = s;
            hi_p = p;
        }
    }
    Some((lo_p, hi_p))
}

fn coplanar_tri_tri_overlap(t1: [[f64; 3]; 3], t2: [[f64; 3]; 3], n: [f64; 3]) -> Option<[f64; 3]> {
    let ax = [n[0].abs(), n[1].abs(), n[2].abs()];
    let (i0, i1) = if ax[0] >= ax[1] && ax[0] >= ax[2] {
        (1, 2)
    } else if ax[1] >= ax[2] {
        (0, 2)
    } else {
        (0, 1)
    };
    let p1 = [[t1[0][i0], t1[0][i1]], [t1[1][i0], t1[1][i1]], [t1[2][i0], t1[2][i1]]];
    let p2 = [[t2[0][i0], t2[0][i1]], [t2[1][i0], t2[1][i1]], [t2[2][i0], t2[2][i1]]];

    for a in 0..3 {
        for b in 0..3 {
            if seg_seg_intersect_2d(p1[a], p1[(a + 1) % 3], p2[b], p2[(b + 1) % 3]) {
                return Some(scale3(add3(t1[a], t2[b]), 0.5));
            }
        }
    }
    for k in 0..3 {
        if pt_in_tri_2d_any_winding(p1[k], p2) {
            return Some(t1[k]);
        }
        if pt_in_tri_2d_any_winding(p2[k], p1) {
            return Some(t2[k]);
        }
    }
    None
}

fn seg_seg_intersect_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let orient = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    (o1 * o2 < 0.0) && (o3 * o4 < 0.0)
}

fn pt_in_tri_2d_any_winding(p: [f64; 2], t: [[f64; 2]; 3]) -> bool {
    let s = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let s0 = s(t[0], t[1]);
    let s1 = s(t[1], t[2]);
    let s2 = s(t[2], t[0]);
    let has_neg = (s0 < -1e-12) || (s1 < -1e-12) || (s2 < -1e-12);
    let has_pos = (s0 > 1e-12) || (s1 > 1e-12) || (s2 > 1e-12);
    !(has_neg && has_pos)
}

/// Exact minimum Euclidean distance and midpoint between two 3D triangles.
fn tri_tri_distance(t1: [[f64; 3]; 3], t2: [[f64; 3]; 3]) -> (f64, [f64; 3]) {
    let mut best_sq = f64::INFINITY;
    let mut best_mid = [0.0; 3];

    for &p in &t1 {
        let q = closest_pt_on_tri(p, t2);
        let d2 = dot3(sub3(p, q), sub3(p, q));
        if d2 < best_sq {
            best_sq = d2;
            best_mid = scale3(add3(p, q), 0.5);
        }
    }
    for &p in &t2 {
        let q = closest_pt_on_tri(p, t1);
        let d2 = dot3(sub3(p, q), sub3(p, q));
        if d2 < best_sq {
            best_sq = d2;
            best_mid = scale3(add3(p, q), 0.5);
        }
    }
    for i in 0..3 {
        let a0 = t1[i];
        let a1 = t1[(i + 1) % 3];
        for j in 0..3 {
            let b0 = t2[j];
            let b1 = t2[(j + 1) % 3];
            let (pa, pb) = closest_pts_seg_seg(a0, a1, b0, b1);
            let d2 = dot3(sub3(pa, pb), sub3(pa, pb));
            if d2 < best_sq {
                best_sq = d2;
                best_mid = scale3(add3(pa, pb), 0.5);
            }
        }
    }
    (best_sq.sqrt(), best_mid)
}

/// Ericson (2004) Voronoi-region closest point on a 3D triangle to point `p`.
fn closest_pt_on_tri(p: [f64; 3], t: [[f64; 3]; 3]) -> [f64; 3] {
    let [a, b, c] = t;
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add3(a, scale3(ab, v));
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add3(a, scale3(ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add3(b, scale3(sub3(c, b), w));
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    add3(a, add3(scale3(ab, v), scale3(ac, w)))
}

fn closest_pts_seg_seg(
    p1: [f64; 3],
    q1: [f64; 3],
    p2: [f64; 3],
    q2: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let d1 = sub3(q1, p1);
    let d2 = sub3(q2, p2);
    let r = sub3(p1, p2);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);

    let (s, t) = if a <= 1e-18 && e <= 1e-18 {
        (0.0, 0.0)
    } else if a <= 1e-18 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot3(d1, r);
        if e <= 1e-18 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-18 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (add3(p1, scale3(d1, s)), add3(p2, scale3(d2, t)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brep::{FeatureOp, evaluate_part};
    use flate2::Compression;
    use flate2::write::DeflateEncoder;
    use std::io::Write;

    #[test]
    fn urdf_import_export_roundtrip() {
        let urdf = r#"<?xml version="1.0"?>
<robot name="two_link_arm">
  <link name="base_link">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.2 0.2 0.1"/></geometry>
    </visual>
  </link>
  <link name="arm_1">
    <inertial><mass value="1.5"/></inertial>
    <collision>
      <origin xyz="0.25 0 0" rpy="0 0 0"/>
      <geometry><cylinder radius="0.03" length="0.5"/></geometry>
    </collision>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base_link"/>
    <child link="arm_1"/>
    <origin xyz="0 0 0.05" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.57" upper="1.57" effort="50" velocity="5"/>
  </joint>
</robot>"#;

        let asm = import_urdf(urdf).expect("URDF import failed");
        assert_eq!(asm.name, "two_link_arm");
        assert_eq!(asm.parts.len(), 2);
        assert_eq!(asm.instances.len(), 2);
        assert_eq!(asm.joints.len(), 1);
        assert!(asm.instances[0].fixed);
        assert!(!asm.instances[1].fixed);
        assert!((asm.instances[1].transform.pos[2] - 0.05).abs() < 1e-9);
        assert_eq!(asm.joints[0].kind, JointKind::Revolute);
        assert_eq!(asm.joints[0].limits, Some([-1.57, 1.57]));

        let xml_out = export_urdf(&asm);
        let asm2 = import_urdf(&xml_out).expect("URDF round-trip re-import failed");
        assert_eq!(asm2.instances.len(), 2);
        assert_eq!(asm2.joints.len(), 1);
        assert!((asm2.instances[1].transform.pos[2] - 0.05).abs() < 1e-5);
        assert!((asm2.joints[0].axis[1] - 1.0).abs() < 1e-5);
    }

    fn build_zip_single(name: &str, data: &[u8]) -> Vec<u8> {
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(data).unwrap();
        let comp = enc.finish().unwrap();
        let name_b = name.as_bytes();
        let mut out = Vec::new();

        // Local file header
        out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes()); // Deflate
        out.extend_from_slice(&0u32.to_le_bytes()); // time/date
        out.extend_from_slice(&0u32.to_le_bytes()); // crc32 (unused by reader)
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_b);
        out.extend_from_slice(&comp);

        let cd_offset = out.len() as u32;
        // Central directory header
        out.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // local offset
        out.extend_from_slice(name_b);

        let cd_size = (out.len() as u32) - cd_offset;
        // EOCD
        out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn import_3mf_deflate_archive() {
        let model_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter">
  <resources>
    <object id="1" name="Tetra">
      <mesh>
        <vertices>
          <vertex x="0" y="0" z="0"/>
          <vertex x="100" y="0" z="0"/>
          <vertex x="0" y="100" z="0"/>
          <vertex x="0" y="0" z="100"/>
        </vertices>
        <triangles>
          <triangle v1="0" v2="2" v3="1"/>
          <triangle v1="0" v2="1" v3="3"/>
          <triangle v1="1" v2="2" v3="3"/>
          <triangle v1="2" v2="0" v3="3"/>
        </triangles>
      </mesh>
    </object>
  </resources>
  <build>
    <item objectid="1" transform="1 0 0 0 1 0 0 0 1 50 0 0"/>
  </build>
</model>"#;
        let zip = build_zip_single("3D/3dmodel.model", model_xml.as_bytes());
        let asm = import_3mf(&zip).expect("3MF parse failed");
        assert_eq!(asm.parts.len(), 1);
        assert_eq!(asm.instances.len(), 1);
        assert!((asm.instances[0].transform.pos[0] - 0.05).abs() < 1e-9);
    }

    #[test]
    fn moller_interference_and_clearance() {
        let mut p_a = CadPart::new("box_a", "BoxA");
        p_a.add_feature(
            "B1",
            CadFeatureKind::PrimitiveBox {
                center: [0.0; 3],
                size: [DimValue::Value(0.1), DimValue::Value(0.1), DimValue::Value(0.1)],
                op: FeatureOp::NewBody,
            },
        );
        let solid_a = evaluate_part(&p_a, &BTreeMap::new()).unwrap();
        let mut solids = BTreeMap::new();
        solids.insert("box_a".into(), solid_a);

        // Overlapping pair: centers 0.06 m apart (overlap 0.04 m).
        let mut asm = AssemblyAsset::new("InterferenceTest");
        asm.parts.push(p_a);
        asm.instances.push(PartInstance {
            id: "i1".into(),
            name: "i1".into(),
            part_id: "box_a".into(),
            transform: Transform3D::from_translation([0.0, 0.0, 0.0]),
            fixed: true,
            material_override: None,
            physics_role: PhysicsRole::RigidBody,
        });
        asm.instances.push(PartInstance {
            id: "i2".into(),
            name: "i2".into(),
            part_id: "box_a".into(),
            transform: Transform3D::from_translation([0.06, 0.0, 0.0]),
            fixed: false,
            material_override: None,
            physics_role: PhysicsRole::RigidBody,
        });
        asm.instances.push(PartInstance {
            id: "i3".into(),
            name: "i3".into(),
            part_id: "box_a".into(),
            transform: Transform3D::from_translation([0.25, 0.0, 0.0]),
            fixed: false,
            material_override: None,
            physics_role: PhysicsRole::RigidBody,
        });

        let pairs = measure_interference(&asm, &solids);
        let p12 = pairs.iter().find(|p| p.instance_a == "i1" && p.instance_b == "i2").unwrap();
        assert!(p12.intersects);
        assert!(p12.intersecting_tri_pairs > 0);
        assert!((p12.penetration_depth - 0.04).abs() < 1e-6);

        let p13 = pairs.iter().find(|p| p.instance_a == "i1" && p.instance_b == "i3").unwrap();
        assert!(!p13.intersects);
        assert!((p13.min_clearance - 0.15).abs() < 1e-6);
    }
}
