//! Pure-Rust MJCF (MuJoCo XML) Importer & `AssemblyAsset` Converter (`omp-cad`).
//!
//! Clean-room parser built on `roxmltree` covering the public MJCF XML schema:
//! `<mujoco>`, `<compiler>`, `<option>`, `<default>` class inheritance (including nested
//! `<default class="...">` and `<body childclass="...">`), `<asset>` (`<mesh>`, `<material>`),
//! `<worldbody>` recursive `<body>` hierarchy, `<inertial>`, `<geom>` (including `fromto`
//! midpoint/quaternion/half-length derivation), `<joint>` / `<freejoint>`, `<site>`,
//! `<actuator>` (`<motor>`, `<position>`, `<velocity>`, `<general>`), `<tendon>`
//! (`<spatial>` and `<fixed>`), and `<equality>` (`<joint>`, `<connect>`, `<weld>`).
//!
//! # Units and Governing Equations
//! - **Units:** SI throughout (`m`, `kg`, `s`, `rad`, `N`, `N·m`, `kg·m²`, `kg/m³`).
//!   When `<compiler angle="degree">` (the MJCF default) is active, angular inputs
//!   (`euler`, `axisangle` angle, `hinge`/`ball` joint `range`, `ref`, `springref`) are
//!   converted to radians on import. `slide` joint coordinates remain in meters.
//! - **Orientations:** All orientation attributes (`quat`, `euler`, `axisangle`, `xyaxes`,
//!   `zaxis`) are normalized to unit quaternions $\mathbf{q} = [w, x, y, z]$ with
//!   $\|\mathbf{q}\| = 1$. For `eulerseq`: lowercase sequences (e.g. `"xyz"`, default) denote
//!   intrinsic rotations $q = q_{c_0}(\theta_0) \otimes q_{c_1}(\theta_1) \otimes q_{c_2}(\theta_2)$;
//!   uppercase sequences (e.g. `"XYZ"`) denote extrinsic rotations
//!   $q = q_{C_2}(\theta_2) \otimes q_{C_1}(\theta_1) \otimes q_{C_0}(\theta_0)$.
//! - **Geom `fromto`:** Given endpoints $\mathbf{p}_1, \mathbf{p}_2 \in \mathbb{R}^3$,
//!   $$\mathbf{p} = \tfrac{1}{2}(\mathbf{p}_1 + \mathbf{p}_2), \quad
//!     h = \tfrac{1}{2}\|\mathbf{p}_2 - \mathbf{p}_1\|, \quad
//!     \mathbf{q} = \mathrm{quat}(\hat{\mathbf{e}}_z \to (\mathbf{p}_2 - \mathbf{p}_1)/(2h)).$$
//! - **Solid Geom Inertia (uniform density $\rho$, default $1000\text{ kg/m}^3$):**
//!   - Sphere ($r$): $V = \frac{4}{3}\pi r^3$, $I = \frac{2}{5} m r^2 \mathbf{I}_3$.
//!   - Box (half-extents $h_x, h_y, h_z$): $V = 8 h_x h_y h_z$,
//!     $I_{xx} = \frac{1}{3}m(h_y^2 + h_z^2)$ (cyclic).
//!   - Cylinder ($r$, half-length $h$ along $z$): $V = 2\pi r^2 h$,
//!     $I_{xx} = I_{yy} = m(\frac{1}{4}r^2 + \frac{1}{3}h^2)$, $I_{zz} = \frac{1}{2}m r^2$.
//!   - Capsule ($r$, cylinder half-length $h$ along $z$, two hemispherical caps):
//!     $V_c = 2\pi r^2 h$, $V_s = \frac{4}{3}\pi r^3$, $m_c = m V_c/(V_c+V_s)$, $m_s = m - m_c$,
//!     $I_{zz} = \frac{1}{2}m_c r^2 + \frac{2}{5}m_s r^2$,
//!     $I_{xx} = I_{yy} = m_c(\frac{1}{4}r^2 + \frac{1}{3}h^2) + m_s(\frac{2}{5}r^2 + \frac{3}{4}hr + h^2)$.
//!   - Ellipsoid (semi-axes $a, b, c$): $V = \frac{4}{3}\pi a b c$,
//!     $I_{xx} = \frac{1}{5}m(b^2 + c^2)$ (cyclic).
//!   - Parallel-axis combination to composite center of mass $\mathbf{c} = \frac{1}{M}\sum m_i \mathbf{p}_i$:
//!     $$\mathbf{I}_{\text{body}} = \sum_i \left(\mathbf{R}_i \mathbf{I}_{i,\text{local}} \mathbf{R}_i^T
//!       + m_i \left(\|\mathbf{d}_i\|^2 \mathbf{I}_3 - \mathbf{d}_i \mathbf{d}_i^T\right)\right),
//!       \quad \mathbf{d}_i = \mathbf{p}_i - \mathbf{c}.$$

use crate::assembly::{AssemblyAsset, PartInstance, PhysicsRole, Transform3D};
use crate::brep::{
    CadFeatureKind, CadParam, CadPart, FeatureOp, add3, cross3, dot3, len3, norm3, scale3, sub3,
};
use crate::mates::{AssemblyJoint, JointKind, JointMotorKind, JointMotorSpec};
use crate::sketch::DimValue;
use roxmltree::{Document, Node};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::PI;
use std::path::Path;

// =========================================================================
// Public Data Model
// =========================================================================

/// Angle unit declared by `<compiler angle="degree|radian"/>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MjcfAngleUnit {
    #[default]
    Degree,
    Radian,
}

/// Coordinate convention declared by `<compiler coordinate="local|global"/>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MjcfCoordinate {
    #[default]
    Local,
    Global,
}

/// Geom inertia synthesis policy declared by `<compiler inertiafromgeom="auto|true|false"/>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MjcfInertiaFromGeom {
    #[default]
    Auto,
    True,
    False,
}

/// `<compiler .../>` settings governing XML interpretation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MjcfCompiler {
    pub angle: MjcfAngleUnit,
    pub coordinate: MjcfCoordinate,
    pub meshdir: Option<String>,
    pub eulerseq: String,
    pub inertiafromgeom: MjcfInertiaFromGeom,
}

impl Default for MjcfCompiler {
    fn default() -> Self {
        Self {
            angle: MjcfAngleUnit::Degree,
            coordinate: MjcfCoordinate::Local,
            meshdir: None,
            eulerseq: "xyz".into(),
            inertiafromgeom: MjcfInertiaFromGeom::Auto,
        }
    }
}

/// `<option .../>` simulation settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MjcfOption {
    /// Simulation time step (`s`), default `0.002`.
    pub timestep: f64,
    /// World gravity acceleration (`m/s²`), default `[0.0, 0.0, -9.81]`.
    pub gravity: [f64; 3],
    /// Optional integrator name (e.g. `"Euler"`, `"RK4"`, `"implicitfast"`).
    pub integrator: String,
    /// Optional ambient fluid density (`kg/m³`).
    pub density: f64,
    /// Optional ambient fluid viscosity (`Pa·s`).
    pub viscosity: f64,
}

impl Default for MjcfOption {
    fn default() -> Self {
        Self {
            timestep: 0.002,
            gravity: [0.0, 0.0, -9.81],
            integrator: "Euler".into(),
            density: 0.0,
            viscosity: 0.0,
        }
    }
}

/// `<asset><mesh .../></asset>` entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MjcfMeshAsset {
    pub name: String,
    pub file: String,
    /// Resolved path including `<compiler meshdir="..."/>` prefix when present.
    pub resolved_file: String,
    pub scale: [f64; 3],
}

/// `<asset><material .../></asset>` entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MjcfMaterialAsset {
    pub name: String,
    pub rgba: [f64; 4],
    pub specular: Option<f64>,
    pub shininess: Option<f64>,
    pub reflectance: Option<f64>,
}

/// `<asset>` catalog.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MjcfAssets {
    pub meshes: BTreeMap<String, MjcfMeshAsset>,
    pub materials: BTreeMap<String, MjcfMaterialAsset>,
}

/// `<inertial .../>` mass properties expressed in the body frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MjcfInertial {
    /// Center of mass in body frame (`m`).
    pub pos: [f64; 3],
    /// Principal inertia frame orientation relative to body frame `[w, x, y, z]`.
    pub quat: [f64; 4],
    /// Rigid body mass (`kg`).
    pub mass: f64,
    /// Principal diagonal moments `[Ixx, Iyy, Izz]` (`kg·m²`) if specified.
    pub diaginertia: Option<[f64; 3]>,
    /// Symmetric tensor `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` (`kg·m²`) if specified.
    pub fullinertia: Option<[f64; 6]>,
    /// Full 3×3 inertia tensor about `pos`, expressed in the **body frame** (`kg·m²`).
    pub inertia_tensor: [[f64; 3]; 3],
}

impl Default for MjcfInertial {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            mass: 0.0,
            diaginertia: None,
            fullinertia: None,
            inertia_tensor: [[0.0; 3]; 3],
        }
    }
}

/// Supported MJCF `<geom type="..."/>` primitives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MjcfGeomType {
    Plane,
    #[default]
    Sphere,
    Capsule,
    Cylinder,
    Box,
    Ellipsoid,
    Mesh,
}

/// `<geom .../>` collision/visual primitive attached to a body (or worldbody).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MjcfGeom {
    pub name: Option<String>,
    pub geom_type: MjcfGeomType,
    /// Geometry size parameters (`m`). Meaning by type:
    /// - `Plane`: `[half_x, half_y, grid_spacing]`
    /// - `Sphere`: `[radius]`
    /// - `Capsule` / `Cylinder`: `[radius, half_length]`
    /// - `Box`: `[half_x, half_y, half_z]`
    /// - `Ellipsoid`: `[rx, ry, rz]`
    /// - `Mesh`: optional override scales (usually empty; see `<asset><mesh>`).
    pub size: Vec<f64>,
    /// Optional raw `fromto` endpoints `[x1, y1, z1, x2, y2, z2]` (`m`, body frame).
    pub fromto: Option<[f64; 6]>,
    /// Local position in body frame (`m`). Derived from `fromto` when `fromto` is set.
    pub pos: [f64; 3],
    /// Local unit quaternion `[w, x, y, z]`. Derived from `fromto` when `fromto` is set.
    pub quat: [f64; 4],
    /// Explicit geom mass override (`kg`).
    pub mass: Option<f64>,
    /// Material density (`kg/m³`), default `1000.0`.
    pub density: f64,
    /// Contact friction coefficients `[sliding, torsional, rolling]`.
    pub friction: [f64; 3],
    /// Contact dimensionality (`1`, `3`, `4`, or `6`), default `3`.
    pub condim: u32,
    /// RGBA color `[r, g, b, a]` in `[0, 1]`.
    pub rgba: [f64; 4],
    /// Referenced `<asset><material>` name, if any.
    pub material: Option<String>,
    /// Referenced `<asset><mesh>` name, if any.
    pub mesh: Option<String>,
    /// Collision bitmask `contype` (default `1`).
    pub contype: u32,
    /// Collision bitmask `conaffinity` (default `1`).
    pub conaffinity: u32,
    /// Visual/collision group index (default `0`).
    pub group: u32,
}

/// Supported MJCF `<joint type="..."/>` kinematic joint kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MjcfJointType {
    #[default]
    Hinge,
    Slide,
    Ball,
    Free,
}

/// `<joint .../>` (or `<freejoint .../>`) connecting a body to its parent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MjcfJoint {
    pub name: String,
    pub joint_type: MjcfJointType,
    /// Joint anchor point in child body frame (`m`).
    pub pos: [f64; 3],
    /// Joint axis unit vector in child body frame (default `[0, 0, 1]`).
    pub axis: [f64; 3],
    /// Whether motion limits are enabled.
    pub limited: bool,
    /// Motion limits `[min, max]` (`rad` for `Hinge`/`Ball`, `m` for `Slide`).
    pub range: Option<[f64; 2]>,
    /// Viscous damping coefficient (`N·m·s/rad` or `N·s/m`).
    pub damping: f64,
    /// Passive spring stiffness (`N·m/rad` or `N/m`).
    pub stiffness: f64,
    /// Reflected rotor inertia / armature (`kg·m²` or `kg`).
    pub armature: f64,
    /// Reference position (`rad` for `Hinge`, `m` for `Slide`) corresponding to XML pose.
    pub ref_pos: f64,
    /// Passive spring equilibrium position (`rad` for `Hinge`, `m` for `Slide`).
    pub springref: f64,
    /// Dry Coulomb friction loss (`N·m` or `N`).
    pub frictionloss: f64,
}

/// `<site .../>` attachment/sensor/tendon waypoint frame on a body.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MjcfSite {
    pub name: String,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub size: Vec<f64>,
    pub site_type: String,
    pub rgba: Option<[f64; 4]>,
}

/// Recursive `<body>` node in `<worldbody>`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MjcfBody {
    pub name: String,
    /// Position relative to parent body (`m`).
    pub pos: [f64; 3],
    /// Unit quaternion `[w, x, y, z]` relative to parent body.
    pub quat: [f64; 4],
    /// True if marked `mocap="true"`.
    pub mocap: bool,
    /// Explicit `<inertial>` child element, if present in XML.
    pub inertial: Option<MjcfInertial>,
    /// Effective inertial properties (explicit `<inertial>` or synthesized from geoms).
    pub computed_inertial: MjcfInertial,
    pub geoms: Vec<MjcfGeom>,
    pub joints: Vec<MjcfJoint>,
    pub sites: Vec<MjcfSite>,
    pub children: Vec<MjcfBody>,
}

/// Actuator family in `<actuator>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MjcfActuatorKind {
    Motor,
    Position,
    Velocity,
    General,
}

/// Transmission target of an `<actuator>` element.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MjcfActuatorTarget {
    Joint(String),
    JointInParent(String),
    Tendon(String),
    Site(String),
    Unknown,
}

/// `<actuator>` child (`<motor>`, `<position>`, `<velocity>`, `<general>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MjcfActuator {
    pub name: String,
    pub kind: MjcfActuatorKind,
    pub target: MjcfActuatorTarget,
    /// 6-component gear vector (scalar gear is `gear[0]`).
    pub gear: [f64; 6],
    /// Position proportional gain (`N·m/rad` or `N/m`) when applicable.
    pub kp: Option<f64>,
    /// Velocity damping gain (`N·m·s/rad` or `N·s/m`) when applicable.
    pub kv: Option<f64>,
    /// Whether control input clamping is active.
    pub ctrl_limited: bool,
    /// Control signal limits `[min, max]`.
    pub ctrl_range: Option<[f64; 2]>,
    /// Whether output force/torque clamping is active.
    pub force_limited: bool,
    /// Output force/torque limits `[min, max]` (`N` or `N·m`).
    pub force_range: Option<[f64; 2]>,
    /// Raw `<general>` gain parameters (`gainprm`), if specified.
    pub gainprm: Vec<f64>,
    /// Raw `<general>` bias parameters (`biasprm`), if specified.
    pub biasprm: Vec<f64>,
    /// Raw `<general>` dynamics parameters (`dynprm`), if specified.
    pub dynprm: Vec<f64>,
}

/// Ordered waypoint inside a `<tendon><spatial>` element.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MjcfTendonWaypoint {
    Site(String),
    Geom {
        geom: String,
        sidesite: Option<String>,
    },
    Pulley {
        divisor: f64,
    },
}

/// Joint coefficient term inside a `<tendon><fixed>` element.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MjcfFixedTendonJoint {
    pub joint: String,
    pub coef: f64,
}

/// `<tendon>` element (`<spatial>` or `<fixed>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MjcfTendon {
    Spatial {
        name: String,
        waypoints: Vec<MjcfTendonWaypoint>,
        stiffness: f64,
        damping: f64,
        springlength: Option<[f64; 2]>,
        limited: bool,
        range: Option<[f64; 2]>,
        width: f64,
        rgba: Option<[f64; 4]>,
    },
    Fixed {
        name: String,
        joints: Vec<MjcfFixedTendonJoint>,
        stiffness: f64,
        damping: f64,
        springlength: Option<[f64; 2]>,
        limited: bool,
        range: Option<[f64; 2]>,
    },
}

/// `<equality>` constraint (`<joint>`, `<connect>`, `<weld>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MjcfEquality {
    /// Polynomial mimic coupling $q_1 = c_0 + c_1 q_2 + c_2 q_2^2 + c_3 q_2^3 + c_4 q_2^4$
    /// (or constant lock $q_1 = c_0$ when `joint2` is `None`).
    Joint {
        name: String,
        joint1: String,
        joint2: Option<String>,
        polycoef: [f64; 5],
        active: bool,
    },
    /// Spherical point-to-point loop-closure constraint at `anchor` (in `body1` local frame, `m`).
    Connect {
        name: String,
        body1: String,
        body2: Option<String>,
        anchor: [f64; 3],
        active: bool,
    },
    /// Rigid 6-DOF weld constraint between `body1` and `body2` (or world when `body2` is `None`).
    Weld {
        name: String,
        body1: String,
        body2: Option<String>,
        relpose: Option<[f64; 7]>,
        anchor: [f64; 3],
        active: bool,
    },
}

/// Parsed MJCF model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MjcfModel {
    pub name: String,
    pub compiler: MjcfCompiler,
    pub option: MjcfOption,
    pub assets: MjcfAssets,
    /// Geoms attached directly to `<worldbody>` (e.g. ground planes, static obstacles).
    pub world_geoms: Vec<MjcfGeom>,
    /// Sites attached directly to `<worldbody>`.
    pub world_sites: Vec<MjcfSite>,
    /// Top-level `<body>` trees inside `<worldbody>`.
    pub bodies: Vec<MjcfBody>,
    pub actuators: Vec<MjcfActuator>,
    pub tendons: Vec<MjcfTendon>,
    pub equalities: Vec<MjcfEquality>,
}

impl MjcfModel {
    /// Find a body by name anywhere in the recursive `<worldbody>` tree.
    pub fn find_body(&self, name: &str) -> Option<&MjcfBody> {
        fn rec<'a>(bodies: &'a [MjcfBody], name: &str) -> Option<&'a MjcfBody> {
            for b in bodies {
                if b.name == name {
                    return Some(b);
                }
                if let Some(found) = rec(&b.children, name) {
                    return Some(found);
                }
            }
            None
        }
        rec(&self.bodies, name)
    }

    /// Collect all joints across the entire body tree in depth-first order.
    pub fn all_joints(&self) -> Vec<(&MjcfBody, &MjcfJoint)> {
        fn rec<'a>(bodies: &'a [MjcfBody], out: &mut Vec<(&'a MjcfBody, &'a MjcfJoint)>) {
            for b in bodies {
                for j in &b.joints {
                    out.push((b, j));
                }
                rec(&b.children, out);
            }
        }
        let mut out = Vec::new();
        rec(&self.bodies, &mut out);
        out
    }

    /// Compute total rigid-body mass (`kg`) summed across all bodies in the tree.
    pub fn total_mass(&self) -> f64 {
        fn rec(bodies: &[MjcfBody]) -> f64 {
            bodies
                .iter()
                .map(|b| b.computed_inertial.mass + rec(&b.children))
                .sum()
        }
        rec(&self.bodies)
    }
}

// =========================================================================
// Detection & Public Entry Points
// =========================================================================

/// Quick root-tag check returning `true` when `xml` is an MJCF `<mujoco>` document.
pub fn is_mjcf_xml(xml: &str) -> bool {
    Document::parse(xml)
        .map(|doc| doc.root_element().tag_name().name() == "mujoco")
        .unwrap_or(false)
}

/// Parse an MJCF XML file from disk.
pub fn import_mjcf_file(path: &Path) -> Result<MjcfModel, String> {
    let xml = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read MJCF file '{}': {e}", path.display()))?;
    import_mjcf_str(&xml)
}

/// Parse an MJCF XML string into a structured [`MjcfModel`].
pub fn import_mjcf_str(xml: &str) -> Result<MjcfModel, String> {
    let doc = Document::parse(xml).map_err(|e| format!("MJCF XML parse error: {e}"))?;
    let root = doc.root_element();
    if root.tag_name().name() != "mujoco" {
        return Err(format!(
            "MJCF root element must be <mujoco>, found <{}>",
            root.tag_name().name()
        ));
    }

    let model_name = root
        .attribute("model")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("mujoco_model")
        .to_string();

    // 1. Parse <compiler> and <option> first so angle/coordinate/meshdir rules apply everywhere.
    let mut compiler = MjcfCompiler::default();
    let mut option = MjcfOption::default();
    for child in elem_children(root) {
        match child.tag_name().name() {
            "compiler" => parse_compiler(child, &mut compiler)?,
            "option" => parse_option(child, &mut option)?,
            _ => {}
        }
    }

    // 2. Parse <default> hierarchy with full parent-to-child attribute inheritance.
    let mut defaults: HashMap<String, DefaultTable> = HashMap::new();
    defaults.insert("main".into(), DefaultTable::default());
    for child in elem_children(root) {
        if child.tag_name().name() == "default" {
            let parent_table = defaults.get("main").cloned().unwrap_or_default();
            parse_default_block(child, &parent_table, &mut defaults, true);
        }
    }

    // 3. Parse <asset> (meshes and materials).
    let mut assets = MjcfAssets::default();
    for child in elem_children(root) {
        if child.tag_name().name() == "asset" {
            parse_asset_section(child, &compiler, &defaults, &mut assets)?;
        }
    }

    // 4. Parse <worldbody> recursive tree.
    let mut world_geoms = Vec::new();
    let mut world_sites = Vec::new();
    let mut bodies = Vec::new();
    let mut counters = AutoCounters::default();

    for child in elem_children(root) {
        if child.tag_name().name() == "worldbody" {
            let world_tf = Transform3D::identity();
            let world_childclass = child.attribute("childclass");
            for wchild in elem_children(child) {
                match wchild.tag_name().name() {
                    "geom" => {
                        let g = parse_geom(
                            wchild,
                            &compiler,
                            &defaults,
                            &assets,
                            world_childclass,
                            &world_tf,
                        )?;
                        world_geoms.push(g);
                    }
                    "site" => {
                        let s = parse_site(
                            wchild,
                            &compiler,
                            &defaults,
                            world_childclass,
                            &world_tf,
                            &mut counters,
                        )?;
                        world_sites.push(s);
                    }
                    "body" => {
                        let b = parse_body(
                            wchild,
                            &compiler,
                            &defaults,
                            &assets,
                            world_childclass,
                            &world_tf,
                            &mut counters,
                        )?;
                        bodies.push(b);
                    }
                    _ => {}
                }
            }
        }
    }

    // 5. Parse <tendon>, <actuator>, <equality>.
    let mut tendons = Vec::new();
    let mut actuators = Vec::new();
    let mut equalities = Vec::new();

    for child in elem_children(root) {
        match child.tag_name().name() {
            "tendon" => parse_tendon_section(child, &defaults, &mut counters, &mut tendons)?,
            "actuator" => parse_actuator_section(child, &defaults, &mut counters, &mut actuators)?,
            "equality" => {
                parse_equality_section(child, &defaults, &mut counters, &mut equalities)?;
            }
            _ => {}
        }
    }

    Ok(MjcfModel {
        name: model_name,
        compiler,
        option,
        assets,
        world_geoms,
        world_sites,
        bodies,
        actuators,
        tendons,
        equalities,
    })
}

// =========================================================================
// Conversion to OMP `AssemblyAsset`
// =========================================================================

/// Convert a parsed [`MjcfModel`] into an OMP [`AssemblyAsset`] compatible with
/// [`crate::mates::migrate_joints`] and the CAD/MCP import pipeline.
pub fn mjcf_to_assembly(m: &MjcfModel) -> AssemblyAsset {
    let mut asm = AssemblyAsset::new(m.name.clone());

    // Index actuators that target joints directly so they attach as `JointMotorSpec`.
    let mut actuator_by_joint: HashMap<&str, &MjcfActuator> = HashMap::new();
    for act in &m.actuators {
        if let MjcfActuatorTarget::Joint(jname) | MjcfActuatorTarget::JointInParent(jname) =
            &act.target
        {
            actuator_by_joint.entry(jname.as_str()).or_insert(act);
        }
    }

    // Track joints referenced by equalities or fixed tendons so compound-joint collapsing
    // never drops or renames a joint that another constraint depends on.
    let mut referenced_joints: HashSet<&str> = HashSet::new();
    for eq in &m.equalities {
        if let MjcfEquality::Joint { joint1, joint2, .. } = eq {
            referenced_joints.insert(joint1.as_str());
            if let Some(j2) = joint2 {
                referenced_joints.insert(j2.as_str());
            }
        }
    }
    for tendon in &m.tendons {
        if let MjcfTendon::Fixed { joints, .. } = tendon {
            for j in joints {
                referenced_joints.insert(j.joint.as_str());
            }
        }
    }

    // Track world transforms and joint-to-body ownership for equality constraints.
    let mut body_world_tf: HashMap<String, Transform3D> = HashMap::new();
    let mut joint_owner: HashMap<String, (String, MjcfJointType, [f64; 3], [f64; 3])> =
        HashMap::new();

    struct VisitCtx<'a> {
        m: &'a MjcfModel,
        asm: &'a mut AssemblyAsset,
        actuator_by_joint: &'a HashMap<&'a str, &'a MjcfActuator>,
        referenced_joints: &'a HashSet<&'a str>,
        body_world_tf: &'a mut HashMap<String, Transform3D>,
        joint_owner: &'a mut HashMap<String, (String, MjcfJointType, [f64; 3], [f64; 3])>,
    }

    fn visit_body(
        body: &MjcfBody,
        parent_name: Option<&str>,
        parent_tf: &Transform3D,
        ctx: &mut VisitCtx<'_>,
    ) {
        let local_tf = Transform3D { pos: body.pos, quat: body.quat };
        let world_tf = parent_tf.compose(&local_tf);
        ctx.body_world_tf.insert(body.name.clone(), world_tf);

        // Build CadPart with primitive features for every non-plane geom on this body.
        let mut part = CadPart::new(body.name.clone(), body.name.clone());
        let mut feat_count = 0usize;

        for (gi, g) in body.geoms.iter().enumerate() {
            let op = if feat_count == 0 { FeatureOp::NewBody } else { FeatureOp::Add };
            let feat_label = g
                .name
                .clone()
                .unwrap_or_else(|| format!("{}_geom_{}", body.name, gi));
            let geom_tf = Transform3D { pos: g.pos, quat: g.quat };

            match g.geom_type {
                MjcfGeomType::Plane => continue,
                MjcfGeomType::Box => {
                    let hx = g.size.first().copied().unwrap_or(0.05).max(1e-5);
                    let hy = g.size.get(1).copied().unwrap_or(hx).max(1e-5);
                    let hz = g.size.get(2).copied().unwrap_or(hy).max(1e-5);
                    part.add_feature(
                        feat_label,
                        CadFeatureKind::PrimitiveBox {
                            center: g.pos,
                            size: [
                                DimValue::Value(2.0 * hx),
                                DimValue::Value(2.0 * hy),
                                DimValue::Value(2.0 * hz),
                            ],
                            op,
                        },
                    );
                    feat_count += 1;
                }
                MjcfGeomType::Sphere => {
                    let r = g.size.first().copied().unwrap_or(0.05).max(1e-5);
                    part.add_feature(
                        feat_label,
                        CadFeatureKind::PrimitiveSphere {
                            center: g.pos,
                            radius: DimValue::Value(r),
                            segments: 24,
                            op,
                        },
                    );
                    feat_count += 1;
                }
                MjcfGeomType::Cylinder => {
                    let r = g.size.first().copied().unwrap_or(0.05).max(1e-5);
                    let half_len = g.size.get(1).copied().unwrap_or(0.05).max(1e-5);
                    let axis = norm3(geom_tf.rotate_dir([0.0, 0.0, 1.0]));
                    part.add_feature(
                        feat_label,
                        CadFeatureKind::PrimitiveCylinder {
                            center: g.pos,
                            axis,
                            radius: DimValue::Value(r),
                            height: DimValue::Value(2.0 * half_len),
                            segments: 24,
                            op,
                        },
                    );
                    feat_count += 1;
                }
                MjcfGeomType::Capsule => {
                    // Approximate capsule as cylinder spanning the full end-to-end length
                    // `2 * half_len + 2 * r` along the capsule's local +Z axis.
                    let r = g.size.first().copied().unwrap_or(0.05).max(1e-5);
                    let half_len = g.size.get(1).copied().unwrap_or(0.05).max(0.0);
                    let axis = norm3(geom_tf.rotate_dir([0.0, 0.0, 1.0]));
                    part.add_feature(
                        feat_label,
                        CadFeatureKind::PrimitiveCylinder {
                            center: g.pos,
                            axis,
                            radius: DimValue::Value(r),
                            height: DimValue::Value(2.0 * half_len + 2.0 * r),
                            segments: 24,
                            op,
                        },
                    );
                    feat_count += 1;
                }
                MjcfGeomType::Ellipsoid => {
                    let rx = g.size.first().copied().unwrap_or(0.05).max(1e-5);
                    let ry = g.size.get(1).copied().unwrap_or(rx).max(1e-5);
                    let rz = g.size.get(2).copied().unwrap_or(ry).max(1e-5);
                    // Volume-equivalent sphere radius r_eq = (rx * ry * rz)^(1/3).
                    let r_eq = (rx * ry * rz).cbrt();
                    part.add_feature(
                        feat_label,
                        CadFeatureKind::PrimitiveSphere {
                            center: g.pos,
                            radius: DimValue::Value(r_eq),
                            segments: 24,
                            op,
                        },
                    );
                    feat_count += 1;
                }
                MjcfGeomType::Mesh => {
                    let scale = g
                        .mesh
                        .as_deref()
                        .and_then(|mname| ctx.m.assets.meshes.get(mname))
                        .map(|ma| ma.scale)
                        .unwrap_or([1.0, 1.0, 1.0]);
                    if let Some(mname) = &g.mesh {
                        part.name = format!("{} ({mname})", body.name);
                    }
                    part.add_feature(
                        feat_label,
                        CadFeatureKind::PrimitiveBox {
                            center: g.pos,
                            size: [
                                DimValue::Value(0.1 * scale[0].abs().max(1e-3)),
                                DimValue::Value(0.1 * scale[1].abs().max(1e-3)),
                                DimValue::Value(0.1 * scale[2].abs().max(1e-3)),
                            ],
                            op,
                        },
                    );
                    feat_count += 1;
                }
            }
        }

        // Preserve effective mass properties as CAD parameters on the part.
        let inert = &body.computed_inertial;
        if inert.mass > 0.0 {
            part.add_param(CadParam::new("mjcf_mass", inert.mass, "kg"));
            part.add_param(CadParam::new("mjcf_ixx", inert.inertia_tensor[0][0], "kg*m^2"));
            part.add_param(CadParam::new("mjcf_iyy", inert.inertia_tensor[1][1], "kg*m^2"));
            part.add_param(CadParam::new("mjcf_izz", inert.inertia_tensor[2][2], "kg*m^2"));
            part.add_param(CadParam::new("mjcf_ixy", inert.inertia_tensor[0][1], "kg*m^2"));
            part.add_param(CadParam::new("mjcf_ixz", inert.inertia_tensor[0][2], "kg*m^2"));
            part.add_param(CadParam::new("mjcf_iyz", inert.inertia_tensor[1][2], "kg*m^2"));
            if len3(inert.pos) > 1e-12 {
                part.add_param(CadParam::new("mjcf_com_x", inert.pos[0], "m"));
                part.add_param(CadParam::new("mjcf_com_y", inert.pos[1], "m"));
                part.add_param(CadParam::new("mjcf_com_z", inert.pos[2], "m"));
            }
        }

        let is_world_fixed = body.mocap || (parent_name.is_none() && body.joints.is_empty());
        ctx.asm.parts.push(part);
        ctx.asm.instances.push(PartInstance {
            id: body.name.clone(),
            name: body.name.clone(),
            part_id: body.name.clone(),
            transform: world_tf,
            fixed: is_world_fixed,
            material_override: body.geoms.first().and_then(|g| g.material.clone()),
            physics_role: PhysicsRole::RigidBody,
        });

        // Register joints for equality lookup before emitting AssemblyJoint(s).
        for j in &body.joints {
            let w_origin = world_tf.transform_point(j.pos);
            let w_axis = norm3(world_tf.rotate_dir(j.axis));
            ctx.joint_owner
                .insert(j.name.clone(), (body.name.clone(), j.joint_type, w_origin, w_axis));
        }

        // Emit kinematic joint(s) connecting parent -> body.
        let part_a = parent_name.map(str::to_string);
        if body.joints.is_empty() {
            if let Some(pa) = part_a {
                // Child body without joints is rigidly welded to its parent body.
                ctx.asm.joints.push(AssemblyJoint {
                    id: format!("fixed_{pa}_{}", body.name),
                    name: format!("fixed_{pa}_{}", body.name),
                    kind: JointKind::Fixed,
                    part_a: Some(pa),
                    part_b: body.name.clone(),
                    frame_origin: world_tf.pos,
                    axis: [0.0, 0.0, 1.0],
                    axis_b: None,
                    limits: None,
                    motor: None,
                    offset_param: None,
                    source_mate: "mjcf:weld_body".into(),
                });
            }
        } else if !try_emit_compound_joints(
            body,
            &part_a,
            &world_tf,
            ctx.actuator_by_joint,
            ctx.referenced_joints,
            ctx.asm,
        ) {
            for j in &body.joints {
                let w_origin = world_tf.transform_point(j.pos);
                let w_axis = norm3(world_tf.rotate_dir(j.axis));
                let (kind, src_tag) = match j.joint_type {
                    MjcfJointType::Hinge => (JointKind::Revolute, "mjcf:hinge"),
                    MjcfJointType::Slide => (JointKind::Prismatic, "mjcf:slide"),
                    MjcfJointType::Ball => (JointKind::Spherical, "mjcf:ball"),
                    MjcfJointType::Free => (
                        JointKind::Generic6Dof { lock_t: [false; 3], lock_r: [false; 3] },
                        "mjcf:free",
                    ),
                };
                let limits = if j.limited { j.range } else { None };
                let motor = ctx
                    .actuator_by_joint
                    .get(j.name.as_str())
                    .and_then(|act| actuator_to_motor_spec(act, j.joint_type));
                ctx.asm.joints.push(AssemblyJoint {
                    id: j.name.clone(),
                    name: j.name.clone(),
                    kind,
                    part_a: part_a.clone(),
                    part_b: body.name.clone(),
                    frame_origin: w_origin,
                    axis: w_axis,
                    axis_b: None,
                    limits,
                    motor,
                    offset_param: None,
                    source_mate: src_tag.into(),
                });
            }
        }

        for child in &body.children {
            visit_body(child, Some(&body.name), &world_tf, ctx);
        }
    }

    let mut ctx = VisitCtx {
        m,
        asm: &mut asm,
        actuator_by_joint: &actuator_by_joint,
        referenced_joints: &referenced_joints,
        body_world_tf: &mut body_world_tf,
        joint_owner: &mut joint_owner,
    };

    let root_tf = Transform3D::identity();
    for b in &m.bodies {
        visit_body(b, None, &root_tf, &mut ctx);
    }

    // Translate active <equality> constraints into closed-loop AssemblyJoints.
    for eq in &m.equalities {
        match eq {
            MjcfEquality::Connect { name, body1, body2, anchor, active } if *active => {
                if let Some(tf1) = body_world_tf.get(body1) {
                    let w_anchor = tf1.transform_point(*anchor);
                    let pa = body2
                        .as_deref()
                        .filter(|b| *b != "world" && body_world_tf.contains_key(*b))
                        .map(str::to_string);
                    asm.joints.push(AssemblyJoint {
                        id: name.clone(),
                        name: name.clone(),
                        kind: JointKind::Spherical,
                        part_a: pa,
                        part_b: body1.clone(),
                        frame_origin: w_anchor,
                        axis: [0.0, 0.0, 1.0],
                        axis_b: None,
                        limits: None,
                        motor: None,
                        offset_param: None,
                        source_mate: "mjcf:equality_connect".into(),
                    });
                }
            }
            MjcfEquality::Weld { name, body1, body2, anchor, active, .. } if *active => {
                if let Some(tf1) = body_world_tf.get(body1) {
                    let w_anchor = tf1.transform_point(*anchor);
                    let pa = body2
                        .as_deref()
                        .filter(|b| *b != "world" && body_world_tf.contains_key(*b))
                        .map(str::to_string);
                    asm.joints.push(AssemblyJoint {
                        id: name.clone(),
                        name: name.clone(),
                        kind: JointKind::Fixed,
                        part_a: pa,
                        part_b: body1.clone(),
                        frame_origin: w_anchor,
                        axis: [0.0, 0.0, 1.0],
                        axis_b: None,
                        limits: None,
                        motor: None,
                        offset_param: None,
                        source_mate: "mjcf:equality_weld".into(),
                    });
                }
            }
            MjcfEquality::Joint { name, joint1, joint2, polycoef, active } if *active => {
                if let (Some(j2_name), Some((b1, t1, o1, ax1))) =
                    (joint2.as_deref(), joint_owner.get(joint1))
                    && let Some((b2, t2, _, _)) = joint_owner.get(j2_name)
                    && *t1 == MjcfJointType::Hinge
                    && *t2 == MjcfJointType::Hinge
                    && b1 != b2
                    && polycoef[1].abs() > 1e-12
                {
                    asm.joints.push(AssemblyJoint {
                        id: name.clone(),
                        name: name.clone(),
                        kind: JointKind::Gear {
                            ratio: polycoef[1],
                            radius_a: None,
                            radius_b: None,
                        },
                        part_a: Some(b2.clone()),
                        part_b: b1.clone(),
                        frame_origin: *o1,
                        axis: *ax1,
                        axis_b: None,
                        limits: None,
                        motor: None,
                        offset_param: None,
                        source_mate: "mjcf:equality_joint".into(),
                    });
                }
            }
            _ => {}
        }
    }

    asm
}

/// Detect canonical multi-joint combinations on a single MJCF body (Cylindrical, Universal, Planar)
/// so Grübler mobility and `migrate_joints` stay exact without false duplicate-mate warnings.
/// Only collapses when none of the constituent joints carry limits, actuators, or equality/tendon
/// references that require preserving individual 1-DOF joints.
fn try_emit_compound_joints(
    body: &MjcfBody,
    part_a: &Option<String>,
    world_tf: &Transform3D,
    actuator_by_joint: &HashMap<&str, &MjcfActuator>,
    referenced_joints: &HashSet<&str>,
    asm: &mut AssemblyAsset,
) -> bool {
    let joints = &body.joints;
    if joints.iter().any(|j| {
        j.limited
            || actuator_by_joint.contains_key(j.name.as_str())
            || referenced_joints.contains(j.name.as_str())
    }) {
        return false;
    }
    if joints.len() == 2 {
        let (j0, j1) = (&joints[0], &joints[1]);
        let ax0 = norm3(world_tf.rotate_dir(j0.axis));
        let ax1 = norm3(world_tf.rotate_dir(j1.axis));
        let same_pos = len3(sub3(j0.pos, j1.pos)) < 1e-6;

        // 1 Slide + 1 Hinge along the same axis -> Cylindrical.
        if same_pos
            && ((j0.joint_type == MjcfJointType::Slide && j1.joint_type == MjcfJointType::Hinge)
                || (j0.joint_type == MjcfJointType::Hinge && j1.joint_type == MjcfJointType::Slide))
            && dot3(ax0, ax1).abs() > 0.999
        {
            let id = format!("{}_{}", j0.name, j1.name);
            asm.joints.push(AssemblyJoint {
                id: id.clone(),
                name: id,
                kind: JointKind::Cylindrical,
                part_a: part_a.clone(),
                part_b: body.name.clone(),
                frame_origin: world_tf.transform_point(j0.pos),
                axis: ax0,
                axis_b: None,
                limits: None,
                motor: None,
                offset_param: None,
                source_mate: "mjcf:slide+hinge".into(),
            });
            return true;
        }

        // 2 non-parallel Hinges at the same anchor -> Universal.
        if same_pos
            && j0.joint_type == MjcfJointType::Hinge
            && j1.joint_type == MjcfJointType::Hinge
            && dot3(ax0, ax1).abs() < 0.999
        {
            let id = format!("{}_{}", j0.name, j1.name);
            asm.joints.push(AssemblyJoint {
                id: id.clone(),
                name: id,
                kind: JointKind::Universal,
                part_a: part_a.clone(),
                part_b: body.name.clone(),
                frame_origin: world_tf.transform_point(j0.pos),
                axis: ax0,
                axis_b: Some(ax1),
                limits: None,
                motor: None,
                offset_param: None,
                source_mate: "mjcf:hinge+hinge".into(),
            });
            return true;
        }
    } else if joints.len() == 3 {
        let slides: Vec<&MjcfJoint> = joints
            .iter()
            .filter(|j| j.joint_type == MjcfJointType::Slide)
            .collect();
        let hinges: Vec<&MjcfJoint> = joints
            .iter()
            .filter(|j| j.joint_type == MjcfJointType::Hinge)
            .collect();
        if slides.len() == 2 && hinges.len() == 1 {
            let s0 = norm3(world_tf.rotate_dir(slides[0].axis));
            let s1 = norm3(world_tf.rotate_dir(slides[1].axis));
            let h = norm3(world_tf.rotate_dir(hinges[0].axis));
            if dot3(s0, h).abs() < 1e-3 && dot3(s1, h).abs() < 1e-3 && dot3(s0, s1).abs() < 0.999 {
                let id = format!("{}_{}_{}", joints[0].name, joints[1].name, joints[2].name);
                asm.joints.push(AssemblyJoint {
                    id: id.clone(),
                    name: id,
                    kind: JointKind::Planar,
                    part_a: part_a.clone(),
                    part_b: body.name.clone(),
                    frame_origin: world_tf.transform_point(hinges[0].pos),
                    axis: h,
                    axis_b: None,
                    limits: None,
                    motor: None,
                    offset_param: None,
                    source_mate: "mjcf:slide+slide+hinge".into(),
                });
                return true;
            }
        }
    }
    false
}

fn actuator_to_motor_spec(
    act: &MjcfActuator,
    joint_type: MjcfJointType,
) -> Option<JointMotorSpec> {
    let kind = match joint_type {
        MjcfJointType::Hinge => JointMotorKind::Rotational,
        MjcfJointType::Slide => JointMotorKind::Linear,
        MjcfJointType::Ball | MjcfJointType::Free => return None,
    };
    let mode = match (act.kind, kind) {
        (MjcfActuatorKind::Position, JointMotorKind::Rotational) => "Angle",
        (MjcfActuatorKind::Position, JointMotorKind::Linear) => "Position",
        (MjcfActuatorKind::Velocity, _) => "Speed",
        (MjcfActuatorKind::Motor | MjcfActuatorKind::General, JointMotorKind::Rotational) => {
            "Torque"
        }
        (MjcfActuatorKind::Motor | MjcfActuatorKind::General, JointMotorKind::Linear) => "Force",
    };
    Some(JointMotorSpec { kind, mode: mode.into(), value: 0.0 })
}

// =========================================================================
// Internal Parsing Helpers
// =========================================================================

#[derive(Clone, Default)]
struct DefaultTable {
    /// Map from XML element tag (`"geom"`, `"joint"`, `"motor"`, ...) to inherited attributes.
    tags: HashMap<String, HashMap<String, String>>,
}

#[derive(Default)]
struct AutoCounters {
    body: usize,
    joint: usize,
    site: usize,
    actuator: usize,
    tendon: usize,
    equality: usize,
}

fn elem_children<'a, 'input>(node: Node<'a, 'input>) -> impl Iterator<Item = Node<'a, 'input>> {
    node.children().filter(|n| n.is_element())
}

fn parse_compiler(node: Node<'_, '_>, out: &mut MjcfCompiler) -> Result<(), String> {
    if let Some(a) = node.attribute("angle") {
        out.angle = match a.trim().to_ascii_lowercase().as_str() {
            "degree" => MjcfAngleUnit::Degree,
            "radian" => MjcfAngleUnit::Radian,
            other => return Err(format!("MJCF unsupported <compiler angle=\"{other}\">")),
        };
    }
    if let Some(c) = node.attribute("coordinate") {
        out.coordinate = match c.trim().to_ascii_lowercase().as_str() {
            "local" => MjcfCoordinate::Local,
            "global" => MjcfCoordinate::Global,
            other => return Err(format!("MJCF unsupported <compiler coordinate=\"{other}\">")),
        };
    }
    if let Some(md) = node.attribute("meshdir") {
        let trimmed = md.trim();
        if !trimmed.is_empty() {
            out.meshdir = Some(trimmed.to_string());
        }
    }
    if let Some(seq) = node.attribute("eulerseq") {
        let trimmed = seq.trim();
        if trimmed.len() == 3 {
            out.eulerseq = trimmed.to_string();
        }
    }
    if let Some(ifg) = node.attribute("inertiafromgeom") {
        out.inertiafromgeom = match ifg.trim().to_ascii_lowercase().as_str() {
            "auto" => MjcfInertiaFromGeom::Auto,
            "true" => MjcfInertiaFromGeom::True,
            "false" => MjcfInertiaFromGeom::False,
            other => {
                return Err(format!(
                    "MJCF unsupported <compiler inertiafromgeom=\"{other}\">"
                ));
            }
        };
    }
    Ok(())
}

fn parse_option(node: Node<'_, '_>, out: &mut MjcfOption) -> Result<(), String> {
    if let Some(ts) = node.attribute("timestep") {
        out.timestep = parse_f64(ts, "option.timestep")?;
    }
    if let Some(g) = node.attribute("gravity") {
        out.gravity = parse_vec3(g, "option.gravity")?;
    }
    if let Some(integ) = node.attribute("integrator") {
        out.integrator = integ.trim().to_string();
    }
    if let Some(d) = node.attribute("density") {
        out.density = parse_f64(d, "option.density")?;
    }
    if let Some(v) = node.attribute("viscosity") {
        out.viscosity = parse_f64(v, "option.viscosity")?;
    }
    Ok(())
}

const ORIENT_KEYS: [&str; 5] = ["quat", "euler", "axisangle", "xyaxes", "zaxis"];

fn is_orient_key(k: &str) -> bool {
    matches!(k, "quat" | "euler" | "axisangle" | "xyaxes" | "zaxis")
}

fn scan_spatial_flags<'a>(keys: impl Iterator<Item = &'a str>) -> (bool, bool, bool) {
    let (mut has_orient, mut has_fromto, mut has_pos) = (false, false, false);
    for k in keys {
        if is_orient_key(k) {
            has_orient = true;
        } else if k == "fromto" {
            has_fromto = true;
        } else if k == "pos" {
            has_pos = true;
        }
    }
    (has_orient, has_fromto, has_pos)
}

fn clear_conflicting_spatial_owned(
    map: &mut HashMap<String, String>,
    has_orient: bool,
    has_fromto: bool,
    has_pos: bool,
) {
    if has_fromto {
        map.remove("pos");
        for k in ORIENT_KEYS {
            map.remove(k);
        }
    }
    if has_orient {
        for k in ORIENT_KEYS {
            map.remove(k);
        }
        map.remove("fromto");
    }
    if has_pos {
        map.remove("fromto");
    }
}

fn clear_conflicting_spatial_borrowed(
    map: &mut HashMap<&str, &str>,
    has_orient: bool,
    has_fromto: bool,
    has_pos: bool,
) {
    if has_fromto {
        map.remove("pos");
        for k in ORIENT_KEYS {
            map.remove(k);
        }
    }
    if has_orient {
        for k in ORIENT_KEYS {
            map.remove(k);
        }
        map.remove("fromto");
    }
    if has_pos {
        map.remove("fromto");
    }
}

fn parse_default_block(
    node: Node<'_, '_>,
    parent_table: &DefaultTable,
    registry: &mut HashMap<String, DefaultTable>,
    is_top_level: bool,
) {
    let class_name = node
        .attribute("class")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            if is_top_level { "main".into() } else { String::new() }
        });

    let mut current = if is_top_level && class_name == "main" {
        registry.get("main").cloned().unwrap_or_else(|| parent_table.clone())
    } else {
        parent_table.clone()
    };

    // Merge all non-<default> child element attributes into this class's table, clearing
    // conflicting orientation / fromto keys inherited from parent classes.
    for child in elem_children(node) {
        let tag = child.tag_name().name();
        if tag == "default" {
            continue;
        }
        let entry = current.tags.entry(tag.to_string()).or_default();
        let (has_orient, has_fromto, has_pos) =
            scan_spatial_flags(child.attributes().map(|a| a.name()));
        clear_conflicting_spatial_owned(entry, has_orient, has_fromto, has_pos);
        for attr in child.attributes() {
            entry.insert(attr.name().to_string(), attr.value().to_string());
        }
    }

    if !class_name.is_empty() {
        registry.insert(class_name, current.clone());
    }

    // Recurse into nested <default class="..."> blocks.
    for child in elem_children(node) {
        if child.tag_name().name() == "default" {
            parse_default_block(child, &current, registry, false);
        }
    }
}

/// Resolve effective attributes for an XML element by merging inherited `<default>` class
/// attributes (`main` -> `childclass`/`class` -> explicit element attributes) as zero-copy
/// borrowed `&str` slices, clearing conflicting orientation / `fromto` keys on override.
fn resolve_attrs<'a, 'input>(
    node: Node<'a, 'input>,
    tag: &str,
    active_childclass: Option<&str>,
    defaults: &'a HashMap<String, DefaultTable>,
) -> HashMap<&'a str, &'a str> {
    let mut out: HashMap<&'a str, &'a str> = HashMap::new();
    let eff_class = node
        .attribute("class")
        .or(active_childclass)
        .unwrap_or("main");

    let table = defaults
        .get(eff_class)
        .or_else(|| defaults.get("main"));

    if let Some(tbl) = table {
        // In MJCF, <general> defaults also act as base defaults for actuator shortcuts.
        if matches!(tag, "motor" | "position" | "velocity")
            && let Some(gen_attrs) = tbl.tags.get("general")
        {
            out.reserve(gen_attrs.len());
            for (k, v) in gen_attrs {
                out.insert(k.as_str(), v.as_str());
            }
        }
        if let Some(tag_attrs) = tbl.tags.get(tag) {
            out.reserve(tag_attrs.len());
            let (ho, hf, hp) = scan_spatial_flags(tag_attrs.keys().map(String::as_str));
            clear_conflicting_spatial_borrowed(&mut out, ho, hf, hp);
            for (k, v) in tag_attrs {
                out.insert(k.as_str(), v.as_str());
            }
        }
    }

    let (ho, hf, hp) = scan_spatial_flags(node.attributes().map(|a| a.name()));
    clear_conflicting_spatial_borrowed(&mut out, ho, hf, hp);
    for attr in node.attributes() {
        out.insert(attr.name(), attr.value());
    }
    out
}

fn parse_asset_section(
    node: Node<'_, '_>,
    compiler: &MjcfCompiler,
    defaults: &HashMap<String, DefaultTable>,
    assets: &mut MjcfAssets,
) -> Result<(), String> {
    for child in elem_children(node) {
        match child.tag_name().name() {
            "mesh" => {
                let attrs = resolve_attrs(child, "mesh", None, defaults);
                let file = attrs.get("file").copied().unwrap_or_default().to_string();
                let name = attrs
                    .get("name")
                    .copied()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        Path::new(&file)
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("mesh")
                            .to_string()
                    });
                let scale = match attrs.get("scale") {
                    Some(s) => parse_vec3(s, "mesh.scale")?,
                    None => [1.0, 1.0, 1.0],
                };
                let resolved_file = match (&compiler.meshdir, file.is_empty()) {
                    (Some(dir), false) if !Path::new(&file).is_absolute() => {
                        format!("{}/{}", dir.trim_end_matches('/'), file)
                    }
                    _ => file.clone(),
                };
                assets.meshes.insert(
                    name.clone(),
                    MjcfMeshAsset { name, file, resolved_file, scale },
                );
            }
            "material" => {
                let attrs = resolve_attrs(child, "material", None, defaults);
                if let Some(name) = attrs
                    .get("name")
                    .copied()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                {
                    let rgba = match attrs.get("rgba") {
                        Some(s) => parse_vec4(s, "material.rgba")?,
                        None => [0.5, 0.5, 0.5, 1.0],
                    };
                    let specular = attrs
                        .get("specular")
                        .map(|s| parse_f64(s, "material.specular"))
                        .transpose()?;
                    let shininess = attrs
                        .get("shininess")
                        .map(|s| parse_f64(s, "material.shininess"))
                        .transpose()?;
                    let reflectance = attrs
                        .get("reflectance")
                        .map(|s| parse_f64(s, "material.reflectance"))
                        .transpose()?;
                    assets.materials.insert(
                        name.clone(),
                        MjcfMaterialAsset { name, rgba, specular, shininess, reflectance },
                    );
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_body(
    node: Node<'_, '_>,
    compiler: &MjcfCompiler,
    defaults: &HashMap<String, DefaultTable>,
    assets: &MjcfAssets,
    parent_childclass: Option<&str>,
    parent_world_tf: &Transform3D,
    counters: &mut AutoCounters,
) -> Result<MjcfBody, String> {
    let name = node
        .attribute("name")
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            counters.body += 1;
            format!("body_{}", counters.body)
        });

    let active_childclass = node.attribute("childclass").or(parent_childclass);

    let raw_pos = match node.attribute("pos") {
        Some(s) => parse_vec3(s, "body.pos")?,
        None => [0.0; 3],
    };
    let pos = match compiler.coordinate {
        MjcfCoordinate::Local => raw_pos,
        MjcfCoordinate::Global => parent_world_tf.inverse().transform_point(raw_pos),
    };

    let quat = parse_orientation_with(|k| node.attribute(k), compiler)?;
    let mocap = parse_bool_opt(node.attribute("mocap")).unwrap_or(false);

    let local_tf = Transform3D { pos, quat };
    let world_tf = parent_world_tf.compose(&local_tf);

    let mut inertial: Option<MjcfInertial> = None;
    let mut geoms = Vec::new();
    let mut joints = Vec::new();
    let mut sites = Vec::new();
    let mut children = Vec::new();

    for child in elem_children(node) {
        match child.tag_name().name() {
            "inertial" => {
                inertial = Some(parse_inertial(child, compiler, &world_tf)?);
            }
            "geom" => {
                geoms.push(parse_geom(
                    child,
                    compiler,
                    defaults,
                    assets,
                    active_childclass,
                    &world_tf,
                )?);
            }
            "joint" => {
                joints.push(parse_joint(
                    child,
                    false,
                    compiler,
                    defaults,
                    active_childclass,
                    &world_tf,
                    counters,
                )?);
            }
            "freejoint" => {
                joints.push(parse_joint(
                    child,
                    true,
                    compiler,
                    defaults,
                    active_childclass,
                    &world_tf,
                    counters,
                )?);
            }
            "site" => {
                sites.push(parse_site(
                    child,
                    compiler,
                    defaults,
                    active_childclass,
                    &world_tf,
                    counters,
                )?);
            }
            "body" => {
                children.push(parse_body(
                    child,
                    compiler,
                    defaults,
                    assets,
                    active_childclass,
                    &world_tf,
                    counters,
                )?);
            }
            _ => {}
        }
    }

    let computed_inertial = match compiler.inertiafromgeom {
        MjcfInertiaFromGeom::True => compute_inertial_from_geoms(&geoms),
        MjcfInertiaFromGeom::False => inertial.clone().unwrap_or_default(),
        MjcfInertiaFromGeom::Auto => match &inertial {
            Some(explicit) => explicit.clone(),
            None => compute_inertial_from_geoms(&geoms),
        },
    };

    Ok(MjcfBody {
        name,
        pos,
        quat,
        mocap,
        inertial,
        computed_inertial,
        geoms,
        joints,
        sites,
        children,
    })
}

fn parse_inertial(
    node: Node<'_, '_>,
    compiler: &MjcfCompiler,
    body_world_tf: &Transform3D,
) -> Result<MjcfInertial, String> {
    let raw_pos = match node.attribute("pos") {
        Some(s) => parse_vec3(s, "inertial.pos")?,
        None => [0.0; 3],
    };
    let pos = match compiler.coordinate {
        MjcfCoordinate::Local => raw_pos,
        MjcfCoordinate::Global => body_world_tf.inverse().transform_point(raw_pos),
    };
    let quat = parse_orientation_with(|k| node.attribute(k), compiler)?;
    let mass = match node.attribute("mass") {
        Some(s) => parse_f64(s, "inertial.mass")?,
        None => 0.0,
    };
    let diaginertia = node
        .attribute("diaginertia")
        .map(|s| parse_vec3(s, "inertial.diaginertia"))
        .transpose()?;
    let fullinertia = node
        .attribute("fullinertia")
        .map(|s| parse_vec6(s, "inertial.fullinertia"))
        .transpose()?;

    let inertia_tensor = if let Some([ixx, iyy, izz, ixy, ixz, iyz]) = fullinertia {
        [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]
    } else if let Some(diag) = diaginertia {
        let r = quat_to_mat3(quat);
        rotate_inertia_tensor(r, [[diag[0], 0.0, 0.0], [0.0, diag[1], 0.0], [0.0, 0.0, diag[2]]])
    } else {
        [[0.0; 3]; 3]
    };

    Ok(MjcfInertial { pos, quat, mass, diaginertia, fullinertia, inertia_tensor })
}

fn parse_geom(
    node: Node<'_, '_>,
    compiler: &MjcfCompiler,
    defaults: &HashMap<String, DefaultTable>,
    assets: &MjcfAssets,
    active_childclass: Option<&str>,
    body_world_tf: &Transform3D,
) -> Result<MjcfGeom, String> {
    let attrs = resolve_attrs(node, "geom", active_childclass, defaults);

    let name = attrs
        .get("name")
        .copied()
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let mesh = attrs
        .get("mesh")
        .copied()
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let material = attrs
        .get("material")
        .copied()
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let geom_type = match attrs.get("type").map(|s| s.trim().to_ascii_lowercase()) {
        Some(ref t) => match t.as_str() {
            "plane" => MjcfGeomType::Plane,
            "sphere" => MjcfGeomType::Sphere,
            "capsule" => MjcfGeomType::Capsule,
            "cylinder" => MjcfGeomType::Cylinder,
            "box" => MjcfGeomType::Box,
            "ellipsoid" => MjcfGeomType::Ellipsoid,
            "mesh" => MjcfGeomType::Mesh,
            other => return Err(format!("MJCF unsupported <geom type=\"{other}\">")),
        },
        None => {
            if mesh.is_some() {
                MjcfGeomType::Mesh
            } else {
                MjcfGeomType::Sphere
            }
        }
    };

    let mut size = match attrs.get("size") {
        Some(s) => parse_f64_list(s, "geom.size")?,
        None => Vec::new(),
    };

    let mut fromto: Option<[f64; 6]> = None;
    let (pos, quat) = if let Some(ft_str) = attrs.get("fromto") {
        let raw_ft = parse_vec6(ft_str, "geom.fromto")?;
        let (p1, p2) = match compiler.coordinate {
            MjcfCoordinate::Local => ([raw_ft[0], raw_ft[1], raw_ft[2]], [raw_ft[3], raw_ft[4], raw_ft[5]]),
            MjcfCoordinate::Global => {
                let inv = body_world_tf.inverse();
                (
                    inv.transform_point([raw_ft[0], raw_ft[1], raw_ft[2]]),
                    inv.transform_point([raw_ft[3], raw_ft[4], raw_ft[5]]),
                )
            }
        };
        fromto = Some([p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]]);
        let mid = scale3(add3(p1, p2), 0.5);
        let diff = sub3(p2, p1);
        let half_len = 0.5 * len3(diff);
        let q = quat_from_zaxis(diff);

        // Populate half-length in `size` for fromto-compatible geom types.
        match geom_type {
            MjcfGeomType::Capsule | MjcfGeomType::Cylinder => {
                let r = size.first().copied().unwrap_or(0.05);
                size = vec![r, half_len];
            }
            MjcfGeomType::Box | MjcfGeomType::Ellipsoid => {
                let sx = size.first().copied().unwrap_or(0.05);
                let sy = size.get(1).copied().unwrap_or(sx);
                size = vec![sx, sy, half_len];
            }
            _ => {}
        }
        (mid, q)
    } else {
        let raw_pos = match attrs.get("pos") {
            Some(s) => parse_vec3(s, "geom.pos")?,
            None => [0.0; 3],
        };
        let pos = match compiler.coordinate {
            MjcfCoordinate::Local => raw_pos,
            MjcfCoordinate::Global => body_world_tf.inverse().transform_point(raw_pos),
        };
        let quat = parse_orientation(&attrs, compiler)?;
        (pos, quat)
    };

    let mass = attrs
        .get("mass")
        .map(|s| parse_f64(s, "geom.mass"))
        .transpose()?;
    let density = match attrs.get("density") {
        Some(s) => parse_f64(s, "geom.density")?,
        None => 1000.0,
    };
    let friction = match attrs.get("friction") {
        Some(s) => {
            let vals = parse_f64_list(s, "geom.friction")?;
            [
                vals.first().copied().unwrap_or(1.0),
                vals.get(1).copied().unwrap_or(0.005),
                vals.get(2).copied().unwrap_or(0.0001),
            ]
        }
        None => [1.0, 0.005, 0.0001],
    };
    let condim = match attrs.get("condim") {
        Some(s) => s
            .trim()
            .parse::<u32>()
            .map_err(|e| format!("MJCF invalid geom.condim '{s}': {e}"))?,
        None => 3,
    };
    let rgba = if let Some(s) = attrs.get("rgba") {
        parse_vec4(s, "geom.rgba")?
    } else if let Some(mat_name) = &material
        && let Some(mat) = assets.materials.get(mat_name)
    {
        mat.rgba
    } else {
        [0.5, 0.5, 0.5, 1.0]
    };
    let contype = attrs
        .get("contype")
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(1);
    let conaffinity = attrs
        .get("conaffinity")
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(1);
    let group = attrs
        .get("group")
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);

    Ok(MjcfGeom {
        name,
        geom_type,
        size,
        fromto,
        pos,
        quat,
        mass,
        density,
        friction,
        condim,
        rgba,
        material,
        mesh,
        contype,
        conaffinity,
        group,
    })
}

fn parse_joint(
    node: Node<'_, '_>,
    is_freejoint_tag: bool,
    compiler: &MjcfCompiler,
    defaults: &HashMap<String, DefaultTable>,
    active_childclass: Option<&str>,
    body_world_tf: &Transform3D,
    counters: &mut AutoCounters,
) -> Result<MjcfJoint, String> {
    // Per MJCF specification, `<freejoint>` / `<joint type="free">` never inherits `<default><joint>`
    // limits, damping, stiffness, armature, or frictionloss.
    let explicit_free = is_freejoint_tag
        || node
            .attribute("type")
            .is_some_and(|t| t.trim().eq_ignore_ascii_case("free"));
    if explicit_free {
        let name = node
            .attribute("name")
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                counters.joint += 1;
                format!("joint_{}", counters.joint)
            });
        let raw_pos = match node.attribute("pos") {
            Some(s) => parse_vec3(s, "joint.pos")?,
            None => [0.0; 3],
        };
        let pos = match compiler.coordinate {
            MjcfCoordinate::Local => raw_pos,
            MjcfCoordinate::Global => body_world_tf.inverse().transform_point(raw_pos),
        };
        return Ok(MjcfJoint {
            name,
            joint_type: MjcfJointType::Free,
            pos,
            axis: [0.0, 0.0, 1.0],
            limited: false,
            range: None,
            damping: 0.0,
            stiffness: 0.0,
            armature: 0.0,
            ref_pos: 0.0,
            springref: 0.0,
            frictionloss: 0.0,
        });
    }

    let attrs = resolve_attrs(node, "joint", active_childclass, defaults);

    let name = attrs
        .get("name")
        .copied()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            counters.joint += 1;
            format!("joint_{}", counters.joint)
        });

    let joint_type = match attrs.get("type").map(|s| s.trim().to_ascii_lowercase()) {
        Some(ref t) => match t.as_str() {
            "hinge" => MjcfJointType::Hinge,
            "slide" => MjcfJointType::Slide,
            "ball" => MjcfJointType::Ball,
            "free" => MjcfJointType::Free,
            other => return Err(format!("MJCF unsupported <joint type=\"{other}\">")),
        },
        None => MjcfJointType::Hinge,
    };

    let raw_pos = match attrs.get("pos") {
        Some(s) => parse_vec3(s, "joint.pos")?,
        None => [0.0; 3],
    };
    let pos = match compiler.coordinate {
        MjcfCoordinate::Local => raw_pos,
        MjcfCoordinate::Global => body_world_tf.inverse().transform_point(raw_pos),
    };

    if joint_type == MjcfJointType::Free {
        return Ok(MjcfJoint {
            name,
            joint_type,
            pos,
            axis: [0.0, 0.0, 1.0],
            limited: false,
            range: None,
            damping: 0.0,
            stiffness: 0.0,
            armature: 0.0,
            ref_pos: 0.0,
            springref: 0.0,
            frictionloss: 0.0,
        });
    }

    let raw_axis = match attrs.get("axis") {
        Some(s) => norm3(parse_vec3(s, "joint.axis")?),
        None => [0.0, 0.0, 1.0],
    };
    let axis = match compiler.coordinate {
        MjcfCoordinate::Local => raw_axis,
        MjcfCoordinate::Global => norm3(body_world_tf.inverse().rotate_dir(raw_axis)),
    };

    let is_angular = matches!(joint_type, MjcfJointType::Hinge | MjcfJointType::Ball);
    let ang_scale = if is_angular && compiler.angle == MjcfAngleUnit::Degree {
        PI / 180.0
    } else {
        1.0
    };

    let range = attrs
        .get("range")
        .map(|s| -> Result<[f64; 2], String> {
            let [lo, hi] = parse_vec2(s, "joint.range")?;
            Ok([lo * ang_scale, hi * ang_scale])
        })
        .transpose()?;

    let limited = match attrs.get("limited").map(|s| s.trim().to_ascii_lowercase()) {
        Some(ref s) if s == "true" => true,
        Some(ref s) if s == "false" => false,
        _ => range.is_some(), // "auto" or omitted -> limited iff range is set
    };

    let damping = match attrs.get("damping") {
        Some(s) => parse_f64(s, "joint.damping")?,
        None => 0.0,
    };
    let stiffness = match attrs.get("stiffness") {
        Some(s) => parse_f64(s, "joint.stiffness")?,
        None => 0.0,
    };
    let armature = match attrs.get("armature") {
        Some(s) => parse_f64(s, "joint.armature")?,
        None => 0.0,
    };
    let ref_pos = match attrs.get("ref") {
        Some(s) => parse_f64(s, "joint.ref")? * ang_scale,
        None => 0.0,
    };
    let springref = match attrs.get("springref") {
        Some(s) => parse_f64(s, "joint.springref")? * ang_scale,
        None => 0.0,
    };
    let frictionloss = match attrs.get("frictionloss") {
        Some(s) => parse_f64(s, "joint.frictionloss")?,
        None => 0.0,
    };

    Ok(MjcfJoint {
        name,
        joint_type,
        pos,
        axis,
        limited,
        range,
        damping,
        stiffness,
        armature,
        ref_pos,
        springref,
        frictionloss,
    })
}

fn parse_site(
    node: Node<'_, '_>,
    compiler: &MjcfCompiler,
    defaults: &HashMap<String, DefaultTable>,
    active_childclass: Option<&str>,
    body_world_tf: &Transform3D,
    counters: &mut AutoCounters,
) -> Result<MjcfSite, String> {
    let attrs = resolve_attrs(node, "site", active_childclass, defaults);
    let name = attrs
        .get("name")
        .copied()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            counters.site += 1;
            format!("site_{}", counters.site)
        });
    let raw_pos = match attrs.get("pos") {
        Some(s) => parse_vec3(s, "site.pos")?,
        None => [0.0; 3],
    };
    let pos = match compiler.coordinate {
        MjcfCoordinate::Local => raw_pos,
        MjcfCoordinate::Global => body_world_tf.inverse().transform_point(raw_pos),
    };
    let quat = parse_orientation(&attrs, compiler)?;
    let size = match attrs.get("size") {
        Some(s) => parse_f64_list(s, "site.size")?,
        None => vec![0.005],
    };
    let site_type = attrs
        .get("type")
        .copied()
        .unwrap_or("sphere")
        .to_string();
    let rgba = attrs
        .get("rgba")
        .map(|s| parse_vec4(s, "site.rgba"))
        .transpose()?;

    Ok(MjcfSite { name, pos, quat, size, site_type, rgba })
}

fn parse_actuator_section(
    node: Node<'_, '_>,
    defaults: &HashMap<String, DefaultTable>,
    counters: &mut AutoCounters,
    out: &mut Vec<MjcfActuator>,
) -> Result<(), String> {
    for child in elem_children(node) {
        let tag = child.tag_name().name();
        let kind = match tag {
            "motor" => MjcfActuatorKind::Motor,
            "position" => MjcfActuatorKind::Position,
            "velocity" => MjcfActuatorKind::Velocity,
            "general" | "intvelocity" | "damper" | "cylinder" | "muscle" => {
                MjcfActuatorKind::General
            }
            _ => continue,
        };
        let attrs = resolve_attrs(child, tag, None, defaults);
        let name = attrs
            .get("name")
            .copied()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                counters.actuator += 1;
                format!("actuator_{}", counters.actuator)
            });

        let target = if let Some(j) = attrs.get("joint").copied().filter(|s| !s.is_empty()) {
            MjcfActuatorTarget::Joint(j.to_string())
        } else if let Some(j) = attrs.get("jointinparent").copied().filter(|s| !s.is_empty()) {
            MjcfActuatorTarget::JointInParent(j.to_string())
        } else if let Some(t) = attrs.get("tendon").copied().filter(|s| !s.is_empty()) {
            MjcfActuatorTarget::Tendon(t.to_string())
        } else if let Some(s) = attrs.get("site").copied().filter(|s| !s.is_empty()) {
            MjcfActuatorTarget::Site(s.to_string())
        } else {
            MjcfActuatorTarget::Unknown
        };

        let gear = match attrs.get("gear") {
            Some(s) => {
                let vals = parse_f64_list(s, "actuator.gear")?;
                let mut g = [0.0; 6];
                for (i, v) in vals.into_iter().take(6).enumerate() {
                    g[i] = v;
                }
                g
            }
            None => [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };

        let gainprm = match attrs.get("gainprm") {
            Some(s) => parse_f64_list(s, "actuator.gainprm")?,
            None => Vec::new(),
        };
        let biasprm = match attrs.get("biasprm") {
            Some(s) => parse_f64_list(s, "actuator.biasprm")?,
            None => Vec::new(),
        };
        let dynprm = match attrs.get("dynprm") {
            Some(s) => parse_f64_list(s, "actuator.dynprm")?,
            None => Vec::new(),
        };

        let kp = match attrs.get("kp") {
            Some(s) => Some(parse_f64(s, "actuator.kp")?),
            None if kind == MjcfActuatorKind::Position => {
                Some(gainprm.first().copied().unwrap_or(1.0))
            }
            None => None,
        };
        let kv = match attrs.get("kv") {
            Some(s) => Some(parse_f64(s, "actuator.kv")?),
            None if kind == MjcfActuatorKind::Velocity => {
                Some(gainprm.first().copied().unwrap_or(1.0))
            }
            None => None,
        };

        let ctrl_range = attrs
            .get("ctrlrange")
            .map(|s| parse_vec2(s, "actuator.ctrlrange"))
            .transpose()?;
        let ctrl_limited =
            match attrs.get("ctrllimited").map(|s| s.trim().to_ascii_lowercase()) {
                Some(ref s) if s == "true" => true,
                Some(ref s) if s == "false" => false,
                _ => ctrl_range.is_some(),
            };

        let force_range = attrs
            .get("forcerange")
            .map(|s| parse_vec2(s, "actuator.forcerange"))
            .transpose()?;
        let force_limited =
            match attrs.get("forcelimited").map(|s| s.trim().to_ascii_lowercase()) {
                Some(ref s) if s == "true" => true,
                Some(ref s) if s == "false" => false,
                _ => force_range.is_some(),
            };

        out.push(MjcfActuator {
            name,
            kind,
            target,
            gear,
            kp,
            kv,
            ctrl_limited,
            ctrl_range,
            force_limited,
            force_range,
            gainprm,
            biasprm,
            dynprm,
        });
    }
    Ok(())
}

fn parse_tendon_section(
    node: Node<'_, '_>,
    defaults: &HashMap<String, DefaultTable>,
    counters: &mut AutoCounters,
    out: &mut Vec<MjcfTendon>,
) -> Result<(), String> {
    for child in elem_children(node) {
        let tag = child.tag_name().name();
        if tag != "spatial" && tag != "fixed" {
            continue;
        }
        // MJCF defaults for tendons live under `<default><tendon .../></default>`.
        let attrs = resolve_attrs(child, "tendon", None, defaults);
        let name = attrs
            .get("name")
            .copied()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                counters.tendon += 1;
                format!("tendon_{}", counters.tendon)
            });
        let stiffness = match attrs.get("stiffness") {
            Some(s) => parse_f64(s, "tendon.stiffness")?,
            None => 0.0,
        };
        let damping = match attrs.get("damping") {
            Some(s) => parse_f64(s, "tendon.damping")?,
            None => 0.0,
        };
        let springlength = match attrs.get("springlength") {
            Some(s) => {
                let vals = parse_f64_list(s, "tendon.springlength")?;
                match vals.len() {
                    0 => None,
                    1 => Some([vals[0], vals[0]]),
                    _ => Some([vals[0], vals[1]]),
                }
            }
            None => None,
        };
        let range = attrs
            .get("range")
            .map(|s| parse_vec2(s, "tendon.range"))
            .transpose()?;
        let limited = match attrs.get("limited").map(|s| s.trim().to_ascii_lowercase()) {
            Some(ref s) if s == "true" => true,
            Some(ref s) if s == "false" => false,
            _ => range.is_some(),
        };

        if tag == "spatial" {
            let width = match attrs.get("width") {
                Some(s) => parse_f64(s, "tendon.width")?,
                None => 0.003,
            };
            let rgba = attrs
                .get("rgba")
                .map(|s| parse_vec4(s, "tendon.rgba"))
                .transpose()?;
            let mut waypoints = Vec::new();
            for wp in elem_children(child) {
                match wp.tag_name().name() {
                    "site" => {
                        if let Some(sname) = wp.attribute("site") {
                            waypoints.push(MjcfTendonWaypoint::Site(sname.to_string()));
                        }
                    }
                    "geom" => {
                        if let Some(gname) = wp.attribute("geom") {
                            waypoints.push(MjcfTendonWaypoint::Geom {
                                geom: gname.to_string(),
                                sidesite: wp.attribute("sidesite").map(str::to_string),
                            });
                        }
                    }
                    "pulley" => {
                        let divisor = wp
                            .attribute("divisor")
                            .map(|s| parse_f64(s, "pulley.divisor"))
                            .transpose()?
                            .unwrap_or(1.0);
                        waypoints.push(MjcfTendonWaypoint::Pulley { divisor });
                    }
                    _ => {}
                }
            }
            out.push(MjcfTendon::Spatial {
                name,
                waypoints,
                stiffness,
                damping,
                springlength,
                limited,
                range,
                width,
                rgba,
            });
        } else {
            let mut joints = Vec::new();
            for jn in elem_children(child) {
                if jn.tag_name().name() == "joint"
                    && let Some(jname) = jn.attribute("joint")
                {
                    let coef = jn
                        .attribute("coef")
                        .map(|s| parse_f64(s, "tendon.joint.coef"))
                        .transpose()?
                        .unwrap_or(1.0);
                    joints.push(MjcfFixedTendonJoint { joint: jname.to_string(), coef });
                }
            }
            out.push(MjcfTendon::Fixed {
                name,
                joints,
                stiffness,
                damping,
                springlength,
                limited,
                range,
            });
        }
    }
    Ok(())
}

fn parse_equality_section(
    node: Node<'_, '_>,
    defaults: &HashMap<String, DefaultTable>,
    counters: &mut AutoCounters,
    out: &mut Vec<MjcfEquality>,
) -> Result<(), String> {
    for child in elem_children(node) {
        let tag = child.tag_name().name();
        let attrs = resolve_attrs(child, "equality", None, defaults);
        let active = parse_bool_opt(attrs.get("active").copied()).unwrap_or(true);
        let name = attrs
            .get("name")
            .copied()
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                counters.equality += 1;
                format!("equality_{}", counters.equality)
            });

        match tag {
            "joint" => {
                let joint1 = attrs
                    .get("joint1")
                    .copied()
                    .map(str::to_string)
                    .ok_or_else(|| format!("MJCF <equality><joint> '{name}' missing joint1"))?;
                let joint2 = attrs
                    .get("joint2")
                    .copied()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let polycoef = match attrs.get("polycoef") {
                    Some(s) => {
                        let vals = parse_f64_list(s, "equality.polycoef")?;
                        let mut c = [0.0; 5];
                        for (i, v) in vals.into_iter().take(5).enumerate() {
                            c[i] = v;
                        }
                        c
                    }
                    None => [0.0, 1.0, 0.0, 0.0, 0.0],
                };
                out.push(MjcfEquality::Joint { name, joint1, joint2, polycoef, active });
            }
            "connect" => {
                let body1 = attrs
                    .get("body1")
                    .copied()
                    .map(str::to_string)
                    .ok_or_else(|| format!("MJCF <equality><connect> '{name}' missing body1"))?;
                let body2 = attrs
                    .get("body2")
                    .copied()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let anchor = match attrs.get("anchor") {
                    Some(s) => parse_vec3(s, "equality.connect.anchor")?,
                    None => [0.0; 3],
                };
                out.push(MjcfEquality::Connect { name, body1, body2, anchor, active });
            }
            "weld" => {
                let body1 = attrs
                    .get("body1")
                    .copied()
                    .map(str::to_string)
                    .ok_or_else(|| format!("MJCF <equality><weld> '{name}' missing body1"))?;
                let body2 = attrs
                    .get("body2")
                    .copied()
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let relpose = attrs
                    .get("relpose")
                    .map(|s| parse_vec7(s, "equality.weld.relpose"))
                    .transpose()?;
                let anchor = match attrs.get("anchor") {
                    Some(s) => parse_vec3(s, "equality.weld.anchor")?,
                    None => [0.0; 3],
                };
                out.push(MjcfEquality::Weld { name, body1, body2, relpose, anchor, active });
            }
            _ => {}
        }
    }
    Ok(())
}

// =========================================================================
// Solid Geom Mass & Inertia Synthesis
// =========================================================================

fn compute_inertial_from_geoms(geoms: &[MjcfGeom]) -> MjcfInertial {
    struct GeomMassItem {
        mass: f64,
        pos: [f64; 3],
        inertia_body_about_geom_com: [[f64; 3]; 3],
    }

    let mut items = Vec::new();
    let mut total_mass = 0.0;
    let mut weighted_pos = [0.0; 3];

    for g in geoms {
        if g.geom_type == MjcfGeomType::Plane {
            continue;
        }
        let (vol, local_i_unit) = geom_volume_and_unit_inertia(g);
        let mass = match g.mass {
            Some(m) if m >= 0.0 => m,
            _ => (g.density * vol).max(0.0),
        };
        if mass <= 0.0 {
            continue;
        }
        let local_i = [
            [local_i_unit[0] * mass, 0.0, 0.0],
            [0.0, local_i_unit[1] * mass, 0.0],
            [0.0, 0.0, local_i_unit[2] * mass],
        ];
        let r = quat_to_mat3(g.quat);
        let rotated_i = rotate_inertia_tensor(r, local_i);
        total_mass += mass;
        weighted_pos = add3(weighted_pos, scale3(g.pos, mass));
        items.push(GeomMassItem {
            mass,
            pos: g.pos,
            inertia_body_about_geom_com: rotated_i,
        });
    }

    if total_mass <= 0.0 {
        return MjcfInertial::default();
    }

    let com = scale3(weighted_pos, 1.0 / total_mass);
    let mut inertia = [[0.0; 3]; 3];

    for item in &items {
        let d = sub3(item.pos, com);
        let d2 = dot3(d, d);
        for row in 0..3 {
            for col in 0..3 {
                let pa = item.mass * (if row == col { d2 } else { 0.0 } - d[row] * d[col]);
                inertia[row][col] += item.inertia_body_about_geom_com[row][col] + pa;
            }
        }
    }

    MjcfInertial {
        pos: com,
        quat: [1.0, 0.0, 0.0, 0.0],
        mass: total_mass,
        diaginertia: None,
        fullinertia: Some([
            inertia[0][0],
            inertia[1][1],
            inertia[2][2],
            inertia[0][1],
            inertia[0][2],
            inertia[1][2],
        ]),
        inertia_tensor: inertia,
    }
}

/// Returns `(volume [m³], [Ixx/m, Iyy/m, Izz/m] [m²])` in the geom's local principal frame.
fn geom_volume_and_unit_inertia(g: &MjcfGeom) -> (f64, [f64; 3]) {
    match g.geom_type {
        MjcfGeomType::Sphere => {
            let r = g.size.first().copied().unwrap_or(0.0).max(0.0);
            let vol = (4.0 / 3.0) * PI * r * r * r;
            let i = 0.4 * r * r;
            (vol, [i, i, i])
        }
        MjcfGeomType::Box => {
            let hx = g.size.first().copied().unwrap_or(0.0).max(0.0);
            let hy = g.size.get(1).copied().unwrap_or(hx).max(0.0);
            let hz = g.size.get(2).copied().unwrap_or(hy).max(0.0);
            let vol = 8.0 * hx * hy * hz;
            (
                vol,
                [
                    (hy * hy + hz * hz) / 3.0,
                    (hx * hx + hz * hz) / 3.0,
                    (hx * hx + hy * hy) / 3.0,
                ],
            )
        }
        MjcfGeomType::Cylinder => {
            let r = g.size.first().copied().unwrap_or(0.0).max(0.0);
            let h = g.size.get(1).copied().unwrap_or(0.0).max(0.0);
            let vol = 2.0 * PI * r * r * h;
            let i_perp = 0.25 * r * r + (h * h) / 3.0;
            let i_z = 0.5 * r * r;
            (vol, [i_perp, i_perp, i_z])
        }
        MjcfGeomType::Capsule => {
            let r = g.size.first().copied().unwrap_or(0.0).max(0.0);
            let h = g.size.get(1).copied().unwrap_or(0.0).max(0.0);
            let v_cyl = 2.0 * PI * r * r * h;
            let v_sph = (4.0 / 3.0) * PI * r * r * r;
            let vol = v_cyl + v_sph;
            if vol <= 0.0 {
                return (0.0, [0.0; 3]);
            }
            let fc = v_cyl / vol;
            let fs = v_sph / vol;
            let i_z = fc * (0.5 * r * r) + fs * (0.4 * r * r);
            let i_perp = fc * (0.25 * r * r + (h * h) / 3.0)
                + fs * (0.4 * r * r + 0.75 * h * r + h * h);
            (vol, [i_perp, i_perp, i_z])
        }
        MjcfGeomType::Ellipsoid => {
            let a = g.size.first().copied().unwrap_or(0.0).max(0.0);
            let b = g.size.get(1).copied().unwrap_or(a).max(0.0);
            let c = g.size.get(2).copied().unwrap_or(b).max(0.0);
            let vol = (4.0 / 3.0) * PI * a * b * c;
            (
                vol,
                [
                    0.2 * (b * b + c * c),
                    0.2 * (a * a + c * c),
                    0.2 * (a * a + b * b),
                ],
            )
        }
        MjcfGeomType::Mesh => {
            // Proxy unit cube inertia when only an explicit mass is supplied without loaded mesh.
            let s = 0.05;
            let i = (s * s + s * s) / 3.0;
            (0.0, [i, i, i])
        }
        MjcfGeomType::Plane => (0.0, [0.0; 3]),
    }
}

// =========================================================================
// Orientation & Linear-Algebra Math Helpers
// =========================================================================

fn parse_orientation(
    attrs: &HashMap<&str, &str>,
    compiler: &MjcfCompiler,
) -> Result<[f64; 4], String> {
    parse_orientation_with(|k| attrs.get(k).copied(), compiler)
}

fn parse_orientation_with<'a>(
    get: impl Fn(&str) -> Option<&'a str>,
    compiler: &MjcfCompiler,
) -> Result<[f64; 4], String> {
    let ang_scale = match compiler.angle {
        MjcfAngleUnit::Degree => PI / 180.0,
        MjcfAngleUnit::Radian => 1.0,
    };
    if let Some(q_str) = get("quat") {
        return Ok(quat_norm(parse_vec4(q_str, "quat")?));
    }
    if let Some(e_str) = get("euler") {
        let e = parse_vec3(e_str, "euler")?;
        return quat_from_euler(
            [e[0] * ang_scale, e[1] * ang_scale, e[2] * ang_scale],
            &compiler.eulerseq,
        );
    }
    if let Some(aa_str) = get("axisangle") {
        let aa = parse_vec4(aa_str, "axisangle")?;
        let axis = norm3([aa[0], aa[1], aa[2]]);
        let half = 0.5 * aa[3] * ang_scale;
        let (s, c) = half.sin_cos();
        return Ok(quat_norm([c, axis[0] * s, axis[1] * s, axis[2] * s]));
    }
    if let Some(xy_str) = get("xyaxes") {
        let v = parse_vec6(xy_str, "xyaxes")?;
        let x = norm3([v[0], v[1], v[2]]);
        let y_raw = [v[3], v[4], v[5]];
        let y = norm3(sub3(y_raw, scale3(x, dot3(y_raw, x))));
        let z = norm3(cross3(x, y));
        let r = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]];
        return Ok(mat3_to_quat(r));
    }
    if let Some(z_str) = get("zaxis") {
        let z = parse_vec3(z_str, "zaxis")?;
        return Ok(quat_from_zaxis(z));
    }
    Ok([1.0, 0.0, 0.0, 0.0])
}

/// Build unit quaternion from 3 Euler angles (`rad`) using an MJCF `eulerseq` (3 chars).
/// Lowercase (`xyz`) = intrinsic; uppercase (`XYZ`) = extrinsic.
fn quat_from_euler(angles: [f64; 3], seq: &str) -> Result<[f64; 4], String> {
    let chars: Vec<char> = seq.chars().collect();
    if chars.len() != 3 {
        return Err(format!("MJCF invalid eulerseq '{seq}' (must be 3 characters)"));
    }
    let mut quats = [[1.0, 0.0, 0.0, 0.0]; 3];
    let mut is_extrinsic = false;
    for i in 0..3 {
        let c = chars[i];
        if i == 0 {
            is_extrinsic = c.is_ascii_uppercase();
        }
        let (s, co) = (0.5 * angles[i]).sin_cos();
        quats[i] = match c.to_ascii_lowercase() {
            'x' => [co, s, 0.0, 0.0],
            'y' => [co, 0.0, s, 0.0],
            'z' => [co, 0.0, 0.0, s],
            _ => return Err(format!("MJCF invalid axis '{c}' in eulerseq '{seq}'")),
        };
    }
    if is_extrinsic {
        Ok(quat_mul(quat_mul(quats[2], quats[1]), quats[0]))
    } else {
        Ok(quat_mul(quat_mul(quats[0], quats[1]), quats[2]))
    }
}

/// Minimal-angle rotation quaternion mapping `+Z = [0, 0, 1]` to `dir`.
fn quat_from_zaxis(dir: [f64; 3]) -> [f64; 4] {
    if len3(dir) < 1e-15 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let z = norm3(dir);
    let c = z[2];
    if c > 1.0 - 1e-12 {
        [1.0, 0.0, 0.0, 0.0]
    } else if c < -1.0 + 1e-12 {
        [0.0, 1.0, 0.0, 0.0]
    } else {
        // cross([0, 0, 1], z) = [-z[1], z[0], 0]
        quat_norm([1.0 + c, -z[1], z[0], 0.0])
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

fn quat_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = quat_norm(q);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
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

/// Compute $\mathbf{R} \mathbf{I} \mathbf{R}^T$.
fn rotate_inertia_tensor(r: [[f64; 3]; 3], i_mat: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut ri = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            ri[a][b] = r[a][0] * i_mat[0][b] + r[a][1] * i_mat[1][b] + r[a][2] * i_mat[2][b];
        }
    }
    let mut out = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            out[a][b] = ri[a][0] * r[b][0] + ri[a][1] * r[b][1] + ri[a][2] * r[b][2];
        }
    }
    out
}

// =========================================================================
// Scalar & Vector Attribute Parsers
// =========================================================================

fn parse_bool_opt(s: Option<&str>) -> Option<bool> {
    match s?.trim().to_ascii_lowercase().as_str() {
        "true" | "1" => Some(true),
        "false" | "0" => Some(false),
        _ => None,
    }
}

fn parse_f64(s: &str, ctx: &str) -> Result<f64, String> {
    s.trim()
        .parse::<f64>()
        .map_err(|e| format!("MJCF invalid float for {ctx} '{s}': {e}"))
}

fn parse_f64_list(s: &str, ctx: &str) -> Result<Vec<f64>, String> {
    s.split_whitespace()
        .map(|tok| {
            tok.parse::<f64>()
                .map_err(|e| format!("MJCF invalid float in {ctx} '{tok}': {e}"))
        })
        .collect()
}

fn parse_vec2(s: &str, ctx: &str) -> Result<[f64; 2], String> {
    let v = parse_f64_list(s, ctx)?;
    if v.len() < 2 {
        return Err(format!("MJCF {ctx} expects 2 floats, got '{}'", s));
    }
    Ok([v[0], v[1]])
}

fn parse_vec3(s: &str, ctx: &str) -> Result<[f64; 3], String> {
    let v = parse_f64_list(s, ctx)?;
    if v.len() < 3 {
        return Err(format!("MJCF {ctx} expects 3 floats, got '{}'", s));
    }
    Ok([v[0], v[1], v[2]])
}

fn parse_vec4(s: &str, ctx: &str) -> Result<[f64; 4], String> {
    let v = parse_f64_list(s, ctx)?;
    if v.len() < 4 {
        return Err(format!("MJCF {ctx} expects 4 floats, got '{}'", s));
    }
    Ok([v[0], v[1], v[2], v[3]])
}

fn parse_vec6(s: &str, ctx: &str) -> Result<[f64; 6], String> {
    let v = parse_f64_list(s, ctx)?;
    if v.len() < 6 {
        return Err(format!("MJCF {ctx} expects 6 floats, got '{}'", s));
    }
    Ok([v[0], v[1], v[2], v[3], v[4], v[5]])
}

fn parse_vec7(s: &str, ctx: &str) -> Result<[f64; 7], String> {
    let v = parse_f64_list(s, ctx)?;
    if v.len() < 7 {
        return Err(format!("MJCF {ctx} expects 7 floats, got '{}'", s));
    }
    Ok([v[0], v[1], v[2], v[3], v[4], v[5], v[6]])
}

// =========================================================================
// Unit Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mates::migrate_joints;

    fn approx(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {a} ≈ {b} (diff = {}, tol = {tol})",
            (a - b).abs()
        );
    }

    #[test]
    fn parse_cartpole_and_migrate_assembly() {
        let xml = r#"
        <mujoco model="cartpole">
          <compiler angle="degree" coordinate="local"/>
          <option timestep="0.005" gravity="0 0 -9.81"/>
          <worldbody>
            <geom name="ground" type="plane" size="5 5 0.1" friction="0.8 0.01 0.001"/>
            <body name="cart" pos="0 0 0.5">
              <joint name="slider" type="slide" axis="1 0 0" limited="true" range="-2.0 2.0" damping="0.1"/>
              <geom name="cart_box" type="box" size="0.2 0.1 0.05" mass="1.0" rgba="0.2 0.4 0.8 1"/>
              <body name="pole" pos="0 0 0.05">
                <joint name="hinge" type="hinge" axis="0 1 0" limited="true" range="-180 180" damping="0.02" armature="0.005"/>
                <geom name="pole_cyl" type="cylinder" pos="0 0 0.5" size="0.02 0.5" mass="0.2"/>
              </body>
            </body>
          </worldbody>
          <actuator>
            <motor name="cart_force" joint="slider" gear="10" ctrllimited="true" ctrlrange="-1 1" forcerange="-20 20"/>
          </actuator>
        </mujoco>
        "#;

        assert!(is_mjcf_xml(xml));
        let model = import_mjcf_str(xml).expect("cartpole MJCF parse failed");
        assert_eq!(model.name, "cartpole");
        approx(model.option.timestep, 0.005, 1e-12);
        approx(model.option.gravity[2], -9.81, 1e-12);
        assert_eq!(model.world_geoms.len(), 1);
        assert_eq!(model.world_geoms[0].geom_type, MjcfGeomType::Plane);
        approx(model.world_geoms[0].friction[0], 0.8, 1e-12);

        // Cart mass & exact box inertia: Ixx = 1/3 * m * (hy^2 + hz^2)
        let cart = model.find_body("cart").expect("missing cart");
        approx(cart.computed_inertial.mass, 1.0, 1e-12);
        approx(
            cart.computed_inertial.inertia_tensor[0][0],
            (0.1_f64.powi(2) + 0.05_f64.powi(2)) / 3.0,
            1e-12,
        );

        // Pole cylinder inertia about its CoM at z = 0.5:
        // Ixx = m*(r^2/4 + h^2/3), Izz = 0.5*m*r^2
        let pole = model.find_body("pole").expect("missing pole");
        approx(pole.computed_inertial.mass, 0.2, 1e-12);
        approx(pole.computed_inertial.pos[2], 0.5, 1e-12);
        approx(
            pole.computed_inertial.inertia_tensor[0][0],
            0.2 * (0.02_f64.powi(2) / 4.0 + 0.5_f64.powi(2) / 3.0),
            1e-12,
        );
        approx(pole.computed_inertial.inertia_tensor[2][2], 0.5 * 0.2 * 0.02_f64.powi(2), 1e-12);

        // Slide range stays in meters; hinge range converted deg -> rad.
        assert_eq!(cart.joints[0].range, Some([-2.0, 2.0]));
        let hr = pole.joints[0].range.expect("hinge range");
        approx(hr[0], -PI, 1e-12);
        approx(hr[1], PI, 1e-12);
        approx(pole.joints[0].armature, 0.005, 1e-12);

        // Actuator check.
        assert_eq!(model.actuators.len(), 1);
        assert_eq!(model.actuators[0].kind, MjcfActuatorKind::Motor);
        assert_eq!(model.actuators[0].target, MjcfActuatorTarget::Joint("slider".into()));
        approx(model.actuators[0].gear[0], 10.0, 1e-12);
        assert_eq!(model.actuators[0].force_range, Some([-20.0, 20.0]));

        // AssemblyAsset conversion & Grübler mobility (2 moving bodies, 1 prismatic + 1 revolute -> M = 12 - 10 = 2).
        let asm = mjcf_to_assembly(&model);
        assert_eq!(asm.parts.len(), 2);
        assert_eq!(asm.instances.len(), 2);
        assert_eq!(asm.joints.len(), 2);
        assert_eq!(asm.joints[0].kind, JointKind::Prismatic);
        assert!(asm.joints[0].motor.is_some());
        assert_eq!(asm.joints[0].motor.as_ref().unwrap().mode, "Force");
        assert_eq!(asm.joints[1].kind, JointKind::Revolute);
        approx(asm.instances[1].transform.pos[2], 0.55, 1e-12);

        let report = migrate_joints(&asm);
        assert_eq!(report.moving_bodies, 2);
        assert_eq!(report.grubler_dof, 2);
        assert!(!report.over_constrained);
    }

    #[test]
    fn parse_two_link_arm_defaults_fromto_actuators_tendons_equalities() {
        let xml = r#"
        <mujoco model="two_link_arm">
          <compiler angle="degree" coordinate="local" meshdir="meshes/"/>
          <default>
            <geom density="2000" condim="4" friction="0.7 0.01 0.002"/>
            <joint damping="0.25" stiffness="1.5" limited="true"/>
            <general ctrllimited="true" ctrlrange="-10 10"/>
            <default class="arm_link">
              <geom type="capsule" rgba="0.8 0.2 0.1 1" density="1500"/>
              <joint axis="0 1 0" range="-90 90"/>
              <default class="forearm">
                <joint range="-120 120" damping="0.4"/>
              </default>
            </default>
          </default>
          <asset>
            <mesh name="hand_mesh" file="hand.stl" scale="0.001 0.001 0.001"/>
            <material name="steel" rgba="0.75 0.78 0.82 1.0" specular="0.6" shininess="0.8"/>
          </asset>
          <worldbody>
            <body name="base" pos="0 0 0">
              <geom name="pedestal" type="box" size="0.1 0.1 0.05" material="steel"/>
              <site name="base_anchor" pos="0.05 0 0.05" size="0.01"/>
              <body name="upper_arm" pos="0 0 0.05" childclass="arm_link">
                <joint name="shoulder" type="hinge" ref="15"/>
                <geom name="upper_cap" fromto="0 0 0 0.4 0 0" size="0.03"/>
                <geom name="elbow_pulley" type="cylinder" pos="0.4 0 0" size="0.025 0.02"/>
                <site name="upper_mid" pos="0.2 0 0.03"/>
                <body name="lower_arm" pos="0.4 0 0" childclass="forearm">
                  <joint name="elbow" type="hinge"/>
                  <geom name="lower_cap" fromto="0 0 0 0.3 0 0" size="0.025"/>
                  <geom name="ee_mesh" type="mesh" mesh="hand_mesh" pos="0.3 0 0"/>
                  <site name="tip_site" pos="0.3 0 0"/>
                </body>
              </body>
            </body>
          </worldbody>
          <tendon>
            <spatial name="biceps" stiffness="500" damping="5" springlength="0.6" width="0.005">
              <site site="base_anchor"/>
              <pulley divisor="2"/>
              <geom geom="elbow_pulley" sidesite="upper_mid"/>
              <site site="tip_site"/>
            </spatial>
            <fixed name="coupled_flex" stiffness="20" damping="0.5" range="-1.0 1.0">
              <joint joint="shoulder" coef="1.0"/>
              <joint joint="elbow" coef="-0.5"/>
            </fixed>
          </tendon>
          <actuator>
            <position name="shoulder_pos" joint="shoulder" kp="120" kv="8"/>
            <velocity name="elbow_vel" joint="elbow" kv="15" forcerange="-40 40"/>
            <general name="biceps_act" tendon="biceps" gear="2.0" gainprm="50" biasprm="0 -50 0"/>
          </actuator>
          <equality>
            <joint name="mimic_elbow" joint1="elbow" joint2="shoulder" polycoef="0.0 0.5 0.0 0.0 0.0"/>
            <connect name="tip_pin" body1="lower_arm" body2="base" anchor="0.3 0 0"/>
            <weld name="base_weld" body1="base" active="false"/>
          </equality>
        </mujoco>
        "#;

        let model = import_mjcf_str(xml).expect("2-link arm parse failed");

        // Asset resolution with meshdir & material fallback.
        let mesh = model.assets.meshes.get("hand_mesh").expect("missing mesh asset");
        assert_eq!(mesh.resolved_file, "meshes/hand.stl");
        approx(mesh.scale[0], 0.001, 1e-12);
        let base = model.find_body("base").expect("missing base");
        approx(base.geoms[0].rgba[0], 0.75, 1e-12);

        // Nested <default> + childclass inheritance check.
        let upper = model.find_body("upper_arm").expect("missing upper_arm");
        let lower = model.find_body("lower_arm").expect("missing lower_arm");
        assert_eq!(upper.geoms[0].geom_type, MjcfGeomType::Capsule);
        approx(upper.geoms[0].density, 1500.0, 1e-12);
        assert_eq!(upper.geoms[0].condim, 4); // inherited from root <default>
        approx(upper.joints[0].damping, 0.25, 1e-12);
        approx(upper.joints[0].stiffness, 1.5, 1e-12);
        approx(upper.joints[0].ref_pos, 15.0_f64.to_radians(), 1e-12);
        approx(upper.joints[0].range.unwrap()[1], 90.0_f64.to_radians(), 1e-12);

        // Forearm class overrides damping & range while keeping arm_link axis & root stiffness.
        approx(lower.joints[0].damping, 0.4, 1e-12);
        approx(lower.joints[0].stiffness, 1.5, 1e-12);
        approx(lower.joints[0].axis[1], 1.0, 1e-12);
        approx(lower.joints[0].range.unwrap()[1], 120.0_f64.to_radians(), 1e-12);

        // Verify `fromto="0 0 0 0.4 0 0"` capsule geometry & quaternion (+Z rotated to +X).
        let cap = &upper.geoms[0];
        approx(cap.pos[0], 0.2, 1e-12);
        approx(cap.pos[1], 0.0, 1e-12);
        approx(cap.pos[2], 0.0, 1e-12);
        approx(cap.size[0], 0.03, 1e-12);
        approx(cap.size[1], 0.2, 1e-12);
        let cap_tf = Transform3D { pos: cap.pos, quat: cap.quat };
        let z_dir = cap_tf.rotate_dir([0.0, 0.0, 1.0]);
        approx(z_dir[0], 1.0, 1e-12);
        approx(z_dir[1], 0.0, 1e-12);
        approx(z_dir[2], 0.0, 1e-12);

        // Verify exact capsule volume & mass on lower_arm (mesh has zero synthesized mass).
        let r = 0.025_f64;
        let h = 0.15_f64;
        let v_cap = 2.0 * PI * r * r * h + (4.0 / 3.0) * PI * r * r * r;
        let m_expected = 1500.0 * v_cap;
        approx(lower.computed_inertial.mass, m_expected, 1e-10);
        // Capsule is aligned with body +X, so Ixx is axial inertia and Iyy == Izz are transverse.
        let v_cyl = 2.0 * PI * r * r * h;
        let v_sph = (4.0 / 3.0) * PI * r * r * r;
        let mc = m_expected * v_cyl / v_cap;
        let ms = m_expected * v_sph / v_cap;
        let i_axial = 0.5 * mc * r * r + 0.4 * ms * r * r;
        let i_perp = mc * (0.25 * r * r + h * h / 3.0) + ms * (0.4 * r * r + 0.75 * h * r + h * h);
        approx(lower.computed_inertial.inertia_tensor[0][0], i_axial, 1e-10);
        approx(lower.computed_inertial.inertia_tensor[1][1], i_perp, 1e-10);
        approx(lower.computed_inertial.inertia_tensor[2][2], i_perp, 1e-10);

        // Tendons.
        assert_eq!(model.tendons.len(), 2);
        match &model.tendons[0] {
            MjcfTendon::Spatial { name, waypoints, stiffness, springlength, .. } => {
                assert_eq!(name, "biceps");
                assert_eq!(waypoints.len(), 4);
                approx(*stiffness, 500.0, 1e-12);
                assert_eq!(*springlength, Some([0.6, 0.6]));
            }
            _ => panic!("expected spatial tendon"),
        }
        match &model.tendons[1] {
            MjcfTendon::Fixed { name, joints, limited, .. } => {
                assert_eq!(name, "coupled_flex");
                assert_eq!(joints.len(), 2);
                approx(joints[1].coef, -0.5, 1e-12);
                assert!(*limited);
            }
            _ => panic!("expected fixed tendon"),
        }

        // Actuators inherit ctrllimited/ctrlrange from <default><general>.
        assert_eq!(model.actuators.len(), 3);
        assert!(model.actuators[0].ctrl_limited);
        assert_eq!(model.actuators[0].ctrl_range, Some([-10.0, 10.0]));
        assert_eq!(model.actuators[0].kp, Some(120.0));
        assert_eq!(model.actuators[0].kv, Some(8.0));
        assert_eq!(model.actuators[1].kind, MjcfActuatorKind::Velocity);
        assert_eq!(model.actuators[2].target, MjcfActuatorTarget::Tendon("biceps".into()));

        // Equalities & assembly conversion.
        assert_eq!(model.equalities.len(), 3);
        let asm = mjcf_to_assembly(&model);
        // base (fixed), upper_arm, lower_arm.
        assert_eq!(asm.instances.len(), 3);
        assert!(asm.instances[0].fixed);
        assert!(!asm.instances[1].fixed);
        // 2 hinge joints + 1 mimic gear + 1 active connect spherical (inactive weld skipped).
        assert_eq!(asm.joints.len(), 4);
        assert!(asm.joints.iter().any(|j| matches!(j.kind, JointKind::Gear { ratio, .. } if (ratio - 0.5).abs() < 1e-12)));
        assert!(asm.joints.iter().any(|j| j.id == "tip_pin" && j.kind == JointKind::Spherical));
        // shoulder has Position motor -> Angle mode; elbow has Velocity motor -> Speed mode.
        let j_sh = asm.joints.iter().find(|j| j.id == "shoulder").unwrap();
        assert_eq!(j_sh.motor.as_ref().unwrap().mode, "Angle");
        let j_el = asm.joints.iter().find(|j| j.id == "elbow").unwrap();
        assert_eq!(j_el.motor.as_ref().unwrap().mode, "Speed");
    }

    #[test]
    fn orientation_encodings_and_parallel_axis_inertia() {
        let xml = r#"
        <mujoco model="orient_and_inertia">
          <compiler angle="degree" eulerseq="XYZ"/>
          <worldbody>
            <body name="b_euler" euler="90 0 0">
              <inertial pos="0 0 0" quat="0.7071067811865476 0 0 0.7071067811865476" mass="2.0" diaginertia="1.0 3.0 5.0"/>
            </body>
            <body name="b_aa" axisangle="0 0 1 90"/>
            <body name="b_xy" xyaxes="0 1 0 -1 0 0"/>
            <body name="b_z" zaxis="0 1 0"/>
            <body name="b_two_spheres">
              <geom type="sphere" pos="0 0 1" size="0.1" mass="1.0"/>
              <geom type="sphere" pos="0 0 -1" size="0.1" mass="1.0"/>
            </body>
          </worldbody>
        </mujoco>
        "#;

        let m = import_mjcf_str(xml).expect("orient test parse failed");

        // b_euler: +90° about X maps +Y -> +Z.
        let b_euler = m.find_body("b_euler").unwrap();
        let tf_e = Transform3D { pos: [0.0; 3], quat: b_euler.quat };
        let y_rot = tf_e.rotate_dir([0.0, 1.0, 0.0]);
        approx(y_rot[2], 1.0, 1e-12);

        // diaginertia [1, 3, 5] rotated by +90° about Z swaps Ixx and Iyy -> [3, 1, 5].
        approx(b_euler.computed_inertial.inertia_tensor[0][0], 3.0, 1e-10);
        approx(b_euler.computed_inertial.inertia_tensor[1][1], 1.0, 1e-10);
        approx(b_euler.computed_inertial.inertia_tensor[2][2], 5.0, 1e-10);

        // b_aa and b_xy both rotate +90° about Z: +X -> +Y.
        for bname in ["b_aa", "b_xy"] {
            let b = m.find_body(bname).unwrap();
            let tf = Transform3D { pos: [0.0; 3], quat: b.quat };
            let x_rot = tf.rotate_dir([1.0, 0.0, 0.0]);
            approx(x_rot[0], 0.0, 1e-12);
            approx(x_rot[1], 1.0, 1e-12);
        }

        // b_z maps +Z -> +Y.
        let b_z = m.find_body("b_z").unwrap();
        let tf_z = Transform3D { pos: [0.0; 3], quat: b_z.quat };
        let z_rot = tf_z.rotate_dir([0.0, 0.0, 1.0]);
        approx(z_rot[1], 1.0, 1e-12);

        // Two unit-mass spheres (r=0.1) at z = ±1: M = 2, CoM = 0,
        // Ixx = Iyy = 2*(0.4*0.1^2 + 1*1^2) = 2.008, Izz = 2*(0.4*0.1^2) = 0.008.
        let b_sp = m.find_body("b_two_spheres").unwrap();
        approx(b_sp.computed_inertial.mass, 2.0, 1e-12);
        approx(b_sp.computed_inertial.pos[2], 0.0, 1e-12);
        approx(b_sp.computed_inertial.inertia_tensor[0][0], 2.008, 1e-12);
        approx(b_sp.computed_inertial.inertia_tensor[1][1], 2.008, 1e-12);
        approx(b_sp.computed_inertial.inertia_tensor[2][2], 0.008, 1e-12);
    }

    #[test]
    fn global_coordinates_freejoint_and_compound_joints() {
        let xml = r#"
        <mujoco model="global_and_compound">
          <compiler angle="radian" coordinate="global"/>
          <worldbody>
            <body name="free_box" pos="1 2 3">
              <freejoint name="root_free"/>
              <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
            </body>
            <body name="parent_b" pos="1 0 0">
              <body name="cyl_child" pos="1.5 0 0">
                <joint name="s1" type="slide" pos="1.5 0 0" axis="0 0 1"/>
                <joint name="h1" type="hinge" pos="1.5 0 0" axis="0 0 1"/>
                <geom type="ellipsoid" pos="1.5 0 0" size="0.1 0.05 0.05" mass="0.5"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        "#;

        let m = import_mjcf_str(xml).expect("global parse failed");
        let child = m.find_body("cyl_child").unwrap();
        // Local offset relative to parent_b at (1,0,0) is (0.5, 0, 0).
        approx(child.pos[0], 0.5, 1e-12);
        approx(child.geoms[0].pos[0], 0.0, 1e-12);
        approx(child.joints[0].pos[0], 0.0, 1e-12);

        let asm = mjcf_to_assembly(&m);
        let cyl_j = asm.joints.iter().find(|j| j.part_b == "cyl_child").unwrap();
        assert_eq!(cyl_j.kind, JointKind::Cylindrical);
        approx(cyl_j.frame_origin[0], 1.5, 1e-12);

        let free_j = asm.joints.iter().find(|j| j.part_b == "free_box").unwrap();
        assert_eq!(
            free_j.kind,
            JointKind::Generic6Dof { lock_t: [false; 3], lock_r: [false; 3] }
        );
    }

    #[test]
    fn rejects_non_mjcf_xml() {
        let urdf = r#"<robot name="r"><link name="base"/></robot>"#;
        assert!(!is_mjcf_xml(urdf));
        assert!(import_mjcf_str(urdf).is_err());
    }

    #[test]
    fn freejoint_skips_default_joint_and_conflicting_spatial_keys_clear() {
        let xml = r#"
        <mujoco model="defaults_and_free">
          <compiler angle="degree"/>
          <default>
            <joint limited="true" range="-30 30" damping="2.5" stiffness="10.0" armature="0.2" frictionloss="0.5"/>
            <geom quat="1 0 0 0" fromto="0 0 0 0 0 1"/>
            <default class="euler_cls">
              <geom euler="0 90 0" pos="0.5 0 0"/>
            </default>
          </default>
          <worldbody>
            <body name="floating" pos="0 0 1">
              <freejoint name="root_free"/>
              <geom class="euler_cls" type="box" size="0.1 0.1 0.1" mass="1.0"/>
            </body>
            <body name="floating_typed" pos="1 0 1">
              <joint name="typed_free" type="free"/>
              <geom class="euler_cls" type="capsule" fromto="0 0 0 0.6 0 0" size="0.02"/>
            </body>
            <body name="actuated_universal" pos="0 1 1">
              <joint name="u1" type="hinge" axis="1 0 0"/>
              <joint name="u2" type="hinge" axis="0 1 0"/>
              <inertial pos="0.1 0 0" mass="2.0" fullinertia="0.05 0.06 0.07 0.002 -0.001 0.003"/>
            </body>
          </worldbody>
          <actuator>
            <motor name="m_u1" joint="u1" gear="1"/>
          </actuator>
        </mujoco>
        "#;

        let m = import_mjcf_str(xml).expect("parse defaults_and_free");
        for bname in ["floating", "floating_typed"] {
            let b = m.find_body(bname).unwrap();
            let j = &b.joints[0];
            assert_eq!(j.joint_type, MjcfJointType::Free);
            assert!(!j.limited);
            assert!(j.range.is_none());
            approx(j.damping, 0.0, 1e-12);
            approx(j.stiffness, 0.0, 1e-12);
            approx(j.armature, 0.0, 1e-12);
            approx(j.frictionloss, 0.0, 1e-12);
        }

        // `euler_cls` cleared inherited `quat` and `fromto`, so geom uses `pos=(0.5,0,0)` and `euler=(0,90,0)` (+Z -> +X).
        let g0 = &m.find_body("floating").unwrap().geoms[0];
        assert!(g0.fromto.is_none());
        approx(g0.pos[0], 0.5, 1e-12);
        let z_rot = Transform3D { pos: [0.0; 3], quat: g0.quat }.rotate_dir([0.0, 0.0, 1.0]);
        approx(z_rot[0], 1.0, 1e-12);

        // Concrete `fromto` cleared inherited `pos` and `euler`.
        let g1 = &m.find_body("floating_typed").unwrap().geoms[0];
        assert!(g1.fromto.is_some());
        approx(g1.pos[0], 0.3, 1e-12);

        // Actuated/limited multi-joint body must NOT collapse into Universal; off-diagonal inertia params emitted.
        let asm = mjcf_to_assembly(&m);
        assert!(asm.joints.iter().any(|j| j.id == "u1" && j.kind == JointKind::Revolute));
        assert!(asm.joints.iter().any(|j| j.id == "u2" && j.kind == JointKind::Revolute));
        let p_u = asm.parts.iter().find(|p| p.id == "actuated_universal").unwrap();
        let ixy = p_u.parameters.get("mjcf_ixy").expect("mjcf_ixy");
        let ixz = p_u.parameters.get("mjcf_ixz").expect("mjcf_ixz");
        let iyz = p_u.parameters.get("mjcf_iyz").expect("mjcf_iyz");
        approx(ixy.value, 0.002, 1e-12);
        approx(ixz.value, -0.001, 1e-12);
        approx(iyz.value, 0.003, 1e-12);
    }
}
