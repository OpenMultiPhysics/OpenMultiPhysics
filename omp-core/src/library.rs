//! Component library ("templates"): every component type that can be placed on the model
//! map, with its interfaces, attributes and the Chrono object(s) it maps to.
//!
//! The library is organised by dimension (0D, 1D, 2D, 3D) and, inside each dimension, by
//! category: rigid bodies, flexible bodies, connections, boundary conditions and additional
//! analyses (plus Chrono::Vehicle systems). Objects never carry their own boundary
//! conditions or loads: those come from boundary-condition components wired to them.

use crate::assemble::{PERI_MATERIALS, bc_params, connector_params};
use crate::model::{Component, FnSpec, Value};
use std::sync::OnceLock;

pub(crate) use crate::comp_def::location_params;
pub use crate::comp_def::*;

impl ParamDef {
    /// Whether this attribute applies, given the component's other attributes.
    pub fn visible(&self, comp: &Component) -> bool {
        self.visible_in(comp, None)
    }

    /// Whether this attribute applies, given the component's other attributes and the study
    /// (conditions on the pseudo attribute "@study", e.g. harmonic amplitudes in a frequency-domain
    /// study instead of time histories). An attribute that does not apply itself counts with its
    /// default value in the conditions of the attributes depending on it.
    pub fn visible_in(&self, comp: &Component, study: Option<crate::model::StudyKind>) -> bool {
        self.visible_in_cases(comp, study, None)
    }

    /// Like [`ParamDef::visible_in`], but resolves parameterized dropdown conditions (`Value::Param`)
    /// against `cases`: if any active case selects an option matching the condition (or the parameter
    /// is not yet defined), the dependent attribute is considered visible.
    pub fn visible_in_cases(
        &self,
        comp: &Component,
        study: Option<crate::model::StudyKind>,
        cases: Option<&crate::model::CaseSetup>,
    ) -> bool {
        let test = |c: &Option<(&'static str, &'static [&'static str])>| -> bool {
            match c {
                None => true,
                Some(("@study", vals)) => study.is_none_or(|s| vals.contains(&s.key())),
                Some((k, vals)) => {
                    let pd = def(&comp.kind).and_then(|d| d.param(k)).filter(|p| p.key != self.key);
                    let applies = pd.is_none_or(|p| p.visible_in_cases(comp, study, cases));
                    let v = if applies {
                        comp.params.get(*k).cloned().or_else(|| pd.map(|p| p.default.clone()))
                    } else {
                        pd.map(|p| p.default.clone())
                    };
                    match v {
                        Some(Value::Choice(s)) | Some(Value::Text(s)) => vals.iter().any(|x| *x == s),
                        Some(Value::Bool(b)) => {
                            let s = b.to_string();
                            vals.iter().any(|x| *x == s)
                        }
                        Some(Value::Param(pname)) if pd.is_some_and(|p| p.kind.is_choice()) => {
                            let Some(cs) = cases else {
                                return true;
                            };
                            let Some(cp) = cs.choice_params.iter().find(|cp| cp.name == pname.trim()) else {
                                return true;
                            };
                            let active: Vec<usize> =
                                cs.cases.iter().enumerate().filter(|(_, c)| c.active).map(|(i, _)| i).collect();
                            let indices: Vec<usize> =
                                if active.is_empty() { (0..cp.values.len()).collect() } else { active };
                            indices.iter().any(|&ci| {
                                cp.values
                                    .get(ci)
                                    .or_else(|| cp.values.last())
                                    .is_some_and(|s| vals.iter().any(|x| *x == s))
                            })
                        }
                        Some(other) => {
                            let s = other.display();
                            vals.iter().any(|x| *x == s)
                        }
                        None => vals.iter().any(|x| x.is_empty()),
                    }
                }
            }
        };
        test(&self.show) && test(&self.show2) && self.show_extra.iter().all(|c| test(&Some(*c)))
    }
}

fn phase_param() -> ParamDef {
    num("phase", "Phase", "Main", "deg", 0.0)
        .when("@study", FREQ_STUDY)
        .help("phase of the harmonic load in the frequency-domain study: A·cos(ωt + φ)")
}

fn joint(
    kind: &'static str,
    name: &'static str,
    icon: &'static str,
    chrono: &'static str,
    desc: &'static str,
    axis: bool,
    extra: Vec<ParamDef>,
) -> CompDef {
    let mut params = location_params(axis, [0.0, 0.0, 1.0]);
    params.extend(extra);
    CompDef {
        kind,
        name,
        dim: Dim::D3,
        cat: Cat::Connection,
        also: &[Dim::D1, Dim::D2],
        icon,
        chrono,
        description: desc,
        interfaces: vec![
            interface("A", Domain::Mech, false, Side::Left),
            interface("B", Domain::Mech, false, Side::Right),
        ],
        params,
    }
}

/// Further Chrono core classes: lock-formulation links, driveline motors, particle clouds and
/// inertia loads. (ChFeeder needs NSC contact: the model check asks for it.)
fn more_chrono() -> Vec<CompDef> {
    use Domain::*;
    use Side::*;
    vec![
        {
            let mut d = joint(
                "joint_brake",
                "Joint Brake",
                "⊜",
                "ChLinkLockBrake",
                "Revolute joint with a friction brake. The braking torque Tmax·command(t) opposes the relative rotation, and a sticking coefficient above 1 locks the joint at rest.",
                true,
                connector_params::JointBrakeParams::param_defs(),
            );
            d.interfaces.push(interface("heat", Heat, false, Bottom));
            d
        },
        joint(
            "clearance_joint",
            "Revolute Joint with Clearance",
            "◎",
            "ChLinkLockClearance",
            "Revolute joint whose pin moves inside the hole within a radial clearance, with contact friction and restitution at the hole wall.",
            true,
            connector_params::ClearanceJointParams::param_defs(),
        ),
        CompDef {
            kind: "lin_actuator",
            name: "Linear Actuator (lock)",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "⇼",
            chrono: "ChLinkLockLinActuator",
            description: "Imposes the distance between a point on A and a point on B: d(t) = offset + f(t). Rotations about the points stay free.",
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: {
                let mut p = two_point([0.0, 0.0, 0.5]);
                p.extend(connector_params::LinActuatorParams::param_defs());
                p
            },
        },
        CompDef {
            kind: "point_spline",
            name: "Point on Spline",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "∿",
            chrono: "ChLinkLockPointSpline",
            description: "Constrains a point of part A to slide along a spline curve fixed to part B (cam or guide track).",
            interfaces: vec![interface("A (follower)", Mech, false, Left), interface("B (curve)", Mech, false, Right)],
            params: connector_params::PointSplineParams::param_defs(),
        },
        CompDef {
            kind: "trajectory",
            name: "Trajectory Joint",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "⤳",
            chrono: "ChLinkLockTrajectory",
            description: "Moves a point of part A along a spline curve on part B following a time law s(t), where the curve parameter runs from 0 to 1.",
            interfaces: vec![interface("A (follower)", Mech, false, Left), interface("B (curve)", Mech, false, Right)],
            params: connector_params::TrajectoryParams::param_defs(),
        },
        CompDef {
            kind: "motor_driveline",
            name: "Rotary Motor (driveline)",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[Dim::D0],
            icon: "Ⓜ",
            chrono: "ChLinkMotorRotationDriveline",
            description: "Revolute joint whose rotor and stator couple to 1D shafts. Build the drive (engines, gears, clutches, torsion springs) in the 0D power-train domain and wire it to the shaft interfaces.",
            interfaces: vec![interface("rotor", Mech, false, Left), interface("stator", Mech, false, Right), interface("rotor shaft", Shaft, false, Top), interface("stator shaft", Shaft, false, Bottom)],
            params: location_params(true, [0.0, 0.0, 1.0]),
        },
        CompDef {
            kind: "motor_driveline_lin",
            name: "Linear Motor (driveline)",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[Dim::D0],
            icon: "Ⓛ",
            chrono: "ChLinkMotorLinearDriveline",
            description: "Prismatic joint whose slider and guide couple to 1D shafts. The translational shafts carry forces, and the rotational shaft carries the reaction torque.",
            interfaces: vec![
                interface("slider", Mech, false, Left),
                interface("guide", Mech, false, Right),
                interface("slider shaft", Shaft, false, Top),
                interface("guide shaft", Shaft, false, Bottom),
                interface("guide rot. shaft", Shaft, false, Bottom),
            ],
            params: location_params(true, [1.0, 0.0, 0.0]),
        },
        CompDef {
            kind: "feeder",
            name: "Vibratory Feeder",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "≋",
            chrono: "ChFeeder",
            description: "Turns a fixed body into a vibratory feeder. Objects touching it move as if its surface vibrated with the given velocity amplitudes, while the body itself stays still. Needs non-smooth contact (NSC) in Run Setup.",
            interfaces: vec![interface("body", Mech, false, Left)],
            params: connector_params::FeederParams::param_defs(),
        },
        CompDef {
            kind: "particle_cloud",
            name: "Particle Cloud",
            dim: Dim::D3,
            cat: Cat::Rigid,
            also: &[],
            icon: "⁘",
            chrono: "ChParticleCloud",
            description: "Many identical spherical particles (granular material) simulated efficiently as one group. They collide with each other and with contact-enabled bodies and floors. Wire 'domain' to a CFD Fluid Domain to couple the particles to the fluid flow (Schiller–Naumann drag, buoyancy, and optional two-way reaction).",
            interfaces: vec![interface("domain", Domain::Fluid, false, Side::Top)],
            params: vec![
                int("n", "Number of particles", "Main", 200),
                num("radius", "Particle radius", "Main", "m", 0.01),
                num("density", "Density", "Main", "kg/m³", 2500.0),
                num("friction", "Friction coefficient", "Contact", "-", 0.4),
                num("young", "Contact stiffness (Young's modulus)", "Contact", "Pa", 1e7),
                num("rolling_friction", "Rolling friction coefficient", "Contact", "m", 0.0).help(ROLLING_HELP),
                num("spinning_friction", "Spinning friction coefficient", "Contact", "m", 0.0).help(SPINNING_HELP),
                int("seed", "Random seed", "Main", 1),
                boolean("cfd_buoyancy", "Fluid buoyancy (when wired to CFD)", "CFD", true),
                boolean("cfd_two_way", "Two-way fluid coupling (momentum feedback)", "CFD", false),
            ],
        },
        CompDef {
            kind: "granular",
            name: "Granular Material",
            dim: Dim::D3,
            cat: Cat::Rigid,
            also: &[],
            icon: "⠿",
            chrono: "ChBody (spheres) · ChSystemMulticore",
            description: "A bed of identical rigid spheres generated on a lattice in a box, optionally inside a walled bin. Each sphere is its own rigid body. Run large granular models with Multicore in Run Setup, which adds parallel collision detection.",
            interfaces: vec![],
            params: vec![
                num("radius", "Sphere radius", "Main", "m", 0.02),
                int("layers", "Max. number of layers", "Main", 8).help("caps the number of layers (0: as many as fit in the fill volume)"),
                num("density", "Density", "Main", "kg/m³", 2000.0),
                num("friction", "Friction coefficient", "Contact", "-", 0.4),
                num("restitution", "Restitution", "Contact", "-", 0.1),
                num("young", "Contact stiffness (Young's modulus)", "Contact", "Pa", 2e6),
                num("rolling_friction", "Rolling friction coefficient", "Contact", "m", 0.0).help(ROLLING_HELP),
                num("spinning_friction", "Spinning friction coefficient", "Contact", "m", 0.0).help(SPINNING_HELP),
                boolean("bin", "Walled bin", "Container", true).help("adds a fixed floor and four walls around the fill volume"),
                num("bin_height", "Wall height", "Container", "m", 0.5).when("bin", &["true"]).help("Height [m] of the four surrounding bin walls above the floor (clamped to at least the fill-volume height when Walled bin is enabled)."),
                int("seed", "Random seed", "Main", 1).help("seed of the small random offsets that break the lattice symmetry"),
            ],
        },
        CompDef {
            kind: "slope_clamp",
            name: "Slope Clamp (ANCF nodes)",
            dim: Dim::D1,
            cat: Cat::Boundary,
            also: &[Dim::D2],
            icon: "⊾",
            chrono: "ChLinkNodeSlopeFrame",
            description: "Constrains the slope (gradient direction, xyzD) of absolute nodal coordinate formulation (ANCF) cable, beam and shell nodes to a body or ground. With a Fixed Support it makes a clamped ANCF end; alone it keeps the direction but lets the node move.",
            interfaces: vec![interface("to", Mech, false, Left), interface("frame", Mech, false, Right)],
            params: connector_params::SlopeClampParams::param_defs(),
        },
        CompDef {
            kind: "node_face_tie",
            name: "Node-to-Face Tie",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[Dim::D2],
            icon: "⧈",
            chrono: "ChLinkNodeFace",
            description: "Ties every node of one FE connection area to the nearest triangle of another part's connection area. Use it to glue non-matching meshes, such as a shell on a solid or two solids with different mesh sizes. It also ties two thermo-elastic (multiphysics) solid parts, for example the layers of a bimetal strip; then both areas must belong to multiphysics parts. Do not also support the tied nodes along the same axes as the face they are tied to (the constraints would be redundant).",
            interfaces: vec![interface("nodes", Mech, false, Left), interface("faces", Mech, false, Right)],
            params: connector_params::NodeFaceTieParams::param_defs(),
        },
        CompDef {
            kind: "fe_cyclic_tie",
            name: "Cyclic Symmetry Tie",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "↻",
            chrono: "OmpFeaCyclicTie / OmpMpCyclicTie (3× ChConstraintTwoGeneric, C_q = [-R, +I])",
            description: "Connects matching sector faces ('master', 'slave') of a 3D FE solid separated by rotation 'angle_deg' about 'axis' through 'origin'. Matches nodes by rotating master coordinates onto the slave face within 'tol' and enforces u_slave = R(axis, angle_deg) · u_master across Static, Modal, Frequency, and Transient studies (shared centerline nodes are pinned radially while keeping axial motion free).",
            interfaces: vec![interface("master", Mech, false, Left), interface("slave", Mech, false, Right)],
            params: connector_params::FeCyclicTieParams::param_defs(),
        },
        CompDef {
            kind: "fe_rbe3",
            name: "Distributing Coupling (RBE3)",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[Dim::D2],
            icon: "⋔",
            chrono: "ChLinkNodeSetFrame",
            description: "Couples a face or connection area of an FE part (translational nodes: corotational / ANCF solids) to a reference body without stiffening it: the body follows the mean motion of the nodes, and a force F and moment M on it are distributed as f_i = (F + (J⁻¹M) × r_i)/n. Use it instead of a rigid attachment to introduce loads, joints or bolts into a face that must stay free to deform.",
            interfaces: vec![interface("nodes", Mech, false, Left), interface("ref", Mech, false, Right)],
            params: vec![],
        },
        CompDef {
            kind: "fe_rbe2",
            name: "Rigid Coupling (RBE2)",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[Dim::D2],
            icon: "⊛",
            chrono: "ChLinkNodeSetFrameRigid",
            description: "Couples a face, edge or connection area of an FE part rigidly to a reference body: the nodes move with the body as points of it (translational nodes in position, beam / shell nodes also in rotation), so the face cannot deform. Use it for stiff load introductions, bolt spiders and rigid attachments; use RBE3 when the face must stay free to deform. Channels: reaction forces and moments on the reference body.",
            interfaces: vec![interface("nodes", Mech, false, Left), interface("ref", Mech, false, Right)],
            params: connector_params::FeRbe2Params::param_defs(),
        },
        CompDef {
            kind: "bolt_pretension",
            name: "Bolt Pretension",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "⊸",
            chrono: "2 × ChLinkNodeSetFrame + ChLinkMotorLinearForce → ChLinkMotorLinearPosition",
            description: "Pretension section of a solid bolt cut in two parts: the two cut faces are coupled by RBE3 to reference points, pulled together with the pretension force until the lock time, then held at the reached length (joint diagram: F_bolt = F_pre + Φ F_ext). Transient studies.",
            interfaces: vec![interface("a", Mech, false, Left), interface("b", Mech, false, Right)],
            params: connector_params::BoltPretensionParams::param_defs(),
        },
        CompDef {
            kind: "beam_sleeve",
            name: "Beam Sleeve (sliding outlet)",
            dim: Dim::D1,
            cat: Cat::Connection,
            also: &[Dim::D3],
            icon: "⊸",
            chrono: "ChLinkBeamIGAFrame",
            description: "An isogeometric analysis (IGA) beam slides through a body frame, with the outlet along the body's X axis. Use it for a cable fed through a guide or a drill string through a rotary table. The beam keeps its contact point on the outlet axis.",
            interfaces: vec![interface("beam", Mech, false, Left), interface("body", Mech, false, Right)],
            params: connector_params::BeamSleeveParams::param_defs(),
        },
        CompDef {
            kind: "peri_solid",
            name: "Peridynamic Solid / Liquid",
            dim: Dim::D3,
            cat: Cat::Flexible,
            also: &[],
            icon: "⁙",
            chrono: "Chrono::Peridynamics: ChPeridynamics, ChMatterPeri*",
            description: "Meshless continuum of particles bonded to their neighbours within a horizon. It models elastic solids that crack and fragment when bonds exceed their critical stretch, springy media, or liquids. Boundary particles collide with bodies, floors and FE parts. Wire a Fixed Support to the region interface to clamp the particles inside the region box.",
            interfaces: vec![interface("region", Mech, true, Left)],
            params: {
                let peri_mats: &'static [&'static str] = PERI_MATERIALS;
                let elastic: &'static [&'static str] = &["Bond-based (ChMatterPeriBB)", "Bond-based implicit (ChMatterPeriBBimplicit)", "Linear elastic state-based (ChMatterPeriLinearElastic)"];
                let springs: &'static [&'static str] = &["Springs (ChMatterPeriSprings)", "Breakable springs (ChMatterPeriSpringsBreakable)"];
                let breakable: &'static [&'static str] = &["Bond-based (ChMatterPeriBB)", "Bond-based implicit (ChMatterPeriBBimplicit)", "Breakable springs (ChMatterPeriSpringsBreakable)"];
                vec![
                    choice("material", "Material model", "Material", peri_mats, "Bond-based (ChMatterPeriBB)"),
                    num("E", "Young's modulus", "Material", "Pa", 45e6).when("material", elastic).help("Young's modulus E [Pa] of the elastic peridynamic solid (sets the bond micromodulus or state-based elastic moduli)."),
                    num("nu", "Poisson ratio", "Material", "-", 0.25).when("material", &["Linear elastic state-based (ChMatterPeriLinearElastic)"]).help("Poisson's ratio ν [-] in [0, 0.5) for the state-based linear elastic model (bond-based peridynamics fixes ν = 1/4)."),
                    num("damping", "Damping (Rayleigh β)", "Material", "s", 1e-4).when("material", elastic),
                    num("max_stretch", "Critical bond stretch (0: unbreakable)", "Material", "-", 0.0).when("material", breakable).help("relative elongation at which a bond breaks, causing cracks and fragmentation"),
                    num("k", "Bond stiffness", "Material", "N/m", 100.0).when("material", springs).help("Spring stiffness k [N/m] of each peridynamic bond for the Springs and Breakable springs models."),
                    num("r", "Bond damping", "Material", "N·s/m", 10.0).when("material", springs).help("Viscous damping coefficient r [N·s/m] of each peridynamic bond for the Springs and Breakable springs models."),
                    num("viscosity", "Viscosity", "Material", "Pa·s", 0.01).when("material", &["Liquid (ChMatterPeriLiquid)"]).help("Dynamic viscosity μ [Pa·s] of the peridynamic liquid model (ChMatterPeriLiquid)."),
                    num("pstiff", "Pressure stiffness", "Material", "m²/s²", 2500.0).when("material", &["Liquid (ChMatterPeriLiquid)"]).help("Pressure stiffness k [m²/s²] of the weakly compressible liquid EOS p = k·(ρ − ρ₀), equal to the squared artificial sound speed c² (keep c ≥ 10× max flow speed and Δt ≲ 0.4·spacing/c)."),
                    num("density", "Density", "Material", "kg/m³", 1000.0),
                    boolean("gravity", "Gravity (self weight)", "Material", true).help("The gravity of the Run Setup acts on the particles. Off: this solid or liquid is weightless."),
                    vec3("pos", "Position", "Placement", "m", [0.0; 3]).help("Initial position [m] of the peridynamic solid or liquid reference frame in absolute world coordinates."),
                    vec3("rot", "Orientation (Euler XYZ)", "Placement", "deg", [0.0; 3]).help("Initial orientation as Euler X-Y-Z angles [deg] applied in order about the fixed axes."),
                    num("spacing", "Particle spacing", "Discretization", "m", 0.2).help("lattice step h of the particles"),
                    num("horizon", "Horizon (× spacing)", "Discretization", "-", 1.6).help("bonds connect particles closer than horizon × spacing"),
                    num("collision", "Collision radius (× spacing)", "Discretization", "-", 0.4).help("radius of the contact spheres of the boundary particles"),
                    vec3("vel", "Initial velocity", "Initial state", "m/s", [0.0; 3]).help("Initial translational velocity [m/s] assigned to all particles at t = 0."),
                    num("friction", "Contact friction", "Contact", "-", 0.2).help("Coulomb friction coefficient μ [-] of the boundary particle contact spheres."),
                    num("young", "Contact stiffness (Young's modulus)", "Contact", "Pa", 1e7).help("Contact Young's modulus [Pa] of the SMC (Hertz) penalty contact model for boundary particles colliding with bodies and floors."),
                ]
            },
        },
        CompDef {
            kind: "added_inertia",
            name: "Added Inertia",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "⊕",
            chrono: "ChLoadBodyInertia",
            description: "Adds mass and inertia to the connected body without changing its geometry. Use it for payloads or fluid added mass in all directions.",
            interfaces: vec![interface("body", Mech, false, Left)],
            params: connector_params::AddedInertiaParams::param_defs(),
        },
        CompDef {
            kind: "hydro_added_mass",
            name: "Hydrodynamic Added Mass",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "≈",
            chrono: "ChLoadHydrodynamics",
            description: "Adds direction-dependent hydrodynamic mass to a floating or submerged body: a diagonal 6×6 block in surge, sway, heave, roll, pitch and yaw.",
            interfaces: vec![interface("body", Mech, false, Left)],
            params: connector_params::HydroAddedMassParams::param_defs(),
        },
    ]
}

fn two_point(default_b: [f64; 3]) -> Vec<ParamDef> {
    let mut p = connector_params::TwoPointParams::param_defs();
    if let Some(pb) = p.iter_mut().find(|d| d.key == "pb") {
        pb.default = Value::Vec3(default_b);
    }
    p
}

/// Help of the rolling / spinning friction coefficients of contact materials (ChContactMaterial::SetRollingFriction /
/// SetSpinningFriction; both are lengths).
const ROLLING_HELP: &str = "Rolling friction coefficient μ_r, a length (typical 1e-4 … 1e-3 m): the contact resists rolling with a torque of up to μ_r × normal force (a sphere rolling on a plane decelerates at 5·μ_r·g/(7·R)). 0 = off. A contact pair uses the smaller coefficient of its two surfaces, so both need a nonzero value.";
const SPINNING_HELP: &str = "Spinning friction coefficient μ_s, a length (typical 1e-4 … 1e-3 m): the contact resists relative rotation about the contact normal with a torque of up to μ_s × normal force. 0 = off. A contact pair uses the smaller coefficient of its two surfaces, so both need a nonzero value.";

fn build_library() -> Vec<CompDef> {
    use Domain::*;
    use Side::*;
    let shaft2 = |a: &str, b: &str| vec![interface(a, Shaft, false, Left), interface(b, Shaft, false, Right)];
    let mech1 = |n: &str| vec![interface(n, Mech, false, Right)];
    let mut v = vec![
        // ================================================================== 0D
        CompDef {
            kind: "shaft",
            name: "Shaft Inertia",
            dim: Dim::D0,
            cat: Cat::Rigid,
            also: &[],
            icon: "J",
            chrono: "ChShaft",
            description: "Rotational inertia with one rotational degree of freedom (1D power-train element).",
            interfaces: vec![interface("shaft", Shaft, true, Right)],
            params: vec![
                num("inertia", "Inertia", "Main", "kg·m²", 1.0).help("Polar moment of inertia"),
                num("angle0", "Initial angle", "Initial state", "rad", 0.0),
                num("speed0", "Initial speed", "Initial state", "rad/s", 0.0),
            ],
        },
        CompDef {
            kind: "shaft_ground",
            name: "Rotational Ground",
            dim: Dim::D0,
            cat: Cat::Boundary,
            also: &[],
            icon: "⏚",
            chrono: "ChShaft (fixed)",
            description: "Fixed rotational reference (housing, chassis). Unconnected shaft interfaces of couplings are grounded automatically.",
            interfaces: vec![interface("shaft", Shaft, true, Top)],
            params: vec![],
        },
        CompDef {
            kind: "torsion_spring",
            name: "Torsion Spring",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "⌇",
            chrono: "ChShaftsTorsionSpringDamper",
            description: "Torsional spring-damper between two shafts.",
            interfaces: shaft2("A", "B"),
            params: connector_params::TorsionSpringParams::param_defs(),
        },
        CompDef {
            kind: "elastic_gear",
            name: "Elastic Gear Pair",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "⚙",
            chrono: "ChShaftsElasticGear",
            description: "Compliant 1D gear pair parameterized by module, tooth counts, tooth form (spur, helical, herringbone, internal), profile shifts, backlash, and full flank microgeometry, with Weber–Banaschek geometry-based or manual mesh stiffness and optional tooth-pass TVMS/STE modulation.",
            interfaces: shaft2("A", "B"),
            params: connector_params::ElasticGearParams::param_defs(),
        },
        CompDef {
            kind: "gear",
            name: "Gear Pair",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "⚙",
            chrono: "ChShaftsGear",
            description: "Ideal 1D gear pair sized by physical module, tooth counts, tooth form (spur, helical, herringbone, external/internal), profile shifts, and flank microgeometry (or legacy speed ratio), with optional meshing efficiency loss and NVH post-analysis.",
            interfaces: vec![
                interface("in", Shaft, false, Left),
                interface("out", Shaft, false, Right),
                interface("heat", Heat, false, Bottom),
            ],
            params: connector_params::GearParams::param_defs(),
        },
        CompDef {
            kind: "gearbox",
            name: "Gearbox on Housing",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[Dim::D3],
            icon: "G",
            chrono: "ChShaftsGearbox / ChShaftsGearboxAngled",
            description: "Parallel or angled (bevel) gearbox whose reaction torque acts on a 3D housing body, sized by physical module, tooth counts, tooth form, profile shifts, and flank microgeometry (or legacy speed ratio), with optional mesh efficiency loss.",
            interfaces: vec![
                interface("in", Shaft, false, Left),
                interface("out", Shaft, false, Right),
                interface("housing", Mech, false, Bottom),
                interface("heat", Heat, false, Top),
            ],
            params: connector_params::GearboxParams::param_defs(),
        },
        CompDef {
            kind: "clutch",
            name: "Clutch",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "⊜",
            chrono: "ChShaftsClutch",
            description: "Friction clutch with a torque limit and a time-dependent engagement (modulation from 0 to 1).",
            interfaces: vec![
                interface("A", Shaft, false, Left),
                interface("B", Shaft, false, Right),
                interface("heat", Heat, false, Bottom),
            ],
            params: connector_params::ClutchBrakeParams::param_defs(),
        },
        CompDef {
            kind: "freewheel",
            name: "Freewheel",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "⟳",
            chrono: "ChShaftsFreewheel",
            description: "One-way clutch in ratcheting (with teeth) or jamming (sprag) mode.",
            interfaces: shaft2("A", "B"),
            params: connector_params::FreewheelParams::param_defs(),
        },
        CompDef {
            kind: "brake",
            name: "Brake",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "⊝",
            chrono: "ChShaftsClutch (to ground)",
            description: "Friction brake acting between the shaft and the ground.",
            interfaces: vec![interface("shaft", Shaft, false, Left), interface("heat", Heat, false, Bottom)],
            params: {
                let mut p = connector_params::ClutchBrakeParams::param_defs();
                for d in &mut p {
                    match d.key {
                        "tmax" => {
                            d.label = "Max. braking torque";
                            d.default = Value::Num(100.0);
                        }
                        "modulation" => {
                            d.label = "Brake command";
                            d.default = Value::Func(FnSpec::Step { t0: 1.0, y0: 0.0, t1: 1.2, y1: 1.0 });
                            d.help = "0 to 1";
                        }
                        "fade_t_ref" => {
                            d.help = "Reference temperature T_ref [K] at which nominal braking torque applies.";
                        }
                        _ => {}
                    }
                }
                p
            },
        },
        CompDef {
            kind: "motor_speed",
            name: "Speed Motor",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "ω",
            chrono: "ChShaftsMotorSpeed",
            description: "Imposes the relative speed between output and stator shafts.",
            interfaces: shaft2("out", "stator"),
            params: connector_params::MotorSpeedParams::param_defs(),
        },
        CompDef {
            kind: "motor_angle",
            name: "Angle Motor",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "θ",
            chrono: "ChShaftsMotorPosition",
            description: "Imposes the relative angle between output and stator shafts.",
            interfaces: shaft2("out", "stator"),
            params: connector_params::MotorAngleParams::param_defs(),
        },
        CompDef {
            kind: "torque_source",
            name: "Torque Source",
            dim: Dim::D0,
            cat: Cat::Boundary,
            also: &[],
            icon: "τ",
            chrono: "ChShaftsMotorLoad",
            description: "Applies a torque between output and stator shafts (the stator is grounded if unconnected). Import the torque history from a CSV file.",
            interfaces: shaft2("out", "stator"),
            params: {
                let mut p = connector_params::TorqueSourceParams::param_defs();
                p.push(num("amp", "Torque amplitude", "Main", "N·m", 10.0).when("@study", FREQ_STUDY).help("Harmonic torque amplitude A [N·m] applied between the output and stator shafts in a frequency-domain study: T(t) = A·cos(ωt + φ)."));
                p.push(phase_param());
                p
            },
        },
        CompDef {
            kind: "applied_torque",
            name: "Applied Torque",
            dim: Dim::D0,
            cat: Cat::Boundary,
            also: &[],
            icon: "T",
            chrono: "ChShaftsAppliedTorque",
            description: "External torque applied to a single shaft, with no reaction. Import the history from a CSV file.",
            interfaces: vec![interface("shaft", Shaft, false, Left)],
            params: {
                let mut p = connector_params::AppliedTorqueParams::param_defs();
                p.push(num("amp", "Torque amplitude", "Main", "N·m", 10.0).when("@study", FREQ_STUDY).help("Harmonic torque amplitude A [N·m] applied to the shaft in a frequency-domain study: T(t) = A·cos(ωt + φ)."));
                p.push(phase_param());
                p
            },
        },
        CompDef {
            kind: "engine",
            name: "Engine",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "E",
            chrono: "ChShaftsThermalEngine",
            description: "Engine defined by a full-load torque curve versus speed, scaled by the throttle.",
            interfaces: shaft2("crank", "block"),
            params: connector_params::EngineParams::param_defs(),
        },
        CompDef {
            kind: "planetary",
            name: "Planetary Gear",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "☉",
            chrono: "ChShaftsPlanetary",
            description: "Epicyclic planetary gear set obeying Willis' formula, sized by module, sun/ring tooth counts, planet count, tooth form, profile shifts, and flank microgeometry (or legacy ordinary ratio t0 = −Z_ring/Z_sun), with coaxiality, assembly, and planet-clearance validation.",
            interfaces: vec![
                interface("carrier", Shaft, false, Left),
                interface("ring", Shaft, false, Right),
                interface("sun", Shaft, false, Bottom),
                interface("heat", Heat, false, Top),
            ],
            params: connector_params::PlanetaryParams::param_defs(),
        },
        CompDef {
            kind: "torque_converter",
            name: "Torque Converter",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "TC",
            chrono: "ChShaftsTorqueConverter",
            description: "Hydrodynamic torque converter with capacity-factor and torque-ratio curves versus speed ratio.",
            interfaces: vec![
                interface("impeller", Shaft, false, Left),
                interface("turbine", Shaft, false, Right),
                interface("stator", Shaft, false, Bottom),
                interface("heat", Heat, false, Top),
            ],
            params: connector_params::TorqueConverterParams::param_defs(),
        },
        CompDef {
            kind: "hydraulic_actuator",
            name: "Hydraulic Actuator",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[Dim::D3],
            icon: "H",
            chrono: "ChHydraulicActuator2",
            description: "Hydraulic circuit (pump, tank, directional valve, hoses) driving a cylinder mounted between two bodies.",
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: {
                let mut p = two_point([0.5, 0.0, 0.0]);
                p.extend(connector_params::HydraulicActuatorParams::param_defs());
                p
            },
        },
        CompDef {
            kind: "shaft_body",
            name: "Shaft–Body Rotation",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[Dim::D3],
            icon: "↻",
            chrono: "ChShaftBodyRotation",
            description: "Couples a 1D shaft to the rotation of a 3D body about an axis (power-train to mechanism).",
            interfaces: vec![interface("shaft", Shaft, false, Left), interface("body", Mech, false, Right)],
            params: connector_params::ShaftBodyParams::param_defs(),
        },
        CompDef {
            kind: "shaft_body_trans",
            name: "Shaft–Body Translation",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[Dim::D3],
            icon: "⇄",
            chrono: "ChShaftBodyTranslation",
            description: "Couples a 1D shaft (as a translational DOF) to the translation of a 3D body along a direction.",
            interfaces: vec![interface("shaft", Shaft, false, Left), interface("body", Mech, false, Right)],
            params: connector_params::ShaftBodyTransParams::param_defs(),
        },
        // ================================================================== 3D rigid
        CompDef {
            kind: "body",
            name: "Rigid Body",
            dim: Dim::D3,
            cat: Cat::Rigid,
            also: &[],
            icon: "■",
            chrono: "ChBody / GeometryAsset mass properties & collision",
            description: "Rigid body bound to a 3D Geometry Asset (or a Point mass when unbound). Mass and inertia come from the asset volume and density, from the asset scaled to a given mass, or are given explicitly.",
            interfaces: vec![interface("frame", Mech, true, Right)],
            params: vec![
                choice("shape", "Shape", "Geometry", &["From Geometry Asset", "Capsule", "Cone"], "From Geometry Asset")
                    .help("Use a bound 3D Geometry Asset (default), or a built-in native Chrono collision primitive (Capsule or Cone)."),
                num("radius", "Radius", "Geometry", "m", 0.05).when("shape", &["Capsule", "Cone"]),
                num("height", "Height", "Geometry", "m", 0.2).when("shape", &["Capsule", "Cone"])
                    .help("Capsule: length of the cylindrical middle section (total length = height + 2·radius). Cone: base-to-apex height."),
                choice("axis", "Symmetry axis", "Geometry", &["X", "Y", "Z"], "Z").when("shape", &["Capsule", "Cone"]),
                choice("mass_mode", "Mass properties", "Mass", &["From density", "Given mass (scaled inertia)", "Given mass and inertia", "Given mass, COM and inertia", "Point mass"], "From density"),
                num("density", "Density", "Mass", "kg/m³", 1000.0).when("mass_mode", &["From density"]),
                num("mass", "Mass", "Mass", "kg", 1.0).when("mass_mode", &["Given mass (scaled inertia)", "Given mass and inertia", "Given mass, COM and inertia", "Point mass"]),
                vec3("com", "Center of mass (reference frame)", "Mass", "m", [0.0; 3]).when("mass_mode", &["Given mass, COM and inertia"]),
                vec3("inertia", "Inertia Ixx, Iyy, Izz (about COM)", "Mass", "kg·m²", [0.01, 0.01, 0.01]).when("mass_mode", &["Given mass and inertia", "Given mass, COM and inertia"]),
                vec3("inertia_xy", "Products Ixy, Ixz, Iyz", "Mass", "kg·m²", [0.0; 3]).when("mass_mode", &["Given mass and inertia", "Given mass, COM and inertia"]),
                vec3("pos", "Position", "Placement", "m", [0.0; 3]),
                vec3("rot", "Orientation (Euler XYZ)", "Placement", "deg", [0.0; 3]),
                boolean("fixed", "Fixed in space", "Placement", false).help("An immovable body, such as terrain, obstacles or walls for contact-enabled bodies. It needs no joint or ground connection."),
                vec3("vel", "Initial velocity", "Initial state", "m/s", [0.0; 3]),
                vec3("angvel", "Initial angular velocity", "Initial state", "rad/s", [0.0; 3]),
                boolean("collide", "Contact", "Contact", false).help("Enables collision with other contact-enabled bodies and parts (SMC or NSC, as chosen in the Run Setup)"),
                num("friction", "Friction coefficient", "Contact", "-", 0.4).when("collide", &["true"]).help("a contact pair uses the smaller friction coefficient of its two surfaces"),
                num("restitution", "Restitution", "Contact", "-", 0.5).when("collide", &["true"]).help("a contact pair uses the smaller restitution of its two surfaces. NSC: Newton's law v' = −e·v at impact (above 0.15 m/s); SMC: the Hertz / Hooke damping is set to give this restitution"),
                num("young", "Contact stiffness (Young's modulus)", "Contact", "Pa", 2e7).when("collide", &["true"]),
                num("rolling_friction", "Rolling friction coefficient", "Contact", "m", 0.0).when("collide", &["true"]).help(ROLLING_HELP),
                num("spinning_friction", "Spinning friction coefficient", "Contact", "m", 0.0).when("collide", &["true"]).help(SPINNING_HELP),
                num("swept_radius", "Mesh collision swept radius", "Contact", "m", 0.0).when("collide", &["true"]).help("Outward sphere-swept thickness for triangle-mesh collision (0 = auto: 2 mm for general meshes, fine precision for parametric Gear assets; negative = exact 0)."),
            ],
        },
        CompDef {
            kind: "ground",
            name: "Ground",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[Dim::D1, Dim::D2],
            icon: "⏚",
            chrono: "ChBody (fixed)",
            description: "Fixed 3D reference frame. Anything wired to it is clamped; unconnected joint interfaces are grounded automatically.",
            interfaces: vec![interface("frame", Mech, true, Top)],
            params: vec![],
        },
        CompDef {
            kind: "floor",
            name: "Contact Floor",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "≡",
            chrono: "ChBody (fixed, collision)",
            description: "Fixed contact surface/slab backed by a 2D/3D Geometry Asset for smooth or complementarity contact with contact-enabled bodies.",
            interfaces: vec![interface("frame", Mech, true, Top)],
            params: vec![
                num("friction", "Friction coefficient", "Main", "-", 0.4),
                num("restitution", "Restitution", "Main", "-", 0.5),
                num("young", "Contact stiffness (Young's modulus)", "Main", "Pa", 2e7),
                num("rolling_friction", "Rolling friction coefficient", "Main", "m", 0.0).help(ROLLING_HELP),
                num("spinning_friction", "Spinning friction coefficient", "Main", "m", 0.0).help(SPINNING_HELP),
            ],
        },
        CompDef {
            kind: "heightfield",
            name: "Heightfield Terrain",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "⛰",
            chrono: "ChBody + ChTriangleMeshConnected (collision)",
            description: "Standalone rigid elevation-grid terrain (no Chrono::Vehicle required) with watertight connected triangle-mesh collision for any contact-enabled rigid body, robot, or particle.",
            interfaces: vec![interface("frame", Mech, true, Top)],
            params: vec![
                choice("preset", "Surface", "Main", &["Flat", "Sinusoidal", "Ridged", "Bowl", "Ramp", "CSV Grid"], "Sinusoidal").help("Analytic elevation surface preset (Flat, Sinusoidal, Ridged, Bowl, Ramp) or an external row-major CSV Grid elevation table."),
                int("nx", "Grid samples X", "Main", 33).help("Number of elevation grid samples along local X (minimum 2; finer grids resolve smaller terrain features at higher mesh cost)."),
                int("ny", "Grid samples Y", "Main", 33).help("Number of elevation grid samples along local Y (minimum 2; finer grids resolve smaller terrain features at higher mesh cost)."),
                num("lx", "Extent X", "Main", "m", 10.0).help("Total terrain patch extent [m] along local X, spanning [−lx/2, +lx/2]."),
                num("ly", "Extent Y", "Main", "m", 10.0).help("Total terrain patch extent [m] along local Y, spanning [−ly/2, +ly/2]."),
                num("amplitude", "Height amplitude", "Main", "m", 0.25).when("preset", &["Sinusoidal", "Ridged", "Bowl", "Ramp"]).help("Peak height scale [m] of the analytic surface (wave amplitude for Sinusoidal/Ridged, edge rise for Bowl, total rise for Ramp)."),
                num("wavelength", "Wavelength", "Main", "m", 4.0).when("preset", &["Sinusoidal", "Ridged"]).help("Spatial wavelength [m] along local X and Y for the Sinusoidal and Ridged surface presets."),
                file("csv_file", "Elevation CSV grid", "Main", "CSV elevation grid (row-major ny x nx)", &["csv", "txt"]).when("preset", &["CSV Grid"])
                    .help("Row-major grid of elevations [m]: ny rows, nx comma- or whitespace-separated values per row (row 0 = -ly/2, col 0 = -lx/2)."),
                vec3("pos", "Position", "Placement", "m", [0.0; 3]).help("Position of the heightfield center (x = 0, y = 0, z = 0 reference) in absolute world coordinates [m]."),
                vec3("rot", "Orientation (Euler XYZ)", "Placement", "deg", [0.0; 3]),
                boolean("fixed", "Fixed in space", "Placement", true),
                num("mass", "Mass", "Placement", "kg", 100.0).when("fixed", &["false"]),
                num("swept_radius", "Collision swept radius", "Contact", "m", 0.002)
                    .help("Outward sphere-swept thickness of the collision triangle mesh (0 = exact zero-offset surface)."),
                num("friction", "Friction coefficient", "Contact", "-", 0.6),
                num("restitution", "Restitution", "Contact", "-", 0.2),
                num("young", "Contact stiffness (Young's modulus)", "Contact", "Pa", 2e7),
                num("rolling_friction", "Rolling friction coefficient", "Contact", "m", 0.0).help(ROLLING_HELP),
                num("spinning_friction", "Spinning friction coefficient", "Contact", "m", 0.0).help(SPINNING_HELP),
            ],
        },
        CompDef {
            kind: "conveyor",
            name: "Conveyor Belt",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "⇶",
            chrono: "ChConveyor",
            description: "Fixed conveyor belt backed by a 3D Geometry Asset: contact-enabled bodies on its surface are transported at the belt speed.",
            interfaces: vec![interface("frame", Mech, true, Top)],
            params: vec![
                vec3("pos", "Center", "Main", "m", [0.0; 3]).help("Position of the conveyor belt reference frame center in absolute world coordinates [m]."),
                vec3("rot", "Orientation (Euler XYZ)", "Main", "deg", [0.0; 3]),
                num("speed", "Belt speed", "Main", "m/s", 0.5),
                num("friction", "Friction coefficient", "Main", "-", 0.6),
            ],
        },
        // ================================================================== 3D connections
        joint("revolute", "Revolute Joint", "◎", "ChLinkMateRevolute / ChLinkLockRevolute (limits)", "Constrains all motion except rotation about the joint axis.", true, limit_params("rad")),
        joint("spherical", "Spherical Joint", "●", "ChLinkMateSpherical", "Ball joint: keeps two points coincident and leaves rotation free.", false, vec![]),
        joint("prismatic", "Prismatic Joint", "▤", "ChLinkMatePrismatic / ChLinkLockPrismatic (limits)", "Constrains all motion except translation along the joint axis.", true, limit_params("m")),
        joint("cylindrical", "Cylindrical Joint", "◫", "ChLinkMateCylindrical", "Leaves translation along and rotation about the joint axis free.", true, vec![]),
        joint(
            "universal",
            "Universal Joint",
            "U",
            "ChLinkUniversal",
            "Cardan joint. The cross arm on A is perpendicular to the shaft of A (the axis), the arm on B to the shaft of B. Without a shaft direction for B both arms are perpendicular to the axis.",
            true,
            connector_params::UniversalJointParams::param_defs(),
        ),
        joint("fixed_joint", "Fixed Joint", "▣", "ChLinkMateFix", "Welds two frames together.", false, vec![]),
        joint("planar", "Planar Joint", "▱", "ChLinkMatePlanar", "Keeps two planes coincident (plane normal = axis).", true, vec![]),
        joint("parallel", "Parallel Axes", "∥", "ChLinkMateParallel", "Keeps the two Z axes parallel (2 rotational constraints).", true, vec![]),
        joint(
            "orthogonal",
            "Orthogonal Axes",
            "⊥",
            "ChLinkMateOrthogonal",
            "Keeps an axis of A perpendicular to an axis of B (1 constraint).",
            true,
            {
                let mut p = connector_params::UniversalJointParams::param_defs();
                if let Some(d) = p.first_mut() {
                    d.label = "Axis of B (absolute)";
                    d.help = "0 0 0: the X axis of the joint frame";
                }
                p
            },
        ),
        joint("distance_z", "Distance Along Axis", "↕", "ChLinkMateDistanceZ", "Keeps a given distance along the Z axis between the two frames.", true, connector_params::DistanceZParams::param_defs()),
        joint("point_line", "Point on Line", "⟂", "ChLinkLockPointLine", "A point of A slides along a line of B: the X axis of the joint frame, perpendicular to the given axis.", true, vec![]),
        joint("point_plane", "Point on Plane", "⊡", "ChLinkLockPointPlane", "A point of A stays in a plane of B (normal = axis).", true, vec![]),
        joint("oldham", "Oldham Coupling", "⊕", "ChLinkLockOldham", "Oldham coupling for parallel shafts with an offset.", true, vec![]),
        joint("rev_prismatic", "Revolute-Prismatic", "◉", "ChLinkLockRevolutePrismatic", "Leaves rotation about the axis and translation along X free.", true, vec![]),
        joint("align", "Align Joint", "≔", "ChLinkLockAlign", "Keeps the frames aligned (rotations locked) and leaves translations free.", false, vec![]),
        joint(
            "generic_joint",
            "Generic Joint (DOF mask)",
            "✱",
            "ChLinkMateGeneric",
            "Constrains any subset of the six relative degrees of freedom in the joint frame.",
            true,
            connector_params::GenericJointParams::param_defs(),
        ),
        CompDef {
            kind: "rev_sph",
            name: "Revolute-Spherical",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "⊙",
            chrono: "ChLinkRevoluteSpherical",
            description: "Composite joint: a revolute on A and a spherical on B at a fixed distance (massless link).",
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: {
                let mut p = two_point([1.0, 0.0, 0.0]);
                p.extend(connector_params::RevSphParams::param_defs());
                p
            },
        },
        CompDef {
            kind: "rev_trans",
            name: "Revolute-Translational",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "⊘",
            chrono: "ChLinkRevoluteTranslational",
            description: "Composite joint: a revolute on A and a translational joint on B connected by a massless link.",
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: {
                let mut p = two_point([1.0, 0.0, 0.0]);
                p.extend(connector_params::RevTransParams::param_defs());
                p
            },
        },
        CompDef {
            kind: "distance",
            name: "Distance Constraint",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[Dim::D1],
            icon: "↔",
            chrono: "ChLinkDistance",
            description: "Massless rigid rod: keeps the distance between two points constant.",
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: two_point([1.0, 0.0, 0.0]),
        },
        CompDef {
            kind: "tsda",
            name: "Spring-Damper",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "⌇",
            chrono: "ChLinkTSDA",
            description: "Translational spring-damper-actuator between two points (linear or nonlinear force law).",
            interfaces: vec![
                interface("A", Mech, false, Left),
                interface("B", Mech, false, Right),
                interface("heat", Heat, false, Bottom),
            ],
            params: {
                let mut p = two_point([0.0, 0.0, -0.5]);
                p.extend(connector_params::TsdaParams::param_defs());
                p
            },
        },
        CompDef {
            kind: "rsda",
            name: "Rotational Spring",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "@",
            chrono: "ChLinkRSDA",
            description: "Rotational spring-damper-actuator about an axis (combine with a revolute joint).",
            interfaces: vec![
                interface("A", Mech, false, Left),
                interface("B", Mech, false, Right),
                interface("heat", Heat, false, Bottom),
            ],
            params: {
                let mut p = location_params(true, [0.0, 0.0, 1.0]);
                p.extend(connector_params::RsdaParams::param_defs());
                p
            },
        },
        CompDef {
            kind: "bushing",
            name: "Bushing",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "◍",
            chrono: "ChLoadBodyBodyBushingGeneric / Spherical",
            description: "Elastic bushing between two bodies: translational and rotational stiffness and damping in the bushing frame.",
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: {
                let mut p = location_params(true, [0.0, 0.0, 1.0]);
                p.extend(connector_params::BushingParams::param_defs());
                p
            },
        },
        CompDef {
            kind: "gear_3d",
            name: "Gear Pair (3D bodies)",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "⚙",
            chrono: "ChLinkLockGear",
            description: "3D gear coupling between two rotating bodies (spur, helical, herringbone, internal ring, or bevel), driven by physical module, tooth counts, profile shifts, backlash, and full flank microgeometry, with rigid, compliant, or TVMS+STE mesh contact and automatic 3D solid gear visualization.",
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: connector_params::Gear3dParams::param_defs(),
        },
        CompDef {
            kind: "pulley",
            name: "Belt Pulley",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "⊚",
            chrono: "ChLinkLockPulley",
            description: "Inextensible belt between two pulleys on two rotating bodies (axes through the body origins).",
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: connector_params::PulleyParams::param_defs(),
        },
        CompDef {
            kind: "screw",
            name: "Screw Joint",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "⧉",
            chrono: "ChLinkLockScrew",
            description: "Screw: rotation about the axis coupled to translation along it by the thread pitch.",
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: {
                let mut p = location_params(true, [0.0, 0.0, 1.0]);
                p.extend(connector_params::ScrewParams::param_defs());
                p
            },
        },
        CompDef {
            kind: "rack_pinion",
            name: "Rack and Pinion",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "⫶",
            chrono: "ChLinkMateRackPinion",
            description: "3D rack-and-pinion coupling between a rotating pinion body and a translating rack body, driven by physical module, pinion teeth, pressure/helix angle, profile shift, backlash, and flank microgeometry (or legacy pitch radius), with automatic 3D solid gear and rack visualization.",
            interfaces: vec![interface("pinion", Mech, false, Left), interface("rack", Mech, false, Right)],
            params: connector_params::RackPinionParams::param_defs(),
        },
        CompDef {
            kind: "motor_rot",
            name: "Rotary Motor",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "M",
            chrono: "ChLinkMotorRotation{Angle,Speed,Torque}",
            description: "Revolute joint that drives the rotation of the rotor relative to the stator.",
            interfaces: vec![interface("rotor", Mech, false, Left), interface("stator", Mech, false, Right)],
            params: motor_params(true),
        },
        CompDef {
            kind: "motor_lin",
            name: "Linear Actuator",
            dim: Dim::D3,
            cat: Cat::Connection,
            also: &[],
            icon: "L",
            chrono: "ChLinkMotorLinear{Position,Speed,Force}",
            description: "Prismatic guide that drives the translation of the slider relative to the guide along the axis.",
            interfaces: vec![interface("slider", Mech, false, Left), interface("guide", Mech, false, Right)],
            params: motor_params(false),
        },
        // ================================================================== boundary conditions (any dimension)
        CompDef {
            kind: "fixed_support",
            name: "Fixed Support",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[Dim::D1, Dim::D2],
            icon: "⊓",
            chrono: "ChLinkMateGeneric / ChLinkNodeFrameGeneric / fixed nodes",
            description: "Clamps whatever it is connected to (body, beam end, edge, face or connection area). Release individual degrees of freedom to make symmetry, roller and pinned supports. On FE nodes the reaction channels sum the element forces on the supported nodes: loads acting directly on those nodes (their own share of the self weight, forces or pressure on them) go straight into the support and are not included. Reaction channels are the force and moment the support exerts on the part (a support holding up a weight reports +weight along the up axis). On thermo-elastic (multiphysics) solid parts only the translation flags apply: all three fixed clamps the nodes, releasing some makes a roller or symmetry plane (u_axis = 0 on the selected nodes).",
            interfaces: mech1("to"),
            params: bc_params::FixedSupportParams::param_defs(),
        },
        CompDef {
            kind: "prescribed_motion",
            name: "Prescribed Motion",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[Dim::D1, Dim::D2],
            icon: "⇝",
            chrono: "ChLinkMotionImposed (+ driven frame for FEA nodes)",
            description: "Imposes a displacement and rotation history (relative to the initial position) on a body or node set. Import histories from CSV files.",
            interfaces: mech1("to"),
            params: bc_params::PrescribedMotionParams::param_defs(),
        },
        CompDef {
            kind: "force",
            name: "Force / Moment",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[Dim::D1, Dim::D2],
            icon: "F",
            chrono: "ChBody force accumulator / nodal forces",
            description: "Force or moment on a body, or force on a node set (beam end, edge, face, connection area). Import time histories from CSV files.",
            interfaces: mech1("to"),
            params: {
                let mut p = bc_params::ForceParams::param_defs();
                p.insert(7, phase_param());
                p
            },
        },
        CompDef {
            kind: "pressure",
            name: "Pressure Load",
            dim: Dim::D2,
            cat: Cat::Boundary,
            also: &[Dim::D3],
            icon: "P",
            chrono: "lumped nodal forces (shell elements, solid boundary faces)",
            description: "Pressure on a shell surface or on the boundary faces of a solid connection area. Positive pressure pushes into the surface (shells: against the normal). Import the history from a CSV file.",
            interfaces: mech1("surface"),
            params: {
                let mut p = bc_params::PressureParams::param_defs();
                p.insert(2, phase_param());
                p
            },
        },
        CompDef {
            kind: "fe_body_load",
            name: "FE Body Load",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "B",
            chrono: "consistent Gauss-point nodal forces (omp_fea_nodal_force_add / omp_mp_nodal_force_add)",
            description: "Consistent volumetric body force integrated over element Gauss points of a 3D FE solid (Tet4, Tet10, Hex8, Hex20, and multiphysics Tet4/Hex8): 'Centrifugal' applies f(x) = ρ·ω²·r_⊥ about an axis and origin; 'Volume force' evaluates spatial expressions fx, fy, fz [N/m³] using coordinates x, y, z, cylindrical radius r, azimuth theta, and case parameters. Works in Static, Modal pre-stress, Frequency, and Transient studies.",
            interfaces: mech1("region"),
            params: {
                let mut p = bc_params::FeBodyLoadParams::param_defs();
                p.push(phase_param());
                p
            },
        },
        CompDef {
            kind: "fe_elastic_support",
            name: "FE Elastic Support",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[Dim::D2],
            icon: "E",
            chrono: "grounded 3-axis ChLoadCustom nodal springs (exact diagonal tangent K = diag(kx, ky, kz))",
            description: "Grounded 3-axis Winkler elastic foundation on FE surface faces (isotropic or orthotropic kx, ky, kz): 'Distributed (per area)' integrates foundation modulus [N/m³] by positive HRZ tributary face area; 'Total stiffness' distributes total stiffness [N/m] proportionally by tributary area. Contributes exact analytical tangent stiffness to Static, Modal, Frequency, and Transient analyses.",
            interfaces: mech1("surface"),
            params: bc_params::FeElasticSupportParams::param_defs(),
        },
        CompDef {
            kind: "temperature_bc",
            name: "Temperature",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "T°",
            chrono: "fixed temperature nodes (ChFieldTemperature / ChNodeFEAxyzP)",
            description: "Imposed temperature on a face or connection area of a thermal part. Import the history from a CSV file.",
            interfaces: mech1("surface"),
            params: bc_params::TemperatureBcParams::param_defs(),
        },
        CompDef {
            kind: "heat_flux_bc",
            name: "Heat Flux",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "q",
            chrono: "ChLoaderHeatFlux",
            description: "Heat flux into a face or connection area of a thermal part (W/m²). Import the history from a CSV file.",
            interfaces: mech1("surface"),
            params: bc_params::HeatFluxBcParams::param_defs(),
        },
        CompDef {
            kind: "convection_bc",
            name: "Convection (FE surface)",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "h",
            chrono: "ChLoaderHeatConvection",
            description: "Convective heat exchange with a fluid at T∞. Import the history from a CSV file.",
            interfaces: mech1("surface"),
            params: bc_params::ConvectionBcParams::param_defs(),
        },
        CompDef {
            kind: "radiation_bc",
            name: "Radiation (FE surface)",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "☀",
            chrono: "ChLoaderHeatRadiation",
            description: "Radiative exchange with an environment at T_env (Stefan-Boltzmann). Import the environment temperature history from a CSV file.",
            interfaces: mech1("surface"),
            params: bc_params::RadiationBcParams::param_defs(),
        },
        CompDef {
            kind: "heat_source",
            name: "Volumetric Heat Source",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "♨",
            chrono: "ChLoaderHeatVolumetricSource",
            description: "Heat generated inside the elements of a connection area (W/m³). Import the history from a CSV file.",
            interfaces: mech1("region"),
            params: bc_params::HeatSourceParams::param_defs(),
        },
        CompDef {
            kind: "voltage_bc",
            name: "Electrode (Electric Potential)",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "V",
            chrono: "fixed ChNodeFEAxyzP (ChContinuumElectrostatics / ChContinuumConductiveDielectric)",
            description: "Electrode on a connection area of an electrostatics part: imposed potential V(t), or the voltage of a circuit node when its 'pin' is wired (the part then acts in the circuit as the capacitance and leakage network between its electrodes; potential reference = circuit ground). Wire the optional 'mech' interface to a rigid body or structural FE part (with 'electro_force' enabled on the electrostatics solid) to transfer Maxwell surface traction ½εE² and deform the gap mesh. Outputs charge, current, electrostatic force, and capacitances.",
            interfaces: vec![
                interface("surface", Mech, false, Right),
                interface("pin", Electric, false, Left),
                interface("mech", Mech, false, Top),
            ],
            params: bc_params::VoltageBcParams::param_defs(),
        },
        CompDef {
            kind: "space_charge",
            name: "Space Charge",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "ρ",
            chrono: "nodal sources of ChNodeFEAxyzP (Poisson equation −∇·(ε∇V) = ρ)",
            description: "Free charge density ρ(t) in a region of an electrostatics part (C/m³). Read as the injected charge: in a conducting region (σ > 0) it relaxes with τ = ε/σ.",
            interfaces: mech1("region"),
            params: bc_params::SpaceChargeParams::param_defs(),
        },
        CompDef {
            kind: "surface_charge",
            name: "Surface Charge",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "σ",
            chrono: "nodal sources of ChNodeFEAxyzP (D·n = σ_s)",
            description: "Free surface charge density σ_s(t) on a boundary area of an electrostatics part (C/m²).",
            interfaces: mech1("surface"),
            params: bc_params::SurfaceChargeParams::param_defs(),
        },
        CompDef {
            kind: "dielectric_region",
            name: "Dielectric Region",
            dim: Dim::D3,
            cat: Cat::Boundary,
            also: &[],
            icon: "ε",
            chrono: "ChElementTetraCorot_4_P::SetMaterial (ChContinuumElectrostatics / ChContinuumConductiveDielectric)",
            description: "Other permittivity and conductivity for the elements of a region of an electrostatics part (layered insulation, inserts, dielectric in air). Different ε/σ between regions give interfacial charge (Maxwell–Wagner relaxation).",
            interfaces: mech1("region"),
            params: bc_params::DielectricRegionParams::param_defs(),
        },
        // ================================================================== additional analysis
        CompDef {
            kind: "point_probe",
            name: "Point Probe",
            dim: Dim::D3,
            cat: Cat::Analysis,
            also: &[Dim::D1, Dim::D2],
            icon: "⌖",
            chrono: "ChBody::GetFrameRefToAbs / FEA node state",
            description: "Records position, velocity, acceleration and displacement of a point on a body (given in body coordinates), or the average over the nodes of a connection area.",
            interfaces: mech1("at"),
            params: connector_params::PointProbeParams::param_defs(),
        },
        CompDef {
            kind: "relative_probe",
            name: "Relative Motion Probe",
            dim: Dim::D3,
            cat: Cat::Analysis,
            also: &[],
            icon: "⇿",
            chrono: "ChFrame / ChBody::GetFrameRefToAbs (relative motion of two body frames)",
            description: "Distance, relative velocity and relative rotation between points on two bodies.",
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: connector_params::RelativeProbeParams::param_defs(),
        },
        CompDef {
            kind: "energy_probe",
            name: "Energy Monitor",
            dim: Dim::D3,
            cat: Cat::Analysis,
            also: &[Dim::D0],
            icon: "Σ",
            chrono: "ChBody / ChShaft kinetic and potential energies; ChTimestepperImplicit, ChIterativeSolver, ChLinkBase::GetConstraintViolation, ChContactContainer::ReportAllContacts",
            description: "Total kinetic energy (bodies and shafts), gravitational and spring energy of the whole model, plus system diagnostics of the run: Newton iterations per step of an implicit integrator, iterations and residual of an iterative solver (0 for direct solvers), wall time per step and real-time factor, the largest constraint violation over all joints (position-level drift of the joints), and contact statistics (deepest penetration, largest and summed normal contact force; the number of contacts is listed with the energies). Needs no connections.",
            interfaces: vec![],
            params: vec![],
        },
        CompDef {
            kind: "beam_stress",
            name: "Beam Stress Monitor",
            dim: Dim::D1,
            cat: Cat::Analysis,
            also: &[Dim::D3],
            icon: "σ",
            chrono: "ChElementBeamIGA::GetStressN / GetStressM",
            description: "Peak axial-plus-bending stress |N/A ± M_z·c/I| over all elements of all isogeometric analysis (IGA) beam parts (FE Line Part, IGA beam). N and M_z are the cut axial force and the moment about the section z axis recovered by nodal equilibrium section cuts across all control points (including both beam ends). A, c and I are the part's stress-recovery section data. Needs no connections.",
            interfaces: vec![],
            params: connector_params::BeamStressParams::param_defs(),
        },
    ];
    v.extend(more_chrono());
    for domain in crate::domain_registry::all_domains() {
        v.extend((domain.defs)());
    }
    apply_import_only_descriptions(&mut v);
    v
}

/// Normalizes descriptions of standalone import-only analysis components so every entry clearly
/// states which geometry, material, or boundary values are imported once from wired companions
/// before running standalone (no live step-by-step co-simulation across those wires).
fn apply_import_only_descriptions(defs: &mut [CompDef]) {
    for d in defs {
        if let Some(desc) =
            crate::domain_registry::import_only_description(d.kind).or_else(|| import_only_description(d.kind))
        {
            d.description = desc;
        }
    }
}

fn import_only_description(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "echem_dac_sorbent" => {
            "Thermal-Swing Adsorption (TSA) Direct Air Capture packed-bed column study using Langmuir or Toth CO2 isotherms and Linear Driving Force (LDF) kinetics. Simulates an adsorption + thermal desorption cycle to compute CO2 loading, bed temperature, outlet breakthrough ppm, specific thermal energy (GJ/tCO2), and discrete mass balance closure. Runs standalone; optionally wire 'gas' and 'thermal' to import ambient air state and desorption temperature values once before running."
        }
        "mhd_blanket_duct" => {
            "Liquid-metal (Pb-17Li, NaK-78) or molten-salt (FLiBe) rectangular MHD blanket duct conjugate heat transfer study. Computes Hartmann, Stuart, and magnetic Reynolds numbers, Hunt/Shercliff MHD pressure drop, pumping power, axial bulk and wall temperature profiles T_bulk(x) and T_wall(x), 1D Hartmann velocity profile, and optional 2D (u, b_x) cross-section field. Runs standalone; optionally wire 'duct', 'magnetic', 'thermal', and 'fluid' to import duct dimensions/materials, magnetic field B0, wall heat flux/temperature, and inlet velocity once before running."
        }
        "th_point_kinetics" => {
            "General-purpose textbook 6-group delayed-neutron point kinetics (Keepin U-235, L-stable ROS2) with Doppler/coolant reactivity feedback coupled to a passive single-phase natural-circulation thermosyphon loop (Way–Wigner decay heat, Todreas–Kazimi Boussinesq momentum/energy balance). Outputs normalized power, coolant temperature, and natural circulation mass flow rate. Runs standalone; optionally wire 'thermal', 'fluid', or 'liquid' to import heat-sink temperature/conductance, flow domain parameters, or loop pipe dimensions once before running."
        }
        "soft_pneumatic_actuator" => {
            "Coupled compressible pneumatic cavity and hyperelastic elastomeric bending actuator (PneuNet / fiber-reinforced soft finger). Solves simultaneous ideal-gas state P_abs * V(kappa) = m * R * T and follower-pressure Neo-Hookean bending equilibrium during either quasi-static pressure sweeps or transient orifice charging. Runs standalone; optionally wire 'part' and 'gas' to import elastomer geometry/modulus, pressure loads, and gas supply pressure/temperature once before running."
        }
        "soft_nitinol_stent" => {
            "Self-expanding superelastic Nitinol (NiTi) vascular stent radial crimping and deployment study. Integrates 1D Brinson / Auricchio SMA return-mapping across V-crown hinge fibers to compute Radial Resistive Force (RRF during crimping), Chronic Outward Force (COF during deployment), radial contact pressure, martensite transformation fraction, and uniaxial superelastic hysteresis dissipation. Runs standalone; optionally wire 'part', 'thermal', and 'fluid' to import stent/vessel geometry, body/ambient temperature, and fluid parameters once before running."
        }
        "am_lpbf" => {
            "Layer-by-layer LPBF inherent-strain FEM with sacrificial support release, per-layer recoater-blade collision diagnostic, and iterative geometric pre-distortion compensation. Runs standalone; optionally wire 'part' and 'thermal' to import build-part geometry, material properties, supports, and build-plate temperature once before running."
        }
        "am_quench" => {
            "Coupled induction heating across the Curie temperature transition and spray-quench transformation solver predicting hardened case depth, martensite fraction, and HRC hardness. Runs standalone; optionally wire 'part', 'magnetic', and 'thermal' to import shaft geometry/material, induction field parameters, and spray-quench convection/temperature values once before running."
        }
        "rf_waveguide_2d" => {
            "2D frequency-domain electromagnetic rectangular waveguide solver with UPML absorbing terminations and discrete TF/SF wave ports. Sweeps f_start..f_stop across an empty guide or centered dielectric slab (eps_r, mu_r, sigma) to compute |S11| (dB), |S21| (dB), passivity |S11|^2 + |S21|^2, cutoff frequency, and the 2D complex field distribution. Runs standalone; optionally wire 'part' or 'port' to import geometry, EM material properties, or excitation values once before running, or wire 'domain' to supply waveguide parameters to 'topopt_wave'."
        }
        "pde_field_2d" => {
            "Scalar field on a 2D domain from the coefficient-form PDE d_a ∂u/∂t − ∇·(c∇u) + β·∇u + a u = f: steady heat conduction and electrostatic potentials (Static), Helmholtz room/cavity modes and diffusion decay rates (Modal), transient diffusion (Transient, BDF2), acoustic frequency response (Frequency). Rectangle, annulus or a bound 2D geometry; P1/P2 triangles (continuous or SIPG DG in Static). Runs standalone; optionally wire 'part', 'thermal', 'elec', or 'acoustic' to import geometry, material coefficients, and boundary values once before running."
        }
        "fvm_flow_2d" => {
            "Incompressible Navier-Stokes on a 2D unstructured finite-volume mesh: steady (Static study, SIMPLEC/SIMPLE) or time-accurate (Transient study, PISO), laminar or turbulent (k-ω SST, GEKO, SSG/LRR-ω Reynolds stresses; optional γ transition and DDES-shielded hybrid RANS-LES) with automatic wall treatment, optional energy equation with Boussinesq buoyancy and discrete-ordinates radiation. Runs standalone; optionally wire 'fluid' and 'thermal' to import 2D domain geometry, fluid/inlet parameters, and wall thermal boundary values once before running."
        }
        "fvm_twofluid_2d" => {
            "Eulerian two-fluid model of a liquid and a dispersed phase on a finite-volume mesh: phase volume fractions, one momentum equation per phase coupled by Schiller-Naumann drag, shared pressure (partial elimination of drag, Rhie-Chow phase fluxes), bubble column or heated tube with subcooled RPI wall boiling and Ranz-Marshall condensation. Runs standalone; optionally wire 'fluid' and 'thermal' to import domain geometry, fluid properties, and heated-wall boundary values once before running."
        }
        "solid_elastic_2d" => {
            "Plane stress/strain elasticity with Q4/Q8 elements: plate with a central hole in tension (Static) with optional submodel, or one sector of a ring with cyclic symmetry (Modal). Checks against Heywood's K_t and thin-ring theory. Runs standalone; optionally wire 'part' and 'thermal' to import geometry, material properties, supports/loads, and thermal boundary values once before running."
        }
        "solid_contact_2d" => {
            "Mortar segment-to-segment contact of two plane bodies on non-matching meshes: frictionless, Coulomb friction, or tied, solved by primal-dual active set with frictional heating μ·p·v and thermal contact conductance (constant or Cooper–Mikic–Yovanovich). Runs standalone; optionally wire 'part' and 'thermal' to import part geometry/materials and thermal boundary values once before running."
        }
        "solid_crack_2d" => {
            "Stress intensity factors K_I, K_II and J integral of a center or edge crack in a plate under tension, from the domain J integral and interaction integral on a quarter-point spider mesh (checked against Tada handbook). Runs standalone; optionally wire 'part' and 'thermal' to import part geometry/material, supports/loads, and thermal boundary values once before running."
        }
        "solid_cohesive_2d" => {
            "Delamination of a double cantilever beam (mode I) or end-notched flexure specimen (mode II) with bilinear mixed-mode cohesive elements between orthotropic arms under displacement or dissipation-based arc-length control. Runs standalone; optionally wire 'part' and 'thermal' to import laminate geometry/material, supports/loads, and thermal boundary values once before running."
        }
        "solid_rve" => {
            "Effective stiffness C (6×6) and conductivity k (3×3) of a two-phase composite from a periodic voxel RVE (fibers, spheres, layers) or Mori–Tanaka orientation averaging, with rule-of-mixtures, Halpin–Tsai, Hashin–Shtrikman, and Backus references. Runs standalone; optionally wire 'part' and 'thermal' to import composite material and thermal boundary values once before running."
        }
        "solid_drape" => {
            "Kinematic fishnet draping of a woven ply over a hemisphere or half cylinder: shear angle, fiber directions, ply thickness change, and element ABD matrices (checked against Chebyshev-net sphere and zero-shear cylinder). Runs standalone; optionally wire 'part' and 'thermal' to import mold/laminate geometry and thermal parameters once before running."
        }
        "solid_cure" => {
            "Degree of cure of a thermoset resin over an isothermal, ramp-and-hold, or adiabatic cure cycle from the Kamal–Sourour autocatalytic model with diffusion control, DiBenedetto glass transition, CHILE resin modulus, and chemical shrinkage strain. Runs standalone; optionally wire 'part' and 'thermal' to import composite part properties and oven/autoclave temperature boundary values once before running."
        }
        "topopt_simp_2d" => {
            "2D continuum compliance topology optimization (SIMP) on structured Q4 elements with cone/Helmholtz filtering, smoothed Heaviside β-continuation, OC/MMA updaters, and 3D extruded solid output. Runs standalone; wire 'part' to an FE Solid or FE Shell part (with wired supports and loads) to import design-domain geometry, material (E, ν), cutouts, supports, and load values once before optimization."
        }
        "topopt_solid_adv" => {
            "2D unstructured Tri3 continuum topology optimization driven by generalized MMA with exact discrete adjoints for qp-relaxed KS stress constraints, Langelaar 45-deg AM overhang filtering, robust compliant force inversion, RAMP modal eigenfrequency maximization, and conductive heat spreading. Runs standalone; wire 'part' to import design-domain geometry, material properties, supports, and loads once before optimization."
        }
        "topopt_solid_3d" => {
            "3D continuum Hex8 SIMP structural topology optimization with automatic SA-AMG-PCG / sparse Cholesky elasticity, 3D Langelaar 45-deg AM overhang filtering, casting draw-direction filtering, member-thickness capping, enclosed-void powder-drain constraints, and optional linearized buckling check. Runs standalone; wire 'part' to import 3D FE geometry, material properties, supports, and loads once before optimization."
        }
        "topopt_implicit_housing" => {
            "3D lights-out implicit assembly and spatially graded TPMS lattice topology optimization with 3D DFM/DfAM gating, conforming Tet4 elasticity, and optional modal frequency constraints. Runs standalone; wire 'part' to import FE solid geometry, material properties, supports, and loads once before optimization."
        }
        "topopt_fluid_cht" => {
            "2D planar or 3D volumetric Darcy–Brinkman fluid flow and Conjugate Heat Transfer (CHT) topology optimization on a staggered MAC grid with exact coupled discrete adjoints (Mode C MMA/GCMMA continuum and Mode A implicit MMV capsules). Runs standalone; wire 'fluid' and optionally 'heat' to import flow-domain geometry, fluid properties, and heat-source values once before optimization."
        }
        "topopt_ipm_motor" => {
            "Multi-objective IPM traction motor rotor topology optimization minimizing magnet mass and maximizing WLTC Class 3b efficiency subject to DFM bridge rules, overspeed centrifugal cyclic stress, torque envelope, and hot demagnetization limits. Runs standalone; wire 'machine' (and optionally 'shaft') to import 2D magnetic domain geometry, winding/material parameters, and shaft operating values once before optimization."
        }
        "topopt_wave" => {
            "2D electromagnetic RF/photonics and acoustic wave inverse design using complex Helmholtz FEM with UPML terminations, exact Wirtinger adjoint sensitivities, density filtering, and Heaviside continuation. Runs standalone; wire 'waveguide' and/or 'acoustic' to import domain geometry, frequency, and material parameters once before optimization."
        }
        _ => return None,
    })
}

fn motor_params(rot: bool) -> Vec<ParamDef> {
    let mut p = location_params(true, if rot { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] });
    let mut md = connector_params::MotorDriveParams::param_defs();
    for d in &mut md {
        match d.key {
            "mode" => {
                if rot {
                    d.kind = ParamKind::Choice(&["Angle", "Speed", "Torque"]);
                    d.default = Value::Choice("Speed".into());
                } else {
                    d.kind = ParamKind::Choice(&["Position", "Speed", "Force"]);
                    d.default = Value::Choice("Position".into());
                }
            }
            "fn" => {
                if rot {
                    d.kind = ParamKind::Func("t [s]", "rad | rad/s | N·m");
                    d.default = Value::Func(FnSpec::Const { v: std::f64::consts::PI });
                } else {
                    d.kind = ParamKind::Func("t [s]", "m | m/s | N");
                    d.default = Value::Func(FnSpec::Sine { amp: 0.1, freq: 1.0, phase: 0.0, offset: 0.0 });
                }
            }
            "guide" => {
                if rot {
                    d.kind = ParamKind::Choice(&["Revolute", "Cylindrical", "Free"]);
                    d.default = Value::Choice("Revolute".into());
                } else {
                    d.kind = ParamKind::Choice(&["Prismatic", "Free"]);
                    d.default = Value::Choice("Prismatic".into());
                }
            }
            _ => {}
        }
    }
    let guide = md.pop().unwrap();
    let fn_def = md.pop().unwrap();
    let mode = md.pop().unwrap();
    p.insert(0, mode);
    p.push(fn_def);
    p.push(guide);
    p
}

fn limit_params(unit: &'static str) -> Vec<ParamDef> {
    let mut p = connector_params::JointLimitsParams::param_defs();
    for d in &mut p {
        if matches!(d.key, "lim_min" | "lim_max") {
            d.kind = ParamKind::Num(unit);
        }
    }
    p
}

pub fn library() -> &'static [CompDef] {
    static LIB: OnceLock<Vec<CompDef>> = OnceLock::new();
    LIB.get_or_init(build_library)
}

pub fn def(kind: &str) -> Option<&'static CompDef> {
    static INDEX: OnceLock<std::collections::HashMap<&'static str, &'static CompDef>> = OnceLock::new();
    INDEX
        .get_or_init(|| {
            let lib = library();
            let mut map = std::collections::HashMap::with_capacity(lib.len());
            for d in lib {
                map.entry(d.kind).or_insert(d);
            }
            map
        })
        .get(kind)
        .copied()
        .or_else(|| crate::domain_registry::extra_def(kind))
}

/// Resolves the canonical family identifier of component kind `kind` (consulting registered
/// domains first so out-of-tree domains registered via [`crate::domain_registry::register_domain`]
/// return their `DomainDescriptor::id`, then falling back to [`CompFamily::from_kind`]).
pub fn kind_family(kind: &str) -> &'static str {
    if let Some(id) = crate::domain_registry::domain_id_for_kind(kind) {
        return id;
    }
    CompFamily::from_kind(kind).as_str()
}

/// Returns `true` if component kind `kind` belongs to `family` (e.g. `"valvetrain"`, `"tendon"`,
/// `"hydroelastic"`, `"fe"`, `"circuit"`, `"gas"`).
pub fn is_kind_family(kind: &str, family: &str) -> bool {
    kind_family(kind) == family
}

/// All interfaces of a placed component: the library interfaces plus geometry-projected interfaces
/// (from [`GeomRef::interfaces`], with safe fallback to [`Component::legacy_fe`] pre-migration).
pub fn interfaces_of(c: &Component) -> Vec<InterfaceDef> {
    if c.sub.is_some() {
        return crate::subassembly::interfaces(c);
    }
    if crate::delphi_dc::is_delphi(&c.kind) {
        return crate::delphi_dc::delphi_interfaces(c);
    }
    if crate::radiation::is_s2s(&c.kind) {
        return crate::radiation::s2s_interfaces(c);
    }
    if c.kind == "ctl_onnx" {
        return crate::control::blocks::onnx_interfaces(c);
    }
    if let Some(v) = crate::hyd::dynamic_interfaces(c) {
        return v;
    }
    let mut v = def(&c.kind).map(|d| d.interfaces.clone()).unwrap_or_default();
    if let Some(g) = &c.geom {
        for iface in &g.interfaces {
            if !v.iter().any(|x| x.name == iface.name) {
                v.push(iface.clone());
            }
        }
    } else if let Some(fe) = &c.legacy_fe {
        let sides = [Side::Left, Side::Right, Side::Bottom, Side::Top];
        for (i, a) in fe.areas.iter().enumerate() {
            if !v.iter().any(|x| x.name == a.name) {
                v.push(interface(&a.name, Domain::Mech, true, sides[i % 4]));
            }
        }
    }
    if c.kind == "fe_solid"
        && matches!(c.params.get("physics"), Some(Value::Choice(s) | Value::Text(s)) if s.contains("electro"))
        && !v.iter().any(|x| x.name == "electro")
    {
        v.push(interface("electro", Domain::Fluid, false, Side::Top));
    }
    v
}

/// Box size of a component on the model map (canvas units).
pub fn map_size(c: &Component) -> [f32; 2] {
    c.size.unwrap_or(MAP_BOX)
}

/// Interface positions of a component on the model map (canvas units, box centered at `c.pos`) with
/// the outward direction of their side. Interfaces keep their default side unless moved by the user;
/// the interfaces of each side are spread evenly along it (one interface sits in the middle).
pub fn interface_points(c: &Component) -> Vec<(InterfaceDef, [f32; 2], [f32; 2])> {
    let interfaces = interfaces_of(c);
    let [cx, cy] = c.pos;
    let [bw, bh] = map_size(c);
    // (interface, side, order key)
    let mut placed: Vec<(&InterfaceDef, Side, f32)> = vec![];
    for side in [Side::Left, Side::Right, Side::Top, Side::Bottom] {
        let def: Vec<_> = interfaces.iter().filter(|p| p.side == side).collect();
        let n = def.len();
        for (i, p) in def.into_iter().enumerate() {
            match c.interface_places.get(&p.name) {
                Some(pl) => placed.push((p, pl.side, pl.order)),
                None => placed.push((p, side, (i as f32 + 1.0) / (n as f32 + 1.0))),
            }
        }
    }
    let mut out = vec![];
    for side in [Side::Left, Side::Right, Side::Top, Side::Bottom] {
        let mut ps: Vec<_> = placed.iter().filter(|x| x.1 == side).collect();
        ps.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        let n = ps.len();
        for (i, (p, _, _)) in ps.iter().enumerate() {
            let s = (i as f32 + 1.0) / (n as f32 + 1.0);
            let (pt, d) = match side {
                Side::Left => ([cx - bw / 2.0, cy - bh / 2.0 + s * bh], [-1.0, 0.0]),
                Side::Right => ([cx + bw / 2.0, cy - bh / 2.0 + s * bh], [1.0, 0.0]),
                Side::Top => ([cx - bw / 2.0 + s * bw, cy - bh / 2.0], [0.0, -1.0]),
                Side::Bottom => ([cx - bw / 2.0 + s * bw, cy + bh / 2.0], [0.0, 1.0]),
            };
            out.push(((*p).clone(), pt, d));
        }
    }
    out
}

/// Thermal boundary conditions and loads.
const THERMAL_KINDS: &[&str] = &["temperature_bc", "heat_flux_bc", "convection_bc", "radiation_bc", "heat_source"];

/// Structured result-channel metadata declared by the owning domain for `kind` (empty if none).
pub fn channels_of(kind: &str) -> &'static [CompChannelSpec] {
    crate::domain_registry::channels_for(kind)
}

impl CompDef {
    /// Physics types the component belongs to: acoustic components (`ac_*`, the WBM analysis),
    /// electrical ones (`el_*` circuits, drives and power electronics, electrostatic potentials;
    /// motors and other electro-mechanical converters with a shaft or mechanical interface count as
    /// mechanics too), thermal loads and conditions, and mechanics for the rest. FE solid parts
    /// carry all three of mechanics, thermal and electric (their physics attribute).
    pub fn physics(&self) -> Vec<Physics> {
        if let Some(p) = crate::domain_registry::physics_for(self) {
            return p;
        }
        let k = self.kind;
        if crate::pde::field2d::is_pde(k) {
            return vec![Physics::Acoustics, Physics::Electric, Physics::Thermal];
        }
        if crate::pde::fvm::model::is_fvm(k) {
            return vec![Physics::Cfd, Physics::Thermal];
        }
        if crate::pde::fvm::twofluid_model::is_twofluid(k) {
            return vec![Physics::Cfd, Physics::Thermal];
        }
        if crate::pde::solid::model::is_solid(k) {
            return crate::pde::solid::model::physics(k);
        }
        if crate::pde::rf_topopt_comps::is_rf_topopt(k) {
            return crate::pde::rf_topopt_comps::physics(k);
        }
        if crate::topopt::comps::is_topopt_comp(k) {
            return crate::topopt::comps::physics(k);
        }
        if crate::electrochem::comps::is_echem(k) {
            return crate::electrochem::comps::physics(k);
        }
        if crate::mhd::comps::is_mhd(k) {
            return crate::mhd::comps::physics(k);
        }
        if crate::soft::cavity_link::is_soft(k) {
            return crate::soft::cavity_link::physics(k);
        }
        if crate::am::is_am(k) {
            return crate::am::physics(k);
        }
        if crate::wbm_link::is_wbm(k) || crate::wbm_link::is_acoustic(k) {
            return vec![Physics::Acoustics];
        }
        if crate::pde::vibroacoustic_cavity::is_cavity(k) {
            return vec![Physics::Acoustics, Physics::Mechanics];
        }
        if crate::acoustics1d::is_acoustics1d(k) {
            return if k == "rayl_radiator" {
                vec![Physics::Acoustics, Physics::Mechanics]
            } else {
                vec![Physics::Acoustics]
            };
        }
        if THERMAL_KINDS.contains(&k) || crate::thermal_net::is_thermal(k) {
            return vec![Physics::Thermal];
        }
        if k.starts_with("chem_") {
            let mut v = vec![Physics::Chemistry];
            if self.interfaces.iter().any(|p| p.domain == Domain::Heat) {
                v.push(Physics::Thermal);
            }
            v.sort();
            return v;
        }
        // check life blocks before control blocks so mechanical life kinds map to Physics::Mechanics
        if crate::life::is_life(k) {
            return match k {
                "ctl_life_fatigue" | "ctl_life_bearing" | "ctl_life_crack" | "ctl_life_gear" => {
                    vec![Physics::Mechanics]
                }
                "ctl_life_creep" => vec![Physics::Mechanics, Physics::Thermal],
                "ctl_life_wear" => vec![Physics::Fluids, Physics::Mechanics],
                "ctl_life_alt" | "ctl_life_mission" => {
                    vec![Physics::Electric, Physics::Mechanics, Physics::Thermal]
                }
                _ => vec![Physics::Electric, Physics::Thermal],
            };
        }
        // control blocks act on thermal and electrical inputs
        if crate::control::is_control(k) {
            return vec![Physics::Electric, Physics::Thermal];
        }
        if crate::aero::is_aero(k) {
            return vec![Physics::Fluids, Physics::Mechanics];
        }
        if crate::sph::is_sph(k) {
            return if k == "sph_inlet" {
                vec![Physics::Cfd, Physics::Fluids, Physics::Thermal]
            } else {
                vec![Physics::Cfd, Physics::Thermal]
            };
        }
        if crate::cfd::is_cfd(k) {
            let mut v = vec![Physics::Cfd];
            if self.interfaces.iter().any(|p| matches!(p.domain, Domain::Mech | Domain::Shaft)) {
                v.push(Physics::Mechanics);
            }
            if self.interfaces.iter().any(|p| p.domain == Domain::Heat) || k == "cfd_domain" {
                v.push(Physics::Thermal);
            }
            if k == "cfd_rotor" || k == "cfd_probe" {
                v.push(Physics::Acoustics);
            }
            if k == "cfd_inlet" {
                v.extend([Physics::Fluids, Physics::Chemistry, Physics::Thermal]);
            }
            v.sort();
            v.dedup();
            return v;
        }
        if self.is_family("valvetrain") {
            let mut v = vec![Physics::Mechanics];
            if matches!(k, "vt_hydraulic" | "vt_actuator") {
                v.push(Physics::Fluids);
            }
            v.sort();
            return v;
        }
        if crate::hyd::is_hyd(k) {
            let mut v = vec![Physics::Fluids, Physics::Thermal];
            if self.interfaces.iter().any(|p| matches!(p.domain, Domain::Mech | Domain::Shaft)) {
                v.push(Physics::Mechanics);
            }
            v.sort();
            return v;
        }
        if crate::refrig::is_refrig(k) {
            let mut v = vec![Physics::Fluids, Physics::Thermal];
            if self.interfaces.iter().any(|p| p.domain == Domain::Shaft) {
                v.push(Physics::Mechanics);
            }
            v.sort();
            return v;
        }
        if crate::gas::is_gas(k) {
            let mut v = vec![Physics::Fluids];
            if matches!(
                k,
                "gas_pipe"
                    | "gas_helmholtz"
                    | "gas_quarter_wave"
                    | "gas_muffler"
                    | "gas_mic"
                    | "gas_source"
                    | "gas_ambient"
            ) {
                v.push(Physics::Acoustics);
            }
            if self.interfaces.iter().any(|p| matches!(p.domain, Domain::Mech | Domain::Shaft)) {
                v.push(Physics::Mechanics);
            }
            if matches!(k, "gas_cylinder" | "gas_rotary_rotor" | "gas_combustor" | "gas_duct" | "gas_rocket_nozzle") {
                v.push(Physics::Thermal);
            }
            if matches!(k, "gas_cylinder" | "gas_rotary_rotor" | "gas_combustor" | "gas_duct" | "gas_setup") {
                v.push(Physics::Chemistry);
            }
            v.sort();
            return v;
        }
        if matches!(k, "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region") {
            return vec![Physics::Electric];
        }
        if k == "fe_solid" {
            return vec![Physics::Electric, Physics::Mechanics, Physics::Thermal];
        }
        if crate::mag::is_magnetic(k) {
            let mut v = vec![Physics::Magnetic];
            if self.interfaces.iter().any(|p| p.domain == Domain::Electric) {
                v.push(Physics::Electric);
            }
            if self.interfaces.iter().any(|p| matches!(p.domain, Domain::Mech | Domain::Shaft)) {
                v.push(Physics::Mechanics);
            }
            if self.interfaces.iter().any(|p| p.domain == Domain::Heat) {
                v.push(Physics::Thermal);
            }
            v.sort();
            return v;
        }
        if k.starts_with("el_") {
            let mech =
                self.interfaces.iter().any(|p| matches!(p.domain, Domain::Mech | Domain::Shaft | Domain::Vehicle));
            let heat = self.interfaces.iter().any(|p| p.domain == Domain::Heat);
            let mut v = vec![Physics::Electric];
            if matches!(k, "el_saturable_inductor" | "el_solenoid") {
                v.push(Physics::Magnetic);
            }
            if mech {
                v.push(Physics::Mechanics);
            }
            if heat {
                v.push(Physics::Thermal);
            }
            v.sort();
            return v;
        }
        vec![Physics::Mechanics]
    }

    /// Whether this component belongs to the core Chrono mechanical / FE / vehicle help domain
    /// where the generic mechanical attribute descriptions in [`crate::docs`] apply.
    ///
    /// Derived directly from the component's category, [`CompDef::physics`], and subsystem
    /// membership instead of a manual prefix blocklist, so newly added non-mechanical domains
    /// (`fvm_*`, `pde_*`, `hydro_*`, `rom_*`, `peri_*`, `solid_*`, etc.) never inherit
    /// mismatched generic mechanical help text.
    pub fn is_mechanical_help_domain(&self) -> bool {
        let k = self.kind;
        if !matches!(
            self.cat,
            Cat::Rigid | Cat::Flexible | Cat::Connection | Cat::Boundary | Cat::Analysis | Cat::Vehicle
        ) {
            return false;
        }
        // Core Chrono FE thermal & electrostatic boundary conditions live in Cat::Boundary and
        // intentionally share the generic FE attribute help (T, Tinf, Tenv, emissivity, V, eps).
        if THERMAL_KINDS.contains(&k)
            || matches!(k, "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region" | "fe_solid")
        {
            return true;
        }
        // Exclude dedicated non-core solver / physics domains whose short attribute keys
        // (`k`, `m`, `b`, `mode`, `ratio`, `l1`, ...) carry domain-specific meanings.
        if crate::pde::field2d::is_pde(k)
            || crate::pde::fvm::model::is_fvm(k)
            || crate::pde::fvm::twofluid_model::is_twofluid(k)
            || crate::pde::solid::model::is_solid(k)
            || crate::pde::rf_topopt_comps::is_rf_topopt(k)
            || crate::rf::is_rf(k)
            || crate::topopt::comps::is_topopt_comp(k)
            || crate::electrochem::comps::is_echem(k)
            || crate::mhd::comps::is_mhd(k)
            || crate::soft::cavity_link::is_soft(k)
            || crate::am::is_am(k)
            || crate::wbm_link::is_wbm(k)
            || crate::wbm_link::is_acoustic(k)
            || crate::pde::vibroacoustic_cavity::is_cavity(k)
            || crate::acoustics1d::is_acoustics1d(k)
            || crate::control::is_control(k)
            || crate::life::is_life(k)
            || crate::rotordyn::is_rotordyn(k)
            || crate::sensors::is_sensor(k)
            || crate::mpm::is_mpm(k)
            || k == crate::vbd::VBD_BODY
            || crate::hydro::is_hydro(k)
            || k == "hydro_added_mass"
            || crate::rom::couple::is_rom_coupled(k)
            || k == "peri_solid"
        {
            return false;
        }
        let phys = self.physics();
        phys.len() == 1 && phys[0] == Physics::Mechanics
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn def_index_matches_linear_scan_for_every_registered_component() {
        let lib = library();
        assert!(!lib.is_empty());
        for d in lib {
            let linear = lib.iter().find(|x| x.kind == d.kind).map(|x| x as *const CompDef);
            let indexed = def(d.kind).map(|x| x as *const CompDef);
            assert_eq!(indexed, linear, "def({:?}) diverged from linear scan", d.kind);
        }
        assert!(def("").is_none());
        assert!(def("__nonexistent_component_kind__").is_none());
    }

    #[test]
    fn family_helpers_classify_known_kinds() {
        assert!(is_kind_family("vt_cam", "valvetrain"));
        assert!(is_kind_family("spatial_tendon", "tendon"));
        assert!(is_kind_family("mimic_joint", "tendon"));
        assert!(is_kind_family("hydroelastic_contact", "hydroelastic"));
        assert!(is_kind_family("fe_solid", "fe"));
        assert!(is_kind_family("gas_pipe", "gas"));
        assert!(is_kind_family("body", "mech"));
        assert!(!is_kind_family("vt_cam", "tendon"));
        assert!(def("vt_spring").unwrap().is_family("valvetrain"));
        assert!(def("spatial_tendon").unwrap().is_family("tendon"));
        assert!(def("hydroelastic_contact").unwrap().is_family("hydroelastic"));
    }
}
