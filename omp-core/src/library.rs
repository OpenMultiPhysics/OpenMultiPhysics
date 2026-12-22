//! Component library ("templates"): every component type that can be placed on the model
//! map, with its interfaces, attributes and the Chrono object(s) it maps to.
//!
//! The library is organised by dimension (0D, 1D, 2D, 3D) and, inside each dimension, by
//! category: rigid bodies, flexible bodies, connections, boundary conditions and additional
//! analyses (plus Chrono::Vehicle systems). Objects never carry their own boundary
//! conditions or loads: those come from boundary-condition components wired to them.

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
    let pts_help = "Points the curve passes through, absolute coordinates 'x y z; x y z; …' (a cubic B-spline). The curve is attached to part B.";
    vec![
        {
            let mut d = joint(
                "joint_brake",
                "Joint Brake",
                "⊜",
                "ChLinkLockBrake",
                "Revolute joint with a friction brake. The braking torque Tmax·command(t) opposes the relative rotation, and a sticking coefficient above 1 locks the joint at rest.",
                true,
                vec![
                    num("tmax", "Max. braking torque", "Main", "N·m", 100.0),
                    func("modulation", "Brake command", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 }),
                    num("stick", "Sticking coefficient", "Main", "-", 1.0)
                        .help("ratio of static to dynamic braking torque"),
                    num("fade_tc", "Thermal fade coefficient", "Thermal", "1/K", 0.0).help(
                        "Linear thermal fade slope α_fade [1/K] in μ(T)/μ₀ = clamp(1 + α_fade·(T − T_ref), fade_min, 2); 0 disables fade.",
                    ),
                    num("fade_t_ref", "Fade reference temperature", "Thermal", "K", 293.15)
                        .help("Reference temperature T_ref [K] at which nominal braking torque applies."),
                    num("fade_min", "Minimum fade torque factor", "Thermal", "-", 0.2)
                        .help("Lower clamp on the thermal fade factor μ(T)/μ₀ (0 to 1)."),
                ],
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
            vec![
                num("clearance", "Radial clearance", "Main", "m", 0.001),
                num("diameter", "Pin diameter", "Main", "m", 0.02),
                num("friction", "Friction coefficient", "Main", "-", 0.1),
                num("restitution", "Restitution", "Main", "-", 0.5),
            ],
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
                p.extend(vec![
                    num("offset", "Distance offset (<0: initial)", "Main", "m", -1.0),
                    func("fn", "Distance change f(t)", "Main", "t [s]", "m", FnSpec::Sine { amp: 0.05, freq: 1.0, phase: 0.0, offset: 0.0 }),
                ]);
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
            params: vec![
                vec3("pa", "Follower point (absolute)", "Main", "m", [0.0; 3]),
                text("points", "Curve points", "Main", "0 0 0; 0.5 0.2 0; 1 0 0").help(pts_help),
            ],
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
            params: vec![
                vec3("pa", "Follower point (absolute)", "Main", "m", [0.0; 3]),
                text("points", "Curve points", "Main", "0 0 0; 0.5 0.2 0; 1 0 0").help(pts_help),
                func("fn", "Time law s(t)", "Main", "t [s]", "-", FnSpec::Ramp { y0: 0.0, slope: 0.25 }),
            ],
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
            params: vec![
                vec3("pos", "Vibration reference point", "Main", "m", [0.0; 3]).help("Reference point [m] in absolute world coordinates about which the virtual rotational vibration velocity acts."),
                vec3("v", "Translational vibration velocity", "Main", "m/s", [0.1, 0.0, 0.05]).help("velocity amplitudes of the virtual vibration. Feeders vibrate along an inclined line, so transport needs a component normal to the surface"),
                vec3("w", "Rotational vibration velocity", "Main", "rad/s", [0.0; 3]).help("Virtual rotational vibration velocity amplitudes [rad/s] about the reference point (combines with translational velocity to transport parts along curved or bowl feeders)."),
            ],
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
            params: vec![
                choice("dir_mode", "Direction", "Main", &["Current slope", "Direction (absolute)"], "Current slope"),
                vec3("dir", "Direction (absolute)", "Main", "-", [1.0, 0.0, 0.0]).when("dir_mode", &["Direction (absolute)"]),
            ],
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
            params: vec![num("max_gap", "Max. gap", "Main", "m", 0.01).help("nodes farther than this from the other surface are not tied")],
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
            params: vec![text("cm", "Constrained components (CM)", "Main", "123456").help("Nastran CM digits in the axes of the reference body: 1-3 translations x, y, z, 4-6 rotations about x, y, z (nodes with rotations only: beams and shells)")],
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
            params: vec![
                num("force", "Pretension force", "Main", "N", 1e4),
                func("fn", "Preload history (factor)", "Main", "t [s]", "-", FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.1, y1: 1.0 }),
                num("t_lock", "Lock time", "Main", "s", 0.15).help("Simulation time [s] at which the pretension force motor switches off and the section locks at its reached axial closure so external loads share with the clamped flange."),
                vec3("axis", "Bolt axis (from side a to side b)", "Main", "-", [0.0, 0.0, 1.0]),
                num("ref_mass", "Reference mass", "Advanced", "kg", 1e-3).help("Small auxiliary mass [kg] assigned to the two internal RBE3 reference bodies at the cut faces (should be negligible compared to the bolt mass, yet large enough for numerical conditioning)."),
            ],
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
            params: vec![vec3("pos", "Outlet position (absolute)", "Main", "m", [0.0; 3]).help("Initial position of the sliding beam outlet in absolute world coordinates [m], attached to the guide body frame.")],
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
                let peri_mats: &'static [&'static str] = crate::assemble::PERI_MATERIALS;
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
            params: vec![
                num("mass", "Added mass", "Main", "kg", 1.0),
                vec3("offset", "Center of the added mass (body frame)", "Main", "m", [0.0; 3]),
                vec3("ixx", "Added moments of inertia", "Main", "kg·m²", [0.0; 3]),
                vec3("ixy", "Added products of inertia", "Main", "kg·m²", [0.0; 3]),
            ],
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
            params: vec![
                vec3("m", "Added mass (x, y, z)", "Main", "kg", [10.0, 10.0, 10.0]),
                vec3("j", "Added inertia (rx, ry, rz)", "Main", "kg·m²", [0.0; 3]),
                choice("frame", "Coefficient axes", "Main", &["Inertial (absolute)", "Body"], "Inertial (absolute)"),
            ],
        },
    ]
}

fn two_point(default_b: [f64; 3]) -> Vec<ParamDef> {
    vec![
        choice("pt_mode", "Points given", "Placement", &["Absolute", "Relative to parts", "Part origins"], "Absolute"),
        vec3("pa", "Point on A", "Placement", "m", [0.0; 3]).when("pt_mode", &["Absolute", "Relative to parts"]),
        vec3("pb", "Point on B", "Placement", "m", default_b).when("pt_mode", &["Absolute", "Relative to parts"]),
    ]
}

const FN_T: (&str, &str) = ("t [s]", "-");

/// Help of the rolling / spinning friction coefficients of contact materials (ChContactMaterial::SetRollingFriction /
/// SetSpinningFriction; both are lengths).
const ROLLING_HELP: &str = "Rolling friction coefficient μ_r, a length (typical 1e-4 … 1e-3 m): the contact resists rolling with a torque of up to μ_r × normal force (a sphere rolling on a plane decelerates at 5·μ_r·g/(7·R)). 0 = off. A contact pair uses the smaller coefficient of its two surfaces, so both need a nonzero value.";
const SPINNING_HELP: &str = "Spinning friction coefficient μ_s, a length (typical 1e-4 … 1e-3 m): the contact resists relative rotation about the contact normal with a torque of up to μ_s × normal force. 0 = off. A contact pair uses the smaller coefficient of its two surfaces, so both need a nonzero value.";

fn build_library() -> Vec<CompDef> {
    use Domain::*;
    use Side::*;
    let shaft2 = |a: &str, b: &str| vec![interface(a, Shaft, false, Left), interface(b, Shaft, false, Right)];
    let mech1 = |n: &str| vec![interface(n, Mech, false, Right)];
    let (fx, fy) = FN_T;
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
            params: vec![num("k", "Torsional stiffness", "Main", "N·m/rad", 1000.0), num("c", "Torsional damping", "Main", "N·m·s/rad", 1.0), num("phase", "Rest phase", "Main", "rad", 0.0)],
        },
        CompDef {
            kind: "elastic_gear",
            name: "Elastic Gear Pair",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "⚙",
            chrono: "ChShaftsElasticGear",
            description: "Gear pair with compliant teeth (stiffness and damping at the contact point).",
            interfaces: shaft2("A", "B"),
            params: vec![
                num("ra", "Primitive radius A", "Main", "m", 0.05),
                num("rb", "Primitive radius B", "Main", "m", 0.1),
                int("teeth_a", "Teeth A", "Main", 0).help("number of teeth; give the tooth counts of both gears (0 = not given: the radii / ratio are used as entered); the common module m = 2·r/z then fixes the geometry"),
                int("teeth_b", "Teeth B", "Main", 0).help("number of teeth; give the tooth counts of both gears (0 = not given: the radii / ratio are used as entered); the common module m = 2·r/z then fixes the geometry"),
                boolean("internal", "Internal gear", "Main", false),
                num("k", "Teeth stiffness", "Main", "N/m", 1e8),
                num("c", "Teeth damping", "Main", "N·s/m", 1e3),
                num("module_mm", "Normal module m_n", "Geometry / NVH", "mm", 0.0)
                    .help("Normal module [mm] (0 = infer from pitch radius or default 3 mm)."),
                num("pressure_angle_deg", "Pressure angle α_n", "Geometry / NVH", "deg", 20.0),
                num("helix_angle_deg", "Helix angle β", "Geometry / NVH", "deg", 0.0)
                    .help("Helix angle [deg] (0 = spur gear; non-zero = helical gear)."),
                num("face_width_mm", "Face width b", "Geometry / NVH", "mm", 0.0)
                    .help("Common working face width [mm] (0 = infer 10·m_n or default 25 mm)."),
                num("tip_relief_um", "Tip relief C_a", "Geometry / NVH", "µm", 0.0),
                boolean("time_varying_mesh", "Time-varying mesh stiffness", "Geometry / NVH", false)
                    .help("Modulate elastic_gear mesh stiffness k_m(θ) and static transmission error e(θ) at tooth-pass harmonics."),
            ],
        },
        CompDef {
            kind: "gear",
            name: "Gear Pair",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "⚙",
            chrono: "ChShaftsGear",
            description: "Ideal gear: ω_out = ratio · ω_in. Use a negative ratio for an external gear pair.",
            interfaces: vec![
                interface("in", Shaft, false, Left),
                interface("out", Shaft, false, Right),
                interface("heat", Heat, false, Bottom),
            ],
            params: vec![
                num("ratio", "Transmission ratio", "Main", "-", -0.5).help("speed ratio ω_out / ω_in (the inverse of a reduction ratio i = ω_in / ω_out); negative for an external gear pair, so a 3.5:1 reduction of an external pair is −1/3.5"),
                int("teeth_in", "Teeth input", "Main", 0).help("number of teeth of the input gear; give both counts (0 = not given: the ratio is used as entered); then |ratio| = z_in / z_out and the sign of the ratio is kept"),
                int("teeth_out", "Teeth output", "Main", 0).help("number of teeth of the output gear (see Teeth input)"),
                num("eta", "Mesh efficiency η", "Losses", "-", 1.0).help("Meshing efficiency η in (0, 1]; 1.0 = ideal lossless gear. When η < 1, mesh loss P_loss = (1 − η)·|T_in·ω_in| adds input drag torque and feeds heat into the optional 'heat' interface."),
                num("module_mm", "Normal module m_n", "Geometry / NVH", "mm", 0.0)
                    .help("Normal module [mm] (0 = infer from pitch radius or default 3 mm)."),
                num("pressure_angle_deg", "Pressure angle α_n", "Geometry / NVH", "deg", 20.0),
                num("helix_angle_deg", "Helix angle β", "Geometry / NVH", "deg", 0.0)
                    .help("Helix angle [deg] (0 = spur gear; non-zero = helical gear)."),
                num("face_width_mm", "Face width b", "Geometry / NVH", "mm", 0.0)
                    .help("Common working face width [mm] (0 = infer 10·m_n or default 25 mm)."),
                num("tip_relief_um", "Tip relief C_a", "Geometry / NVH", "µm", 0.0),
                boolean("time_varying_mesh", "Time-varying mesh stiffness", "Geometry / NVH", false)
                    .help("Include time-varying mesh stiffness modulation in NVH post-analysis."),
            ],
        },
        CompDef {
            kind: "gearbox",
            name: "Gearbox on Housing",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[Dim::D3],
            icon: "G",
            chrono: "ChShaftsGearbox / ChShaftsGearboxAngled",
            description: "Gear pair whose reaction torque acts on a 3D housing body. The shafts are parallel or angled (bevel).",
            interfaces: vec![
                interface("in", Shaft, false, Left),
                interface("out", Shaft, false, Right),
                interface("housing", Mech, false, Bottom),
                interface("heat", Heat, false, Top),
            ],
            params: vec![
                choice("type", "Type", "Main", &["Parallel shafts", "Angled (bevel)"], "Parallel shafts"),
                num("ratio", "Transmission ratio", "Main", "-", 0.5).help("speed ratio ω_out / ω_in; negative when the output turns against the input (external gear pair)"),
                int("teeth_in", "Teeth input", "Main", 0).help("number of teeth of the input gear; give both counts (0 = not given: the ratio is used as entered); then |ratio| = z_in / z_out and the sign of the ratio is kept"),
                int("teeth_out", "Teeth output", "Main", 0).help("number of teeth of the output gear (see Teeth input)"),
                vec3("dir", "Shaft direction (housing frame)", "Main", "-", [0.0, 0.0, 1.0]).when("type", &["Parallel shafts"]),
                vec3("dir1", "Input direction (housing frame)", "Main", "-", [1.0, 0.0, 0.0]).when("type", &["Angled (bevel)"]).help("Direction vector [-] of the input shaft in the housing body frame (normalized automatically; used by angled / bevel gearboxes)."),
                vec3("dir2", "Output direction (housing frame)", "Main", "-", [0.0, 1.0, 0.0]).when("type", &["Angled (bevel)"]).help("Direction vector [-] of the output shaft in the housing body frame (normalized automatically; used by angled / bevel gearboxes)."),
                num("eta", "Mesh efficiency η", "Losses", "-", 1.0).help("Meshing efficiency η in (0, 1]; 1.0 = ideal lossless gearbox. When η < 1, mesh loss P_loss = (1 − η)·|T_in·ω_in| adds input drag torque and feeds heat into the optional 'heat' interface."),
                num("module_mm", "Normal module m_n", "Geometry / NVH", "mm", 0.0)
                    .help("Normal module [mm] (0 = infer from pitch radius or default 3 mm)."),
                num("pressure_angle_deg", "Pressure angle α_n", "Geometry / NVH", "deg", 20.0),
                num("helix_angle_deg", "Helix angle β", "Geometry / NVH", "deg", 0.0)
                    .help("Helix angle [deg] (0 = spur gear; non-zero = helical gear)."),
                num("face_width_mm", "Face width b", "Geometry / NVH", "mm", 0.0)
                    .help("Common working face width [mm] (0 = infer 10·m_n or default 25 mm)."),
                num("tip_relief_um", "Tip relief C_a", "Geometry / NVH", "µm", 0.0),
                boolean("time_varying_mesh", "Time-varying mesh stiffness", "Geometry / NVH", false)
                    .help("Include time-varying mesh stiffness modulation in NVH post-analysis."),
            ],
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
            params: vec![
                num("tmax", "Max. transmitted torque", "Main", "N·m", 200.0),
                func("modulation", "Engagement", "Main", fx, fy, FnSpec::Step { t0: 0.5, y0: 0.0, t1: 1.0, y1: 1.0 }).help("0 = open, 1 = fully engaged"),
                num("fade_tc", "Thermal fade coefficient", "Thermal", "1/K", 0.0).help("Linear thermal fade slope α_fade [1/K] in μ(T)/μ₀ = clamp(1 + α_fade·(T − T_ref), fade_min, 2); 0 disables fade."),
                num("fade_t_ref", "Fade reference temperature", "Thermal", "K", 293.15).help("Reference temperature T_ref [K] at which nominal clutch torque applies."),
                num("fade_min", "Minimum fade torque factor", "Thermal", "-", 0.2).help("Lower clamp on the thermal fade factor μ(T)/μ₀ (0 to 1)."),
            ],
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
            params: vec![
                choice("mode", "Mode", "Main", &["Jamming", "Ratcheting"], "Jamming"),
                int("teeth", "Ratchet teeth", "Main", 24).when("mode", &["Ratcheting"]),
                boolean("reverse", "Free in reverse direction", "Main", false).help("off: A may overrun B forward and drives B backward; on: A may turn backward relative to B and drives B forward (bicycle freewheel, A = sprocket)"),
            ],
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
            params: vec![
                num("tmax", "Max. braking torque", "Main", "N·m", 100.0),
                func("modulation", "Brake command", "Main", fx, fy, FnSpec::Step { t0: 1.0, y0: 0.0, t1: 1.2, y1: 1.0 }).help("0 to 1"),
                num("fade_tc", "Thermal fade coefficient", "Thermal", "1/K", 0.0).help("Linear thermal fade slope α_fade [1/K] in μ(T)/μ₀ = clamp(1 + α_fade·(T − T_ref), fade_min, 2); 0 disables fade."),
                num("fade_t_ref", "Fade reference temperature", "Thermal", "K", 293.15).help("Reference temperature T_ref [K] at which nominal braking torque applies."),
                num("fade_min", "Minimum fade torque factor", "Thermal", "-", 0.2).help("Lower clamp on the thermal fade factor μ(T)/μ₀ (0 to 1)."),
            ],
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
            params: vec![func("speed", "Speed", "Main", fx, "rad/s", FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.5, y1: 100.0 })],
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
            params: vec![func("angle", "Angle", "Main", fx, "rad", FnSpec::Sine { amp: 0.5, freq: 1.0, phase: 0.0, offset: 0.0 })],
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
            params: vec![func("torque", "Torque", "Main", fx, "N·m", FnSpec::Const { v: 10.0 }).when("@study", TIME_STUDIES), num("amp", "Torque amplitude", "Main", "N·m", 10.0).when("@study", FREQ_STUDY).help("Harmonic torque amplitude A [N·m] applied between the output and stator shafts in a frequency-domain study: T(t) = A·cos(ωt + φ)."), phase_param()],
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
            params: vec![func("torque", "Torque", "Main", fx, "N·m", FnSpec::Const { v: 10.0 }).when("@study", TIME_STUDIES), num("amp", "Torque amplitude", "Main", "N·m", 10.0).when("@study", FREQ_STUDY).help("Harmonic torque amplitude A [N·m] applied to the shaft in a frequency-domain study: T(t) = A·cos(ωt + φ)."), phase_param()],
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
            params: vec![
                func("curve", "Torque curve", "Main", "ω [rad/s]", "N·m", FnSpec::Table { pts: vec![[-100.0, 0.0], [0.0, 150.0], [200.0, 300.0], [400.0, 320.0], [600.0, 250.0], [700.0, 0.0]] })
                    .help("Full-load torque as a function of crankshaft speed"),
                func("throttle", "Throttle", "Main", fx, fy, FnSpec::Const { v: 1.0 }).help("0 to 1"),
            ],
        },
        CompDef {
            kind: "planetary",
            name: "Planetary Gear",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "☉",
            chrono: "ChShaftsPlanetary",
            description: "Planetary gear set obeying Willis' formula. The ordinary ratio t0 = ω_sun/ω_ring with the carrier held equals −Z_ring/Z_sun.",
            interfaces: vec![
                interface("carrier", Shaft, false, Left),
                interface("ring", Shaft, false, Right),
                interface("sun", Shaft, false, Bottom),
                interface("heat", Heat, false, Top),
            ],
            params: vec![
                num("t0", "Ordinary ratio", "Main", "-", -2.5).help("Willis ordinary speed ratio t0 = ω_sun / ω_ring with the carrier held (ω_sun = (1 − t0)·ω_carrier + t0·ω_ring; −Z_ring / Z_sun for a standard internal-ring epicyclic set, must not equal 1; overridden when both tooth counts are nonzero)"),
                int("teeth_sun", "Teeth sun", "Main", 0).help("number of teeth of the sun gear; give both counts (0 = not given: t0 is used as entered); then t0 = −z_ring / z_sun"),
                int("teeth_ring", "Teeth ring", "Main", 0).help("number of teeth of the ring gear (see Teeth sun)"),
                num("eta", "Mesh efficiency η", "Losses", "-", 1.0).help("Carrier-frame rolling mesh efficiency η in (0, 1]; 1.0 = ideal lossless planetary set. When η < 1, internal mesh drag acts between sun and carrier and feeds loss power into the optional 'heat' interface."),
                num("module_mm", "Normal module m_n", "Geometry / NVH", "mm", 0.0)
                    .help("Normal module [mm] (0 = infer from pitch radius or default 3 mm)."),
                num("pressure_angle_deg", "Pressure angle α_n", "Geometry / NVH", "deg", 20.0),
                num("helix_angle_deg", "Helix angle β", "Geometry / NVH", "deg", 0.0)
                    .help("Helix angle [deg] (0 = spur gear; non-zero = helical gear)."),
                num("face_width_mm", "Face width b", "Geometry / NVH", "mm", 0.0)
                    .help("Common working face width [mm] (0 = infer 10·m_n or default 25 mm)."),
                num("tip_relief_um", "Tip relief C_a", "Geometry / NVH", "µm", 0.0),
                boolean("time_varying_mesh", "Time-varying mesh stiffness", "Geometry / NVH", false)
                    .help("Include time-varying mesh stiffness modulation in NVH post-analysis."),
            ],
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
            params: vec![
                func("capacity", "Capacity factor K(SR)", "Main", "speed ratio", "rad/s/√(N·m)", FnSpec::Table { pts: vec![[0.0, 15.0], [0.25, 15.0], [0.5, 15.5], [0.75, 17.0], [0.9, 26.0], [1.0, 1000.0]] }),
                func("torque_ratio", "Torque ratio TR(SR)", "Main", "speed ratio", "-", FnSpec::Table { pts: vec![[0.0, 2.0], [0.25, 1.8], [0.5, 1.5], [0.75, 1.15], [1.0, 1.0]] }),
                num("visc_drag", "Viscous churning drag", "Thermal", "N·m·s/rad", 0.0).help("Optional oil-churning viscous drag coefficient c_visc [N·m·s/rad] between impeller and turbine (0 = disabled)."),
                num("visc_beta", "Oil viscosity exponent β", "Thermal", "K", 0.0).help("Arrhenius oil viscosity exponent β [K] in μ(T)/μ_ref = exp(β·(1/T − 1/T_ref)); 0 = constant viscosity."),
                num("visc_t_ref", "Oil reference temperature", "Thermal", "K", 353.15).help("Reference oil temperature T_ref [K] for viscous churning drag."),
            ],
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
                p.extend(vec![
                    func("input", "Valve command", "Main", fx, fy, FnSpec::Sine { amp: 1.0, freq: 0.5, phase: 0.0, offset: 0.0 }).help("−1 to 1"),
                    num("p_pump", "Pump pressure", "Circuit", "Pa", 7.6e6),
                    num("p_tank", "Tank pressure", "Circuit", "Pa", 0.541e6),
                    num("l1", "Initial chamber length 1", "Cylinder", "m", 0.221),
                    num("l2", "Initial chamber length 2", "Cylinder", "m", 0.221),
                    num("p1", "Initial chamber pressure 1", "Cylinder", "Pa", 4.163e6),
                    num("p2", "Initial chamber pressure 2", "Cylinder", "Pa", 3.461e6),
                    num("f0", "Initial load (0 = none)", "Cylinder", "N", 0.0).help("Force the cylinder carries at the start (positive pushes A and B apart): the piston-side initial pressure is then set to (f0 + p2·A2)/A1, replacing 'Initial chamber pressure 1'"),
                    num("piston_d", "Piston diameter", "Cylinder", "m", 0.08).help("bore; piston-side area A1 = π·D²/4"),
                    num("rod_d", "Rod diameter", "Cylinder", "m", 0.035).help("rod-side area A2 = π·(D² − d²)/4. The force is p1·A1 − p2·A2 minus Chrono's fixed viscous friction of 1e5 N·s/m and end-stop dampers"),
                ]);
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
            params: vec![vec3("axis", "Axis (body frame)", "Main", "-", [0.0, 0.0, 1.0])],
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
            params: vec![vec3("axis", "Direction (body frame)", "Main", "-", [1.0, 0.0, 0.0]), vec3("pos", "Point (body frame)", "Main", "m", [0.0; 3]).help("Attachment point [m] in the body's local reference frame where the translational shaft force acts.")],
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
            vec![vec3("axis_b", "Shaft direction of B (absolute)", "Placement", "-", [0.0; 3]).help("direction of B's shaft for an angled Cardan joint; 0 0 0: both cross arms perpendicular to the axis")],
        ),
        joint("fixed_joint", "Fixed Joint", "▣", "ChLinkMateFix", "Welds two frames together.", false, vec![]),
        joint("planar", "Planar Joint", "▱", "ChLinkMatePlanar", "Keeps two planes coincident (plane normal = axis).", true, vec![]),
        joint("parallel", "Parallel Axes", "∥", "ChLinkMateParallel", "Keeps the two Z axes parallel (2 rotational constraints).", true, vec![]),
        joint("orthogonal", "Orthogonal Axes", "⊥", "ChLinkMateOrthogonal", "Keeps an axis of A perpendicular to an axis of B (1 constraint).", true, vec![vec3("axis_b", "Axis of B (absolute)", "Placement", "-", [0.0; 3]).help("0 0 0: the X axis of the joint frame")]),
        joint("distance_z", "Distance Along Axis", "↕", "ChLinkMateDistanceZ", "Keeps a given distance along the Z axis between the two frames.", true, vec![num("distance", "Distance", "Main", "m", 0.0)]),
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
            vec![
                boolean("cx", "Constrain X", "DOFs", true),
                boolean("cy", "Constrain Y", "DOFs", true),
                boolean("cz", "Constrain Z", "DOFs", true),
                boolean("crx", "Constrain rotation X", "DOFs", false),
                boolean("cry", "Constrain rotation Y", "DOFs", false),
                boolean("crz", "Constrain rotation Z", "DOFs", false),
            ],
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
                p.push(vec3("axis", "Revolute axis (absolute)", "Placement", "-", [0.0, 0.0, 1.0]));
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
                p.push(vec3("axis", "Revolute axis (absolute)", "Placement", "-", [0.0, 0.0, 1.0]));
                p.push(vec3("dir_x", "Translation direction (absolute)", "Placement", "-", [1.0, 0.0, 0.0]));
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
                p.extend(vec![
                    choice("law", "Force law", "Main", &["Linear", "Nonlinear table"], "Linear"),
                    num("k", "Stiffness", "Main", "N/m", 1000.0).when("law", &["Linear"]),
                    num("c", "Damping", "Main", "N·s/m", 10.0),
                    func("f_defl", "Spring force F(deflection)", "Main", "deflection [m]", "N", FnSpec::Table { pts: vec![[-0.1, -200.0], [0.0, 0.0], [0.1, 100.0]] }).when("law", &["Nonlinear table"]),
                    num("l0", "Rest length (<0: initial)", "Main", "m", -1.0),
                    func("force", "Actuator force", "Main", fx, "N", FnSpec::Const { v: 0.0 }).help("positive pushes A and B apart. The 'force' output channel uses the same sign: a stretched spring reports a negative force"),
                    num("c_temp_tc", "Damping temperature coefficient", "Thermal", "1/K", 0.0).help("Exponential damping temperature coefficient α_c [1/K] in c(T) = c₀·exp(α_c·(T − T_ref)); 0 = constant damping."),
                    num("c_t_ref", "Damping reference temperature", "Thermal", "K", 293.15).help("Reference temperature T_ref [K] at which nominal damping c₀ applies."),
                ]);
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
                p.extend(vec![
                    num("k", "Stiffness", "Main", "N·m/rad", 100.0),
                    num("c", "Damping", "Main", "N·m·s/rad", 1.0),
                    num("angle0", "Rest angle", "Main", "rad", 0.0).help("relative to the initial configuration; the 'angle' output is the deflection from this rest angle"),
                    func("torque", "Actuator torque", "Main", fx, "N·m", FnSpec::Const { v: 0.0 }),
                    num("c_temp_tc", "Damping temperature coefficient", "Thermal", "1/K", 0.0).help("Exponential damping temperature coefficient α_c [1/K] in c(T) = c₀·exp(α_c·(T − T_ref)); 0 = constant damping."),
                    num("c_t_ref", "Damping reference temperature", "Thermal", "K", 293.15).help("Reference temperature T_ref [K] at which nominal damping c₀ applies."),
                ]);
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
                p.extend(vec![
                    choice("type", "Type", "Main", BUSHING_TYPES, "Generic (6 DOF)"),
                    vec3("kt", "Translational stiffness", "Main", "N/m", [1e5, 1e5, 1e5]),
                    vec3("ct", "Translational damping", "Main", "N·s/m", [1e2, 1e2, 1e2]),
                    vec3("kr", "Rotational stiffness", "Main", "N·m/rad", [1e3, 1e3, 1e3]).when("type", &["Generic (6 DOF)", "Mate (6 DOF, ChLinkMate-style)"]),
                    vec3("cr", "Rotational damping", "Main", "N·m·s/rad", [1.0, 1.0, 1.0]).when("type", &["Generic (6 DOF)", "Mate (6 DOF, ChLinkMate-style)"]),
                    vec3("yield", "Plastic yield force", "Main", "N", [1e3, 1e3, 1e3]).when("type", &["Plastic (translations)"]).help("Force beyond which the translational bushing deforms plastically."),
                ]);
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
            description: "Kinematic gear coupling between two rotating bodies (spur, helical, internal or epicyclic). The shafts go through the body origins or through given points. Combine with revolute joints.",
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: vec![
                num("ra", "Primitive radius A", "Main", "m", 0.1),
                num("rb", "Primitive radius B", "Main", "m", 0.2),
                int("teeth_a", "Teeth A", "Main", 0).help("number of teeth; give the tooth counts of both gears (0 = not given: the radii / ratio are used as entered); the common module m = 2·r/z then fixes the geometry"),
                int("teeth_b", "Teeth B", "Main", 0).help("number of teeth; give the tooth counts of both gears (0 = not given: the radii / ratio are used as entered); the common module m = 2·r/z then fixes the geometry"),
                boolean("epicyclic", "Internal (epicyclic) gear", "Main", false),
                vec3("axis", "Shaft axis (body A frame)", "Main", "-", [0.0, 0.0, 1.0]).help("direction of both parallel shafts, in the frame of body A at the start; body B takes the same direction in space"),
                num("alpha", "Pressure angle", "Main", "deg", 20.0),
                num("beta", "Helix angle", "Main", "deg", 0.0),
                choice("shafts", "Shafts through", "Placement", &["Body origins", "Absolute points"], "Body origins"),
                vec3("pos_a", "Point on shaft A (absolute)", "Placement", "m", [0.0; 3]).when("shafts", &["Absolute points"]),
                vec3("pos_b", "Point on shaft B (absolute)", "Placement", "m", [0.0; 3]).when("shafts", &["Absolute points"]),
            ],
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
            params: vec![num("ra", "Pulley radius A", "Main", "m", 0.1), num("rb", "Pulley radius B", "Main", "m", 0.2), int("teeth_a", "Teeth A (toothed belt)", "Main", 0).help("number of teeth; give the tooth counts of both gears (0 = not given: the radii / ratio are used as entered); the common module m = 2·r/z then fixes the geometry"), int("teeth_b", "Teeth B (toothed belt)", "Main", 0).help("number of teeth; give the tooth counts of both gears (0 = not given: the radii / ratio are used as entered); the common module m = 2·r/z then fixes the geometry"), vec3("axis", "Shaft axis (body A frame)", "Main", "-", [0.0, 0.0, 1.0]).help("direction of both parallel shafts, in the frame of body A at the start; body B takes the same direction in space")],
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
                p.push(num("pitch", "Thread pitch (per turn)", "Main", "m", 0.01));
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
            description: "Pinion on body A (axis = pinion Z) meshing with a rack on body B (rack along X).",
            interfaces: vec![interface("pinion", Mech, false, Left), interface("rack", Mech, false, Right)],
            params: vec![
                num("radius", "Pinion radius", "Main", "m", 0.05),
                num("alpha", "Pressure angle", "Main", "deg", 20.0),
                vec3("pinion_pos", "Pinion center (absolute)", "Main", "m", [0.0; 3]).help("Center of the pinion pitch circle in absolute world coordinates [m]."),
                vec3("pinion_axis", "Pinion axis (absolute)", "Main", "-", [0.0, 0.0, 1.0]).help("Pinion rotation axis direction [-] in absolute world coordinates (normalized automatically)."),
                vec3("rack_dir", "Rack direction (absolute)", "Main", "-", [1.0, 0.0, 0.0]).help("Rack translation direction [-] in absolute world coordinates (normalized automatically; perpendicular to the pinion axis)."),
            ],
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
            params: {
                let mut p = location_params(true, [0.0, 0.0, 1.0]);
                p.insert(0, choice("mode", "Control", "Main", &["Angle", "Speed", "Torque"], "Speed"));
                p.push(func("fn", "Set-point", "Main", fx, "rad | rad/s | N·m", FnSpec::Const { v: std::f64::consts::PI }));
                p.push(choice("guide", "Guide constraint", "Main", &["Revolute", "Cylindrical", "Free"], "Revolute"));
                p
            },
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
            params: {
                let mut p = location_params(true, [1.0, 0.0, 0.0]);
                p.insert(0, choice("mode", "Control", "Main", &["Position", "Speed", "Force"], "Position"));
                p.push(func("fn", "Set-point", "Main", fx, "m | m/s | N", FnSpec::Sine { amp: 0.1, freq: 1.0, phase: 0.0, offset: 0.0 }));
                p.push(choice("guide", "Guide constraint", "Main", &["Prismatic", "Free"], "Prismatic"));
                p
            },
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
            params: vec![
                boolean("cx", "Fix X", "DOFs", true),
                boolean("cy", "Fix Y", "DOFs", true),
                boolean("cz", "Fix Z", "DOFs", true),
                boolean("crx", "Fix rotation X", "DOFs", true).help("bodies and beam/shell nodes"),
                boolean("cry", "Fix rotation Y", "DOFs", true),
                boolean("crz", "Fix rotation Z", "DOFs", true),
            ],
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
            params: vec![
                func("x", "Displacement X", "Motion", fx, "m", FnSpec::Const { v: 0.0 }),
                func("y", "Displacement Y", "Motion", fx, "m", FnSpec::Const { v: 0.0 }),
                func("z", "Displacement Z", "Motion", fx, "m", FnSpec::Sine { amp: 0.01, freq: 1.0, phase: 0.0, offset: 0.0 }),
                vec3("axis", "Rotation axis", "Motion", "-", [0.0, 0.0, 1.0]),
                func("angle", "Rotation angle", "Motion", fx, "rad", FnSpec::Const { v: 0.0 }),
            ],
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
            params: vec![
                choice("type", "Type", "Main", &["Force", "Moment"], "Force"),
                choice("mode", "Definition", "Main", &["Direction × f(t)", "Components fx(t), fy(t), fz(t)"], "Direction × f(t)").when("@study", TIME_STUDIES),
                vec3("dir", "Direction × magnitude", "Main", "N | N·m", [0.0, 0.0, 1.0]).when("mode", &["Direction × f(t)"]).help("force (or moment) vector; in a frequency-domain study its amplitude vector"),
                func("fn", "Time history", "Main", fx, fy, FnSpec::Const { v: 1.0 }).when("mode", &["Direction × f(t)"]).when("@study", TIME_STUDIES),
                func("fx", "X component", "Main", fx, "N | N·m", FnSpec::Const { v: 0.0 }).when("mode", &["Components fx(t), fy(t), fz(t)"]).when("@study", TIME_STUDIES),
                func("fy", "Y component", "Main", fx, "N | N·m", FnSpec::Const { v: 0.0 }).when("mode", &["Components fx(t), fy(t), fz(t)"]).when("@study", TIME_STUDIES),
                func("fz", "Z component", "Main", fx, "N | N·m", FnSpec::Const { v: 1.0 }).when("mode", &["Components fx(t), fy(t), fz(t)"]).when("@study", TIME_STUDIES),
                phase_param(),
                vec3("point", "Application point (bodies)", "Main", "m", [0.0; 3]).help("world coordinates at t = 0 of the material point on the body (moves with the body while keeping the force's global direction); with Body-fixed vectors or Body-fixed application point, coordinates in the body's reference frame"),
                boolean("local", "Body-fixed (local) vectors", "Main", false),
                boolean("point_local", "Body-fixed application point (local coords)", "Main", false)
                    .when("type", &["Force"])
                    .when("local", &["false"])
                    .help("Interpret 'point' directly in the body's reference frame while the force vector keeps its global direction."),
                boolean("point_space_fixed", "Space-fixed application point (world-pinned)", "Main", false)
                    .when("type", &["Force"])
                    .when("local", &["false"])
                    .when("point_local", &["false"])
                    .help("Keep the application point frozen in world coordinates as the body translates (adds Eulerian torque (point − x_body) × F)."),
                choice("distribute", "On node sets", "Main", &["Total (split equally)", "Per node"], "Total (split equally)"),
            ],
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
            params: vec![
                num("p", "Pressure", "Main", "Pa", 1000.0).help("pressure (amplitude in a frequency-domain study)"),
                func("fn", "Time history", "Main", fx, fy, FnSpec::Const { v: 1.0 }).when("@study", TIME_STUDIES),
                phase_param(),
                boolean("flip", "Reverse direction", "Main", false),
                boolean("follower", "Follower load (deformed area)", "Main", false).help("Update pressure direction and area with the deformed surface triangles and assemble the exact analytical load-stiffness Jacobian for nonlinear 3D FE solids (not supported on multiphysics parts)."),
                text("source_channel", "Pressure channel (optional)", "Main", "").help("Optional result channel ('Component | channel', e.g. 'Enclosure | pressure' [Pa]) driving the live pressure load Δp(t) = p_channel(t) − p_ref in Transient studies; leave empty to use 'p · fn(t)'."),
                num("p_ref", "Reference pressure p_ref", "Main", "Pa", 0.0).help("Reference/ambient pressure p_ref [Pa] subtracted from 'source_channel' to form the net gauge pressure load Δp = p_channel − p_ref."),
            ],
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
            params: vec![func("T", "Temperature", "Main", fx, "K", FnSpec::Const { v: 293.15 })],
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
            params: vec![func("q", "Heat flux", "Main", fx, "W/m²", FnSpec::Const { v: 1e4 })],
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
            params: vec![num("h", "Heat transfer coefficient h", "Main", "W/(m²·K)", 25.0), func("Tinf", "Fluid temperature", "Main", fx, "K", FnSpec::Const { v: 293.15 })],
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
            params: vec![func("Tenv", "Environment temperature", "Main", fx, "K", FnSpec::Const { v: 293.15 }), num("emissivity", "Emissivity", "Main", "-", 1.0)],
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
            params: vec![func("q", "Heat generation", "Main", fx, "W/m³", FnSpec::Const { v: 1e5 })],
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
            params: vec![func("V", "Potential", "Main", fx, "V", FnSpec::Const { v: 100.0 }).help("ignored when the pin is wired to a circuit")],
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
            params: vec![func("rho", "Charge density", "Main", fx, "C/m³", FnSpec::Const { v: 1e-6 })],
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
            params: vec![func("sigma_s", "Surface charge density", "Main", fx, "C/m²", FnSpec::Const { v: 1e-6 })],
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
            params: vec![num("eps", "Permittivity", "Main", "F/m", 8.854e-12), num("sigma", "Conductivity", "Main", "S/m", 0.0)],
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
            params: vec![vec3("point", "Point (body frame)", "Main", "m", [0.0; 3])],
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
            params: vec![vec3("pa", "Point on A (body frame)", "Main", "m", [0.0; 3]), vec3("pb", "Point on B (body frame)", "Main", "m", [0.0; 3])],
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
            params: vec![num("t_skip", "Ignore until", "Main", "s", 0.0).help("Initial transient (settling) during which the stress is reported as zero.")],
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
        if let Some(desc) = import_only_description(d.kind) {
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

fn limit_params(unit: &'static str) -> Vec<ParamDef> {
    vec![
        boolean("limits", "Limits", "Limits", false)
            .help("end stops on the joint coordinate, measured from the initial configuration (0 = as assembled)"),
        num("lim_min", "Lower limit", "Limits", unit, -1.0).when("limits", &["true"]),
        num("lim_max", "Upper limit", "Limits", unit, 1.0).when("limits", &["true"]),
    ]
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

impl CompDef {
    /// Physics types the component belongs to: acoustic components (`ac_*`, the WBM analysis),
    /// electrical ones (`el_*` circuits, drives and power electronics, electrostatic potentials;
    /// motors and other electro-mechanical converters with a shaft or mechanical interface count as
    /// mechanics too), thermal loads and conditions, and mechanics for the rest. FE solid parts
    /// carry all three of mechanics, thermal and electric (their physics attribute).
    pub fn physics(&self) -> Vec<Physics> {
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
        // control blocks act on thermal and electrical inputs
        if crate::control::is_control(k) {
            return vec![Physics::Electric, Physics::Thermal];
        }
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
