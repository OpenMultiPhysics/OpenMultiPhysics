//! Component library ("templates"): every component type that can be placed on the model
//! map, with its interfaces, attributes and the Chrono object(s) it maps to.
//!
//! The library is organised by dimension (0D, 1D, 2D, 3D) and, inside each dimension, by
//! category: rigid bodies, flexible bodies, connections, boundary conditions and additional
//! analyses (plus Chrono::Vehicle systems). Objects never carry their own boundary
//! conditions or loads: those come from boundary-condition components wired to them.

use crate::model::{Component, FnSpec, Value};
use std::sync::OnceLock;

/// Dimensional category (library folders).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dim {
    D0,
    D1,
    D2,
    D3,
}

impl Dim {
    pub const ALL: [Dim; 4] = [Dim::D0, Dim::D1, Dim::D2, Dim::D3];
    pub fn name(self) -> &'static str {
        match self {
            Dim::D0 => "0D · lumped / power-train / hydraulics",
            Dim::D1 => "1D · beams, cables, trusses",
            Dim::D2 => "2D · shells",
            Dim::D3 => "3D · bodies, solids, mechanisms, vehicles",
        }
    }
    pub fn short(self) -> &'static str {
        match self {
            Dim::D0 => "0D",
            Dim::D1 => "1D",
            Dim::D2 => "2D",
            Dim::D3 => "3D",
        }
    }
    pub fn color(self) -> [u8; 3] {
        match self {
            Dim::D0 => [214, 140, 52],
            Dim::D1 => [86, 168, 92],
            Dim::D2 => [72, 152, 196],
            Dim::D3 => [150, 110, 200],
        }
    }
}

/// Second level of the library tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cat {
    Rigid,
    Flexible,
    Connection,
    Boundary,
    Analysis,
    Vehicle,
    /// electrical circuits, power electronics and drives (`el_*`)
    Electric,
    /// lumped heat transfer: thermal masses, conduction, convection, radiation (`th_*`)
    Thermal,
    /// gas dynamics, combustion and engines (`gas_*`)
    Gas,
    /// chemistry, mixture thermodynamics and transport studies (`chem_*`, Cantera)
    Chemistry,
    /// computational fluid dynamics: lattice Boltzmann flow domains, immersed bodies, rotors (`cfd_*`, `omp-lbm`)
    Cfd,
    /// refrigeration and heat pump cycles with real refrigerants (`ref_*`, Cantera pure fluids)
    Refrigeration,
    /// valvetrains: cams, followers, pushrods, rockers, springs, hydraulic lost motion and camless actuators (`vt_*`)
    Valvetrain,
    /// magnetics: 0D reluctance networks, 2D/axi and 3D magnetic FEA (`mag_*`)
    Magnetic,
    /// liquid hydraulic and coolant networks: pipes, pumps, valves, cold plates, heat exchangers, water hammer (`hyd_*`)
    Hydraulics,
}

impl Cat {
    pub const ALL: [Cat; 15] = [Cat::Rigid, Cat::Flexible, Cat::Connection, Cat::Boundary, Cat::Analysis, Cat::Vehicle, Cat::Electric, Cat::Magnetic, Cat::Thermal, Cat::Gas, Cat::Valvetrain, Cat::Hydraulics, Cat::Refrigeration, Cat::Chemistry, Cat::Cfd];
    pub fn name(self) -> &'static str {
        match self {
            Cat::Rigid => "Rigid bodies",
            Cat::Flexible => "Flexible bodies",
            Cat::Connection => "Connections",
            Cat::Boundary => "Boundary conditions",
            Cat::Analysis => "Additional analysis",
            Cat::Vehicle => "Vehicle (Chrono::Vehicle)",
            Cat::Electric => "Electrical circuits, power electronics, drives",
            Cat::Magnetic => "Magnetics (0D reluctance, 2D / 3D FEA)",
            Cat::Thermal => "Heat transfer (lumped thermal network)",
            Cat::Gas => "Gas dynamics, combustion & engines (Cantera)",
            Cat::Chemistry => "Chemistry (Cantera)",
            Cat::Cfd => "CFD (LBM, SPH and finite volume)",
            Cat::Refrigeration => "Refrigeration & heat pumps (real refrigerants, Cantera)",
            Cat::Valvetrain => "Valvetrain (cams, followers, springs, hydraulic and camless actuation)",
            Cat::Hydraulics => "Liquid hydraulics & coolant loops (pipes, pumps, valves, water hammer)",
        }
    }
}

/// Physical domain of an interface: what can be wired to what.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Domain {
    /// 3D mechanical frame (rigid body, FEA node or node set / surface)
    Mech,
    /// 1D rotational shaft (ChShaft)
    Shaft,
    /// Chrono::Vehicle subsystem interface
    Vehicle,
    /// acoustic (WBM) model built on the map
    Acoustic,
    /// electrical pin (circuit node)
    Electric,
    /// magnetic flux / FE domain interface (`mag_*`)
    Magnetic,
    /// control signal bundle between a controller, a converter and a machine
    Signal,
    /// heat interface of the lumped thermal network (also wires to painted surfaces of thermal FE parts)
    Heat,
    /// gas flow interface of the gas dynamics network (pipe ends, volumes, valves)
    Gas,
    /// CFD flow domain: immersed bodies, rotors and probes wired to a CFD Fluid Domain
    Fluid,
    /// refrigerant line of a vapor-compression loop (compressor, heat exchangers, valves)
    Refrigerant,
    /// motion chain of a valvetrain (cam, follower, pushrod, rocker, valve, springs, valve lift to an engine cylinder)
    Valvetrain,
    /// liquid line of a hydraulic or coolant network (pipes, pumps, valves, cold plates, tanks)
    Liquid,
    /// duct acoustic interface of the 1D transfer-matrix duct chain (`duct_*`: source, pipes, chambers, resonators, end)
    Duct,
}

impl Domain {
    pub fn name(self) -> &'static str {
        match self {
            Domain::Mech => "3D mechanical",
            Domain::Shaft => "1D shaft",
            Domain::Vehicle => "vehicle system",
            Domain::Acoustic => "acoustic model (WBM)",
            Domain::Electric => "electrical pin",
            Domain::Magnetic => "magnetic flux",
            Domain::Signal => "control signal",
            Domain::Heat => "heat",
            Domain::Gas => "gas flow",
            Domain::Fluid => "CFD flow domain",
            Domain::Refrigerant => "refrigerant line",
            Domain::Valvetrain => "valvetrain (motion chain)",
            Domain::Liquid => "liquid line",
            Domain::Duct => "duct acoustic",
        }
    }
    pub fn color(self) -> [u8; 3] {
        match self {
            Domain::Mech => [120, 170, 255],
            Domain::Shaft => [255, 170, 60],
            Domain::Vehicle => [110, 210, 150],
            Domain::Acoustic => [200, 130, 255],
            Domain::Electric => [240, 90, 90],
            Domain::Magnetic => [75, 195, 180],
            Domain::Signal => [150, 150, 160],
            Domain::Heat => [255, 120, 40],
            Domain::Gas => [80, 200, 220],
            Domain::Fluid => [70, 140, 235],
            Domain::Refrigerant => [40, 190, 160],
            Domain::Valvetrain => [190, 150, 90],
            Domain::Liquid => [60, 110, 220],
            Domain::Duct => [255, 130, 200],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Side {
    Left,
    Right,
    Top,
    Bottom,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InterfaceDef {
    pub name: String,
    pub domain: Domain,
    /// Owner interfaces expose the component's own body/shaft/nodes; connector interfaces attach
    /// to an owner (unconnected connector interfaces of joints are grounded).
    pub owner: bool,
    pub side: Side,
}

#[derive(Clone, Debug)]
pub enum ParamKind {
    Num(&'static str),
    Int,
    Vec3(&'static str),
    Bool,
    Choice(&'static [&'static str]),
    /// choice whose options are computed (e.g. element types of a part dimension)
    DynChoice(fn() -> Vec<&'static str>),
    /// function: (x label/unit, y unit)
    Func(&'static str, &'static str),
    Text,
    /// file path: (description, extensions)
    File(&'static str, &'static [&'static str]),
}

impl ParamKind {
    /// Options of a dropdown (`Choice` / `DynChoice`) attribute, or `None` for other kinds.
    pub fn choice_options(&self) -> Option<Vec<&'static str>> {
        match self {
            ParamKind::Choice(o) => Some(o.to_vec()),
            ParamKind::DynChoice(f) => Some(f()),
            _ => None,
        }
    }

    pub fn is_choice(&self) -> bool {
        matches!(self, ParamKind::Choice(_) | ParamKind::DynChoice(_))
    }
}

#[derive(Clone, Debug)]
pub struct ParamDef {
    pub key: &'static str,
    pub label: &'static str,
    pub group: &'static str,
    pub kind: ParamKind,
    pub default: Value,
    pub help: &'static str,
    /// shown only when attribute `.0` has one of the values `.1` (choices by name,
    /// booleans as "true"/"false")
    pub show: Option<(&'static str, &'static [&'static str])>,
    /// second visibility condition (both must hold)
    pub show2: Option<(&'static str, &'static [&'static str])>,
    /// additional visibility conditions (3rd and beyond; all must hold)
    pub show_extra: Vec<(&'static str, &'static [&'static str])>,
}

impl ParamDef {
    pub fn when(mut self, key: &'static str, vals: &'static [&'static str]) -> Self {
        if self.show.is_none() {
            self.show = Some((key, vals));
        } else if self.show2.is_none() {
            self.show2 = Some((key, vals));
        } else {
            self.show_extra.push((key, vals));
        }
        self
    }
    pub fn help(mut self, h: &'static str) -> Self {
        self.help = h;
        self
    }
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
    pub fn visible_in_cases(&self, comp: &Component, study: Option<crate::model::StudyKind>, cases: Option<&crate::model::CaseSetup>) -> bool {
        let test = |c: &Option<(&'static str, &'static [&'static str])>| -> bool {
            match c {
                None => true,
                Some(("@study", vals)) => study.is_none_or(|s| vals.contains(&s.key())),
                Some((k, vals)) => {
                    let pd = def(&comp.kind).and_then(|d| d.param(k)).filter(|p| p.key != self.key);
                    let applies = pd.is_none_or(|p| p.visible_in_cases(comp, study, cases));
                    let v = if applies { comp.params.get(*k).cloned().or_else(|| pd.map(|p| p.default.clone())) } else { pd.map(|p| p.default.clone()) };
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
                            let active: Vec<usize> = cs.cases.iter().enumerate().filter(|(_, c)| c.active).map(|(i, _)| i).collect();
                            let indices: Vec<usize> = if active.is_empty() { (0..cp.values.len()).collect() } else { active };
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

#[derive(Clone, Debug)]
pub struct CompDef {
    pub kind: &'static str,
    pub name: &'static str,
    pub dim: Dim,
    pub cat: Cat,
    /// further library folders the component is listed in
    pub also: &'static [Dim],
    /// glyph drawn in the canvas icon
    pub icon: &'static str,
    pub chrono: &'static str,
    pub description: &'static str,
    pub interfaces: Vec<InterfaceDef>,
    pub params: Vec<ParamDef>,
}

/// Studies in which time histories apply (all but the frequency-domain study).
pub const TIME_STUDIES: &[&str] = &["Transient", "Static", "Modal"];
/// The frequency-domain study.
pub const FREQ_STUDY: &[&str] = &["Frequency"];

/// Loads that become harmonic in a frequency-domain study: (component kind, time-history
/// attribute, amplitude attribute or "" when the amplitude is in other attributes).
pub const HARMONIC_LOADS: &[(&str, &str, &str)] = &[("force", "fn", ""), ("pressure", "fn", ""), ("torque_source", "torque", "amp"), ("applied_torque", "torque", "amp")];

fn phase_param() -> ParamDef {
    num("phase", "Phase", "Main", "deg", 0.0).when("@study", FREQ_STUDY).help("phase of the harmonic load in the frequency-domain study: A·cos(ωt + φ)")
}

pub fn interface(name: &str, domain: Domain, owner: bool, side: Side) -> InterfaceDef {
    InterfaceDef { name: name.into(), domain, owner, side }
}

/// Optional housing (stator) interface of a machine that drives a shaft: wired to a body, the reaction of the shaft torque
/// acts on that body about [`housing_axis`] (a motor's stator, an engine block, a compressor casing); unwired, the
/// reaction goes to the ground.
pub fn housing_interface(side: Side) -> InterfaceDef {
    interface("housing", Domain::Mech, false, side)
}

/// Direction of the shaft in the frame of the body wired to the housing interface.
pub fn housing_axis(group: &'static str) -> ParamDef {
    vec3("housing_axis", "Shaft axis in the housing frame", group, "-", [0.0, 0.0, 1.0]).help("Direction of positive shaft rotation in the frame of the body wired to the 'housing' interface: the reaction of the shaft torque acts on that body about this axis (the stator of a motor, an engine block, a compressor casing). Unused while the housing interface is open (the reaction goes to the ground).")
}

fn pd(key: &'static str, label: &'static str, group: &'static str, kind: ParamKind, default: Value) -> ParamDef {
    ParamDef { key, label, group, kind, default, help: "", show: None, show2: None, show_extra: Vec::new() }
}
pub fn num(key: &'static str, label: &'static str, group: &'static str, unit: &'static str, v: f64) -> ParamDef {
    pd(key, label, group, ParamKind::Num(unit), Value::Num(v))
}
pub fn int(key: &'static str, label: &'static str, group: &'static str, v: i64) -> ParamDef {
    pd(key, label, group, ParamKind::Int, Value::Int(v))
}
pub fn vec3(key: &'static str, label: &'static str, group: &'static str, unit: &'static str, v: [f64; 3]) -> ParamDef {
    pd(key, label, group, ParamKind::Vec3(unit), Value::Vec3(v))
}
pub fn boolean(key: &'static str, label: &'static str, group: &'static str, v: bool) -> ParamDef {
    pd(key, label, group, ParamKind::Bool, Value::Bool(v))
}
pub fn choice(key: &'static str, label: &'static str, group: &'static str, opts: &'static [&'static str], v: &str) -> ParamDef {
    pd(key, label, group, ParamKind::Choice(opts), Value::Choice(v.into()))
}
pub fn func(key: &'static str, label: &'static str, group: &'static str, x: &'static str, y: &'static str, v: FnSpec) -> ParamDef {
    pd(key, label, group, ParamKind::Func(x, y), Value::Func(v))
}
pub fn text(key: &'static str, label: &'static str, group: &'static str, v: &str) -> ParamDef {
    pd(key, label, group, ParamKind::Text, Value::Text(v.into()))
}
pub fn file(key: &'static str, label: &'static str, group: &'static str, desc: &'static str, ext: &'static [&'static str]) -> ParamDef {
    pd(key, label, group, ParamKind::File(desc, ext), Value::Text(String::new()))
}

pub const FACES: [&str; 6] = ["x0", "x1", "y0", "y1", "z0", "z1"];

/// Interface name for a solid face.
pub fn face_interface(face: &str) -> &'static str {
    match face {
        "x0" => "face x0",
        "x1" => "face x1",
        "y0" => "face y0",
        "y1" => "face y1",
        "z0" => "face z0",
        _ => "face z1",
    }
}

/// Joint location options (shared by all joints, motors and frame-based connectors).
pub const LOC_MODES: &[&str] = &["Auto (between parts)", "Absolute", "Relative to A", "Relative to B"];
pub const AXIS_MODES: &[&str] = &["Absolute", "In A frame", "In B frame"];

pub(crate) fn location_params(axis: bool, default_axis: [f64; 3]) -> Vec<ParamDef> {
    let mut p = vec![
        choice("loc_mode", "Location", "Placement", LOC_MODES, "Auto (between parts)").help(
            "Auto: at the finite element node if a beam or shell node is connected. Otherwise at the center of the overlap of the two parts' bounding boxes \
             (or the midpoint of their closest points), or at the body origin when the other side is ground.",
        ),
        vec3("pos", "Absolute position", "Placement", "m", [0.0; 3])
            .when("loc_mode", &["Absolute"])
            .help("Joint or connector frame origin in absolute world coordinates [m] (used when Location is set to Absolute)."),
        vec3("offset", "Offset in the part frame", "Placement", "m", [0.0; 3]).when("loc_mode", &["Relative to A", "Relative to B"]),
    ];
    if axis {
        p.push(choice("axis_mode", "Axis given", "Placement", AXIS_MODES, "Absolute"));
        p.push(vec3("axis", "Axis direction", "Placement", "-", default_axis));
    }
    p
}

fn joint(kind: &'static str, name: &'static str, icon: &'static str, chrono: &'static str, desc: &'static str, axis: bool, extra: Vec<ParamDef>) -> CompDef {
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
        interfaces: vec![interface("A", Domain::Mech, false, Side::Left), interface("B", Domain::Mech, false, Side::Right)],
        params,
    }
}

pub const BUSHING_TYPES: &[&str] = &["Generic (6 DOF)", "Spherical (translations only)", "Plastic (translations)", "Mate (6 DOF, ChLinkMate-style)"];

/// Further Chrono core classes: lock-formulation links, driveline motors, particle clouds and
/// inertia loads. (ChFeeder needs NSC contact: the model check asks for it.)
fn more_chrono() -> Vec<CompDef> {
    use Domain::*;
    use Side::*;
    let pts_help = "Points the curve passes through, absolute coordinates 'x y z; x y z; …' (a cubic B-spline). The curve is attached to part B.";
    vec![
        joint(
            "joint_brake",
            "Joint Brake",
            "⊜",
            "ChLinkLockBrake",
            "Revolute joint with a friction brake. The braking torque Tmax·command(t) opposes the relative rotation, and a sticking coefficient above 1 locks the joint at rest.",
            true,
            vec![
                num("tmax", "Max. braking torque", "Main", "N·m", 100.0),
                func("modulation", "Brake command", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 }),
                num("stick", "Sticking coefficient", "Main", "-", 1.0).help("ratio of static to dynamic braking torque"),
            ],
        ),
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
            description: "Ties every node of one FE connection area to the nearest triangle of another part's connection area. Use it to glue non-matching meshes, such as a shell on a solid or two solids with different mesh sizes.",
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

/// Element-dependent attribute sets of FE parts.
fn elems_1d() -> Vec<&'static str> {
    crate::fe::element_labels(crate::fe::PartDim::Line)
}
fn elems_2d() -> Vec<&'static str> {
    crate::fe::element_labels(crate::fe::PartDim::Shell)
}
fn elems_3d() -> Vec<&'static str> {
    crate::fe::element_labels(crate::fe::PartDim::Solid)
}

const BEAMS: &[&str] = &["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam", "Tapered Timoshenko beam (FPM)", "ANCF beam 3243", "ANCF beam 3333"];
/// beams with a mass-proportional Rayleigh damping α (the IGA Cosserat section damping is
/// stiffness-proportional only)
const ROT_BEAMS: &[&str] = &["Euler beam", "Tapered Timoshenko beam", "Tapered Timoshenko beam (FPM)"];
const SHELL_REISSNER_LIKE: &[&str] = &["Reissner shell (4-node)", "BST thin shell (triangle)"];
const SHELL_ANCF: &[&str] = &["ANCF shell 3423 (4-node)", "ANCF shell 3443 (4-node)", "ANCF shell 3833 (8-node)"];
pub const PHYSICS_3D: &[&str] = &[
    "Elastic (corotational / ANCF)",
    "Thermal (multiphysics)",
    "Thermo-elastic (multiphysics)",
    "Hyperelastic Neo-Hookean (multiphysics)",
    "Hyperelastic Mooney-Rivlin (multiphysics)",
    "Hyperelastic Ogden (multiphysics)",
    "Elastoplastic J2 (multiphysics)",
    "Scalar field: heat conduction (Tetra 4_P)",
    "Scalar field: electrostatics (Tetra 4_P)",
];
const PH_ELASTIC: &[&str] = &["Elastic (corotational / ANCF)"];
const PH_MECH_MP: &[&str] = &["Thermo-elastic (multiphysics)", "Hyperelastic Neo-Hookean (multiphysics)", "Hyperelastic Mooney-Rivlin (multiphysics)", "Hyperelastic Ogden (multiphysics)", "Elastoplastic J2 (multiphysics)"];
const PH_HAS_E: &[&str] = &["Elastic (corotational / ANCF)", "Thermo-elastic (multiphysics)", "Hyperelastic Neo-Hookean (multiphysics)", "Elastoplastic J2 (multiphysics)"];
const PH_THERMAL: &[&str] = &["Thermal (multiphysics)", "Thermo-elastic (multiphysics)", "Scalar field: heat conduction (Tetra 4_P)"];

/// Help of the rolling / spinning friction coefficients of contact materials (ChContactMaterial::SetRollingFriction /
/// SetSpinningFriction; both are lengths).
const ROLLING_HELP: &str = "Rolling friction coefficient μ_r, a length (typical 1e-4 … 1e-3 m): the contact resists rolling with a torque of up to μ_r × normal force (a sphere rolling on a plane decelerates at 5·μ_r·g/(7·R)). 0 = off. A contact pair uses the smaller coefficient of its two surfaces, so both need a nonzero value.";
const SPINNING_HELP: &str = "Spinning friction coefficient μ_s, a length (typical 1e-4 … 1e-3 m): the contact resists relative rotation about the contact normal with a torque of up to μ_s × normal force. 0 = off. A contact pair uses the smaller coefficient of its two surfaces, so both need a nonzero value.";

pub const CONTACT_TYPES: &[&str] = &["None", "Surface mesh (faces)", "Node cloud", "Segments (beams, cables)"];

/// Contact settings of FE parts (ChContactSurfaceMesh / NodeCloud / SegmentSet, SMC material).
fn contact_params() -> Vec<ParamDef> {
    vec![
        choice("contact", "Contact surface", "Contact", CONTACT_TYPES, "None").help(
            "Lets the part collide with contact-enabled bodies, floors and other FE parts (smooth contact, SMC).\n• Surface mesh: boundary faces of solids and shells; mesh–mesh contact\n• Node cloud: a small sphere at every node; cheap, node–surface contact only\n• Segments: swept spheres along beam and cable elements",
        ),
        num("contact_radius", "Sphere-swept thickness", "Contact", "m", 0.002)
            .help("Radius swept around faces / segments, or node sphere radius. Small positive values make contact robust (Chrono demos use 1–3 mm).")
            .when("contact", &["Surface mesh (faces)", "Node cloud", "Segments (beams, cables)"]),
        num("contact_friction", "Friction coefficient", "Contact", "-", 0.3)
            .help("Coulomb friction coefficient μ [-] of the FE contact surface (a contact pair uses the smaller coefficient of its two surfaces).")
            .when("contact", &["Surface mesh (faces)", "Node cloud", "Segments (beams, cables)"]),
        num("contact_restitution", "Restitution", "Contact", "-", 0.2)
            .help("Coefficient of restitution of the contact surface (a contact pair uses the smaller of its two surfaces; SMC: the Hertz / Hooke damping is set to give it).")
            .when("contact", &["Surface mesh (faces)", "Node cloud", "Segments (beams, cables)"]),
        num("contact_rolling_friction", "Rolling friction coefficient", "Contact", "m", 0.0)
            .help(ROLLING_HELP)
            .when("contact", &["Surface mesh (faces)", "Node cloud", "Segments (beams, cables)"]),
        num("contact_spinning_friction", "Spinning friction coefficient", "Contact", "m", 0.0)
            .help(SPINNING_HELP)
            .when("contact", &["Surface mesh (faces)", "Node cloud", "Segments (beams, cables)"]),
        num("contact_young", "Contact Young's modulus", "Contact", "Pa", 1e7)
            .help("Penalty stiffness of the SMC (Hertz) contact model; lower values allow larger penetration but permit larger time steps.")
            .when("contact", &["Surface mesh (faces)", "Node cloud", "Segments (beams, cables)"]),
    ]
}

fn reduction_params() -> Vec<ParamDef> {
    vec![
        boolean("reduce", "Modal reduction (Chrono::Modal)", "Model reduction", false)
            .help("Reduces the part with modal coordinates: connection-area nodes stay as boundary nodes, and all other nodes are replaced by modal coordinates. Chrono::Modal assumes six velocity coordinates per node, so it supports Euler, IGA and Timoshenko beams and Reissner shells; solids (3-DOF nodes), ANCF elements and field parts are refused. Both methods (Craig-Bampton and Herting) need the interfaces of the geometry as boundary nodes."),
        int("n_modes", "Retained modes", "Model reduction", 8).when("reduce", &["true"]),
        choice("reduction", "Method", "Model reduction", &["Craig-Bampton", "Herting"], "Craig-Bampton")
            .when("reduce", &["true"])
            .help("Craig-Bampton: static constraint modes plus fixed-interface modes. Herting: static constraint modes plus free-interface (free-free) modes of the whole part, for parts that are free or lightly supported (needs at least 6 retained modes: the rigid-body modes)."),
    ]
}

fn fe_parts() -> Vec<CompDef> {
    use Domain::*;
    use Side::*;
    let mut v = vec![];
    // ------------------------------------------------------------------ 1D part
    let mut p = vec![
        pd("element", "Element type", "Elements", ParamKind::DynChoice(elems_1d), Value::Choice("Euler beam".into())),
        int("order", "B-spline order", "Elements", 3).when("element", &["IGA beam (Cosserat rod)"]),
    ];
    p.extend(vec![
        choice("section", "Section", "Section", &["Rectangular", "Circular"], "Rectangular").when("element", BEAMS),
        num("wy", "Width Y (or diameter)", "Section", "m", 0.02).when("element", BEAMS),
        num("wz", "Width Z", "Section", "m", 0.02).when("element", BEAMS).when("section", &["Rectangular"]),
        vec3("ydir", "Section Y direction", "Section", "-", [0.0, 1.0, 0.0]).when("element", BEAMS),
        num("d", "Diameter", "Section", "m", 0.01).when("element", &["ANCF cable", "Truss bar"]),
        num("k", "Spring stiffness", "Spring", "N/m", 1e4).when("element", &["Spring-damper"]),
        num("c", "Spring damping", "Spring", "N·s/m", 10.0).when("element", &["Spring-damper"]),
        num("E", "Young's modulus", "Material", "Pa", 2.1e11).when("element", &["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam", "Tapered Timoshenko beam (FPM)", "ANCF beam 3243", "ANCF beam 3333", "ANCF cable", "Truss bar"]),
        num("nu", "Poisson ratio", "Material", "-", 0.3).when("element", BEAMS),
        num("rho", "Density", "Material", "kg/m³", 7800.0).when("element", &["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam", "Tapered Timoshenko beam (FPM)", "ANCF beam 3243", "ANCF beam 3333", "ANCF cable", "Truss bar"]),
        num("alpha", "Rayleigh α (mass)", "Material", "1/s", 0.0).when("element", ROT_BEAMS),
        num("beta", "Rayleigh β (stiffness)", "Material", "s", 1e-4).when("element", &["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam", "Tapered Timoshenko beam (FPM)", "ANCF cable", "Truss bar"]),
        boolean("rayleigh", "Rotary inertia (Rayleigh beam)", "Section", false)
            .when("element", &["Euler beam"])
            .help("Euler-Bernoulli beam with the rotational inertia of the section (better high-frequency modes of thick beams)."),
        boolean("plastic", "Elastoplastic section", "Plasticity", false)
            .when("element", &["IGA beam (Cosserat rod)"])
            .help("The section yields when the axial or shear force, or the bending or torsion moment, reaches its yield value (lumped plasticity with linear hardening)."),
        num("yield_n", "Yield force (axial, shear)", "Plasticity", "N", 1e5).when("plastic", &["true"]).when("element", &["IGA beam (Cosserat rod)"]),
        num("yield_m", "Yield moment (bending, torsion)", "Plasticity", "N·m", 1e3).when("plastic", &["true"]).when("element", &["IGA beam (Cosserat rod)"]),
        num("hardening", "Hardening ratio", "Plasticity", "-", 0.0).when("plastic", &["true"]).when("element", &["IGA beam (Cosserat rod)"]).help("post-yield stiffness as a fraction of the elastic stiffness"),
        num("stress_c", "Outer fibre distance c", "Stress recovery", "m", 0.0)
            .when("element", &["IGA beam (Cosserat rod)"])
            .help("Section data of the Beam Stress Monitor: σ = |N/A ± M_z·c/I| from the cut force N and the moment M_z about the section z axis. Enter 0 to use the section's own value (c = Width Y / 2, the diameter / 2 of a circular section)."),
        num("stress_area", "Area A for the axial stress", "Stress recovery", "m²", 0.0).when("element", &["IGA beam (Cosserat rod)"]).help("0: area of the section (rectangular or circular)."),
        num("stress_inertia", "Second moment of area I", "Stress recovery", "m⁴", 0.0).when("element", &["IGA beam (Cosserat rod)"]).help("0: second moment of area of the section about its z axis (Width Z · Width Y³ / 12, or π·d⁴/64)."),
        num("damping", "Damping coefficient (stiffness-proportional)", "Material", "s", 0.05).when("element", &["ANCF beam 3243", "ANCF beam 3333"]),
        boolean("gravity", "Self weight (automatic gravity)", "Material", true),
        vec3("vel", "Initial velocity", "Initial state", "m/s", [0.0; 3]).help("Velocity of every node at t = 0 (a flexible part moving with the rigid bodies it is attached to)."),
    ]);
    p.extend(contact_params());
    p.extend(reduction_params());
    v.push(CompDef {
        kind: "fe_line",
        name: "FE Line Part",
        dim: Dim::D1,
        cat: Cat::Flexible,
        also: &[],
        icon: "〰",
        chrono: "ChMesh + ChElementBeam* / ChElementCableANCF / ChElementBar / ChElementSpring",
        description: "General 1D finite element part: lines, arcs, polylines, helices or imported points, meshed with beam, cable, truss or spring elements. Connection areas (ends, painted or listed nodes) become interfaces. Results include the peak section forces and moments (N, Vy, Vz, T, My, Mz): evaluated in the Euler / Timoshenko / cable elements, recovered by equilibrium of the internal nodal forces for IGA and ANCF beams.",
        interfaces: vec![],
        params: p,
    });
    // ------------------------------------------------------------------ 2D part
    let mut p = vec![pd("element", "Element type", "Elements", ParamKind::DynChoice(elems_2d), Value::Choice("Reissner shell (4-node)".into()))];
    p.extend(vec![
        num("t", "Thickness", "Section", "m", 0.005),
        text("layup", "Laminate layup (plies)", "Section", "").help("Plies from the bottom up, one per line: '<material> <thickness> [mm|um] <angle in deg>' (materials carbon_epoxy, e_glass_epoxy, nafems_r0031, custom:E1:E2:G12:nu12:rho; thickness in m; optional 'yield=<Pa> h=<Pa>'), or a stacking notation '[0/90]s carbon_epoxy 0.5 mm'. Angle 0 = along the element x axis. Empty: single layer from the Section / Material attributes. The laminate thickness replaces Thickness."),
        num("fiber", "Fiber angle", "Section", "deg", 0.0).when("material", &["Orthotropic"]),
        choice("material", "Material model", "Material", &["Isotropic", "Orthotropic"], "Isotropic"),
        num("E", "Young's modulus", "Material", "Pa", 7e10).when("material", &["Isotropic"]),
        num("nu", "Poisson ratio", "Material", "-", 0.33).when("material", &["Isotropic"]),
        num("Ex", "Young's modulus E_x", "Material", "Pa", 7e10).when("material", &["Orthotropic"]),
        num("Ey", "Young's modulus E_y", "Material", "Pa", 7e10).when("material", &["Orthotropic"]),
        num("nuxy", "Poisson ratio ν_xy", "Material", "-", 0.3).when("material", &["Orthotropic"]),
        num("Gxy", "Shear modulus G_xy", "Material", "Pa", 2.6e10).when("material", &["Orthotropic"]),
        num("Gxz", "Shear modulus G_xz", "Material", "Pa", 2.6e10).when("material", &["Orthotropic"]).when("element", &["Reissner shell (4-node)", "ANCF shell 3423 (4-node)", "ANCF shell 3443 (4-node)", "ANCF shell 3833 (8-node)"]),
        num("Gyz", "Shear modulus G_yz", "Material", "Pa", 2.6e10).when("material", &["Orthotropic"]).when("element", &["Reissner shell (4-node)", "ANCF shell 3423 (4-node)", "ANCF shell 3443 (4-node)", "ANCF shell 3833 (8-node)"]),
        num("rho", "Density", "Material", "kg/m³", 2700.0),
        num("beta", "Rayleigh β (stiffness)", "Material", "s", 0.0).when("element", SHELL_REISSNER_LIKE),
        num("damping", "Structural damping (stiffness-proportional)", "Material", "s", 0.01).when("element", SHELL_ANCF),
        boolean("gravity", "Self weight (automatic gravity)", "Material", true),
    ]);
    p.extend(contact_params());
    p.extend(reduction_params());
    v.push(CompDef {
        kind: "fe_shell",
        name: "FE Shell Part",
        dim: Dim::D2,
        cat: Cat::Flexible,
        also: &[],
        icon: "▱",
        chrono: "ChMesh + ChElementShellReissner4 / ChElementShellANCF_3423|3443|3833 / ChElementShellBST",
        description: "General shell part: rectangles, circles, ellipses and polygons combined with boolean operations in a plane, or an imported STL/OBJ surface, meshed with any shell element.",
        interfaces: vec![],
        params: p,
    });
    // ------------------------------------------------------------------ 3D part
    let mut p = vec![
        choice("physics", "Physics", "Elements", PHYSICS_3D, "Elastic (corotational / ANCF)"),
        pd("element", "Element type", "Elements", ParamKind::DynChoice(elems_3d), Value::Choice("Tetra 4 (corotational)".into())),
    ];
    p.extend(vec![
        num("E", "Young's modulus", "Material", "Pa", 2.1e11).when("physics", PH_HAS_E),
        num("nu", "Poisson ratio", "Material", "-", 0.3).when("physics", PH_HAS_E),
        num("rho", "Density", "Material", "kg/m³", 7800.0).when("physics", &["Elastic (corotational / ANCF)", "Thermal (multiphysics)", "Thermo-elastic (multiphysics)", "Hyperelastic Neo-Hookean (multiphysics)", "Hyperelastic Mooney-Rivlin (multiphysics)", "Hyperelastic Ogden (multiphysics)", "Elastoplastic J2 (multiphysics)", "Scalar field: heat conduction (Tetra 4_P)"]),
        num("beta", "Rayleigh β (stiffness)", "Material", "s", 1e-4).when("physics", PH_ELASTIC),
        num("ray_alpha", "Rayleigh α (mass)", "Material", "1/s", 0.0).when("physics", PH_ELASTIC).help("mass-proportional Rayleigh damping"),
        choice("plasticity", "Plasticity", "Plasticity", &["None", "J2 (von Mises)", "Drucker-Prager", "Drucker-Prager cap"], "None")
            .when("element", &["Hexa ANCF 3813_9"])
            .help("Finite-strain elastoplasticity of the Hexa ANCF 3813_9 element (Hencky strain, return mapping). Use J2 for metals and Drucker-Prager (with cap) for soils and granular media."),
        num("yield", "Yield stress", "Plasticity", "Pa", 2e5)
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["J2 (von Mises)", "Drucker-Prager", "Drucker-Prager cap"]),
        num("hardening_slope", "Hardening slope", "Plasticity", "Pa", 0.0)
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["J2 (von Mises)", "Drucker-Prager", "Drucker-Prager cap"]),
        num("friction_angle", "Friction angle", "Plasticity", "deg", 10.0)
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["Drucker-Prager", "Drucker-Prager cap"]),
        num("dilatancy", "Dilatancy angle", "Plasticity", "deg", 0.0)
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["Drucker-Prager", "Drucker-Prager cap"]),
        choice("dp_match", "Meaning of the yield stress", "Plasticity", &["Shear", "Compression", "Tension"], "Shear")
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["Drucker-Prager", "Drucker-Prager cap"])
            .help("Which test the Yield stress belongs to (linear Drucker-Prager cone √J2 + η·p = ξ·c with η = tan φ/√3, p = tr σ/3 positive in tension). Shear: ξ = 1/√3, the intercept q = √(3 J2) of the cone on the q axis (pure-shear strength c/√3, uniaxial compressive strength c/(1 − tan φ/3)). Compression: ξ = (1 − tan φ/3)/√3, so the uniaxial compressive strength is the Yield stress. Tension: ξ = (1 + tan φ/3)/√3, so the uniaxial tensile strength is the Yield stress."),
        num("cap_beta", "Cap ratio β", "Plasticity", "-", 0.0)
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["Drucker-Prager cap"])
            .help("Shape of the elliptical cap: its extent along the pressure axis relative to its height, (p − p_t + a)²/β² + J2/η² = a² with the cone apex pressure p_t = ξ·c/η and the hardening distance a. 0 selects 0.5·tan(friction angle) (cap eccentricity 0.5)."),
        text("cap_hardening", "Cap hardening table", "Plasticity", "0:1e6, 0.02:2e6, 0.05:6e6")
            .when("element", &["Hexa ANCF 3813_9"])
            .when("plasticity", &["Drucker-Prager cap"])
            .help("Hydrostatic compression strength of the cap p_b [Pa] versus the plastic volumetric compaction α (> 0 when the soil compacts), as 'α:p_b' pairs separated by commas or lines, α increasing, at least two pairs; the first pair gives the initial cap position. The table is extrapolated linearly outside its range. The compaction hardens the cap: a(α) = (p_b + p_t)/(1 + β) is the distance between the cone apex and the cone-cap junction."),
        num("sy", "Yield stress σ_y", "Plasticity", "Pa", 2.5e8).when("physics", &["Elastoplastic J2 (multiphysics)"]).help("Initial uniaxial von Mises yield stress σ_y [Pa] (> 0; typical 200–500 MPa for structural steels)."),
        num("h_iso", "Isotropic hardening modulus", "Plasticity", "Pa", 0.0).when("physics", &["Elastoplastic J2 (multiphysics)"]).help("slope of the uniaxial yield stress vs. equivalent plastic strain"),
        num("sigma_inf", "Saturation yield stress (Voce)", "Plasticity", "Pa", 2.5e8).when("physics", &["Elastoplastic J2 (multiphysics)"]).help("≤ σ_y: no Voce term"),
        num("voce_delta", "Saturation rate (Voce)", "Plasticity", "-", 0.0).when("physics", &["Elastoplastic J2 (multiphysics)"]).help("Exponential Voce hardening saturation rate δ [-] in σ_y(ε_p) = σ_y0 + H_iso·ε_p + (σ_∞ − σ_y0)·(1 − exp(−δ·ε_p)); 0 disables the Voce term."),
        num("h_kin", "Kinematic hardening modulus", "Plasticity", "Pa", 0.0).when("physics", &["Elastoplastic J2 (multiphysics)"]).help("Prager linear kinematic hardening (Bauschinger effect); uniaxial plastic modulus = isotropic + kinematic"),
        num("c10", "C10", "Material", "Pa", 4e5).when("physics", &["Hyperelastic Mooney-Rivlin (multiphysics)"]).help("First Mooney–Rivlin deviatoric strain-energy coefficient C10 [Pa] in W_dev = C10·(Ī_1 − 3) + C01·(Ī_2 − 3); small-strain shear modulus is μ = 2·(C10 + C01) with C10 + C01 > 0."),
        num("c01", "C01", "Material", "Pa", 1e5).when("physics", &["Hyperelastic Mooney-Rivlin (multiphysics)"]).help("Second Mooney–Rivlin deviatoric strain-energy coefficient C01 [Pa] in W_dev = C10·(Ī_1 − 3) + C01·(Ī_2 − 3); setting C01 = 0 reduces to Neo-Hookean."),
        num("kappa", "Bulk modulus", "Material", "Pa", 5e7).when("physics", &["Hyperelastic Mooney-Rivlin (multiphysics)", "Hyperelastic Ogden (multiphysics)"]).help("Volumetric bulk modulus κ [Pa] (> 0) controlling compressibility of the hyperelastic solid (nearly incompressible elastomers use κ ≫ μ, typical 10⁷–10⁹ Pa)."),
        num("ogden_mu1", "Ogden μ1", "Material", "Pa", 6.3e5).when("physics", &["Hyperelastic Ogden (multiphysics)"]).help("First Ogden shear coefficient μ1 [Pa] in W_dev = Σ (μ_i/α_i)·(λ̄_1^{α_i} + λ̄_2^{α_i} + λ̄_3^{α_i} − 3); each active pair requires μ_i·α_i > 0."),
        num("ogden_a1", "Ogden α1", "Material", "-", 1.3).when("physics", &["Hyperelastic Ogden (multiphysics)"]).help("First Ogden stretch exponent α1 [-] paired with μ1 (must have the same sign as μ1 so μ1·α1 > 0)."),
        num("ogden_mu2", "Ogden μ2", "Material", "Pa", 1.2e3).when("physics", &["Hyperelastic Ogden (multiphysics)"]).help("Second Ogden shear coefficient μ2 [Pa] (0 omits term 2; when nonzero, requires μ2·α2 > 0)."),
        num("ogden_a2", "Ogden α2", "Material", "-", 5.0).when("physics", &["Hyperelastic Ogden (multiphysics)"]).help("Second Ogden stretch exponent α2 [-] paired with μ2 (must have the same sign as μ2 when μ2 ≠ 0)."),
        num("ogden_mu3", "Ogden μ3", "Material", "Pa", -1.0e4).when("physics", &["Hyperelastic Ogden (multiphysics)"]).help("Third Ogden shear coefficient μ3 [Pa] (0 omits term 3; when nonzero, requires μ3·α3 > 0)."),
        num("ogden_a3", "Ogden α3", "Material", "-", -2.0).when("physics", &["Hyperelastic Ogden (multiphysics)"]).help("terms with μ = 0 are ignored; every term needs μ·α > 0"),
        num("k", "Thermal conductivity", "Material", "W/(m·K)", 45.0).when("physics", PH_THERMAL),
        num("cp", "Specific heat", "Material", "J/(kg·K)", 460.0).when("physics", PH_THERMAL).help("Specific heat capacity at constant pressure c_p [J/(kg·K)] governing transient thermal inertia ρ·c_p·∂T/∂t (typical ≈ 460 for steel, ≈ 900 for aluminium)."),
        num("alpha", "Thermal expansion", "Material", "1/K", 1.2e-5).when("physics", &["Thermo-elastic (multiphysics)"]),
        num("eps", "Permittivity", "Material", "F/m", 8.854e-12).when("physics", &["Scalar field: electrostatics (Tetra 4_P)"]),
        num("sigma", "Conductivity", "Material", "S/m", 0.0).when("physics", &["Scalar field: electrostatics (Tetra 4_P)"]).help("electrical conductivity of a leaky dielectric: free charge relaxes with τ = ε/σ (0: perfect insulator); regions with another ε or σ: Dielectric Region"),
        num("T0", "Initial temperature", "Initial state", "K", 293.0).when("physics", PH_THERMAL),
        boolean("gravity", "Self weight (automatic gravity)", "Material", true).when("physics", &["Elastic (corotational / ANCF)", "Thermo-elastic (multiphysics)", "Hyperelastic Neo-Hookean (multiphysics)", "Hyperelastic Mooney-Rivlin (multiphysics)", "Hyperelastic Ogden (multiphysics)", "Elastoplastic J2 (multiphysics)"]),
    ]);
    p.extend(contact_params());
    let red: Vec<ParamDef> = reduction_params().into_iter().map(|r| r.when("physics", PH_ELASTIC)).collect();
    p.extend(red);
    let _ = PH_MECH_MP;
    v.push(CompDef {
        kind: "fe_solid",
        name: "FE Solid Part",
        dim: Dim::D3,
        cat: Cat::Flexible,
        also: &[],
        icon: "◭",
        chrono: "ChMesh + ChElementTetraCorot_4|10 / ChElementHexaCorot_8|20 / ChElementHexaANCF_3813|3813_9|3843 / ChElementTetraCorot_4_P; ChFEModel* (multiphysics)",
        description: "General solid part: boxes, spheres, cylinders, cones, tori and ellipsoids combined with boolean operations, imported STL/OBJ surfaces (CAD exports) or imported volume meshes; meshed with tetrahedra or hexahedra of order 1 or 2. Physics: elastic, thermal, thermo-elastic, hyperelastic (Neo-Hookean, Mooney-Rivlin, Ogden), elastoplastic (J2 with isotropic / kinematic hardening) or electrostatic.",
        interfaces: vec![],
        params: p,
    });
    let _ = (Mech, Left);
    v
}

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
            interfaces: shaft2("in", "out"),
            params: vec![
                num("ratio", "Transmission ratio", "Main", "-", -0.5).help("speed ratio ω_out / ω_in (the inverse of a reduction ratio i = ω_in / ω_out); negative for an external gear pair, so a 3.5:1 reduction of an external pair is −1/3.5"),
                int("teeth_in", "Teeth input", "Main", 0).help("number of teeth of the input gear; give both counts (0 = not given: the ratio is used as entered); then |ratio| = z_in / z_out and the sign of the ratio is kept"),
                int("teeth_out", "Teeth output", "Main", 0).help("number of teeth of the output gear (see Teeth input)"),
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
            interfaces: vec![interface("in", Shaft, false, Left), interface("out", Shaft, false, Right), interface("housing", Mech, false, Bottom)],
            params: vec![
                choice("type", "Type", "Main", &["Parallel shafts", "Angled (bevel)"], "Parallel shafts"),
                num("ratio", "Transmission ratio", "Main", "-", 0.5).help("speed ratio ω_out / ω_in; negative when the output turns against the input (external gear pair)"),
                int("teeth_in", "Teeth input", "Main", 0).help("number of teeth of the input gear; give both counts (0 = not given: the ratio is used as entered); then |ratio| = z_in / z_out and the sign of the ratio is kept"),
                int("teeth_out", "Teeth output", "Main", 0).help("number of teeth of the output gear (see Teeth input)"),
                vec3("dir", "Shaft direction (housing frame)", "Main", "-", [0.0, 0.0, 1.0]).when("type", &["Parallel shafts"]),
                vec3("dir1", "Input direction (housing frame)", "Main", "-", [1.0, 0.0, 0.0]).when("type", &["Angled (bevel)"]).help("Direction vector [-] of the input shaft in the housing body frame (normalized automatically; used by angled / bevel gearboxes)."),
                vec3("dir2", "Output direction (housing frame)", "Main", "-", [0.0, 1.0, 0.0]).when("type", &["Angled (bevel)"]).help("Direction vector [-] of the output shaft in the housing body frame (normalized automatically; used by angled / bevel gearboxes)."),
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
            interfaces: shaft2("A", "B"),
            params: vec![
                num("tmax", "Max. transmitted torque", "Main", "N·m", 200.0),
                func("modulation", "Engagement", "Main", fx, fy, FnSpec::Step { t0: 0.5, y0: 0.0, t1: 1.0, y1: 1.0 }).help("0 = open, 1 = fully engaged"),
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
            interfaces: vec![interface("shaft", Shaft, false, Left)],
            params: vec![
                num("tmax", "Max. braking torque", "Main", "N·m", 100.0),
                func("modulation", "Brake command", "Main", fx, fy, FnSpec::Step { t0: 1.0, y0: 0.0, t1: 1.2, y1: 1.0 }).help("0 to 1"),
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
            interfaces: vec![interface("carrier", Shaft, false, Left), interface("ring", Shaft, false, Right), interface("sun", Shaft, false, Bottom)],
            params: vec![
                num("t0", "Ordinary ratio", "Main", "-", -2.5).help("Willis ordinary speed ratio t0 = ω_sun / ω_ring with the carrier held (ω_sun = (1 − t0)·ω_carrier + t0·ω_ring; −Z_ring / Z_sun for a standard internal-ring epicyclic set, must not equal 1; overridden when both tooth counts are nonzero)"),
                int("teeth_sun", "Teeth sun", "Main", 0).help("number of teeth of the sun gear; give both counts (0 = not given: t0 is used as entered); then t0 = −z_ring / z_sun"),
                int("teeth_ring", "Teeth ring", "Main", 0).help("number of teeth of the ring gear (see Teeth sun)"),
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
            interfaces: vec![interface("impeller", Shaft, false, Left), interface("turbine", Shaft, false, Right), interface("stator", Shaft, false, Bottom)],
            params: vec![
                func("capacity", "Capacity factor K(SR)", "Main", "speed ratio", "rad/s/√(N·m)", FnSpec::Table { pts: vec![[0.0, 15.0], [0.25, 15.0], [0.5, 15.5], [0.75, 17.0], [0.9, 26.0], [1.0, 1000.0]] }),
                func("torque_ratio", "Torque ratio TR(SR)", "Main", "speed ratio", "-", FnSpec::Table { pts: vec![[0.0, 2.0], [0.25, 1.8], [0.5, 1.5], [0.75, 1.15], [1.0, 1.0]] }),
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
        joint("orthogonal", "Orthogonal Axes", "⊥", "ChLinkMateOrthogonal", "Keeps the Z axis of A perpendicular to the X axis of B (1 constraint).", true, vec![]),
        joint("distance_z", "Distance Along Axis", "↕", "ChLinkMateDistanceZ", "Keeps a given distance along the Z axis between the two frames.", true, vec![num("distance", "Distance", "Main", "m", 0.0)]),
        joint("point_line", "Point on Line", "⟂", "ChLinkLockPointLine", "A point of A slides along a line (the axis) of B.", true, vec![]),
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
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: {
                let mut p = two_point([0.0, 0.0, -0.5]);
                p.extend(vec![
                    choice("law", "Force law", "Main", &["Linear", "Nonlinear table"], "Linear"),
                    num("k", "Stiffness", "Main", "N/m", 1000.0).when("law", &["Linear"]),
                    num("c", "Damping", "Main", "N·s/m", 10.0),
                    func("f_defl", "Spring force F(deflection)", "Main", "deflection [m]", "N", FnSpec::Table { pts: vec![[-0.1, -200.0], [0.0, 0.0], [0.1, 100.0]] }).when("law", &["Nonlinear table"]),
                    num("l0", "Rest length (<0: initial)", "Main", "m", -1.0),
                    func("force", "Actuator force", "Main", fx, "N", FnSpec::Const { v: 0.0 }).help("positive pushes A and B apart. The 'force' output channel uses the same sign: a stretched spring reports a negative force"),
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
            interfaces: vec![interface("A", Mech, false, Left), interface("B", Mech, false, Right)],
            params: {
                let mut p = location_params(true, [0.0, 0.0, 1.0]);
                p.extend(vec![
                    num("k", "Stiffness", "Main", "N·m/rad", 100.0),
                    num("c", "Damping", "Main", "N·m·s/rad", 1.0),
                    num("angle0", "Rest angle", "Main", "rad", 0.0).help("relative to the initial configuration; the 'angle' output is the deflection from this rest angle"),
                    func("torque", "Actuator torque", "Main", fx, "N·m", FnSpec::Const { v: 0.0 }),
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
            description: "Kinematic gear coupling between two rotating bodies (spur, helical, internal or epicyclic). The shafts are the bodies' axes through their origins. Combine with revolute joints.",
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
            description: "Clamps whatever it is connected to (body, beam end, edge, face or connection area). Release individual degrees of freedom to make symmetry, roller and pinned supports. On FE nodes the reaction channels sum the element forces on the supported nodes: loads acting directly on those nodes (their own share of the self weight, forces or pressure on them) go straight into the support and are not included. Reaction channels are the force and moment the support exerts on the part (a support holding up a weight reports +weight along the up axis).",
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
            description: "Electrode on a connection area of an electrostatics part: imposed potential V(t), or the voltage of a circuit node when its 'pin' is wired (the part then acts in the circuit as the capacitance and leakage network between its electrodes; potential reference = circuit ground). Outputs charge, current and capacitances.",
            interfaces: vec![interface("surface", Mech, false, Right), interface("pin", Electric, false, Left)],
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
    v.extend(fe_parts());
    v.extend(more_chrono());
    v.extend(crate::bearing::defs());
    v.extend(crate::wbm_link::defs());
    v.extend(crate::acoustics1d::defs());
    v.extend(crate::circuit::defs());
    v.extend(crate::mag::defs::defs());
    v.extend(crate::thermal_net::defs());
    v.extend(crate::delphi_dc::delphi_defs());
    v.extend(crate::radiation::s2s_defs());
    v.extend(crate::pde::field2d::defs());
    v.extend(crate::pde::vibroacoustic_cavity::defs());
    v.extend(crate::pde::fvm::model::defs());
    v.extend(crate::pde::fvm::twofluid_model::defs());
    v.extend(crate::pde::solid::model::defs());
    v.extend(crate::pde::rf_topopt_comps::defs());
    v.extend(crate::topopt::comps::defs());
    v.extend(crate::electrochem::comps::defs());
    v.extend(crate::mhd::comps::defs());
    v.extend(crate::soft::cavity_link::defs());
    v.extend(crate::am::defs());
    v.extend(crate::control::defs());
    v.extend(crate::control_blocks::block_defs());
    v.extend(crate::plc::defs());
    v.extend(crate::rom::couple::defs());
    v.extend(crate::life::defs());
    v.extend(crate::gas::defs());
    v.extend(crate::refrig::defs());
    v.extend(crate::valvetrain::defs());
    v.extend(crate::hydro::defs());
    v.extend(crate::sensors::defs());
    v.extend(crate::robotics::localize::defs());
    v.extend(crate::tendon::defs());
    v.extend(crate::hydroelastic::defs());
    v.extend(crate::mpm::defs());
    v.extend(crate::vbd::defs());
    v.extend(crate::hyd::defs());
    v.extend(crate::chem::defs());
    v.extend(crate::cfd::defs());
    v.extend(crate::sph::defs());
    v.extend(crate::vehicle::defs());
    v
}

fn limit_params(unit: &'static str) -> Vec<ParamDef> {
    vec![
        boolean("limits", "Limits", "Limits", false).help("end stops on the joint coordinate, measured from the initial configuration (0 = as assembled)"),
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
    v
}

/// Default box size of a component on the model map (canvas units).
pub const MAP_BOX: [f32; 2] = [76.0, 60.0];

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

/// Physics type of a component (library filter).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Physics {
    Acoustics,
    /// computational fluid dynamics with the lattice Boltzmann method (`omp-lbm`, `cfd_*`)
    Cfd,
    Chemistry,
    Electric,
    Fluids,
    Magnetic,
    Mechanics,
    Thermal,
}

impl Physics {
    /// Alphabetical.
    pub const ALL: [Physics; 8] = [Physics::Acoustics, Physics::Cfd, Physics::Chemistry, Physics::Electric, Physics::Fluids, Physics::Magnetic, Physics::Mechanics, Physics::Thermal];
    pub fn name(self) -> &'static str {
        match self {
            Physics::Acoustics => "Acoustics",
            Physics::Chemistry => "Chemistry",
            Physics::Electric => "Electrical",
            Physics::Cfd => "CFD (Lattice Boltzmann)",
            Physics::Fluids => "Fluids & combustion",
            Physics::Magnetic => "Magnetics",
            Physics::Mechanics => "Mechanics",
            Physics::Thermal => "Thermal",
        }
    }
    /// Label of at most four letters for filter buttons ([`Physics::name`] stays the full name, for tooltips).
    pub fn short(self) -> &'static str {
        match self {
            Physics::Acoustics => "Acou",
            Physics::Chemistry => "Chem",
            Physics::Electric => "Elec",
            Physics::Cfd => "LBM",
            Physics::Fluids => "Flu",
            Physics::Magnetic => "Mag",
            Physics::Mechanics => "Mech",
            Physics::Thermal => "Ther",
        }
    }
    /// Physics type from a (prefix of its) name or its short label, case-insensitive: "acoustic", "chem", "electric", "fluid", "lbm", ...
    pub fn parse(s: &str) -> Option<Physics> {
        let s = s.trim().to_lowercase();
        if s.is_empty() {
            return None;
        }
        Physics::ALL.into_iter().find(|x| x.name().to_lowercase().starts_with(&s)).or_else(|| Physics::ALL.into_iter().find(|x| x.short().to_lowercase() == s))
    }
    pub fn icon(self) -> &'static str {
        match self {
            Physics::Acoustics => "♫",
            Physics::Chemistry => "⚗",
            Physics::Electric => "⚡",
            Physics::Cfd => "🌀",
            Physics::Fluids => "🔥",
            Physics::Magnetic => "🧲",
            Physics::Mechanics => "⚙",
            Physics::Thermal => "🌡",
        }
    }
}

/// Thermal boundary conditions and loads.
const THERMAL_KINDS: &[&str] = &["temperature_bc", "heat_flux_bc", "convection_bc", "radiation_bc", "heat_source"];

/// Physics libraries other than Chrono that compute components. The `chrono` text of such a
/// component starts with "<library>: " followed by the primary object of that library
/// (e.g. "Cantera: IdealGasReactor"); a text without such a prefix names a Chrono object.
pub const PHYSICS_LIBS: &[&str] = &["AM & Welding solver", "Cantera", "Circuit engine", "Duct acoustics", "omp-lbm", "Gas network", "Hydraulic network", "Magnetics solver", "PDE solver", "Refrigerant cycle", "Thermal network", "Valvetrain engine", "WBM"];

/// Splits a `chrono` text into (library, object).
pub fn split_physics_ref(text: &'static str) -> (&'static str, &'static str) {
    for lib in PHYSICS_LIBS {
        if let Some(rest) = text.strip_prefix(lib).and_then(|r| r.strip_prefix(": ")) {
            return (lib, rest);
        }
    }
    ("Chrono", text)
}

impl CompDef {
    /// Library that computes the component: "Chrono" for Chrono objects, otherwise the library
    /// named in the `chrono` text ("Cantera", "Circuit engine", "Gas network", "Thermal network", "WBM").
    pub fn physics_lib(&self) -> &'static str {
        split_physics_ref(self.chrono).0
    }

    /// Primary object of the physics library (class name or short description), without the library.
    pub fn physics_object(&self) -> &'static str {
        split_physics_ref(self.chrono).1
    }

    /// Label for UIs, e.g. "Chrono: ChLinkLockRevolute" or "Cantera: IdealGasReactor".
    pub fn physics_ref(&self) -> String {
        format!("{}: {}", self.physics_lib(), self.physics_object())
    }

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
            return if k == "rayl_radiator" { vec![Physics::Acoustics, Physics::Mechanics] } else { vec![Physics::Acoustics] };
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
        if crate::sph::is_sph(k) {
            return vec![Physics::Cfd, Physics::Thermal];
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
        if crate::valvetrain::is_vt(k) {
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
            if matches!(k, "gas_pipe" | "gas_helmholtz" | "gas_quarter_wave" | "gas_muffler" | "gas_mic" | "gas_source" | "gas_ambient") {
                v.push(Physics::Acoustics);
            }
            if self.interfaces.iter().any(|p| matches!(p.domain, Domain::Mech | Domain::Shaft)) {
                v.push(Physics::Mechanics);
            }
            if matches!(k, "gas_cylinder" | "gas_rotary_rotor" | "gas_combustor" | "gas_duct") {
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
            let mech = self.interfaces.iter().any(|p| matches!(p.domain, Domain::Mech | Domain::Shaft | Domain::Vehicle));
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

    pub fn interface(&self, name: &str) -> Option<&InterfaceDef> {
        self.interfaces.iter().find(|p| p.name == name)
    }
    pub fn param(&self, key: &str) -> Option<&ParamDef> {
        self.params.iter().find(|p| p.key == key)
    }
    pub fn groups(&self) -> Vec<&'static str> {
        let mut g: Vec<&'static str> = vec![];
        for p in &self.params {
            if !g.contains(&p.group) {
                g.push(p.group);
            }
        }
        g
    }
    pub fn in_dim(&self, d: Dim) -> bool {
        self.dim == d || self.also.contains(&d)
    }
    /// Joints and other connectors whose location uses [`LOC_MODES`].
    pub fn has_location(&self) -> bool {
        self.param("loc_mode").is_some()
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
}
