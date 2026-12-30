//! Component taxonomy primitives: dimensions, categories, interface domains, sides, physics
//! labels, parameter kinds, and shared study/library constants.
//!
//! Pure `kernel` layer: zero dependencies on other `omp-core` modules.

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
    pub const ALL: [Cat; 15] = [
        Cat::Rigid,
        Cat::Flexible,
        Cat::Connection,
        Cat::Boundary,
        Cat::Analysis,
        Cat::Vehicle,
        Cat::Electric,
        Cat::Magnetic,
        Cat::Thermal,
        Cat::Gas,
        Cat::Valvetrain,
        Cat::Hydraulics,
        Cat::Refrigeration,
        Cat::Chemistry,
        Cat::Cfd,
    ];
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
    pub const ALL: [Physics; 8] = [
        Physics::Acoustics,
        Physics::Cfd,
        Physics::Chemistry,
        Physics::Electric,
        Physics::Fluids,
        Physics::Magnetic,
        Physics::Mechanics,
        Physics::Thermal,
    ];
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
        Physics::ALL
            .into_iter()
            .find(|x| x.name().to_lowercase().starts_with(&s))
            .or_else(|| Physics::ALL.into_iter().find(|x| x.short().to_lowercase() == s))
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

/// Studies in which time histories apply (all but the frequency-domain study).
pub const TIME_STUDIES: &[&str] = &["Transient", "Static", "Modal", "Buckling"];
/// The frequency-domain study.
pub const FREQ_STUDY: &[&str] = &["Frequency"];

/// Loads that become harmonic in a frequency-domain study: (component kind, time-history
/// attribute, amplitude attribute or "" when the amplitude is in other attributes).
pub const HARMONIC_LOADS: &[(&str, &str, &str)] = &[
    ("force", "fn", ""),
    ("pressure", "fn", ""),
    ("torque_source", "torque", "amp"),
    ("applied_torque", "torque", "amp"),
];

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

pub const BUSHING_TYPES: &[&str] =
    &["Generic (6 DOF)", "Spherical (translations only)", "Plastic (translations)", "Mate (6 DOF, ChLinkMate-style)"];

pub const PHYSICS_3D: &[&str] = &[
    "Elastic (corotational / ANCF)",
    "Thermal (multiphysics)",
    "Thermo-elastic (multiphysics)",
    "Hyperelastic Neo-Hookean (multiphysics)",
    "Hyperelastic Mooney-Rivlin (multiphysics)",
    "Hyperelastic Ogden (multiphysics)",
    "Signorini (multiphysics)",
    "Elastoplastic J2 (multiphysics)",
    "Creep (multiphysics)",
    "Scalar field: heat conduction (Tetra 4_P)",
    "Scalar field: electrostatics (Tetra 4_P)",
];

pub const CONTACT_TYPES: &[&str] = &["None", "Surface mesh (faces)", "Node cloud", "Segments (beams, cables)"];

/// Default box size of a component on the model map (canvas units).
pub const MAP_BOX: [f32; 2] = [76.0, 60.0];

/// Physics libraries other than Chrono that compute components. The `chrono` text of such a
/// component starts with "<library>: " followed by the primary object of that library
/// (e.g. "Cantera: IdealGasReactor"); a text without such a prefix names a Chrono object.
pub const PHYSICS_LIBS: &[&str] = &[
    "AM & Welding solver",
    "Cantera",
    "Circuit engine",
    "Duct acoustics",
    "omp-lbm",
    "Gas network",
    "Hydraulic network",
    "Magnetics solver",
    "PDE solver",
    "Refrigerant cycle",
    "Thermal network",
    "Valvetrain engine",
    "WBM",
];

/// Splits a `chrono` text into (library, object).
pub fn split_physics_ref(text: &'static str) -> (&'static str, &'static str) {
    for lib in PHYSICS_LIBS {
        if let Some(rest) = text.strip_prefix(lib).and_then(|r| r.strip_prefix(": ")) {
            return (lib, rest);
        }
    }
    ("Chrono", text)
}

pub fn interface(name: &str, domain: Domain, owner: bool, side: Side) -> InterfaceDef {
    InterfaceDef { name: name.into(), domain, owner, side }
}

/// Optional housing (stator) interface of a machine that drives a shaft: wired to a body, the
/// reaction of the shaft torque acts on that body about `housing_axis` (a motor's stator, an engine
/// block, a compressor casing); unwired, the reaction goes to the ground.
pub fn housing_interface(side: Side) -> InterfaceDef {
    interface("housing", Domain::Mech, false, side)
}
