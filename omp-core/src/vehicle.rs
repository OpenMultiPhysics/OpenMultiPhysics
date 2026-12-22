//! Chrono::Vehicle components: predefined wheeled vehicles (Chrono vehicle models),
//! vehicles assembled from Chrono::Vehicle JSON specification files (any chassis,
//! suspension, steering, driveline, engine, transmission, tire and brake template of
//! the module), tracked vehicles, rigid / height-map / mesh / SCM deformable terrain and
//! open-loop, path-follower and data-file drivers.
//!
//! The vehicle chassis is an ordinary rigid body of the model: other components (payload,
//! trailer hitch, crane, sensors, FE parts) can be wired to its `chassis` interface.

use crate::assemble::{Ctx, Probe, Target, Visual};
use crate::comp_def::{
    Cat, CompDef, Dim, Domain, InterfaceDef, ParamDef, ParamKind, Side, boolean, choice, file, int, interface, num,
    vec3,
};
use crate::math::euler_quat;
use crate::model::{Component, FnSpec};
use crate::params::P;
use crate::result::ChannelMeta;
use crate::scene::{Anchor, DynTerrain, TriSurf};

pub const WHEELED_MODELS: &[&str] = &[
    "HMMWV (full)",
    "HMMWV (reduced)",
    "Sedan",
    "UAZ bus",
    "Gator utility vehicle",
    "City bus",
    "MAN 5t truck",
    "MAN 7t truck",
    "MAN 10t truck",
    "FEDA",
    "Jeep Cherokee",
    "BMW E90",
    "ARTcar (1:10 RC car)",
    "Duro",
    "Mercedes G500",
    "Unimog U401",
    "MTV truck",
    "LMTV truck",
    "M-Role (full)",
];
pub const TIRES: &[&str] =
    &["TMeasy", "Pacejka 89", "Pacejka 02", "Fiala", "TMsimple", "Rigid", "Rigid mesh", "ANCF shell", "Reissner shell"];
pub const ENGINES: &[&str] = &["Shafts", "Simple map", "Simple"];
/// Transmissions of the wheeled models. The order is the bridge's `kTrans`. The CVT exists for the HMMWV models only
/// (a model-check error for the others); no listed model builds a manual transmission.
pub const TRANSMISSIONS: &[&str] = &["Automatic (shafts)", "Automatic (simple map)", "Automatic (simple CVT)"];
/// Transmissions of the tracked models (M113, Marder): Chrono has shafts and simple-map automatic transmissions for them.
pub const TRACKED_TRANSMISSIONS: &[&str] = &["Automatic (shafts)", "Automatic (simple map)"];
pub const DRIVES: &[&str] = &["AWD", "RWD", "FWD", "Simple", "AWD 6x6", "AWD 8x8", "Simple XWD"];
pub const BRAKES: &[&str] = &["Shafts", "Simple"];
pub const STEERINGS: &[&str] = &["Pitman arm", "Pitman arm (compliant column)", "Rack-pinion"];
pub const TRACKED_MODELS: &[&str] = &["M113", "Marder"];
pub const TERRAINS: &[&str] =
    &["Flat rigid", "Rigid box patch", "Rigid mesh (OBJ)", "Height map (BMP)", "SCM deformable soil"];
pub const DRIVERS: &[&str] = &["Open-loop inputs", "Path follower", "Data file (t, steering, throttle, braking)"];
pub const PATHS: &[&str] = &["Straight line", "Circle", "Double lane change"];

const OWNERS: &[&str] = &["vehicle_wheeled", "vehicle_json", "vehicle_tracked", "vehicle_custom"];

/// Vehicle subsystems of the output channels (groups of the Vehicle view).
pub const SUBSYSTEMS: &[&str] = &[
    "Chassis",
    "Driver",
    "Engine",
    "Transmission",
    "Driveline",
    "Tracks",
    "Steering",
    "Suspension",
    "Brakes",
    "Wheels & tires",
];

/// Output channels of a vehicle: (subsystem, name, unit), in the order of the `omp_vehicle_get` output.
/// The sprocket channels exist for tracked vehicles only.
pub const VEHICLE_CHANNELS: &[(&str, &str, &str)] = &[
    ("Chassis", "position x", "m"),
    ("Chassis", "position y", "m"),
    ("Chassis", "position z", "m"),
    ("Chassis", "velocity x", "m/s"),
    ("Chassis", "velocity y", "m/s"),
    ("Chassis", "velocity z", "m/s"),
    ("Chassis", "speed", "m/s"),
    // Cardan ZYX angles of the chassis (X forward, Y left, Z up) in radians (retained for
    // backward compatibility; canonical degree channels `roll (deg)`, `pitch (deg)`, `yaw (deg)`
    // matching rigid-body angles are emitted in `DERIVED_CHANNELS`).
    ("Chassis", "yaw", "rad"),
    ("Chassis", "roll", "rad"),
    ("Chassis", "pitch", "rad"),
    ("Engine", "engine speed", "rad/s"),
    ("Engine", "engine torque", "N·m"),
    ("Transmission", "gear", "-"),
    // Compatibility aliases mirroring the connected `vehicle_driver` component's canonical
    // `throttle`, `steering`, and `braking` channels (retained for Vehicle view and `vehicle_metrics`).
    ("Driver", "throttle input", "-"),
    ("Driver", "steering input", "-"),
    ("Driver", "braking input", "-"),
    ("Driveline", "driveshaft speed", "rad/s"),
    ("Transmission", "driveshaft torque", "N·m"),
    ("Tracks", "sprocket speed L", "rad/s"),
    ("Tracks", "sprocket speed R", "rad/s"),
    ("Tracks", "sprocket torque L", "N·m"),
    ("Tracks", "sprocket torque R", "N·m"),
    ("Tracks", "max. track shoe tension L", "N"),
    ("Tracks", "max. track shoe tension R", "N"),
    ("Chassis", "aerodynamic drag force", "N"),
    ("Chassis", "roll rate", "rad/s"),
    ("Chassis", "pitch rate", "rad/s"),
    ("Transmission", "torque converter slippage", "-"),
    ("Transmission", "torque converter input torque", "N·m"),
    ("Transmission", "torque converter output torque", "N·m"),
    ("Transmission", "torque converter output speed", "rad/s"),
    // Direct chassis kinematics from Chrono (ChChassis::GetYawRate, GetPointAcceleration(VNULL))
    ("Chassis", "yaw rate", "rad/s"),
    ("Chassis", "longitudinal acceleration", "m/s²"),
    ("Chassis", "lateral acceleration", "m/s²"),
    ("Chassis", "vertical acceleration", "m/s²"),
    // Wheeled-vehicle dynamic load transfer and per-axle friction utilization
    ("Chassis", "longitudinal load transfer", "N"),
    ("Chassis", "lateral load transfer", "N"),
    ("Wheels & tires", "front axle friction utilization", "-"),
    ("Wheels & tires", "rear axle friction utilization", "-"),
];
/// Index of the first sprocket channel; the track channels (sprockets, shoe tension) end before `DRAG_CHANNEL`.
const SPROCKET_BASE: usize = 18;
/// Index of the chassis drag channel (only for vehicles with aerodynamic drag), of the roll rate that follows, of the first
/// torque converter channel (only for transmissions with a converter), of direct chassis kinematics, and of wheeled-only
/// load-transfer / axle-utilization channels.
const DRAG_CHANNEL: usize = 24;
const CONVERTER_BASE: usize = 27;
const DIRECT_KIN_BASE: usize = 31;
const LOAD_TRANSFER_BASE: usize = 35;

/// Output channels of every wheel: (subsystem, name, unit), in the order of the `omp_vehicle_get` output.
/// The channel of a wheel is named "<wheel label> <name>".
pub const WHEEL_CHANNELS: &[(&str, &str, &str)] = &[
    ("Wheels & tires", "angular speed", "rad/s"),
    ("Wheels & tires", "tire force Fx", "N"),
    ("Wheels & tires", "tire force Fy", "N"),
    ("Wheels & tires", "tire force Fz", "N"),
    ("Wheels & tires", "longitudinal slip", "-"),
    ("Wheels & tires", "slip angle", "rad"),
    ("Wheels & tires", "tire moment Mx", "N·m"),
    ("Wheels & tires", "tire moment My", "N·m"),
    ("Wheels & tires", "tire moment Mz", "N·m"),
    ("Steering", "steer angle", "rad"),
    ("Suspension", "wheel travel", "m"),
    ("Suspension", "spring force", "N"),
    ("Suspension", "shock force", "N"),
    ("Brakes", "brake torque", "N·m"),
    ("Driveline", "drive torque", "N·m"),
    ("Wheels & tires", "camber angle", "rad"),
    ("Wheels & tires", "tire deflection", "m"),
    ("Wheels & tires", "friction utilization", "-"),
];

/// Canonical `vehicle_driver` channel names paired with their legacy vehicle-side alias names
/// under the vehicle's `"Driver"` subsystem group (both read the same underlying Chrono driver
/// outputs; retained for one-release backward compatibility with `vehicle_metrics` and Vehicle view).
pub const DRIVER_CANONICAL_CHANNELS: &[(&str, &str)] = &[
    ("throttle", "throttle input"),
    ("steering", "steering input"),
    ("braking", "braking input"),
];

/// Quantities derived from the vehicle channels after the run (see [`derived`]): (subsystem, name, unit).
pub const DERIVED_CHANNELS: &[(&str, &str, &str)] = &[
    ("Chassis", "roll (deg)", "deg"),
    ("Chassis", "pitch (deg)", "deg"),
    ("Chassis", "yaw (deg)", "deg"),
    ("Chassis", "sideslip angle", "rad"),
    ("Chassis", "distance travelled", "m"),
    ("Engine", "engine power", "W"),
];

/// Index of the first per-wheel value in the `omp_vehicle_get` output, and number of values per wheel.
pub const WHEEL_BASE: usize = VEHICLE_CHANNELS.len();
/// Per-wheel values: the wheel channels, then the SCM soil sinkage under the wheel (a channel of the terrain component).
pub const WHEEL_STRIDE: usize = WHEEL_CHANNELS.len() + 1;
const SINKAGE_SLOT: usize = WHEEL_CHANNELS.len();

/// A vehicle of the model for the Vehicle view of the results: its channels (component `name`) grouped by
/// subsystem, and its wheels for the plan view.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct VehicleViz {
    pub name: String,
    pub model: String,
    pub tracked: bool,
    pub wheels: Vec<WheelViz>,
    /// half length (x) and half width (y) of the chassis footprint in the chassis frame [m], and the
    /// x offset of its center
    pub chassis: [f64; 3],
}

/// A wheel of a vehicle: label (channel prefix), axle (0 = front), side, position on the axle
/// (0 single, 1 inner, 2 outer), spindle position in the chassis frame and tire size.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct WheelViz {
    pub label: String,
    pub axle: usize,
    pub right: bool,
    pub pos: u8,
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub width: f64,
}

const CONNECTORS: &[&str] = &["vehicle_terrain", "vehicle_driver"];

/// Subsystem components of an assembled vehicle (consumed when the vehicle is built).
pub fn is_subsystem(kind: &str) -> bool {
    kind.starts_with("veh_")
}

/// Library sub-group of a vehicle component (the Vehicle group of the library).
pub fn group(kind: &str) -> &'static str {
    match kind {
        "vehicle_wheeled" | "vehicle_json" | "vehicle_tracked" | "vehicle_custom" => "Vehicles",
        "vehicle_terrain" | "vehicle_driver" => "Terrain & drivers",
        "vehicle_metrics" => "Vehicle analyses",
        k if is_subsystem(k) => "Subsystems (templates)",
        _ => "Other",
    }
}

/// First string value of `"key"` in a JSON text.
fn json_str<'a>(t: &'a str, key: &str) -> Option<&'a str> {
    let rest = &t[t.find(&format!("\"{key}\""))? + key.len() + 2..];
    let rest = &rest[rest.find(':')? + 1..];
    let rest = &rest[rest.find('"')? + 1..];
    Some(&rest[..rest.find('"')?])
}

/// Tire templates that Chrono's `ReadTireJSON` builds (the tire files of other templates, the magic-formula parameter
/// files and the retired Pacejka tire among them, have no class and are not offered).
const TIRE_TEMPLATES: &[&str] = &[
    "RigidTire",
    "TMeasyTire",
    "TMsimpleTire",
    "FialaTire",
    "Pac89Tire",
    "Pac02Tire",
    "ANCFTire",
    "ReissnerTire",
    "SolidFEATire",
];

/// Whether Chrono can build the subsystem file of type `ty` with the JSON text `t`: its tire template must be one
/// that `ReadTireJSON` knows, and a solid axle needs its "Trackbar" block (the reader throws without it).
fn buildable(ty: &str, t: &str) -> bool {
    match ty {
        "Tire" => json_str(t, "Template").is_some_and(|m| TIRE_TEMPLATES.contains(&m)),
        "Suspension" => json_str(t, "Template") != Some("SolidAxle") || t.contains("\"Trackbar\""),
        _ => true,
    }
}

/// Whether the suspension template of the specification file `file` (relative to the vehicle data directory) can be
/// steered; `None` when the file cannot be read. Chrono's `IsSteerable()` of the template classes: a steering
/// mechanism assigned to an axle with another template has no effect on the wheels.
pub fn suspension_steerable(file: &str) -> Option<bool> {
    let t = std::fs::read_to_string(data(file)).ok()?;
    const FIXED: &[&str] = &[
        "DeDionAxle",
        "LeafspringAxle",
        "SAELeafspringAxle",
        "RigidSuspension",
        "RigidPinnedAxle",
        "PushPipeAxle",
        "RigidPanhardAxle",
        "ThreeLinkIRS",
        "SemiTrailingArm",
        "SolidThreeLinkAxle",
    ];
    Some(!FIXED.contains(&json_str(&t, "Template")?))
}

/// Chrono::Vehicle JSON specification files by "Type" (relative to the vehicle data directory).
fn catalog() -> &'static Vec<(String, String)> {
    static C: std::sync::OnceLock<Vec<(String, String)>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let root = std::path::PathBuf::from(data(""));
        let mut out = vec![];
        let mut stack = vec![root.clone()];
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().map(|x| x == "json").unwrap_or(false) {
                    let Ok(t) = std::fs::read_to_string(&p) else { continue };
                    // first "Type": "…" entry of the file
                    if let Some(i) = t.find("\"Type\"") {
                        let rest = &t[i + 6..];
                        if let (Some(a), Some(_)) = (rest.find('"'), rest.find(':')) {
                            let rest = &rest[a + 1..];
                            if let Some(b) = rest.find('"') {
                                let ty = rest[..b].to_string();
                                if !buildable(&ty, &t) {
                                    continue;
                                }
                                let rel = p
                                    .strip_prefix(&root)
                                    .map(|r| r.to_string_lossy().replace('\\', "/"))
                                    .unwrap_or_default();
                                out.push((ty, rel));
                            }
                        }
                    }
                }
            }
        }
        out.sort_by(|a, b| a.1.cmp(&b.1));
        out
    })
}

fn files_of(ty: &str) -> Vec<&'static str> {
    catalog().iter().filter(|(t, _)| t == ty).map(|(_, f)| f.as_str()).collect()
}
fn chassis_files() -> Vec<&'static str> {
    files_of("Chassis")
}
fn suspension_files() -> Vec<&'static str> {
    files_of("Suspension")
}
fn steering_files() -> Vec<&'static str> {
    files_of("Steering")
}
fn driveline_files() -> Vec<&'static str> {
    files_of("Driveline")
}
fn wheel_files() -> Vec<&'static str> {
    files_of("Wheel")
}
fn brake_files() -> Vec<&'static str> {
    files_of("Brake")
}
fn engine_files() -> Vec<&'static str> {
    files_of("Engine")
}
fn transmission_files() -> Vec<&'static str> {
    files_of("Transmission")
}
fn tire_files() -> Vec<&'static str> {
    files_of("Tire")
}

fn dynfile(
    key: &'static str,
    label: &'static str,
    list: fn() -> Vec<&'static str>,
    default: &str,
    help: &'static str,
) -> ParamDef {
    ParamDef {
        key,
        label,
        group: "Template",
        kind: ParamKind::DynChoice(list),
        default: crate::model::Value::Choice(default.into()),
        help,
        show: None,
        show2: None,
        show_extra: Vec::new(),
    }
}

fn sub(
    kind: &'static str,
    name: &'static str,
    icon: &'static str,
    chrono: &'static str,
    desc: &'static str,
    params: Vec<ParamDef>,
) -> CompDef {
    CompDef {
        kind,
        name,
        dim: Dim::D3,
        cat: Cat::Vehicle,
        also: &[],
        icon,
        chrono,
        description: desc,
        interfaces: vec![interface("vehicle", Domain::Vehicle, false, Side::Top)],
        params,
    }
}

crate::define_params! {
    pub struct VehicleInitParams {
        init_pos: vec3("Initial position", "Initial state", "m", [0.0, 0.0, 0.6]),
        init_yaw: num("Initial heading (yaw)", "Initial state", "deg", 0.0),
        init_speed: num("Initial forward speed", "Initial state", "m/s", 0.0)
            .help("forward speed along the initial heading. Wheeled vehicles start rolling: chassis, suspension and steering bodies move with this speed and the wheels spin at speed / tire radius (no slip; the nodes of deformable tires move with their wheel). Tracked vehicles start with the track in motion: shoes on the ground at rest, shoes on the top run at twice the speed, sprocket, idler and road wheels spinning. Engine and driveline start at the matching speeds. Parts wired to the chassis interface keep their own initial velocity"),
    }
}

crate::define_params! {
    /// Aerodynamic drag of the chassis (`ChChassis::SetAerodynamicDrag`): F = ½·ρ·Cd·A·v² along the chassis x axis, off for Cd = 0.
    pub struct VehicleAeroParams {
        cd: num("Drag coefficient Cd", "Aerodynamics", "-", 0.0)
            .help("aerodynamic drag of the chassis F = ½·ρ·Cd·A·v² against the forward speed; 0 = no aerodynamic drag"),
        frontal_area: num("Frontal area A", "Aerodynamics", "m²", 2.5)
            .help("reference (frontal) area of the aerodynamic drag"),
        air_density: num("Air density ρ", "Aerodynamics", "kg/m³", 1.225)
            .help("air density of the aerodynamic drag (1.225 kg/m³ at sea level, 15 °C)"),
    }
}

crate::define_params! {
    pub struct VehicleMetricsParams {
        v_target: num("Acceleration target speed", "Main", "m/s", 20.0),
        t_from: num("Evaluate from time", "Main", "s", 0.0)
            .help("ignore the settling phase at the start of the run"),
    }
}

crate::define_params! {
    pub struct VehicleTerrainParams {
        terrain_type("type"): choice("Terrain type", "Main", TERRAINS, "Flat rigid"),
        length: num("Length", "Main", "m", 200.0)
            .when("type", &["Flat rigid", "Rigid box patch", "Height map (BMP)", "SCM deformable soil"]),
        width: num("Width", "Main", "m", 200.0)
            .when("type", &["Flat rigid", "Rigid box patch", "Height map (BMP)", "SCM deformable soil"]),
        height: num("Surface height", "Main", "m", 0.0)
            .when("type", &["Flat rigid", "Rigid box patch", "Height map (BMP)", "SCM deformable soil"]),
        file: file("Mesh / height map file", "Main", "terrain", &["obj", "bmp", "png"])
            .when("type", &["Rigid mesh (OBJ)", "Height map (BMP)"])
            .help("Optional for Rigid mesh when a 3D Geometry Asset is bound to this terrain"),
        hmax: num("Height map max. height", "Main", "m", 1.0)
            .when("type", &["Height map (BMP)"]),
        friction: num("Friction coefficient", "Contact", "-", 0.9),
        restitution: num("Restitution", "Contact", "-", 0.01),
        young: num("Contact stiffness (Young's modulus)", "Contact", "Pa", 2e7),
        kphi: num("Bekker Kφ", "Soil (SCM)", "Pa/m^n", 0.2e6)
            .when("type", &["SCM deformable soil"]),
        kc: num("Bekker Kc", "Soil (SCM)", "Pa/m^(n-1)", 0.0)
            .when("type", &["SCM deformable soil"]),
        n: num("Bekker n", "Soil (SCM)", "-", 1.1)
            .when("type", &["SCM deformable soil"]),
        cohesion: num("Mohr cohesion", "Soil (SCM)", "Pa", 0.0)
            .when("type", &["SCM deformable soil"]),
        phi: num("Friction angle", "Soil (SCM)", "deg", 30.0)
            .when("type", &["SCM deformable soil"]),
        janosi: num("Janosi shear modulus", "Soil (SCM)", "m", 0.01)
            .when("type", &["SCM deformable soil"]),
        elastic_k: num("Elastic stiffness", "Soil (SCM)", "Pa/m", 4e7)
            .when("type", &["SCM deformable soil"]),
        damping_r: num("Damping", "Soil (SCM)", "Pa·s/m", 3e4)
            .when("type", &["SCM deformable soil"]),
        resolution: num("Grid resolution", "Soil (SCM)", "m", 0.05)
            .when("type", &["SCM deformable soil"]),
    }
}

crate::define_params! {
    pub struct VehicleDriverParams {
        driver_type("type"): choice("Driver type", "Main", DRIVERS, "Open-loop inputs"),
        throttle: func("Throttle", "Inputs", "t [s]", "-", FnSpec::Step { t0: 0.5, y0: 0.0, t1: 1.5, y1: 0.6 })
            .when("type", &["Open-loop inputs"])
            .help("accelerator pedal over time, dimensionless 0 (released) to 1 (full throttle); values outside 0…1 are clamped"),
        steering: func("Steering", "Inputs", "t [s]", "-", FnSpec::Const { v: 0.0 })
            .when("type", &["Open-loop inputs"])
            .help("normalized steering wheel input over time, −1 (full right) to +1 (full left); 1 is the maximum steering angle of the vehicle"),
        braking: func("Braking", "Inputs", "t [s]", "-", FnSpec::Const { v: 0.0 })
            .when("type", &["Open-loop inputs"])
            .help("brake pedal over time, dimensionless 0 to 1: the fraction of the maximum brake torque of the vehicle. There is no ABS: a high level (above about 0.5–0.6 for the predefined road vehicles on dry ground) locks the wheels and the vehicle stops much farther than with a controlled brake"),
        speed: func("Target speed", "Path", "t [s]", "m/s", FnSpec::Const { v: 10.0 })
            .when("type", &["Path follower"])
            .help("speed the path follower holds (PI speed controller: throttle or brake from the speed error; a vehicle that starts from rest accelerates at full throttle until it is within 2 m/s of the target). A very large value (e.g. 1000 m/s) means full throttle"),
        path: choice("Path", "Path", PATHS, "Straight line")
            .when("type", &["Path follower"]),
        path_length: num("Straight / run-in length", "Path", "m", 100.0)
            .when("type", &["Path follower"])
            .help("length of the straight path, or of the initial run of the circle and of the initial and final run of the double lane change. A path that is too short for the run (highest target speed, capped at 70 m/s, times the study time, plus 30 m) is extended automatically so that the driver never reaches its end: the straight line is made longer, the double lane change gets a longer final run, the circle more laps"),
        radius: num("Circle radius", "Path", "m", 20.0)
            .when("type", &["Path follower"])
            .when("path", &["Circle"]),
        offset: num("Lane offset (− = right turn)", "Path", "m", 4.0)
            .when("type", &["Path follower"])
            .when("path", &["Circle", "Double lane change"]),
        file: file("Driver data file", "Main", "driver data", &["txt", "csv", "dat"])
            .when("type", &["Data file (t, steering, throttle, braking)"]),
    }
}

/// Subsystem template components and vehicle analyses.
fn subsystem_defs() -> Vec<CompDef> {
    let tmpl = "Chrono::Vehicle JSON specification of the subsystem template (from Chrono's vehicle data directory: HMMWV, Sedan, UAZ, CityBus, MAN, generic, …).";
    vec![
        sub(
            "veh_chassis",
            "Chassis",
            "▭",
            "ChRigidChassis (JSON)",
            "Chassis body of an assembled vehicle: mass, inertia, driver position and visualization.",
            vec![dynfile("file", "Chassis template", chassis_files, "hmmwv/chassis/HMMWV_Chassis.json", tmpl)],
        ),
        sub(
            "veh_axle",
            "Axle (suspension, wheels, brakes)",
            "⊷",
            "ChSuspension + ChWheel + ChBrake (JSON)",
            "One axle: suspension template (double wishbone, MacPherson strut, multi-link, solid axle, leaf spring, …) at a location on the chassis, with its wheels and brakes. Axles are numbered front (0) to rear.",
            vec![
                int("index", "Axle number (0 = front)", "Main", 0)
                    .help("order of the axles in the vehicle; the driveline and steering refer to these numbers"),
                dynfile(
                    "suspension",
                    "Suspension template",
                    suspension_files,
                    "hmmwv/suspension/HMMWV_DoubleWishboneFront.json",
                    tmpl,
                ),
                vec3("location", "Suspension location (chassis frame)", "Main", "m", [1.688965, 0.0, 0.0]),
                int("steering", "Steering mechanism index (-1: none)", "Main", 0)
                    .help("index of the steering subsystem (0 = first) that steers this axle, or -1"),
                boolean("driven", "Driven by the driveline", "Main", false),
                dynfile("wheel", "Wheel template", wheel_files, "hmmwv/wheel/HMMWV_Wheel.json", tmpl),
                dynfile("brake", "Brake template", brake_files, "hmmwv/brake/HMMWV_BrakeSimple_Front.json", tmpl),
            ],
        ),
        sub(
            "veh_steering",
            "Steering",
            "⎈",
            "ChSteering (JSON)",
            "Steering mechanism template (Pitman arm, rack-pinion, rotary arm) placed on the chassis.",
            vec![
                int("index", "Steering index", "Main", 0),
                dynfile("file", "Steering template", steering_files, "hmmwv/steering/HMMWV_PitmanArm.json", tmpl),
                vec3("location", "Location (chassis frame)", "Main", "m", [1.24498, 0.0, 0.101322]),
                vec3("rot", "Orientation (Euler XYZ)", "Main", "deg", [0.0, 18.5, 0.0]),
            ],
        ),
        sub(
            "veh_driveline",
            "Driveline",
            "⧓",
            "ChDrivelineWV (JSON)",
            "Driveline template (2WD or 4WD, shafts-based or simple). It drives the axles marked ‘driven’.",
            vec![dynfile(
                "file",
                "Driveline template",
                driveline_files,
                "hmmwv/driveline/HMMWV_Driveline2WD.json",
                tmpl,
            )],
        ),
        sub(
            "veh_engine",
            "Engine",
            "⚙",
            "ChEngine (JSON)",
            "Engine template (shafts-based, simple map, simple).",
            vec![dynfile("file", "Engine template", engine_files, "hmmwv/powertrain/HMMWV_EngineShafts.json", tmpl)],
        ),
        sub(
            "veh_transmission",
            "Transmission",
            "⚙",
            "ChTransmission (JSON)",
            "Transmission template (automatic shafts, simple map, CVT, manual).",
            vec![dynfile(
                "file",
                "Transmission template",
                transmission_files,
                "hmmwv/powertrain/HMMWV_AutomaticTransmissionShafts.json",
                tmpl,
            )],
        ),
        sub(
            "veh_tire",
            "Tires",
            "◯",
            "ChTire (JSON)",
            "Tire template used on all wheels (TMeasy, Pacejka, Fiala, rigid, ANCF, …).",
            vec![dynfile("file", "Tire template", tire_files, "hmmwv/tire/HMMWV_TMeasyTire.json", tmpl)],
        ),
        CompDef {
            kind: "vehicle_metrics",
            name: "Vehicle Performance Analysis",
            dim: Dim::D3,
            cat: Cat::Vehicle,
            also: &[],
            icon: "⏱",
            chrono: "post-processing of Chrono::Vehicle outputs",
            description: "Computes vehicle dynamics metrics from the run: acceleration time to a target speed, stopping distance after the brake input, maximum lateral acceleration, roll and yaw rate, and ride-comfort RMS vertical acceleration. It also adds longitudinal, lateral and vertical acceleration and yaw rate channels in the vehicle frame. Shown in Results → Summary.",
            interfaces: vec![interface("vehicle", Domain::Vehicle, false, Side::Top)],
            params: VehicleMetricsParams::param_defs(),
        },
    ]
}

pub fn is_vehicle(kind: &str) -> bool {
    OWNERS.contains(&kind)
}
pub fn is_vehicle_connector(kind: &str) -> bool {
    CONNECTORS.contains(&kind)
}

fn init_params() -> Vec<ParamDef> {
    VehicleInitParams::param_defs()
}

fn aero_params() -> Vec<ParamDef> {
    VehicleAeroParams::param_defs()
}

fn veh_interfaces() -> Vec<InterfaceDef> {
    vec![
        interface("chassis", Domain::Mech, true, Side::Top),
        interface("systems", Domain::Vehicle, true, Side::Bottom),
        interface("shaft", Domain::Shaft, false, Side::Right),
    ]
}

pub fn defs() -> Vec<CompDef> {
    let mut v = defs_main();
    v.extend(subsystem_defs());
    v
}

/// Domain-specific parameter help for Chrono::Vehicle components.
pub fn specific_help(kind: &str, key: &str) -> Option<&'static str> {
    Some(match (kind, key) {
        ("vehicle_driver", "speed") => "Target speed of the path-follower driver's PID speed controller.",
        ("vehicle_driver", "radius") => "Radius of the circular path.",
        ("vehicle_terrain", "file") => {
            "OBJ mesh (mesh terrain, optional if a 3D Geometry Asset is bound) or grayscale image (height map) for the terrain patch."
        }
        ("vehicle_terrain", "height") => "Height of the terrain reference plane (Z).",
        ("vehicle_terrain", "length") => "Terrain patch length (X).",
        ("vehicle_driver", "steering") => "Open-loop steering input in [−1, 1] versus time.",
        ("vehicle_wheeled", "steering") => {
            "Steering mechanism template of the predefined model (Pitman arm, rack-pinion, …)."
        }
        ("vehicle_driver", "throttle") => "Open-loop throttle input in [0, 1] versus time.",
        ("vehicle_wheeled" | "vehicle_tracked", "model") => {
            "Predefined Chrono::Vehicle model, assembled from its subsystem templates."
        }
        ("vehicle_wheeled" | "vehicle_tracked" | "vehicle_json" | "vehicle_custom", "shaft_ratio") => {
            "Coupling ratio r = ω_driveshaft / ω_shaft when the optional 'shaft' interface is wired to an external OMP shaft (1.0 = direct driveline input shaft)."
        }
        ("vehicle_terrain", "n") => "Bekker–Wong sinkage exponent n: p = (Kc/b + Kφ)·zⁿ.",
        _ => return None,
    })
}

/// Long-form documentation notes for Chrono::Vehicle components.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    match kind {
        "vehicle_wheeled" | "vehicle_tracked" | "vehicle_json" => Some(
            "Chrono::Vehicle model (see [[manual:Vehicles]]).\n\n- Wire payloads, trailers and sensors to the chassis interface, which is an ordinary body owner\n- Wire a terrain and a driver to the systems interface\n- Use SparseQR (wheeled) or Barzilai-Borwein (tracked: a direct solver treats the lock clutches of the braked differential as rigid, so the vehicle cannot steer) as the solver; tracked vehicles run with the linearized Euler rule (dt ≤ 0.5 ms with SMC contact) or with HHT-α (about eight times slower; Euler implicit (Newton) and Newmark are switched to the linearized rule); wheeled vehicles also run with HHT-α or Euler implicit (Newton). Deformable (ANCF, Reissner) tires: use HHT-α with dt ≤ 0.5 ms and the default SparseQR solver (a fast multithreaded LU: Apple Accelerate or Pardiso); they keep their wheel spin at about 1.5 s of solver time per 0.5 ms step for a full HMMWV, while the linearized Euler rule loses the spin of the rotating tire mesh (see the integrator help)\n- A wheeled vehicle starts rolling at its initial speed (the nodes of deformable tires move with their wheel); a tracked vehicle starts with its track moving (shoes on the ground at rest). Bodies that ride on a moving vehicle need the same initial velocity\n- There is no ABS: a high brake pedal level locks the wheels (about 0.5 and above for the 4000 N·m road-vehicle brakes) and the stop becomes much longer",
        ),
        _ => None,
    }
}

fn defs_main() -> Vec<CompDef> {
    let mut wheeled = vec![
        choice("model", "Vehicle model", "Main", WHEELED_MODELS, "HMMWV (full)"),
        choice("tire", "Tire model", "Subsystems", TIRES, "TMeasy"),
        choice("engine", "Engine", "Subsystems", ENGINES, "Shafts").help("used by models that offer engine options"),
        choice("transmission", "Transmission", "Subsystems", TRANSMISSIONS, "Automatic (shafts)")
            .help("used by models that offer transmission options; the simple CVT exists for the HMMWV models only"),
        choice("drive", "Driveline", "Subsystems", DRIVES, "AWD"),
        choice("brake", "Brakes", "Subsystems", BRAKES, "Simple"),
        choice("steering", "Steering", "Subsystems", STEERINGS, "Pitman arm"),
        num("shaft_ratio", "External shaft ratio (ω_driveshaft / ω_shaft)", "Subsystems", "-", 1.0)
            .help("Speed ratio r = ω_driveshaft / ω_shaft when the optional 'shaft' interface is wired to an external OMP shaft (replaces the built-in engine and transmission)."),
    ];
    wheeled.extend(init_params());
    wheeled.extend(aero_params());
    let mut json = vec![
        file("vehicle_file", "Vehicle JSON", "Specification", "vehicle", &["json"]).help("wheeled vehicle specification (references chassis, suspensions, steering, driveline, wheels, brakes); empty = HMMWV"),
        file("engine_file", "Engine JSON", "Specification", "engine", &["json"]),
        file("trans_file", "Transmission JSON", "Specification", "transmission", &["json"]),
        file("tire_file", "Tire JSON", "Specification", "tire", &["json"]),
        num("shaft_ratio", "External shaft ratio (ω_driveshaft / ω_shaft)", "Subsystems", "-", 1.0)
            .help("Speed ratio r = ω_driveshaft / ω_shaft when the optional 'shaft' interface is wired to an external OMP shaft (replaces the built-in engine and transmission)."),
    ];
    json.extend(init_params());
    json.extend(aero_params());
    let mut tracked = vec![
        choice("model", "Vehicle model", "Main", TRACKED_MODELS, "M113"),
        choice("shoe", "Track shoe", "Subsystems", &["Single pin", "Double pin"], "Single pin"),
        choice("engine", "Engine", "Subsystems", ENGINES, "Shafts"),
        choice("transmission", "Transmission", "Subsystems", TRACKED_TRANSMISSIONS, "Automatic (shafts)"),
        choice(
            "driveline",
            "Driveline",
            "Subsystems",
            &["Braked differential steering", "Simple"],
            "Braked differential steering",
        ),
        choice("brake", "Brakes", "Subsystems", BRAKES, "Simple"),
        num("shaft_ratio", "External shaft ratio (ω_driveshaft / ω_shaft)", "Subsystems", "-", 1.0)
            .help("Speed ratio r = ω_driveshaft / ω_shaft when the optional 'shaft' interface is wired to an external OMP shaft (replaces the built-in engine and transmission)."),
    ];
    tracked.extend(init_params());
    tracked.extend(aero_params());
    vec![
        CompDef {
            kind: "vehicle_wheeled",
            name: "Wheeled Vehicle",
            dim: Dim::D3,
            cat: Cat::Vehicle,
            also: &[],
            icon: "🚙",
            chrono: "chrono_models::vehicle (HMMWV, Sedan, UAZ, Gator, CityBus, MAN, FEDA, Cherokee, BMW E90, ARTcar, Duro, G500, U401, MTV, LMTV, M-Role)",
            description: "Predefined wheeled vehicle with selectable tire, engine, transmission, driveline, brake and steering templates. Wire a Terrain and a Driver to its ‘systems’ interface. Its chassis is a rigid body.",
            interfaces: veh_interfaces(),
            params: wheeled,
        },
        CompDef {
            kind: "vehicle_json",
            name: "Wheeled Vehicle (JSON)",
            dim: Dim::D3,
            cat: Cat::Vehicle,
            also: &[],
            icon: "{}",
            chrono: "WheeledVehicle + ReadEngineJSON / ReadTransmissionJSON / ReadTireJSON",
            description: "Wheeled vehicle built from Chrono::Vehicle JSON specification files. Combine any chassis, suspension (double wishbone, MacPherson, multi-link, solid axle, leaf spring, …), steering, driveline, engine, transmission, brake and tire templates.",
            interfaces: veh_interfaces(),
            params: json,
        },
        CompDef {
            kind: "vehicle_custom",
            name: "Assembled Wheeled Vehicle",
            dim: Dim::D3,
            cat: Cat::Vehicle,
            also: &[],
            icon: "🛠",
            chrono: "WheeledVehicle (assembled from subsystem components)",
            description: "Wheeled vehicle you assemble on the model map from subsystem components wired to its systems interface: chassis, axles (suspension, wheels, brakes), steering mechanisms, driveline, engine, transmission and tires. Each is a Chrono::Vehicle template. Terrain and driver connect to the same interface.",
            interfaces: veh_interfaces(),
            params: {
                let mut p = vec![
                    num("wheelbase", "Wheelbase", "Main", "m", 3.378),
                    num("turn_radius", "Minimum turning radius", "Main", "m", 7.62),
                    num("max_steer", "Maximum steering angle", "Main", "deg", 30.23),
                    num("shaft_ratio", "External shaft ratio (ω_driveshaft / ω_shaft)", "Subsystems", "-", 1.0)
                        .help("Speed ratio r = ω_driveshaft / ω_shaft when the optional 'shaft' interface is wired to an external OMP shaft (replaces the built-in engine and transmission)."),
                ];
                p.extend(init_params());
                p.extend(aero_params());
                p
            },
        },
        CompDef {
            kind: "vehicle_tracked",
            name: "Tracked Vehicle",
            dim: Dim::D3,
            cat: Cat::Vehicle,
            also: &[],
            icon: "⛟",
            chrono: "chrono_models::vehicle::m113 / marder (ChTrackedVehicle)",
            description: "Predefined tracked vehicle (M113, Marder) with track shoes, sprockets, idlers and road-wheel suspensions.",
            interfaces: veh_interfaces(),
            params: tracked,
        },
        CompDef {
            kind: "vehicle_terrain",
            name: "Vehicle Terrain",
            dim: Dim::D3,
            cat: Cat::Vehicle,
            also: &[],
            icon: "⛰",
            chrono: "RigidTerrain / SCMTerrain",
            description: "Terrain for a vehicle: flat rigid ground, box patch, rigid mesh (from file or bound 3D Geometry Asset), BMP height map or deformable soil from the soil contact model (SCM, Bekker–Wong / Janosi).",
            interfaces: vec![interface("vehicle", Domain::Vehicle, false, Side::Top)],
            params: VehicleTerrainParams::param_defs(),
        },
        CompDef {
            kind: "vehicle_driver",
            name: "Vehicle Driver",
            dim: Dim::D3,
            cat: Cat::Vehicle,
            also: &[],
            icon: "🕹",
            chrono: "ChDriver / ChPathFollowerDriver / ChDataDriver",
            description: "Driver inputs: open-loop throttle, steering and braking histories (import each from CSV), a path follower with a target speed, or a data file.",
            interfaces: vec![interface("vehicle", Domain::Vehicle, false, Side::Top)],
            params: VehicleDriverParams::param_defs(),
        },
    ]
}

fn idx(list: &[&str], v: &str) -> f64 {
    list.iter().position(|x| *x == v).unwrap_or(0) as f64
}

fn data(rel: &str) -> String {
    format!("{}/vehicle/{rel}", crate::chrono::data_dir().trim_end_matches('/'))
}

pub(crate) fn build_vehicle(cx: &mut Ctx, comp: &Component, p: &P) -> Result<Vec<(String, Target)>, String> {
    let name = comp.name.as_str();
    let init_p = VehicleInitParams::try_read(p)?;
    let pos = init_p.init_pos;
    let init = [pos[0], pos[1], pos[2], init_p.init_yaw, init_p.init_speed];
    // supports come from components wired to the chassis interface, never from attributes
    let fixed = 0.0;
    let shaft_wired = p.project.connections.iter().any(|c| {
        (c.a.comp == comp.id && c.a.interface == "shaft") || (c.b.comp == comp.id && c.b.interface == "shaft")
    });
    let v = match comp.kind.as_str() {
        "vehicle_wheeled" => {
            let model = idx(WHEELED_MODELS, &p.choice("model")) as i32;
            let (eng_opt, tr_opt) = if shaft_wired {
                // Lightweight placeholder powertrain (zero extra shafts) replaced by `attach_external_shafts`
                (2.0, 1.0)
            } else {
                (idx(ENGINES, &p.choice("engine")), idx(TRANSMISSIONS, &p.choice("transmission")))
            };
            let opts = [
                idx(TIRES, &p.choice("tire")),
                eng_opt,
                tr_opt,
                idx(DRIVES, &p.choice("drive")),
                idx(BRAKES, &p.choice("brake")),
                idx(STEERINGS, &p.choice("steering")),
                fixed,
            ];
            cx.sim.vehicle_add(model, "", "", "", "", &opts, init)?
        }
        "vehicle_custom" => {
            static VEH_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let seq = VEH_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let (veh, engine, trans, tire) = assembled_json(comp, p)?;
            let dir = std::env::temp_dir().join(format!("omp_vehicle_{}_{}_{}", std::process::id(), comp.id, seq));
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let vf = dir.join("vehicle.json");
            std::fs::write(&vf, veh).map_err(|e| e.to_string())?;
            cx.log.push(format!("{name}: assembled vehicle specification written to {}", vf.display()));
            cx.sim.vehicle_add(
                -1,
                &vf.to_string_lossy(),
                &data(&engine),
                &data(&trans),
                &data(&tire),
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, fixed],
                init,
            )?
        }
        "vehicle_json" => {
            let f = |k: &str, d: &str| {
                let t = p.text(k);
                if t.is_empty() { data(d) } else { t }
            };
            cx.sim.vehicle_add(
                -1,
                &f("vehicle_file", "hmmwv/vehicle/HMMWV_Vehicle.json"),
                &f("engine_file", "hmmwv/powertrain/HMMWV_EngineShafts.json"),
                &f("trans_file", "hmmwv/powertrain/HMMWV_AutomaticTransmissionShafts.json"),
                &f("tire_file", "hmmwv/tire/HMMWV_TMeasyTire.json"),
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, fixed],
                init,
            )?
        }
        _ => {
            let model = idx(TRACKED_MODELS, &p.choice("model")) as i32;
            if p.choice("model") == "Marder" && p.choice("driveline") != "Simple" {
                cx.log.push(format!("{name}: the Marder model has only the simple driveline (no braked differential steering in Chrono): it is used"));
            }
            if p.choice("model") == "Marder"
                && (p.choice("engine") == "Shafts" || p.choice("transmission").contains("shafts"))
            {
                cx.log.push(format!("{name}: warning: with the Shafts engine / transmission the Marder (about 33 t, torque converter) hardly moves (engine at about 38 rad/s, 0.5 m/s after 3 s); use the Simple map engine with the Automatic (simple map) transmission"));
            }
            let (eng_opt, tr_opt) = if shaft_wired {
                (2.0, 1.0)
            } else {
                (idx(ENGINES, &p.choice("engine")), idx(TRACKED_TRANSMISSIONS, &p.choice("transmission")))
            };
            let opts = [
                if p.choice("shoe") == "Double pin" { 1.0 } else { 0.0 },
                eng_opt,
                tr_opt,
                // the Marder model has only the simple driveline (Chrono leaves its braked differential steering unimplemented)
                if p.choice("driveline") == "Simple" || p.choice("model") == "Marder" { 1.0 } else { 0.0 },
                idx(BRAKES, &p.choice("brake")),
                0.0,
                fixed,
            ];
            cx.sim.tracked_vehicle_add(model, &opts, init)?
        }
    };
    cx.vehicles.push(v);
    let chassis = cx.sim.vehicle_chassis(v);
    cx.add_point(pos);
    // Chrono's own visualization assets (meshes of the predefined models); primitives otherwise
    let mut done = std::collections::HashSet::new();
    let mut mesh_cache: Vec<((usize, usize), std::sync::Arc<TriSurf>)> = vec![];
    for (body, shape, size, offset) in cx.sim.vehicle_parts(v) {
        cx.body_seen(body);
        if !done.insert(body) {
            continue;
        }
        let label = if body == chassis { name.to_string() } else { String::new() };
        let (verts, tris, rgb) = cx.sim.body_visual(body);
        if !tris.is_empty() {
            let (verts, tris) = decimate(verts, tris, 12000);
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for p in &verts {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k] as f64);
                    hi[k] = hi[k].max(p[k] as f64);
                }
            }
            // identical parts (track shoes, wheels) share one surface
            let key = (verts.len(), tris.len());
            let surf = match mesh_cache.iter().find(|(k, s)| *k == key && s.verts.first() == verts.first()) {
                Some((_, s)) => s.clone(),
                None => {
                    let s = std::sync::Arc::new(TriSurf { verts, tris });
                    mesh_cache.push((key, s.clone()));
                    s
                }
            };
            let color = if rgb == [255, 255, 255] { [170, 170, 175] } else { rgb };
            cx.add_visual(Visual::Body {
                id: body,
                comp: comp.id,
                shape: 9,
                dims: [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]],
                offset: [0.0; 3],
                color,
                name: label,
                surf: Some(surf),
            });
            continue;
        }
        if shape < 0 {
            continue;
        }
        let (sh, dims) = if shape == 2 { (2u8, [size[0], size[1], 1.0]) } else { (0u8, size) };
        let color = if body == chassis {
            [200, 170, 90]
        } else if shape == 2 {
            [50, 50, 55]
        } else {
            [120, 120, 120]
        };
        cx.add_visual(Visual::Body {
            id: body,
            comp: comp.id,
            shape: sh,
            dims,
            offset,
            color,
            name: label,
            surf: None,
        });
    }
    // channels
    let tracked = comp.kind == "vehicle_tracked";
    // aerodynamic drag of the chassis (Chrono switches it off for Cd = 0)
    let aero = VehicleAeroParams::try_read(p)?;
    let (cd, area, rho) = (aero.cd, aero.frontal_area, aero.air_density);
    if cd > 0.0 {
        if area <= 0.0 || rho <= 0.0 {
            return Err("aerodynamic drag needs a positive frontal area and air density".into());
        }
        cx.sim.vehicle_set_aero(v, cd, area, rho)?;
    }
    let converter = !shaft_wired && cx.sim.vehicle_has_converter(v);
    for (k, (_, n, u)) in VEHICLE_CHANNELS.iter().enumerate() {
        let skip = (k >= SPROCKET_BASE && k < DRAG_CHANNEL && !tracked)
            || (k == DRAG_CHANNEL && cd <= 0.0)
            || (k >= CONVERTER_BASE && k < DIRECT_KIN_BASE && !converter)
            || (k >= LOAD_TRANSFER_BASE && tracked);
        if skip {
            continue;
        }
        cx.add_channel(name, n, u, Probe::Vehicle(v, k));
    }
    let info = cx.sim.vehicle_wheel_info(v);
    let nw = cx.sim.vehicle_wheels(v).min(8);
    let mut wheels = vec![];
    for w in 0..nw {
        let wheel = match info.get(w) {
            Some(i) => {
                let pos = ["", " inner", " outer"].get(i[2] as usize).copied().unwrap_or("");
                let label = format!("wheel {}{}{pos}", i[0] as usize + 1, if i[1] > 0.5 { "R" } else { "L" });
                WheelViz {
                    label,
                    axle: i[0] as usize,
                    right: i[1] > 0.5,
                    pos: i[2] as u8,
                    x: i[3],
                    y: i[4],
                    radius: i[6],
                    width: i[7],
                }
            }
            None => WheelViz {
                label: format!("wheel {}{}", w / 2 + 1, if w % 2 == 0 { "L" } else { "R" }),
                axle: w / 2,
                right: w % 2 == 1,
                ..Default::default()
            },
        };
        for (k, (_, n, u)) in WHEEL_CHANNELS.iter().enumerate() {
            cx.add_channel(
                name,
                &format!("{} {n}", wheel.label),
                u,
                Probe::Vehicle(v, WHEEL_BASE + WHEEL_STRIDE * w + k),
            );
        }
        wheels.push(wheel);
    }
    // chassis footprint of the plan view: around the wheels, or the chassis visual of tracked vehicles
    let chassis_box = if wheels.iter().any(|w| w.radius > 0.0) {
        let (x0, x1) = wheels
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |a, w| (a.0.min(w.x - w.radius), a.1.max(w.x + w.radius)));
        let hw = wheels.iter().fold(0.0f64, |a, w| a.max(w.y.abs() - 0.5 * w.width));
        [0.5 * (x1 - x0) + 0.35, (hw - 0.05).max(0.3), 0.5 * (x0 + x1)]
    } else {
        let (lo, hi) = cx
            .sim
            .vehicle_parts(v)
            .iter()
            .find(|p| p.0 == chassis)
            .map(|p| (p.2, p.3))
            .map(|(size, off)| {
                ([off[0] - size[0] / 2.0, off[1] - size[1] / 2.0], [off[0] + size[0] / 2.0, off[1] + size[1] / 2.0])
            })
            .unwrap_or(([-2.5, -1.2], [2.5, 1.2]));
        [0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1]), 0.5 * (lo[0] + hi[0])]
    };
    let model = match comp.kind.as_str() {
        "vehicle_wheeled" | "vehicle_tracked" => p.choice("model"),
        "vehicle_json" => "JSON specification".into(),
        _ => "assembled".into(),
    };
    cx.vehicle_viz.push(VehicleViz { name: name.to_string(), model, tracked, wheels, chassis: chassis_box });
    if cx.interactive {
        let index = cx.live_vehicles.len();
        cx.live_vehicles.push(crate::realtime::LiveVehicle {
            index,
            vehicle_id: v,
            comp_id: comp.id,
            comp_name: comp.name.clone(),
            has_driver: false,
            is_tracked: tracked,
        });
    }
    let _ = Anchor { body: chassis, local: [0.0; 3] };
    Ok(vec![("chassis".into(), Target::Body(chassis)), ("systems".into(), Target::Vehicle(v))])
}

pub(crate) fn connect(cx: &mut Ctx, kind: &str, p: &P, v: i32, with_terrain: &mut Vec<i32>) -> Result<(), String> {
    match kind {
        "vehicle_terrain" => {
            let tp = VehicleTerrainParams::try_read(p)?;
            let mut ty = idx(TERRAINS, &tp.terrain_type) as i32;
            let mut length = tp.length;
            let mut width = tp.width;
            let mut height = tp.height;
            let mut file = tp.file;
            let mut vis_lx = length;
            let mut vis_ly = width;

            if let Some(gr) = &p.comp.geom {
                let asset = p
                    .project
                    .geometry(gr.asset_id)
                    .ok_or_else(|| format!("references missing Geometry Asset #{}", gr.asset_id))?;
                let env = crate::geom::eval::case_env(&p.project.cases, p.case);
                if ty == 3 {
                    if file.is_empty() {
                        for f in asset.features.iter().filter(|f| f.enabled) {
                            if let crate::geom::GeomOp::SurfaceImport { src } = &f.shape {
                                file = crate::geom::eval::materialize_import_file(src)?;
                                break;
                            }
                        }
                    }
                } else {
                    let outcome = crate::geom::eval::eval_asset(asset, &env, Some(&p.project.geometries))?;
                    let prev = &outcome.preview;
                    if !prev.verts.is_empty() {
                        let mut lo = [f64::INFINITY; 3];
                        let mut hi = [f64::NEG_INFINITY; 3];
                        for q in &prev.verts {
                            for k in 0..3 {
                                lo[k] = lo[k].min(q[k]);
                                hi[k] = hi[k].max(q[k]);
                            }
                        }
                        let span_x = (hi[0] - lo[0]).max(0.1);
                        let span_y = (hi[1] - lo[1]).max(0.1);
                        let enabled: Vec<_> = asset.features.iter().filter(|f| f.enabled).collect();
                        let is_centered_box = enabled.len() == 1
                            && enabled[0].op == crate::geom::BoolOpOrMod::Union
                            && match &enabled[0].shape {
                                crate::geom::GeomOp::Box { center, rot_deg, .. } => {
                                    let c = crate::geom::eval_v3(center, &env, "m").ok();
                                    let r = crate::geom::eval_v3(rot_deg, &env, "deg").ok();
                                    match (c, r) {
                                        (Some(c), Some(r)) => {
                                            c[0].abs() < 1e-6
                                                && c[1].abs() < 1e-6
                                                && (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt() < 1e-12
                                        }
                                        _ => false,
                                    }
                                }
                                _ => false,
                            }
                            && (lo[0].abs() - hi[0].abs()).abs() < 1e-6
                            && (lo[1].abs() - hi[1].abs()).abs() < 1e-6;
                        if ty == 2 || ((ty == 0 || ty == 1) && !is_centered_box && !prev.tris.is_empty()) {
                            let obj_path = match outcome.brep_obj_path.clone() {
                                Some(path) => path,
                                None => crate::geom::eval::write_cached_obj(&prev.verts, &prev.tris, &prev.face_ids)?,
                            };
                            ty = 2;
                            file = obj_path;
                            length = span_x;
                            width = span_y;
                            height = 0.0;
                            vis_lx = 2.0 * lo[0].abs().max(hi[0].abs()).max(0.5);
                            vis_ly = 2.0 * lo[1].abs().max(hi[1].abs()).max(0.5);
                        } else {
                            length = span_x;
                            width = span_y;
                            height = hi[2];
                            vis_lx = length;
                            vis_ly = width;
                        }
                    }
                }
            }

            let mut par = vec![length, width, height, tp.friction, tp.restitution, tp.young];
            if ty == 3 {
                par.push(tp.hmax);
            }
            if ty == 4 {
                par.extend([
                    tp.kphi,
                    tp.kc,
                    tp.n,
                    tp.cohesion,
                    tp.phi,
                    tp.janosi,
                    tp.elastic_k,
                    tp.damping_r,
                    tp.resolution,
                ]);
            }
            if (ty == 2 || ty == 3) && file.is_empty() {
                return Err("choose a terrain mesh / height map file or bind a 3D Geometry Asset".into());
            }
            cx.sim.terrain_add(v, ty, &file, &par)?;
            terrain_visual(cx, p.comp.id, v, ty, vis_lx, vis_ly, height, if ty == 4 { tp.resolution } else { 0.0 });
            if !with_terrain.contains(&v) {
                with_terrain.push(v);
            }
            // what the terrain carries: the sum of the tire forces over the wheels (wheeled vehicles)
            let nw = cx.sim.vehicle_wheels(v).min(8);
            if nw > 0 {
                let name = p.comp.name.clone();
                for (off, label) in
                    [(1, "tire force Fx (sum)"), (2, "tire force Fy (sum)"), (3, "vertical load (sum of tire Fz)")]
                {
                    let parts: Vec<Probe> =
                        (0..nw).map(|w| Probe::Vehicle(v, WHEEL_BASE + WHEEL_STRIDE * w + off)).collect();
                    cx.add_channel(&name, label, "N", Probe::Sum(std::sync::Arc::new(parts)));
                }
                // deformable soil: sinkage of the soil under each wheel
                if ty == 4 {
                    let info = cx.sim.vehicle_wheel_info(v);
                    for w in 0..nw {
                        let label = match info.get(w) {
                            Some(i) => format!(
                                "wheel {}{}{}",
                                i[0] as usize + 1,
                                if i[1] > 0.5 { "R" } else { "L" },
                                ["", " inner", " outer"].get(i[2] as usize).copied().unwrap_or("")
                            ),
                            None => format!("wheel {}{}", w / 2 + 1, if w % 2 == 0 { "L" } else { "R" }),
                        };
                        cx.add_channel(
                            &name,
                            &format!("{label} soil sinkage"),
                            "m",
                            Probe::Vehicle(v, WHEEL_BASE + WHEEL_STRIDE * w + SINKAGE_SLOT),
                        );
                    }
                }
            }
        }
        _ => {
            if cx.interactive
                && let Some(lv) = cx.live_vehicles.iter_mut().find(|lv| lv.vehicle_id == v)
            {
                lv.has_driver = true;
            }
            // Canonical driver command channels on the `vehicle_driver` component
            // (mirrored on the vehicle's "Driver" subsystem as `throttle input` / `steering input` /
            // `braking input` for backward compatibility; see `DRIVER_CANONICAL_CHANNELS`).
            let name = p.comp.name.clone();
            for (k, label) in [(13, "throttle"), (14, "steering"), (15, "braking")] {
                cx.add_channel(&name, label, "-", Probe::Vehicle(v, k));
            }
            let dp = VehicleDriverParams::try_read(p)?;
            let ty = idx(DRIVERS, &dp.driver_type) as i32;
            match ty {
                0 => {
                    let f1 = cx.fn_id(&dp.throttle)?;
                    let f2 = cx.fn_id(&dp.steering)?;
                    let f3 = cx.fn_id(&dp.braking)?;
                    cx.sim.driver_add(v, 0, f1, f2, f3, &[], "")?;
                }
                1 => {
                    let f1 = cx.fn_id(&dp.speed)?;
                    // the path length the run needs is appended (older models and the bridge treat it as optional)
                    let par = [idx(PATHS, &dp.path), dp.path_length, dp.radius, dp.offset, path_need(p)];
                    cx.sim.driver_add(v, 1, f1, -1, -1, &par, "")?;
                }
                _ => {
                    if dp.file.is_empty() {
                        return Err("choose a driver data file".into());
                    }
                    cx.sim.driver_add(v, 2, -1, -1, -1, &[], &dp.file)?;
                }
            }
        }
    }
    Ok(())
}

/// Length of path [m] a path-follower driver needs for the run: the highest target speed of the study time (sampled over
/// [0, t_end], capped at 70 m/s) times the study time, plus 30 m for the look-ahead and a margin. The bridge lengthens
/// the path to at least this value.
pub fn path_need(p: &P) -> f64 {
    let f = VehicleDriverParams::read(p).speed;
    let t_end = p.project.study.t_end.max(0.0);
    let n = 200;
    let vmax = (0..=n).map(|k| f.eval(t_end * k as f64 / n as f64)).fold(0.0f64, f64::max);
    vmax.min(70.0) * t_end + 30.0
}

/// For a path-follower driver: (length of the path as given by its attributes [m], length the run needs [m], see
/// [`path_need`]); `None` for other drivers. Given length: straight line `path_length`; circle: initial run plus the two
/// laps the driver drives by default; double lane change: initial and final run plus ramps (2 · 13.5 m) and the
/// 11 m lane.
pub fn path_lengths(project: &crate::model::Project, comp: &Component) -> Option<(f64, f64)> {
    if comp.kind != "vehicle_driver" {
        return None;
    }
    let p = P { comp, project, case: 0 };
    let dp = VehicleDriverParams::try_read(&p).ok()?;
    if dp.driver_type != "Path follower" {
        return None;
    }
    let (run, radius) = (dp.path_length, dp.radius);
    let given = match idx(PATHS, &dp.path) as i32 {
        1 => run + 2.0 * std::f64::consts::TAU * radius.abs(),
        2 => 2.0 * run + 2.0 * 13.5 + 11.0,
        _ => run,
    };
    Some((given, path_need(&p)))
}

/// Couples external OMP shafts wired to any vehicle's optional `shaft` interface to that
/// vehicle's driveline via [`crate::chrono::Sim::vehicle_attach_shaft`].
///
/// Governing equations (lossless `ChShaftsGearbox` adapter):
/// * Speed relation: $\omega_{\text{driveshaft}} = r \, \omega_{\text{shaft}}$ [rad/s]
/// * Torque balance: $\tau_{\text{driveshaft}} = \tau_{\text{reaction,2}}$,
///   $\tau_{\text{reaction,shaft}} = -r \, \tau_{\text{driveshaft}}$ [N·m]
/// * Power conservation: $P_{\text{shaft}} = \tau_{\text{shaft}} \omega_{\text{shaft}} = \tau_{\text{driveshaft}} \omega_{\text{driveshaft}}$ [W]
pub(crate) fn attach_external_shafts(
    cx: &mut Ctx,
    project: &crate::model::Project,
    case: usize,
    refs: &std::collections::HashMap<(u32, String), crate::assemble::Ref>,
    targets: &std::collections::HashMap<(u32, String), Target>,
) -> Result<(), String> {
    for comp in project.components.iter().filter(|c| is_vehicle(&c.kind)) {
        let shaft_wired = project.connections.iter().any(|c| {
            (c.a.comp == comp.id && c.a.interface == "shaft") || (c.b.comp == comp.id && c.b.interface == "shaft")
        });
        if !shaft_wired {
            continue;
        }
        let Some(crate::assemble::Ref::Shaft(sid)) = refs.get(&(comp.id, "shaft".to_string())) else {
            continue;
        };
        let Some(Target::Vehicle(vid)) = targets.get(&(comp.id, "systems".to_string())) else {
            continue;
        };
        let p = P { comp, project, case };
        let ratio = p.num("shaft_ratio").unwrap_or(1.0);
        if !ratio.is_finite() || ratio.abs() <= 1e-12 {
            return Err(format!("{}: external shaft ratio must be non-zero", comp.name));
        }
        cx.sim.vehicle_attach_shaft(*vid, *sid, ratio)?;
        cx.log.push(format!(
            "{}: external shaft coupled to vehicle driveline (ratio ω_driveshaft / ω_shaft = {})",
            comp.name,
            crate::model::fmt_num(ratio)
        ));
    }
    Ok(())
}

/// Vehicles without a terrain component get flat rigid ground (with a log message).
pub(crate) fn finish(cx: &mut Ctx, with_terrain: &[i32]) -> Result<(), String> {
    for v in cx.vehicles.clone() {
        if !with_terrain.contains(&v) {
            cx.sim.terrain_add(v, 0, "", &[400.0, 400.0, 0.0, 0.9, 0.01, 2e7])?;
            terrain_visual(cx, u32::MAX, v, 0, 400.0, 400.0, 0.0, 0.0);
            cx.add_log("vehicle without a terrain component: flat rigid ground added".into());
        }
    }
    Ok(())
}

/// Vertex-clustering decimation of a triangle surface to roughly `max_tris` triangles (large
/// vehicle meshes are drawn by the software renderer).
pub fn decimate(verts: Vec<[f32; 3]>, tris: Vec<[u32; 3]>, max_tris: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    if tris.len() <= max_tris || verts.is_empty() {
        return (verts, tris);
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in &verts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let mut res = (((max_tris as f32) / 2.0).sqrt() * 1.3) as i64;
    loop {
        let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt().max(1e-9);
        let cell = diag / res as f32;
        let mut map: std::collections::HashMap<(i64, i64, i64), u32> = Default::default();
        let mut acc: Vec<([f32; 3], u32)> = vec![];
        let ids: Vec<u32> = verts
            .iter()
            .map(|p| {
                let key =
                    (((p[0] - lo[0]) / cell) as i64, ((p[1] - lo[1]) / cell) as i64, ((p[2] - lo[2]) / cell) as i64);
                let id = *map.entry(key).or_insert_with(|| {
                    acc.push(([0.0; 3], 0));
                    (acc.len() - 1) as u32
                });
                let a = &mut acc[id as usize];
                for k in 0..3 {
                    a.0[k] += p[k];
                }
                a.1 += 1;
                id
            })
            .collect();
        let mut seen = std::collections::HashSet::new();
        let nt: Vec<[u32; 3]> = tris
            .iter()
            .map(|t| t.map(|k| ids[k as usize]))
            .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
            .filter(|t| {
                let mut s = *t;
                s.sort();
                seen.insert(s)
            })
            .collect();
        if nt.len() <= max_tris * 3 / 2 || res < 8 {
            let nv = acc.iter().map(|(p, n)| p.map(|x| x / *n as f32)).collect();
            return (nv, nt);
        }
        res = res * 3 / 4;
    }
}

/// Wheeled vehicle JSON (Chrono::Vehicle "WheeledVehicle" template) of an assembled vehicle,
/// and the engine / transmission / tire files, from the subsystem components wired to it.
fn assembled_json(comp: &Component, p: &P) -> Result<(String, String, String, String), String> {
    let project = p.project;
    let subs: Vec<&Component> = project
        .connections
        .iter()
        .filter_map(|c| {
            let other = if c.a.comp == comp.id && c.a.interface == "systems" {
                Some(c.b.comp)
            } else if c.b.comp == comp.id && c.b.interface == "systems" {
                Some(c.a.comp)
            } else {
                None
            };
            other.and_then(|id| project.comp(id))
        })
        .filter(|c| is_subsystem(&c.kind))
        .collect();
    let case = p.case;
    fn mk<'a>(c: &'a Component, project: &'a crate::model::Project, case: usize) -> P<'a> {
        P { comp: c, project, case }
    }
    let one = |kind: &str| subs.iter().find(|c| c.kind == kind).copied();
    let chassis = one("veh_chassis").ok_or("connect a Chassis component to the systems interface")?;
    let mut axles: Vec<&Component> = subs.iter().filter(|c| c.kind == "veh_axle").copied().collect();
    if axles.is_empty() {
        return Err("connect at least one Axle component".into());
    }
    axles.sort_by_key(|c| mk(c, project, case).int("index").unwrap_or(0));
    let mut steer: Vec<&Component> = subs.iter().filter(|c| c.kind == "veh_steering").copied().collect();
    steer.sort_by_key(|c| mk(c, project, case).int("index").unwrap_or(0));
    let dl = one("veh_driveline").ok_or("connect a Driveline component")?;
    let engine = one("veh_engine").ok_or("connect an Engine component")?;
    let trans = one("veh_transmission").ok_or("connect a Transmission component")?;
    let tire = one("veh_tire").ok_or("connect a Tires component")?;
    let mut axj = vec![];
    let mut driven = vec![];
    for (i, a) in axles.iter().enumerate() {
        let q = mk(a, project, case);
        let loc = q.vec3("location")?;
        let mut o = serde_json::json!({
            "Suspension Input File": q.choice("suspension"),
            "Suspension Location": loc,
            "Left Wheel Input File": q.choice("wheel"),
            "Right Wheel Input File": q.choice("wheel"),
            "Left Brake Input File": q.choice("brake"),
            "Right Brake Input File": q.choice("brake"),
        });
        let si = q.int("steering")?;
        if si >= 0 {
            if si as usize >= steer.len() {
                return Err(format!(
                    "axle {} refers to steering {si}, but only {} steering component(s) are connected",
                    a.name,
                    steer.len()
                ));
            }
            o["Steering Index"] = serde_json::json!(si);
        }
        if q.boolean("driven") {
            driven.push(i);
        }
        axj.push(o);
    }
    if driven.is_empty() {
        driven.push(axles.len() - 1);
    }
    let stj: Vec<serde_json::Value> = steer
        .iter()
        .map(|c| {
            let q = mk(c, project, case);
            let e = q.vec3("rot").unwrap_or([0.0; 3]);
            let quat = euler_quat(e);
            serde_json::json!({ "Input File": q.choice("file"), "Location": q.vec3("location").unwrap_or([0.0; 3]), "Orientation": quat })
        })
        .collect();
    let cp = P { comp, project, case: p.case };
    let mut v = serde_json::json!({
        "Name": comp.name,
        "Type": "Vehicle",
        "Template": "WheeledVehicle",
        "Chassis": { "Input File": mk(chassis, project, case).choice("file") },
        "Axles": axj,
        "Wheelbase": cp.num("wheelbase")?,
        "Minimum Turning Radius": cp.num("turn_radius")?,
        "Maximum Steering Angle (deg)": cp.num("max_steer")?,
        "Driveline": { "Input File": mk(dl, project, case).choice("file"), "Suspension Indexes": driven },
    });
    if !stj.is_empty() {
        v["Steering Subsystems"] = serde_json::json!(stj);
    }
    Ok((
        serde_json::to_string_pretty(&v).unwrap(),
        mk(engine, project, case).choice("file"),
        mk(trans, project, case).choice("file"),
        mk(tire, project, case).choice("file"),
    ))
}

/// Heading unwrapped to a continuous angle.
fn unwrap_angle(yaw: &[f64]) -> Vec<f64> {
    let mut psi = yaw.to_vec();
    for i in 1..psi.len() {
        let mut d = psi[i] - psi[i - 1];
        while d > std::f64::consts::PI {
            d -= std::f64::consts::TAU;
        }
        while d < -std::f64::consts::PI {
            d += std::f64::consts::TAU;
        }
        psi[i] = psi[i - 1] + d;
    }
    psi
}

/// Time derivative by central differences (one-sided at the ends).
fn derivative(t: &[f64], y: &[f64]) -> Vec<f64> {
    let n = t.len().min(y.len());
    (0..n)
        .map(|i| {
            let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
            if t[b] > t[a] { (y[b] - y[a]) / (t[b] - t[a]) } else { 0.0 }
        })
        .collect()
}

/// Derived channels of every vehicle of the results (see [`DERIVED_CHANNELS`]): sideslip angle,
/// distance travelled, and engine power. Longitudinal/lateral acceleration and yaw rate are
/// recorded directly from Chrono's chassis kinematics (`VEHICLE_CHANNELS`); finite-difference
/// fallbacks are appended only if those direct channels are absent (legacy results).
pub fn derived(res: &mut crate::run::CaseResult) {
    let n = res.time.len();
    if n < 2 {
        return;
    }
    for veh in res.vehicles.clone() {
        let ch =
            |n: &str| res.channels.iter().position(|c| c.comp == veh.name && c.name == n).map(|k| res.data[k].clone());
        let (Some(vx), Some(vy), Some(yaw)) = (ch("velocity x"), ch("velocity y"), ch("yaw")) else { continue };
        let (px, py) =
            (ch("position x").unwrap_or_else(|| vec![0.0; n]), ch("position y").unwrap_or_else(|| vec![0.0; n]));
        let t = &res.time;
        let psi = unwrap_angle(&yaw);
        let beta: Vec<f64> = (0..n)
            .map(|i| {
                let (u, w) =
                    (vx[i] * psi[i].cos() + vy[i] * psi[i].sin(), -vx[i] * psi[i].sin() + vy[i] * psi[i].cos());
                if u.hypot(w) > 0.5 { w.atan2(u.abs()) } else { 0.0 }
            })
            .collect();
        let mut dist = vec![0.0; n];
        for i in 1..n {
            dist[i] = dist[i - 1] + (px[i] - px[i - 1]).hypot(py[i] - py[i - 1]);
        }
        let mut derived_out: Vec<(&str, &str, Vec<f64>)> = vec![
            ("sideslip angle", "rad", beta),
            ("distance travelled", "m", dist),
        ];
        // Canonical chassis Euler angles in degrees matching rigid-body angle conventions
        // (existing `roll`, `pitch`, `yaw` in radians are preserved for backward compatibility).
        if let Some(roll) = ch("roll")
            && ch("roll (deg)").is_none()
        {
            derived_out.push(("roll (deg)", "deg", roll.into_iter().map(f64::to_degrees).collect()));
        }
        if let Some(pitch) = ch("pitch")
            && ch("pitch (deg)").is_none()
        {
            derived_out.push(("pitch (deg)", "deg", pitch.into_iter().map(f64::to_degrees).collect()));
        }
        if ch("yaw (deg)").is_none() {
            derived_out.push(("yaw (deg)", "deg", yaw.iter().copied().map(f64::to_degrees).collect()));
        }
        if let (Some(w), Some(m)) = (ch("engine speed"), ch("engine torque")) {
            derived_out.push(("engine power", "W", w.iter().zip(&m).map(|(w, m)| w * m).collect()));
        }
        // Fallback for legacy results that did not record direct chassis kinematics
        let need_along = ch("longitudinal acceleration").is_none();
        let need_alat = ch("lateral acceleration").is_none();
        let need_r = ch("yaw rate").is_none();
        if need_along || need_alat || need_r {
            let (ax, ay, r) = (derivative(t, &vx), derivative(t, &vy), derivative(t, &psi));
            if need_along {
                let along = (0..n).map(|i| ax[i] * psi[i].cos() + ay[i] * psi[i].sin()).collect();
                derived_out.push(("longitudinal acceleration", "m/s²", along));
            }
            if need_alat {
                let alat = (0..n).map(|i| -ax[i] * psi[i].sin() + ay[i] * psi[i].cos()).collect();
                derived_out.push(("lateral acceleration", "m/s²", alat));
            }
            if need_r {
                derived_out.push(("yaw rate", "rad/s", r));
            }
        }
        for (cn, u, d) in derived_out {
            res.channels.push(ChannelMeta { comp: veh.name.clone(), name: cn.to_string(), unit: u.to_string() });
            res.data.push(d);
        }
    }
}

/// Vehicle performance analysis (component `vehicle_metrics`): summary metrics and vehicle-frame
/// kinematics channels, preferring the direct Chrono chassis kinematics channels and falling back
/// to central-difference differentiation only when absent.
pub fn metrics(project: &crate::model::Project, case: usize, res: &mut crate::run::CaseResult) {
    for m in project.components.iter().filter(|c| c.kind == "vehicle_metrics") {
        let Some(veh) = project.connections.iter().find_map(|c| {
            let o = if c.a.comp == m.id {
                Some(c.b.comp)
            } else if c.b.comp == m.id {
                Some(c.a.comp)
            } else {
                None
            };
            o.and_then(|id| project.comp(id)).filter(|c| is_vehicle(&c.kind))
        }) else {
            res.log.push(format!("{}: not connected to a vehicle", m.name));
            continue;
        };
        let p = P { comp: m, project, case };
        let mp = VehicleMetricsParams::read(&p);
        let (v_target, t_from) = (mp.v_target, mp.t_from);
        let ch =
            |n: &str| res.channels.iter().position(|c| c.comp == veh.name && c.name == n).map(|k| res.data[k].clone());
        let (Some(vx), Some(vy), Some(vz), Some(speed), Some(yaw)) =
            (ch("velocity x"), ch("velocity y"), ch("velocity z"), ch("speed"), ch("yaw"))
        else {
            res.log.push(format!("{}: vehicle channels not found", m.name));
            continue;
        };
        let roll = ch("roll").unwrap_or_default();
        let brake = ch("braking input").unwrap_or_default();
        let (px, py) = (ch("position x").unwrap_or_default(), ch("position y").unwrap_or_default());
        let t = res.time.clone();
        let n = t.len();
        if n < 3 {
            continue;
        }
        // Prefer direct Chrono chassis kinematics; fall back to central differences only if absent.
        let direct_along = ch("longitudinal acceleration").filter(|v| v.len() >= n);
        let direct_alat = ch("lateral acceleration").filter(|v| v.len() >= n);
        let direct_az = ch("vertical acceleration").filter(|v| v.len() >= n);
        let direct_r = ch("yaw rate").filter(|v| v.len() >= n);
        let (along, alat, az, r) =
            if let (Some(al), Some(at), Some(av), Some(yr)) = (direct_along, direct_alat, direct_az, direct_r) {
                (al, at, av, yr)
            } else {
                let psi = unwrap_angle(&yaw);
                let (ax, ay, az_fd, r_fd) =
                    (derivative(&t, &vx), derivative(&t, &vy), derivative(&t, &vz), derivative(&t, &psi));
                let along_fd: Vec<f64> = (0..n).map(|i| ax[i] * psi[i].cos() + ay[i] * psi[i].sin()).collect();
                let alat_fd: Vec<f64> = (0..n).map(|i| -ax[i] * psi[i].sin() + ay[i] * psi[i].cos()).collect();
                (along_fd, alat_fd, az_fd, r_fd)
            };
        let name = m.name.clone();
        for (cn, u, d) in [
            ("longitudinal acceleration", "m/s²", along.clone()),
            ("lateral acceleration", "m/s²", alat.clone()),
            ("vertical acceleration", "m/s²", az.clone()),
            ("yaw rate", "rad/s", r.clone()),
        ] {
            res.channels.push(ChannelMeta { comp: name.clone(), name: cn.into(), unit: u.into() });
            res.data.push(d);
        }
        let from = t.iter().position(|x| *x >= t_from).unwrap_or(0);
        let mut put = |k: &str, v: f64, u: &str| {
            if v.is_finite() {
                res.metrics.push((name.clone(), k.to_string(), v, u.to_string()));
                res.log.push(format!("{name}: {k} = {} {u}", crate::model::fmt_num(v)));
            }
        };
        let maxabs = |v: &[f64]| v[from..].iter().fold(0.0f64, |a, x| a.max(x.abs()));
        put("max. speed", speed[from..].iter().cloned().fold(0.0, f64::max), "m/s");
        if let Some(k) = (from..n).find(|i| speed[*i] >= v_target) {
            put(&format!("time to {} m/s", crate::model::fmt_num(v_target)), t[k] - t[from], "s");
        }
        put("max. longitudinal acceleration", along[from..].iter().cloned().fold(f64::NEG_INFINITY, f64::max), "m/s²");
        put("max. deceleration", -along[from..].iter().cloned().fold(f64::INFINITY, f64::min), "m/s²");
        put("max. lateral acceleration", maxabs(&alat), "m/s²");
        put("max. yaw rate", maxabs(&r), "rad/s");
        if !roll.is_empty() {
            put("max. roll angle", maxabs(&roll).to_degrees(), "deg");
        }
        if !brake.is_empty()
            && let Some(k0) = (from..n).find(|i| brake[*i] > 0.1)
            && let Some(k1) = (k0..n).find(|i| speed[*i] < 0.1)
        {
            let d = ((px[k1] - px[k0]).powi(2) + (py[k1] - py[k0]).powi(2)).sqrt();
            put("stopping distance", d, "m");
            put("stopping time", t[k1] - t[k0], "s");
        }
        let zs = &az[from..];
        let mean = zs.iter().sum::<f64>() / zs.len().max(1) as f64;
        put(
            "ride: RMS vertical acceleration",
            (zs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / zs.len().max(1) as f64).sqrt(),
            "m/s²",
        );
    }
}

/// Ground visual of a vehicle terrain: rigid patches are sampled once (a flat patch is a single
/// quad, meshes / height maps a 120 × 120 grid); SCM soil emits a single deformable terrain visual
/// covering the full patch whose tiles are kept in memory when reasonable and updated around the
/// vehicle every output frame, so wheel ruts persist cleanly across both live and recorded views.
fn terrain_visual(cx: &mut Ctx, comp: u32, v: i32, ty: i32, length: f64, width: f64, height: f64, resolution: f64) {
    let (lx, ly) = (length.max(0.1), width.max(0.1));
    let (x0, y0) = (-lx / 2.0, -ly / 2.0);
    if ty == 4 {
        // deformable soil: the full patch is rendered as deformable soil, with tiles within reach
        // of the vehicle (as far as its parts reach, plus the ruts and bulldozed soil next to the
        // wheels) sampled every frame
        let step = resolution.max(0.04);
        let body = cx.sim.vehicle_chassis(v);
        let c = cx.sim.body_get(body);
        let parts: Vec<i32> = cx.sim.vehicle_parts(v).iter().map(|p| p.0).collect();
        let far = parts.iter().map(|b| {
            let q = cx.sim.body_get(*b);
            (q[0] - c[0]).hypot(q[1] - c[1])
        });
        let reach = (far.fold(0.0, f64::max) + 1.5).clamp(3.0, 15.0);
        let (lo, hi) = ([x0, y0], [x0 + lx, y0 + ly]);
        cx.terrains.push(DynTerrain { vehicle: v, body, dx: step, base: height, reach, lo, hi });
        let k = cx.terrains.len() - 1;
        let (nx, ny) = ((lx / step).round() as usize + 1, (ly / step).round() as usize + 1);
        cx.visuals.push(Visual::Terrain {
            comp,
            dynamic: Some(k),
            x0,
            y0,
            dx: step,
            dy: step,
            nx,
            ny,
            heights: std::sync::Arc::new(vec![]),
            base: height,
            deformable: true,
        });
        return;
    }
    let n = if ty == 2 || ty == 3 { 120 } else { 2 };
    let (dx, dy) = (lx / (n - 1) as f64, ly / (n - 1) as f64);
    let heights = if n > 2 { cx.sim.terrain_heights(v, x0, y0, dx, dy, n, n) } else { vec![height as f32; 4] };
    cx.visuals.push(Visual::Terrain {
        comp,
        dynamic: None,
        x0,
        y0,
        dx,
        dy,
        nx: n,
        ny: n,
        heights: std::sync::Arc::new(heights),
        base: height,
        deformable: false,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheel_channel_layout_is_nonempty() {
        assert!(!WHEEL_CHANNELS.is_empty());
    }
}
