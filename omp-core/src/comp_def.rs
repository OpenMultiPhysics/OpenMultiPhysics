//! Component and parameter schema definitions (`CompDef`, `ParamDef`) and builder helpers.
//!
//! `schema` layer: depends only on `crate::comp_types` (`kernel`) and `crate::model` (`schema`).
//! Registry lookup and domain-aware methods (`ParamDef::visible*`, `CompDef::physics`,
//! `CompDef::is_mechanical_help_domain`) live in `crate::library`.

pub use crate::comp_types::*;
use crate::model::{FnSpec, Value};

/// Canonical component-family classification used to replace scattered `kind.starts_with("xx_")`
/// prefix checks with data-driven lookups.
///
/// Built-in families map 1-to-1 to the solver/domain taxonomy (`"mech"`, `"fe"`, `"vehicle"`,
/// `"circuit"`, `"mag"`, `"thermal"`, `"gas"`, `"chem"`, `"cfd"`, `"sph"`, `"refrig"`, `"hyd"`,
/// `"valvetrain"`, `"control"`, `"life"`, `"plc"`, `"acoustics"`, `"hydro"`, `"hydroelastic"`,
/// `"tendon"`, `"sensors"`, `"mpm"`, `"vbd"`, `"rom"`, `"pde"`, `"fvm"`, `"solid"`, `"topopt"`,
/// `"electrochem"`, `"mhd"`, `"soft"`, `"am"`). Out-of-tree domains registered via
/// [`crate::domain_registry::register_domain`] resolve to their `DomainDescriptor::id` through
/// [`crate::library::kind_family`] and [`crate::library::is_kind_family`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompFamily {
    Mech,
    Fe,
    Vehicle,
    Circuit,
    Magnetic,
    Thermal,
    Gas,
    Chemistry,
    Cfd,
    Sph,
    Refrig,
    Hydraulics,
    Valvetrain,
    Control,
    Life,
    Plc,
    Acoustics,
    Hydro,
    Hydroelastic,
    Tendon,
    Sensors,
    Mpm,
    Vbd,
    Rom,
    Pde,
    Fvm,
    Solid,
    Topopt,
    Electrochem,
    Mhd,
    Rf,
    Soft,
    Am,
}

impl CompFamily {
    /// Stable lowercase family identifier matching `DomainDescriptor::id` for migrated domains.
    pub const fn as_str(self) -> &'static str {
        match self {
            CompFamily::Mech => "mech",
            CompFamily::Fe => "fe",
            CompFamily::Vehicle => "vehicle",
            CompFamily::Circuit => "circuit",
            CompFamily::Magnetic => "mag",
            CompFamily::Thermal => "thermal",
            CompFamily::Gas => "gas",
            CompFamily::Chemistry => "chem",
            CompFamily::Cfd => "cfd",
            CompFamily::Sph => "sph",
            CompFamily::Refrig => "refrig",
            CompFamily::Hydraulics => "hyd",
            CompFamily::Valvetrain => "valvetrain",
            CompFamily::Control => "control",
            CompFamily::Life => "life",
            CompFamily::Plc => "plc",
            CompFamily::Acoustics => "acoustics",
            CompFamily::Hydro => "hydro",
            CompFamily::Hydroelastic => "hydroelastic",
            CompFamily::Tendon => "tendon",
            CompFamily::Sensors => "sensors",
            CompFamily::Mpm => "mpm",
            CompFamily::Vbd => "vbd",
            CompFamily::Rom => "rom",
            CompFamily::Pde => "pde",
            CompFamily::Fvm => "fvm",
            CompFamily::Solid => "solid",
            CompFamily::Topopt => "topopt",
            CompFamily::Electrochem => "electrochem",
            CompFamily::Mhd => "mhd",
            CompFamily::Rf => "rf",
            CompFamily::Soft => "soft",
            CompFamily::Am => "am",
        }
    }

    /// Classifies a built-in component `kind` string into its [`CompFamily`].
    pub fn from_kind(kind: &str) -> Self {
        if matches!(kind, "spatial_tendon" | "mimic_joint") {
            return CompFamily::Tendon;
        }
        if kind == "hydroelastic_contact" {
            return CompFamily::Hydroelastic;
        }
        if kind.starts_with("vt_") {
            return CompFamily::Valvetrain;
        }
        if kind.starts_with("el_") {
            return CompFamily::Circuit;
        }
        if kind.starts_with("mag_") {
            return CompFamily::Magnetic;
        }
        if kind == "th_point_kinetics" || kind.starts_with("mhd_") {
            return CompFamily::Mhd;
        }
        if matches!(
            kind,
            "rf_cavity_3d"
                | "rf_fdtd_3d"
                | "rf_em_2d"
                | "rf_antenna"
                | "rf_tline"
                | "rf_microwave_heating"
        ) {
            return CompFamily::Rf;
        }
        if kind.starts_with("th_")
            || matches!(kind, "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc" | "heat_source")
        {
            return CompFamily::Thermal;
        }
        if kind.starts_with("gas_") {
            return CompFamily::Gas;
        }
        if kind.starts_with("chem_") {
            return CompFamily::Chemistry;
        }
        if kind.starts_with("cfd_") {
            return CompFamily::Cfd;
        }
        if kind.starts_with("sph_") {
            return CompFamily::Sph;
        }
        if kind.starts_with("ref_") {
            return CompFamily::Refrig;
        }
        if kind.starts_with("hyd_") {
            return CompFamily::Hydraulics;
        }
        if kind.starts_with("ctl_life_") {
            return CompFamily::Life;
        }
        if kind == "ctl_plc" {
            return CompFamily::Plc;
        }
        if kind.starts_with("ctl_") {
            return CompFamily::Control;
        }
        if kind.starts_with("ac_") || kind.starts_with("wbm_") || kind.starts_with("duct_") || kind == "rayl_radiator" {
            return CompFamily::Acoustics;
        }
        if matches!(kind, "hydro_body" | "hydro_added_mass") {
            return CompFamily::Hydro;
        }
        if kind.starts_with("sens_") || kind.starts_with("sensor_") {
            return CompFamily::Sensors;
        }
        if kind.starts_with("mpm_") {
            return CompFamily::Mpm;
        }
        if kind.starts_with("vbd_") {
            return CompFamily::Vbd;
        }
        if kind.starts_with("rom_") {
            return CompFamily::Rom;
        }
        if kind.starts_with("fvm_") {
            return CompFamily::Fvm;
        }
        if kind.starts_with("solid_") {
            return CompFamily::Solid;
        }
        if kind.starts_with("topopt_") || kind.starts_with("rf_") {
            return CompFamily::Topopt;
        }
        if kind.starts_with("echem_") {
            return CompFamily::Electrochem;
        }
        if kind.starts_with("soft_") {
            return CompFamily::Soft;
        }
        if kind.starts_with("am_") || matches!(kind, "weld_process" | "heat_source_moving") {
            return CompFamily::Am;
        }
        if kind.starts_with("pde_") || kind == "vibroacoustic_cavity" {
            return CompFamily::Pde;
        }
        if kind.starts_with("fe_") {
            return CompFamily::Fe;
        }
        if kind.starts_with("veh_") || kind.starts_with("vehicle_") {
            return CompFamily::Vehicle;
        }
        CompFamily::Mech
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompChannelSpec {
    pub name: &'static str,
    pub unit: &'static str,
    pub summary: &'static str,
}

/// Optional declarative metadata contributed by a domain for one component kind without breaking
/// existing `CompDef` struct literals.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompMeta {
    pub channels: &'static [CompChannelSpec],
    pub physics: &'static [Physics],
    pub import_only: Option<&'static str>,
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

    /// Canonical family identifier for this component (e.g. `"valvetrain"`, `"tendon"`,
    /// `"hydroelastic"`, `"circuit"`, `"fe"`, `"mech"`).
    pub fn family(&self) -> &'static str {
        CompFamily::from_kind(self.kind).as_str()
    }

    /// Typed [`CompFamily`] classification of this component.
    pub fn comp_family(&self) -> CompFamily {
        CompFamily::from_kind(self.kind)
    }

    /// Returns `true` if this component belongs to `family` (e.g. `"valvetrain"`, `"fe"`, `"gas"`).
    pub fn is_family(&self, family: &str) -> bool {
        self.family() == family
    }
}

/// Direction of the shaft in the frame of the body wired to the housing interface.
pub fn housing_axis(group: &'static str) -> ParamDef {
    vec3("housing_axis", "Shaft axis in the housing frame", group, "-", [0.0, 0.0, 1.0]).help(
        "Direction of positive shaft rotation in the frame of the body wired to the 'housing' interface: \
         the reaction of the shaft torque acts on that body about this axis (the stator of a motor, an \
         engine block, a compressor casing). Unused while the housing interface is open (the reaction goes to the ground).",
    )
}

pub(crate) fn pd(
    key: &'static str,
    label: &'static str,
    group: &'static str,
    kind: ParamKind,
    default: Value,
) -> ParamDef {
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

pub fn choice(
    key: &'static str,
    label: &'static str,
    group: &'static str,
    opts: &'static [&'static str],
    v: &str,
) -> ParamDef {
    pd(key, label, group, ParamKind::Choice(opts), Value::Choice(v.into()))
}

pub fn func(
    key: &'static str,
    label: &'static str,
    group: &'static str,
    x: &'static str,
    y: &'static str,
    v: FnSpec,
) -> ParamDef {
    pd(key, label, group, ParamKind::Func(x, y), Value::Func(v))
}

pub fn text(key: &'static str, label: &'static str, group: &'static str, v: &str) -> ParamDef {
    pd(key, label, group, ParamKind::Text, Value::Text(v.into()))
}

pub fn file(
    key: &'static str,
    label: &'static str,
    group: &'static str,
    desc: &'static str,
    ext: &'static [&'static str],
) -> ParamDef {
    pd(key, label, group, ParamKind::File(desc, ext), Value::Text(String::new()))
}

pub(crate) fn location_params(axis: bool, default_axis: [f64; 3]) -> Vec<ParamDef> {
    let mut p = vec![
        choice("loc_mode", "Location", "Placement", LOC_MODES, "Auto (between parts)").help(
            "Auto: at the finite element node if a beam or shell node is connected. Otherwise at the center of the overlap of the two parts' bounding boxes \
             (or the midpoint of their closest points), or at the body origin when the other side is ground.",
        ),
        vec3("pos", "Absolute position", "Placement", "m", [0.0; 3])
            .when("loc_mode", &["Absolute"])
            .help("Joint or connector frame origin in absolute world coordinates [m] (used when Location is set to Absolute)."),
        vec3("offset", "Offset in the part frame", "Placement", "m", [0.0; 3])
            .when("loc_mode", &["Relative to A", "Relative to B"]),
    ];
    if axis {
        p.push(choice("axis_mode", "Axis given", "Placement", AXIS_MODES, "Absolute"));
        p.push(vec3("axis", "Axis direction", "Placement", "-", default_axis));
    }
    p
}
