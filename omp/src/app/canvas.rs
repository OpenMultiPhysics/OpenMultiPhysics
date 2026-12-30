//! Model map: a 2D canvas on which components are placed and their interfaces wired together.
//! Connections use right-angle horizontal/vertical routing by default: drag any segment up/down
//! or left/right to adjust its route. Enter "Edit connections" mode to insert/move/delete control
//! points and unlock individual segments as non-orthogonal (free angle).

use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use omp::library::{self, Domain, Side};
use omp::model::{Connection, InterfacePlace, InterfaceRef, Project};
use omp::validate::Issue;
use std::collections::HashMap;

pub const BOX_W: f32 = library::MAP_BOX[0];
pub const BOX_H: f32 = library::MAP_BOX[1];

/// Box size of a component on the map (canvas units).
pub fn comp_size(c: &omp::model::Component) -> Vec2 {
    c.size.map(|s| Vec2::new(s[0], s[1])).unwrap_or(Vec2::new(BOX_W, BOX_H))
}

/// Drag-and-drop payload for placing a CMOS standard cell from the Component Library onto the map.
#[derive(Clone, Copy, Debug)]
pub struct StdCellDrag(pub &'static str);

#[derive(Clone, Debug, PartialEq)]
pub enum Selection {
    Comp(u32),
    Conn(usize),
    Note(usize),
}

enum Drag {
    None,
    Pan,
    Move {
        ids: Vec<u32>,
        starts: Vec<(u32, [f32; 2])>,
        raw_delta: Vec2,
        snapped_x: bool,
        snapped_y: bool,
    },
    MoveNote(usize),
    Wire(InterfaceRef, Pos2),
    /// control point `k` of connection `ci` (edit-connections mode only)
    Ctrl {
        ci: usize,
        k: usize,
        prev_horiz: bool,
        next_horiz: bool,
        moved: bool,
    },
    /// dragging a segment in edit-connections mode to insert and pull a new control point
    InsertCtrl {
        ci: usize,
        seg: usize,
        start_screen: Pos2,
        inserted: Option<usize>,
    },
    /// sliding an orthogonal segment up/down or left/right in default right-angle mode
    Seg {
        ci: usize,
        seg: usize,
        pts_pair: Option<(usize, usize)>,
        horizontal: bool,
        moved: bool,
    },
    /// resizing a component box from its bottom-right corner
    Resize {
        id: u32,
        top_left: Pos2,
        start_size: Vec2,
        raw_delta: Vec2,
        snapped_x: bool,
        snapped_y: bool,
    },
    /// drawing a connection from a component (its interface is chosen on release)
    WireComp(u32, Pos2),
    /// selection rectangle (shift + drag on the background; ⌘/Ctrl held on release adds to the selection), from this screen point
    Band(Pos2),
}

/// Visual alignment guide line (in canvas coordinates) shown while snapping a component.
#[derive(Clone, Copy, Debug)]
struct SnapGuide {
    /// true: vertical line at `coord` spanning `y in [span_min, span_max]`;
    /// false: horizontal line at `coord` spanning `x in [span_min, span_max]`
    vertical: bool,
    coord: f32,
    span_min: f32,
    span_max: f32,
}

/// Copied components and their internal connections (plus referenced geometry assets and
/// subassembly definitions) for copy/paste within or across model tabs.
#[derive(Clone, Debug)]
pub struct ComponentClipboard {
    pub components: Vec<omp::model::Component>,
    pub connections: Vec<Connection>,
    pub geometries: HashMap<u32, omp::geom::GeometryAsset>,
    pub subs: Vec<omp::subassembly::SubDef>,
    /// Number of default-offset pastes performed from this snapshot so repeated `Cmd/Ctrl+V`
    /// cascades cleanly instead of stacking copies on top of each other.
    pub paste_count: u32,
}

/// Work that changes the level shown or the component lists under the geometry computed for the frame: done after
/// drawing, like deletions.
enum Action {
    /// group the components into a new subassembly
    Group(Vec<u32>),
    /// open the inside of an instance
    Enter(u32),
    /// replace an instance by its contents
    Explode(u32),
    /// store an instance's subassembly in the user library
    SaveLibrary(u32),
    /// store an instance's subassembly in a file
    SaveFile(u32),
    /// duplicate the selected component(s) and their internal connections
    Duplicate,
    /// paste copied components (at an explicit canvas center, or offset from their source positions)
    Paste(Option<[f32; 2]>),
}

/// A connection waiting for the user to choose its interfaces (several valid interface pairs).
#[derive(Clone, Debug)]
pub struct PendingConn {
    pub a: u32,
    pub b: u32,
    /// valid (interface of a, interface of b) pairs, best first
    pub pairs: Vec<(String, String)>,
    pub pa: String,
    pub pb: String,
    pub ends: Option<[InterfacePlace; 2]>,
    pub auto_sides: bool,
}

/// How component boxes and icons on the Model Map are colored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MapColorMode {
    /// Color by primary physics domain (Mechanics, Electrical, Thermal, Fluids, CFD, Chemistry, Acoustics, Control).
    Physics,
    /// Color by dimensionality (0D, 1D, 2D, 3D).
    Dimensionality,
    /// Color by engineering role / part type (Body, Flexible/FE, Connection, Drive/Source, Boundary, Analysis/Probe).
    #[default]
    PartType,
    /// Color by underlying physics solver / engine (Chrono, Cantera, omp-lbm, Circuit, Thermal, Gas, Refrig, Valvetrain, WBM).
    Solver,
    /// Color by validation & model status (Error, Warning, Parameterized, Disconnected, Valid).
    Status,
}

impl MapColorMode {
    pub const ALL: [MapColorMode; 5] = [
        MapColorMode::Physics,
        MapColorMode::Dimensionality,
        MapColorMode::PartType,
        MapColorMode::Solver,
        MapColorMode::Status,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Physics => "Physics",
            Self::Dimensionality => "Dimensionality",
            Self::PartType => "Part type",
            Self::Solver => "Solver / engine",
            Self::Status => "Status / checks",
        }
    }

    pub fn tip(self) -> &'static str {
        match self {
            Self::Physics => {
                "Color components by primary physics domain (Mechanics, Electrical, Thermal, Fluids, CFD, Chemistry, Acoustics, Control)"
            }
            Self::Dimensionality => "Color components by spatial dimensionality (0D, 1D, 2D, 3D)",
            Self::PartType => {
                "Color components by role (bodies and parts, joints and links, drives and sources, loads and boundaries, flexible / FE, probes and analysis, control)"
            }
            Self::Solver => {
                "Color components by underlying solver or library (Chrono, Cantera, omp-lbm, Circuit, Thermal, Gas, Refrig, Valvetrain, WBM)"
            }
            Self::Status => "Color components by model check status (Error, Warning, Parameterized, Unwired, OK)",
        }
    }
}

/// Name of the delete key in context menus.
const DELETE_KEY: &str = if cfg!(target_os = "macos") { "⌫" } else { "Del" };

/// Display name of a category, used by the map legend and the project tree groups.
pub fn category_name(cat: super::theme::Category) -> &'static str {
    use super::theme::Category;
    match cat {
        Category::Body => "Bodies & parts",
        Category::Constraint => "Joints & links",
        Category::Drive => "Drives & sources",
        Category::Boundary => "Loads & boundaries",
        Category::Flexible => "Flexible / FE",
        Category::Analysis => "Probes & analysis",
        Category::Control => "Control",
    }
}

/// Where a component's name goes: under the box unless a wired interface leaves that edge, then the first
/// free edge of top, right and left. `wired` is `[bottom, top, right, left]`.
fn name_label_rect(r: Rect, size: Vec2, wired: [bool; 4]) -> Rect {
    let c = r.center();
    let below = Pos2::new(c.x - size.x * 0.5, r.bottom() + 4.0);
    let spots = [
        below,
        Pos2::new(c.x - size.x * 0.5, r.top() - 4.0 - size.y),
        Pos2::new(r.right() + 6.0, c.y - size.y * 0.5),
        Pos2::new(r.left() - 6.0 - size.x, c.y - size.y * 0.5),
    ];
    let min = spots.iter().zip(wired).find(|(_, used)| !used).map_or(below, |(p, _)| *p);
    Rect::from_min_size(min, size)
}

/// Returns `(color, short_band_tag, legend_label)` for a non-subassembly component under `mode`.
pub fn comp_color_and_tag(
    mode: MapColorMode,
    c: &omp::model::Component,
    d: &library::CompDef,
    project: &Project,
    issues: &[Issue],
    dark: bool,
) -> (Color32, &'static str, &'static str) {
    use super::theme::{self, Category};
    use library::{Cat, Physics};
    match mode {
        MapColorMode::Dimensionality => {
            let label = match d.dim {
                library::Dim::D0 => "0D",
                library::Dim::D1 => "1D",
                library::Dim::D2 => "2D",
                library::Dim::D3 => "3D",
            };
            (theme::dim_color(d.dim, dark), d.dim.short(), label)
        }
        MapColorMode::Physics => {
            // Control blocks get their own distinct color so they stand out in coupled models
            if omp::control::is_control(d.kind) {
                return (theme::category_color(Category::Control, dark), "CTRL", "Control");
            }
            // Multiphysics FE parts can override their active physics via the `physics` attribute
            if let Some(omp::model::Value::Choice(ph)) = c.params.get("physics") {
                let p = ph.to_lowercase();
                if p.contains("electro") {
                    return (theme::domain_color(Domain::Electric, dark), "ELEC", "Electrical");
                }
                if p.contains("thermal") && !p.contains("elastic") && !p.contains("deform") {
                    return (theme::domain_color(Domain::Heat, dark), "THERM", "Thermal");
                }
            }
            // Primary physics from category first, falling back to CompDef::physics()
            match d.cat {
                Cat::Electric => (theme::domain_color(Domain::Electric, dark), "ELEC", "Electrical"),
                Cat::Magnetic => (theme::domain_color(Domain::Magnetic, dark), "MAG", "Magnetics"),
                Cat::Thermal => (theme::domain_color(Domain::Heat, dark), "THERM", "Thermal"),
                Cat::Gas | Cat::Refrigeration | Cat::Hydraulics => {
                    (theme::domain_color(Domain::Gas, dark), "FLUID", "Fluids")
                }
                Cat::Cfd => (theme::domain_color(Domain::Fluid, dark), "CFD", "CFD"),
                Cat::Chemistry => (theme::domain_color(Domain::Vehicle, dark), "CHEM", "Chemistry"),
                Cat::Vehicle | Cat::Valvetrain | Cat::Rigid | Cat::Flexible => {
                    (theme::domain_color(Domain::Mech, dark), "MECH", "Mechanics")
                }
                _ => {
                    let ps = d.physics();
                    let primary = if ps.contains(&Physics::Acoustics) {
                        Physics::Acoustics
                    } else if ps.contains(&Physics::Cfd) {
                        Physics::Cfd
                    } else if ps.contains(&Physics::Chemistry) {
                        Physics::Chemistry
                    } else if ps.contains(&Physics::Electric) {
                        Physics::Electric
                    } else if ps.contains(&Physics::Magnetic) {
                        Physics::Magnetic
                    } else if ps.contains(&Physics::Thermal) {
                        Physics::Thermal
                    } else if ps.contains(&Physics::Fluids) {
                        Physics::Fluids
                    } else {
                        Physics::Mechanics
                    };
                    match primary {
                        Physics::Mechanics => (theme::domain_color(Domain::Mech, dark), "MECH", "Mechanics"),
                        Physics::Electric => (theme::domain_color(Domain::Electric, dark), "ELEC", "Electrical"),
                        Physics::Thermal => (theme::domain_color(Domain::Heat, dark), "THERM", "Thermal"),
                        Physics::Fluids => (theme::domain_color(Domain::Gas, dark), "FLUID", "Fluids"),
                        Physics::Cfd => (theme::domain_color(Domain::Fluid, dark), "CFD", "CFD"),
                        Physics::Chemistry => (theme::domain_color(Domain::Vehicle, dark), "CHEM", "Chemistry"),
                        Physics::Acoustics => (theme::domain_color(Domain::Acoustic, dark), "ACOUST", "Acoustics"),
                        Physics::Magnetic => (theme::domain_color(Domain::Magnetic, dark), "MAG", "Magnetics"),
                    }
                }
            }
        }
        MapColorMode::PartType => {
            let cat = super::theme::component_category(d);
            let tag = match cat {
                Category::Body => "BODY",
                Category::Constraint => "CONN",
                Category::Drive => "DRIVE",
                Category::Boundary => "BC",
                Category::Flexible => "FLEX",
                Category::Analysis => "EVAL",
                Category::Control => "CTRL",
            };
            (theme::category_color(cat, dark), tag, category_name(cat))
        }
        MapColorMode::Solver => match d.physics_lib() {
            "Cantera" => (theme::domain_color(Domain::Vehicle, dark), "CANTERA", "Cantera"),
            "omp-lbm" => (theme::domain_color(Domain::Fluid, dark), "OMP-LBM", "omp-lbm"),
            "Circuit engine" => (theme::domain_color(Domain::Electric, dark), "CIRCUIT", "Circuit engine"),
            "Thermal network" => (theme::domain_color(Domain::Heat, dark), "THERMAL", "Thermal network"),
            "Gas network" => (theme::domain_color(Domain::Gas, dark), "GAS", "Gas network"),
            "Refrigerant cycle" => (theme::domain_color(Domain::Refrigerant, dark), "REFRIG", "Refrigerant"),
            "Valvetrain engine" => (theme::domain_color(Domain::Valvetrain, dark), "VALVE", "Valvetrain"),
            "WBM" => (theme::domain_color(Domain::Acoustic, dark), "WBM", "WBM acoustics"),
            _ => (theme::domain_color(Domain::Mech, dark), "CHRONO", "Chrono"),
        },
        MapColorMode::Status => {
            let mut has_err = false;
            let mut has_warn = false;
            for iss in issues {
                if iss.comp == Some(c.id) {
                    if iss.error {
                        has_err = true;
                    } else {
                        has_warn = true;
                    }
                }
            }
            if has_err {
                return (theme::error(dark), "ERROR", "Error");
            }
            if has_warn {
                return (theme::warn(dark), "WARN", "Warning");
            }
            let has_param =
                c.params.values().any(|v| matches!(v, omp::model::Value::Param(_))) || !c.fn_exprs.is_empty();
            if has_param {
                return (theme::info(dark), "PARAM", "Parameterized");
            }
            let wired = project.connections.iter().any(|cn| cn.a.comp == c.id || cn.b.comp == c.id);
            if !wired && !d.interfaces.is_empty() {
                return (theme::ink_muted(dark), "UNWIRED", "Unwired");
            }
            (theme::success(dark), "OK", "Valid")
        }
    }
}

/// Statistic extracted from a channel time-series for the Schematic RLT Contour Overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum RltStat {
    #[default]
    Final,
    PeakAbs,
    Mean,
    Min,
    Max,
}

impl RltStat {
    pub const ALL: [RltStat; 5] = [RltStat::Final, RltStat::PeakAbs, RltStat::Mean, RltStat::Min, RltStat::Max];

    pub fn name(self) -> &'static str {
        match self {
            Self::Final => "Final",
            Self::PeakAbs => "Peak |·|",
            Self::Mean => "Mean",
            Self::Min => "Min",
            Self::Max => "Max",
        }
    }

    /// Evaluates this statistic over the finite samples of `data`.
    pub fn eval(self, data: &[f64]) -> Option<f64> {
        match self {
            Self::Final => data.iter().rev().copied().find(|v| v.is_finite()),
            Self::PeakAbs => data.iter().copied().filter(|v| v.is_finite()).map(f64::abs).reduce(f64::max),
            Self::Mean => {
                let (mut sum, mut n) = (0.0, 0usize);
                for &v in data {
                    if v.is_finite() {
                        sum += v;
                        n += 1;
                    }
                }
                (n > 0).then(|| sum / n as f64)
            }
            Self::Min => data.iter().copied().filter(|v| v.is_finite()).reduce(f64::min),
            Self::Max => data.iter().copied().filter(|v| v.is_finite()).reduce(f64::max),
        }
    }
}

/// Extracted scalar result value for one component on the Model Map RLT overlay.
#[derive(Clone, Debug)]
pub struct RltCompValue {
    pub value: f64,
    pub unit: String,
    pub channel: String,
}

/// Curated quantity presets for the Schematic RLT Contour Overlay toolbar selector.
pub const RLT_QUANTITY_PRESETS: &[(&str, &str)] = &[
    ("", "Auto"),
    ("temperature", "Temperature"),
    ("voltage", "Voltage"),
    ("current", "Current"),
    ("power", "Power"),
    ("heat flow", "Heat flow"),
    ("displacement", "Displacement"),
    ("stress", "Stress"),
    ("pressure", "Pressure"),
    ("force", "Force"),
    ("torque", "Torque"),
    ("velocity", "Velocity"),
    ("flux density", "Flux density"),
];

/// Blue -> cyan -> green -> yellow -> red colormap for the Schematic RLT Contour Overlay,
/// backed by the shared [`omp::colormap::Colormap::Default`] LUT.
fn rlt_colormap(t: f32) -> Color32 {
    let [r, g, b] = omp::colormap::eval_rgb(omp::colormap::Colormap::Default, t as f64);
    Color32::from_rgb(r, g, b)
}

/// High-contrast text color (dark ink or white) over a colored badge fill.
fn rlt_contrast_text(col: Color32) -> Color32 {
    super::theme::contrast_ink(col)
}

/// Compact engineering formatting for RLT value pills and legend bounds (auto-scales common SI units).
fn fmt_rlt_value(v: f64, unit: &str) -> String {
    if !v.is_finite() {
        return super::viewkit::fmt_unit(v, unit);
    }
    let a = v.abs();
    let u = unit.trim();
    match u {
        "N" if a >= 1e6 => format!("{} MN", super::viewkit::fmt2(v * 1e-6)),
        "N" if a >= 1e3 => format!("{} kN", super::viewkit::fmt2(v * 1e-3)),
        "Pa" if a >= 1e9 => format!("{} GPa", super::viewkit::fmt2(v * 1e-9)),
        "Pa" if a >= 1e6 => format!("{} MPa", super::viewkit::fmt2(v * 1e-6)),
        "Pa" if a >= 1e3 => format!("{} kPa", super::viewkit::fmt2(v * 1e-3)),
        "W" if a >= 1e6 => format!("{} MW", super::viewkit::fmt2(v * 1e-6)),
        "W" if a >= 1e3 => format!("{} kW", super::viewkit::fmt2(v * 1e-3)),
        "W" if a > 0.0 && a < 1e-1 => format!("{} mW", super::viewkit::fmt2(v * 1e3)),
        "V" if a >= 1e3 => format!("{} kV", super::viewkit::fmt2(v * 1e-3)),
        "V" if a > 0.0 && a < 1e-1 => format!("{} mV", super::viewkit::fmt2(v * 1e3)),
        "A" if a >= 1e3 => format!("{} kA", super::viewkit::fmt2(v * 1e-3)),
        "A" if a > 0.0 && a < 1e-1 => format!("{} mA", super::viewkit::fmt2(v * 1e3)),
        "m" if a > 0.0 && a < 1e-1 => super::viewkit::fmt_length(v),
        "T" if a > 0.0 && a < 1e-1 => format!("{} mT", super::viewkit::fmt2(v * 1e3)),
        "N·m" | "Nm" if a >= 1e3 => format!("{} kN·m", super::viewkit::fmt2(v * 1e-3)),
        _ => super::viewkit::fmt_unit(v, u),
    }
}

/// Returns match strength (`Some(2)` direct substring, `Some(1)` physical alias/unit match) for `q_lc`.
fn rlt_channel_matches(name: &str, unit: &str, q_lc: &str) -> Option<u8> {
    let n = name.to_lowercase();
    let u = unit.trim();
    let u_lc = u.to_lowercase();
    if n.contains(q_lc) || (!u_lc.is_empty() && u_lc == q_lc) {
        return Some(2);
    }
    let alias = match q_lc {
        "temperature" => matches!(u, "K" | "°C" | "degC" | "°F") || n.contains("temp"),
        "voltage" => matches!(u, "V" | "mV" | "kV" | "µV" | "uV") || n.contains("volt"),
        "current" => matches!(u, "A" | "mA" | "kA" | "µA" | "uA") || n.contains("curr"),
        "power" => matches!(u, "W" | "kW" | "MW" | "mW" | "hp") && !n.contains("heat"),
        "heat flow" => n.contains("heat") || n.contains("q_dot") || matches!(u, "W/m²" | "W/m2"),
        "displacement" => n.contains("disp") || n.contains("position") || n.contains("|u|") || n.contains("stroke"),
        "stress" => n.contains("von mises") || n.contains("sigma") || n.contains("stress"),
        "pressure" => matches!(u, "Pa" | "kPa" | "MPa" | "bar" | "mbar" | "psi" | "atm") && !n.contains("stress"),
        "force" => matches!(u, "N" | "kN" | "MN" | "mN" | "lbf") || n.contains("thrust") || n.contains("drag"),
        "torque" => matches!(u, "N·m" | "Nm" | "kN·m" | "mN·m") || n.contains("moment"),
        "velocity" => matches!(u, "m/s" | "mm/s" | "km/h" | "mph" | "rad/s" | "rpm") || n.contains("speed"),
        "flux density" => {
            matches!(u, "T" | "mT")
                || n.contains("|b|")
                || n.contains("b_mag")
                || n.contains("bmag")
                || n.contains("flux")
        }
        _ => false,
    };
    alias.then_some(1)
}

/// Priority rank (higher is preferred) for choosing a component's primary physical channel in `"Auto"` mode.
fn rlt_auto_priority(name: &str, unit: &str) -> u8 {
    let n = name.to_lowercase();
    let u = unit.trim();
    let penalty: u8 = if n.contains("error") || n.contains("residual") || n.contains("setpoint") { 0 } else { 20 };
    let base: u8 = if n.contains("temperature") || matches!(u, "K" | "°C" | "degC" | "°F") {
        16
    } else if n.contains("von mises") || n.contains("stress") {
        15
    } else if n.contains("flux density") || n.contains("|b|") || matches!(u, "T" | "mT" | "Wb") {
        14
    } else if n.contains("pressure") || (matches!(u, "Pa" | "kPa" | "MPa" | "bar") && !n.contains("stress")) {
        13
    } else if n.contains("voltage") || matches!(u, "V" | "mV" | "kV") {
        12
    } else if n.contains("heat") || n.contains("power") || matches!(u, "W" | "kW" | "MW" | "mW") {
        11
    } else if n.contains("current") || matches!(u, "A" | "mA" | "kA") {
        10
    } else if n.contains("torque") || n.contains("force") || matches!(u, "N·m" | "Nm" | "N" | "kN") {
        9
    } else if n.contains("velocity") || n.contains("speed") || matches!(u, "m/s" | "rad/s" | "rpm") {
        8
    } else if n.contains("displacement") || n.contains("position") || matches!(u, "m" | "mm") {
        7
    } else {
        4
    };
    base + penalty
}

/// One-shot navigation/quick-start actions emitted by the empty-canvas welcome overlay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CanvasOut {
    pub open_library: bool,
    pub add_geometry: bool,
    pub open_examples: bool,
    pub import_robot: bool,
    pub open_pcb_review: bool,
}

/// Compact short label for a connection [`Domain`].
pub(super) fn short_domain_name(d: Domain) -> &'static str {
    match d {
        Domain::Mech => "Mech",
        Domain::Shaft => "Shaft",
        Domain::Vehicle => "Vehicle",
        Domain::Acoustic => "Acoustic",
        Domain::Electric => "Electric",
        Domain::Magnetic => "Magnetic",
        Domain::Signal => "Signal",
        Domain::Heat => "Heat",
        Domain::Gas => "Gas",
        Domain::Fluid => "Fluid",
        Domain::Refrigerant => "Refrigerant",
        Domain::Valvetrain => "Valvetrain",
        Domain::Liquid => "Liquid",
        Domain::Duct => "Duct",
    }
}

/// Distinct short domain names for a component (or a specific interface on it), in library order.
fn comp_domain_summary(project: &Project, id: u32, iface: Option<&str>) -> String {
    let Some(c) = project.comp(id) else { return "?".into() };
    let ifaces = library::interfaces_of(c);
    let mut doms: Vec<&'static str> = Vec::new();
    for it in &ifaces {
        if iface.is_some_and(|n| n != it.name) {
            continue;
        }
        let s = short_domain_name(it.domain);
        if !doms.contains(&s) {
            doms.push(s);
        }
    }
    if doms.is_empty() {
        "none".into()
    } else {
        doms.join("/")
    }
}

/// Builds a concise domain-mismatch description between `(a, pa)` and `(b, pb)`.
fn mismatch_description(project: &Project, a: u32, pa: Option<&str>, b: u32, pb: Option<&str>) -> String {
    let name = |id: u32| project.comp(id).map(|c| c.name.clone()).unwrap_or_default();
    let da = comp_domain_summary(project, a, pa);
    let db = comp_domain_summary(project, b, pb);
    let la = match pa {
        Some(p) => format!("{}.{p} ({da})", name(a)),
        None => format!("{} ({da})", name(a)),
    };
    let lb = match pb {
        Some(p) => format!("{}.{p} ({db})", name(b)),
        None => format!("{} ({db})", name(b)),
    };
    format!("{la} <-> {lb}")
}

pub struct Canvas {
    pub pan: Vec2,
    pub zoom: f32,
    pub selected: Option<Selection>,
    /// the "Model info" side panel is wanted (shown while nothing is selected)
    pub show_info: bool,
    /// the selected item's properties are shown in the side panel (opened on click, double-click,
    /// right-click, or a selection made outside the map)
    pub props_open: bool,
    /// when pinned, clicking empty canvas background keeps the right Properties / Model Info panel open
    pub props_pinned: bool,
    /// the map decided `props_open` for the selection it made this frame (read and cleared by the app)
    pub props_decided: bool,
    /// the user explicitly clicked an entity on the map (or tree) to open its Properties panel,
    /// which should take priority over the inline Assistant panel
    pub props_clicked: bool,
    /// height (px) occupied by the bottom hint/error pill on the last frame (used by Model Tree bottom margin)
    pub last_hint_h: f32,
    /// bend point last clicked, as (connection, point): Del removes only it while its connection is selected (edit-connections mode)
    bend: Option<(usize, usize)>,
    /// segment right-clicked for the context menu: (connection, segment, projected canvas pos)
    ctx_seg: Option<(usize, usize, Pos2)>,
    /// canvas position of the most recent secondary click (anchor for "Paste here" / "Add text note")
    ctx_pos: Option<Pos2>,
    pub placing: Option<&'static str>,
    drag: Drag,
    pub message: Option<String>,
    pub fit_request: bool,
    /// user images of components: (content hash, texture)
    textures: std::collections::HashMap<u32, (u64, Option<egui::TextureHandle>)>,
    /// "Edit connections" mode: click a component, then another one, to connect them
    pub edit_conn: bool,
    /// first component picked in edit-connections mode
    pub pick: Option<u32>,
    /// connection waiting for the interface choice (popup)
    pub pending: Option<PendingConn>,
    /// several components selected (shift or ⌘/Ctrl + click, or shift + drag a rectangle): 2 or more, else empty
    pub multi: Vec<u32>,
    /// subassembly whose instance is placed by the next click on the map
    pub placing_sub: Option<String>,
    /// note shown in the hint line (what the last action did)
    pub info: Option<String>,
    /// live search filter for components placed on the map (entered in the Model Tree)
    pub search: String,
    /// whether the Navigator (minimap) overlay on the map is expanded
    pub nav_open: bool,
    /// one-shot request to pan/center the map onto this component id
    pub focus_comp: Option<u32>,
    /// if true, `focus_comp` only pans when the component is currently off-screen
    pub focus_if_offscreen: bool,
    /// screen rect of the map viewport on the last frame (anchor for the Model Tree overlay)
    pub last_rect: Rect,
    /// how component boxes and icons are colored on the map
    pub color_mode: MapColorMode,
    /// automatically attach connections to the facing sides of their boxes (shortest lines)
    pub tidy_lines: bool,
    /// snap component edges and centers (left, middle, right, top, bottom) to nearby parts when moving, resizing, or placing
    pub snap: bool,
    /// active smart-guide lines painted during a snapped move, resize, or placement
    snap_guides: Vec<SnapGuide>,
    /// show Schematic RLT Contour Overlays (result values & colormap tinting) on component boxes
    pub rlt_overlay: bool,
    /// active result case index for the RLT overlay
    pub rlt_case: usize,
    /// time-series reduction statistic for the RLT overlay
    pub rlt_stat: RltStat,
    /// channel-name filter for the RLT overlay (empty = "Auto" matching each component's primary channel)
    pub rlt_quantity: String,
    /// cached per-component extracted scalar results keyed by component name
    rlt_values: HashMap<String, RltCompValue>,
    /// cached global (min, max) over `rlt_values`
    rlt_range: Option<(f64, f64)>,
    /// cache key: (results ptr, results len, case idx, channel/sample signature, stat, quantity)
    rlt_cache_key: Option<(usize, usize, usize, usize, RltStat, String)>,
    /// whether the latest `set_rlt_data` call received non-empty results
    rlt_has_results: bool,
    /// active case name for legend display
    rlt_case_name: String,
    /// whether multiple cases exist in the active results
    rlt_multi_case: bool,
    /// one-shot quick-start actions emitted by the empty-canvas welcome overlay (cleared at the start of `show`)
    pub out: CanvasOut,
}

impl Default for Canvas {
    fn default() -> Self {
        Canvas {
            pan: Vec2::new(40.0, 40.0),
            zoom: 1.0,
            selected: None,
            show_info: true,
            props_open: false,
            props_pinned: false,
            props_decided: false,
            props_clicked: false,
            last_hint_h: 0.0,
            bend: None,
            ctx_seg: None,
            ctx_pos: None,
            placing: None,
            drag: Drag::None,
            message: None,
            fit_request: true,
            textures: Default::default(),
            edit_conn: false,
            pick: None,
            pending: None,
            multi: vec![],
            placing_sub: None,
            info: None,
            search: String::new(),
            nav_open: false,
            focus_comp: None,
            focus_if_offscreen: false,
            last_rect: Rect::NOTHING,
            color_mode: MapColorMode::PartType,
            tidy_lines: true,
            snap: true,
            snap_guides: Vec::new(),
            rlt_overlay: false,
            rlt_case: 0,
            rlt_stat: RltStat::Final,
            rlt_quantity: String::new(),
            rlt_values: HashMap::new(),
            rlt_range: None,
            rlt_cache_key: None,
            rlt_has_results: false,
            rlt_case_name: String::new(),
            rlt_multi_case: false,
            out: CanvasOut::default(),
        }
    }
}

/// Returns true if placed component `c` matches the lowercase search query (space-separated AND tokens
/// across component name, kind, category, physics reference, subassembly name, bound geometry, and note).
pub fn comp_matches_search(c: &omp::model::Component, project: &Project, query_lc: &str) -> bool {
    let q = query_lc.trim();
    if q.is_empty() {
        return true;
    }
    let name_lc = c.name.to_lowercase();
    let kind_lc = c.kind.to_lowercase();
    let note_lc = c.note.to_lowercase();
    let sub_lc = c.sub.as_ref().map(|s| s.def.to_lowercase()).unwrap_or_default();
    let (def_name, def_cat, def_dim, def_phys) = library::def(&c.kind)
        .map(|d| {
            (
                d.name.to_lowercase(),
                d.cat.name().to_lowercase(),
                d.dim.short().to_lowercase(),
                d.physics_ref().to_lowercase(),
            )
        })
        .unwrap_or_default();
    let (geom_name, geom_reg) = c
        .geom
        .as_ref()
        .map(|gr| {
            let gn = project.geometry(gr.asset_id).map(|a| a.name.to_lowercase()).unwrap_or_default();
            let gr_name = gr.region.as_deref().unwrap_or("").to_lowercase();
            (gn, gr_name)
        })
        .unwrap_or_default();
    q.split_whitespace().all(|tok| {
        name_lc.contains(tok)
            || kind_lc.contains(tok)
            || def_name.contains(tok)
            || def_cat.contains(tok)
            || def_dim.contains(tok)
            || def_phys.contains(tok)
            || sub_lc.contains(tok)
            || geom_name.contains(tok)
            || geom_reg.contains(tok)
            || note_lc.contains(tok)
    })
}

fn dim_color(col: Color32, bg: Color32, t: f32) -> Color32 {
    let inv = 1.0 - t;
    let r = (col.r() as f32 * inv + bg.r() as f32 * t).round().clamp(0.0, 255.0) as u8;
    let g = (col.g() as f32 * inv + bg.g() as f32 * t).round().clamp(0.0, 255.0) as u8;
    let b = (col.b() as f32 * inv + bg.b() as f32 * t).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgba_unmultiplied(r, g, b, col.a())
}

impl Canvas {
    /// Extracts and caches one scalar `(value, unit, channel)` per component name from `results`
    /// for the Schematic RLT Contour Overlay. Call right before [`Canvas::show`].
    pub fn set_rlt_data(&mut self, results: &[omp::run::CaseResult]) {
        if results.is_empty() {
            self.rlt_has_results = false;
            self.rlt_values.clear();
            self.rlt_range = None;
            self.rlt_cache_key = None;
            self.rlt_case_name.clear();
            self.rlt_multi_case = false;
            return;
        }
        self.rlt_has_results = true;
        self.rlt_multi_case = results.len() > 1;
        let ci = self.rlt_case.min(results.len() - 1);
        self.rlt_case = ci;
        if !self.rlt_overlay {
            return;
        }
        let r = &results[ci];
        let sig = r
            .sample_count()
            .wrapping_mul(31)
            .wrapping_add(r.channels.len())
            .wrapping_mul(31)
            .wrapping_add(r.metrics.len());
        let key = (results.as_ptr() as usize, results.len(), ci, sig, self.rlt_stat, self.rlt_quantity.clone());
        if self.rlt_cache_key.as_ref() == Some(&key) {
            return;
        }
        self.rlt_case_name = r.case_name.clone();
        self.rlt_values.clear();
        let q_lc = self.rlt_quantity.trim().to_lowercase();
        let auto_mode = q_lc.is_empty();

        // Track best (score, RltCompValue) per component name.
        // Score tuple: (match_quality, is_nonzero, priority)
        let mut best: HashMap<String, ((u8, u8, u8), RltCompValue)> = HashMap::new();
        for (k, ch) in r.channels.iter().enumerate() {
            let match_q = if auto_mode {
                1
            } else {
                let Some(m) = rlt_channel_matches(&ch.name, &ch.unit, &q_lc) else { continue };
                m
            };
            let vals = r.channel_cow(k);
            if vals.is_empty() {
                continue;
            }
            let Some(val) = self.rlt_stat.eval(&vals) else { continue };
            let nonzero = u8::from(val.abs() > super::viewkit::NEAR_ZERO_TOL);
            let prio = rlt_auto_priority(&ch.name, &ch.unit);
            let score = (match_q, nonzero, prio);
            let replace = best.get(&ch.comp).is_none_or(|(s, _)| score > *s);
            if replace {
                best.insert(
                    ch.comp.clone(),
                    (score, RltCompValue { value: val, unit: ch.unit.clone(), channel: ch.name.clone() }),
                );
            }
        }
        // Fallback to scalar metrics for components without a matching time-series channel
        for (comp, name, val, unit) in &r.metrics {
            if !val.is_finite() || best.contains_key(comp) {
                continue;
            }
            let match_q = if auto_mode {
                1
            } else {
                let Some(m) = rlt_channel_matches(name, unit, &q_lc) else { continue };
                m
            };
            let v = if self.rlt_stat == RltStat::PeakAbs { val.abs() } else { *val };
            let nonzero = u8::from(v.abs() > super::viewkit::NEAR_ZERO_TOL);
            let prio = rlt_auto_priority(name, unit);
            let score = (match_q, nonzero, prio);
            let replace = best.get(comp).is_none_or(|(s, _)| score > *s);
            if replace {
                best.insert(
                    comp.clone(),
                    (score, RltCompValue { value: v, unit: unit.clone(), channel: name.clone() }),
                );
            }
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for (comp, (_, rv)) in best {
            lo = lo.min(rv.value);
            hi = hi.max(rv.value);
            self.rlt_values.insert(comp, rv);
        }
        self.rlt_range = if lo.is_finite() && hi.is_finite() { Some((lo, hi)) } else { None };
        self.rlt_cache_key = Some(key);
    }

    /// Renders the compact RLT overlay toolbar controls (toggle + quantity / stat / case selectors)
    /// when simulation `results` are available.
    pub fn rlt_toolbar(&mut self, ui: &mut egui::Ui, results: &[omp::run::CaseResult]) {
        if results.is_empty() {
            return;
        }
        ui.separator();
        ui.toggle_value(&mut self.rlt_overlay, "RLT overlay")
            .on_hover_text("Overlay simulation results as color contours and value badges on component boxes");
        if self.rlt_overlay {
            let cur_q: String = RLT_QUANTITY_PRESETS
                .iter()
                .find(|(k, _)| *k == self.rlt_quantity.as_str())
                .map(|(_, l)| (*l).to_string())
                .unwrap_or_else(
                    || if self.rlt_quantity.is_empty() { "Auto".into() } else { self.rlt_quantity.clone() },
                );
            egui::ComboBox::from_id_salt("map_rlt_qty").selected_text(cur_q).width(104.0).show_ui(ui, |ui| {
                for &(val, lbl) in RLT_QUANTITY_PRESETS {
                    if ui.selectable_label(self.rlt_quantity == val, lbl).clicked() {
                        self.rlt_quantity = val.to_string();
                    }
                }
            });
            egui::ComboBox::from_id_salt("map_rlt_stat").selected_text(self.rlt_stat.name()).width(74.0).show_ui(
                ui,
                |ui| {
                    for st in RltStat::ALL {
                        ui.selectable_value(&mut self.rlt_stat, st, st.name());
                    }
                },
            );
            if results.len() > 1 {
                let ci = self.rlt_case.min(results.len() - 1);
                self.rlt_case = ci;
                egui::ComboBox::from_id_salt("map_rlt_case").selected_text(&results[ci].case_name).width(96.0).show_ui(
                    ui,
                    |ui| {
                        for (i, r) in results.iter().enumerate() {
                            ui.selectable_value(&mut self.rlt_case, i, &r.case_name);
                        }
                    },
                );
            }
        }
    }

    /// Forgets what refers to ids and indices of the model state that was replaced (undo / redo): the
    /// drag in progress, the bend point, the first pick of the connect mode and the interface-choice popup.
    pub fn reset_transient(&mut self) {
        self.drag = Drag::None;
        self.snap_guides.clear();
        self.bend = None;
        self.ctx_seg = None;
        self.ctx_pos = None;
        self.pick = None;
        self.pending = None;
        self.multi.clear();
    }

    /// The selection's properties are what the side panel shows.
    pub fn props_showing(&self) -> bool {
        self.props_open && self.selected.is_some()
    }

    /// Selects from the map without opening the properties (a panel that is already showing follows the selection).
    fn select_quiet(&mut self, s: Selection) {
        if !self.props_showing() {
            self.props_open = false;
        }
        self.selected = Some(s);
        self.props_decided = true;
    }

    /// Selection by a click: opens the properties when `open` (double-click, right-click), else keeps them as they are.
    fn select_click(&mut self, s: Selection, open: bool) {
        if open {
            self.select_open(s);
        } else {
            self.select_quiet(s);
        }
    }

    /// Selects from the map and opens the properties (click, double-click, right-click).
    fn select_open(&mut self, s: Selection) {
        self.selected = Some(s);
        self.props_open = true;
        self.props_decided = true;
        self.props_clicked = true;
    }

    /// The level shown changed (a subassembly was entered or left): nothing selected, view fitted.
    pub fn after_level_change(&mut self) {
        self.selected = None;
        self.multi.clear();
        self.fit_request = true;
        self.reset_transient();
        self.show_info = true;
    }

    /// Opens the inside of the instance `id`. Do not call while the map of the frame is being drawn (use the context
    /// menu / double click of the canvas, which defer it).
    pub fn enter_instance(&mut self, project: &mut Project, id: u32) -> bool {
        match omp::subassembly::enter(project, id) {
            Ok(_) => {
                self.after_level_change();
                true
            }
            Err(e) => {
                self.message = Some(e);
                false
            }
        }
    }

    /// Closes open subassemblies until `depth` levels are open.
    pub fn leave_to(&mut self, project: &mut Project, depth: usize) -> bool {
        if project.nav.len() <= depth {
            return false;
        }
        omp::subassembly::exit_to(project, depth);
        self.after_level_change();
        true
    }

    /// Groups the components `ids` into a subassembly. Returns true when the model changed.
    pub fn group(&mut self, project: &mut Project, ids: &[u32]) -> bool {
        match omp::subassembly::group(project, ids, None) {
            Ok(g) => {
                if self.tidy_lines {
                    for c in &mut project.connections {
                        if c.a.comp == g.instance || c.b.comp == g.instance {
                            c.auto_sides = true;
                            c.ends = None;
                        }
                    }
                }
                self.multi.clear();
                self.selected = Some(Selection::Comp(g.instance));
                self.message = None;
                self.info = Some(format!(
                    "Created sub-assembly '{}' with {} {} from {} components; double-click it to edit the inside{}",
                    g.def,
                    g.ports.len(),
                    if g.ports.len() == 1 { "interface" } else { "interfaces" },
                    ids.len(),
                    g.notes.iter().map(|n| format!(" · {n}")).collect::<String>()
                ));
                true
            }
            Err(e) => {
                self.message = Some(e);
                false
            }
        }
    }

    /// Explodes a sub-assembly instance into its constituent components, resetting connection
    /// attachment sides for the ungrouped components when `tidy_lines` is active.
    pub fn explode_subassembly(&mut self, project: &mut Project, id: u32) -> bool {
        match omp::subassembly::explode(project, id) {
            Ok(ids) => {
                if self.tidy_lines {
                    for c in &mut project.connections {
                        if ids.contains(&c.a.comp) || ids.contains(&c.b.comp) {
                            c.auto_sides = true;
                            c.ends = None;
                        }
                    }
                }
                self.multi = if ids.len() >= 2 { ids.clone() } else { vec![] };
                self.selected = if ids.len() == 1 { Some(Selection::Comp(ids[0])) } else { None };
                self.info = Some(format!("ungrouped into {} components", ids.len()));
                true
            }
            Err(e) => {
                self.message = Some(e);
                false
            }
        }
    }

    fn apply_action(&mut self, project: &mut Project, a: Action, clipboard: &mut Option<ComponentClipboard>) -> bool {
        match a {
            Action::Group(ids) => self.group(project, &ids),
            Action::Enter(id) => self.enter_instance(project, id),
            Action::Explode(id) => self.explode_subassembly(project, id),
            Action::SaveLibrary(id) => {
                let def = project.comp(id).and_then(|c| c.sub.as_ref()).map(|s| s.def.clone());
                match def.map(|d| omp::subassembly::save_to_user_library(project, &d)) {
                    Some(Ok(path)) => self.info = Some(format!("saved to the sub-assembly library: {}", path.display())),
                    Some(Err(e)) => self.message = Some(e),
                    None => {}
                }
                false
            }
            Action::SaveFile(id) => {
                let def = project.comp(id).and_then(|c| c.sub.as_ref()).map(|s| s.def.clone());
                if let Some(d) = def
                    && let Some(path) = crate::app::viewkit::save_dialog("Sub-assembly", &["json"], format!("{}.{}", d.replace(' ', "_"), omp::subassembly::FILE_EXT))
                {
                    match omp::subassembly::save_def(project, &d, &path) {
                        Ok(()) => self.info = Some(format!("saved {}", path.display())),
                        Err(e) => self.message = Some(e),
                    }
                }
                false
            }
            Action::Duplicate => self.duplicate_selected(project),
            Action::Paste(at) => {
                let Some(clip) = clipboard.as_mut() else {
                    return false;
                };
                let n = clip.components.len();
                let ok = self.paste_clipboard(project, clip, at);
                if ok {
                    self.info =
                        Some(if n == 1 { "Pasted 1 component".into() } else { format!("Pasted {n} components") });
                }
                ok
            }
        }
    }
}

/// Interface positions (canvas units) of a component placed at `pos` (box center). Interfaces keep their
/// default side unless moved by the user; the interfaces of each side are spread evenly along it
/// (one interface sits in the middle).
pub fn interface_positions(c: &omp::model::Component) -> Vec<(String, Pos2, Domain, bool, Vec2)> {
    library::interface_points(c)
        .into_iter()
        .map(|(p, pt, d)| (p.name, Pos2::new(pt[0], pt[1]), p.domain, p.owner, Vec2::new(d[0], d[1])))
        .collect()
}

/// Adds the connection with its line attachment.
fn finish_connection(
    project: &mut Project,
    a: u32,
    pa: &str,
    b: u32,
    pb: &str,
    ends: Option<[InterfacePlace; 2]>,
    auto_sides: bool,
) -> bool {
    let old_ends = if auto_sides { Some(conn_ends_and_sides(project)) } else { None };
    if !project.connect((a, pa), (b, pb)) {
        return false;
    }
    if let Some(c) = project.connections.last_mut() {
        c.ends = if auto_sides { None } else { ends };
        c.auto_sides = auto_sides;
    }
    if let Some(old_ends) = old_ends {
        let new_ends = conn_ends_and_sides(project);
        sync_ortho_after_box_change(project, &old_ends, &new_ends, &[a, b], None, true);
    }
    true
}

fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> (f32, f32) {
    let ab = b - a;
    let l2 = ab.length_sq();
    let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    ((a + ab * t).distance(p), t)
}

/// Signal links of the PID controllers, as (from, to) component ids: measured component -> controller and
/// controller -> driven component. The names are read like `control.rs` does: 'Component | channel' /
/// 'Component | attribute', the part before the first '|' trimmed and compared with the component names.
/// Names that do not resolve (or point at the controller itself) give no link.
pub fn signal_links(project: &Project) -> Vec<(u32, u32)> {
    let mut out = vec![];
    for c in project.components.iter().filter(|c| c.kind == "ctl_pid") {
        for (key, into) in [("meas", true), ("target", false)] {
            let Some(omp::model::Value::Text(s)) = c.params.get(key) else { continue };
            let Some((name, _)) = s.split_once('|') else { continue };
            let name = name.trim();
            let Some(other) = project.components.iter().find(|x| x.name == name && x.id != c.id) else { continue };
            out.push(if into { (other.id, c.id) } else { (c.id, other.id) });
        }
    }
    out
}

/// Where the line from the center of `r` towards `to` leaves the box `r`.
fn rect_exit(r: Rect, to: Pos2) -> Pos2 {
    let d = to - r.center();
    let tx = if d.x.abs() > 1e-6 { r.width() * 0.5 / d.x.abs() } else { f32::INFINITY };
    let ty = if d.y.abs() > 1e-6 { r.height() * 0.5 / d.y.abs() } else { f32::INFINITY };
    let t = tx.min(ty);
    if t.is_finite() { r.center() + d * t } else { r.center() }
}

/// Thin dashed arrow from box `a` to box `b` (signal link: not a physical connection).
fn paint_signal_link(painter: &egui::Painter, a: Rect, b: Rect, col: Color32, zoom: f32) {
    let (ca, cb) = (a.center(), b.center());
    let dir = (cb - ca).normalized();
    if !dir.x.is_finite() || !dir.y.is_finite() {
        return;
    }
    // shifted to the right of the travel direction: the two links of a controller whose measured and driven
    // component are the same one then run side by side
    let off = Vec2::new(-dir.y, dir.x) * 3.0 * zoom.sqrt();
    let p0 = rect_exit(a, cb) + off;
    let p1 = rect_exit(b, ca) + off;
    let len = p0.distance(p1);
    if !len.is_finite() || len < 8.0 || (p1 - p0).dot(dir) <= 0.0 {
        return;
    }
    let stroke = Stroke::new(1.2, col);
    let (dash, gap) = (6.0_f32, 4.0_f32);
    let period = dash + gap;
    let mut s = 0.0_f32;
    while s < len {
        let e = (s + dash).min(len);
        painter.line_segment([p0 + dir * s, p0 + dir * e], stroke);
        let next_s = s + period;
        if next_s <= s {
            break;
        }
        s = next_s;
    }
    let head = (7.0 * zoom.sqrt()).clamp(5.0, 10.0);
    let n = Vec2::new(-dir.y, dir.x);
    for sg in [-1.0_f32, 1.0] {
        painter.line_segment([p1, p1 - dir * head + n * (head * 0.45 * sg)], stroke);
    }
}

/// Dashed tinted line with a subtle `"named link"` midpoint badge connecting a continuum/contact
/// component (MPM, VBD, peridynamics, hydroelastic) to a rigid body referenced by name.
fn paint_named_body_link(
    painter: &egui::Painter,
    a: Rect,
    b: Rect,
    col: Color32,
    bg: Color32,
    zoom: f32,
    label: &str,
) {
    let (ca, cb) = (a.center(), b.center());
    let dir = (cb - ca).normalized();
    if !dir.x.is_finite() || !dir.y.is_finite() {
        return;
    }
    let p0 = rect_exit(a, cb);
    let p1 = rect_exit(b, ca);
    let len = p0.distance(p1);
    if len < 8.0 || (p1 - p0).dot(dir) <= 0.0 {
        return;
    }
    let stroke = Stroke::new(1.3, col);
    paint_dashed_seg(painter, p0, p1, stroke, 5.0, 4.0);
    let head = (6.5 * zoom.sqrt()).clamp(4.5, 9.0);
    let n = Vec2::new(-dir.y, dir.x);
    for sg in [-1.0_f32, 1.0] {
        painter.line_segment([p1, p1 - dir * head + n * (head * 0.45 * sg)], stroke);
    }
    if zoom >= 0.55 && len >= 48.0 {
        let mid = p0 + (p1 - p0) * 0.5;
        let tag = if label.is_empty() { "named link".to_string() } else { format!("named link: {label}") };
        let font = FontId::proportional((9.5 * zoom.sqrt()).max(super::theme::FONT_MIN));
        let galley = painter.layout_no_wrap(tag, font, col);
        let pad = Vec2::new(4.0, 1.5);
        let pill = Rect::from_center_size(mid, galley.size() + pad * 2.0);
        painter.rect_filled(pill, CornerRadius::same(3), bg.gamma_multiply(0.92));
        painter.rect_stroke(
            pill,
            CornerRadius::same(3),
            Stroke::new(0.8, col.gamma_multiply(0.65)),
            StrokeKind::Inside,
        );
        painter.galley(pill.min + pad, galley, col);
    }
}

/// The components selected when a Shift+drag rectangle is released: the `boxed` ones, or with `additive` (⌘/Ctrl held on
/// release) those added to the present selection, which is the multi-selection or, when that is empty, the single
/// selected component `prev_single`. The present selection keeps its order, new ids follow in rectangle order, none twice.
fn merge_band_selection(prev_multi: &[u32], prev_single: Option<u32>, boxed: Vec<u32>, additive: bool) -> Vec<u32> {
    if !additive {
        return boxed;
    }
    let mut prev = prev_multi.to_vec();
    if prev.is_empty()
        && let Some(first) = prev_single
    {
        prev.push(first);
    }
    for id in boxed {
        if !prev.contains(&id) {
            prev.push(id);
        }
    }
    prev
}

/// Box of a component on the map (canvas units).
pub fn comp_rect(c: &omp::model::Component) -> Rect {
    Rect::from_center_size(Pos2::new(c.pos[0], c.pos[1]), comp_size(c))
}

/// Smallest axis-aligned rectangle in canvas coordinates containing all model components.
pub fn components_bounds(project: &Project) -> Option<Rect> {
    let mut it = project.components.iter();
    let first = it.next()?;
    let mut b = comp_rect(first);
    for c in it {
        b = b.union(comp_rect(c));
    }
    Some(b)
}

/// Point at `order` (0..1) along `side` of a box.
pub fn side_point(r: Rect, side: Side, order: f32) -> Pos2 {
    match side {
        Side::Left => Pos2::new(r.left(), r.top() + order * r.height()),
        Side::Right => Pos2::new(r.right(), r.top() + order * r.height()),
        Side::Top => Pos2::new(r.left() + order * r.width(), r.top()),
        Side::Bottom => Pos2::new(r.left() + order * r.width(), r.bottom()),
    }
}

/// Side of a box nearest to `p`, with the position of `p` along it.
pub fn nearest_side(r: Rect, p: Pos2) -> InterfacePlace {
    let (dl, dr, dt, db) =
        ((p.x - r.left()).abs(), (p.x - r.right()).abs(), (p.y - r.top()).abs(), (p.y - r.bottom()).abs());
    let m = dl.min(dr).min(dt).min(db);
    let (side, order) = if m == dl {
        (Side::Left, (p.y - r.top()) / r.height())
    } else if m == dr {
        (Side::Right, (p.y - r.top()) / r.height())
    } else if m == dt {
        (Side::Top, (p.x - r.left()) / r.width())
    } else {
        (Side::Bottom, (p.x - r.left()) / r.width())
    };
    InterfacePlace { side, order: order.clamp(0.08, 0.92) }
}

/// Sides of two boxes that face each other (the shortest line between them).
pub fn facing_sides(a: Rect, b: Rect) -> (Side, Side) {
    let d = b.center() - a.center();
    // horizontal unless the boxes are clearly stacked vertically
    if d.x.abs() / (a.width() + b.width()) >= d.y.abs() / (a.height() + b.height()) {
        if d.x >= 0.0 { (Side::Right, Side::Left) } else { (Side::Left, Side::Right) }
    } else if d.y >= 0.0 {
        (Side::Bottom, Side::Top)
    } else {
        (Side::Top, Side::Bottom)
    }
}

/// True if `side` exits horizontally (left or right).
fn side_is_h(side: Side) -> bool {
    matches!(side, Side::Left | Side::Right)
}

/// Outward unit normal for a box side (canvas/screen coordinates).
fn side_outward(side: Side) -> Vec2 {
    match side {
        Side::Left => Vec2::new(-1.0, 0.0),
        Side::Right => Vec2::new(1.0, 0.0),
        Side::Top => Vec2::new(0.0, -1.0),
        Side::Bottom => Vec2::new(0.0, 1.0),
    }
}

/// Converts an interface outward direction vector into its box side, falling back to the nearest side.
fn dir_to_side(dir: Vec2, r: Rect, p: Pos2) -> Side {
    if dir.x < -0.5 {
        Side::Left
    } else if dir.x > 0.5 {
        Side::Right
    } else if dir.y < -0.5 {
        Side::Top
    } else if dir.y > 0.5 {
        Side::Bottom
    } else {
        nearest_side(r, p).side
    }
}

/// Preferred box side facing a waypoint `q`, favoring straight alignment when `q` projects onto the box.
fn side_toward_pt(r: Rect, q: Pos2) -> Side {
    let in_x = q.x >= r.left() - 2.0 && q.x <= r.right() + 2.0;
    let in_y = q.y >= r.top() - 2.0 && q.y <= r.bottom() + 2.0;
    if in_x && !in_y {
        return if q.y < r.center().y { Side::Top } else { Side::Bottom };
    }
    if in_y && !in_x {
        return if q.x < r.center().x { Side::Left } else { Side::Right };
    }
    facing_sides(r, Rect::from_center_size(q, Vec2::ZERO)).0
}

/// Resolved canvas endpoints and exit sides `(pa, side_a, pb, side_b)` for each connection.
fn conn_ends_and_sides(project: &Project) -> Vec<Option<(Pos2, Side, Pos2, Side)>> {
    let rects: HashMap<u32, Rect> = project.components.iter().map(|c| (c.id, comp_rect(c))).collect();
    let mut interface_info: HashMap<(u32, &str), (Pos2, Vec2)> = HashMap::new();
    let interfaces: Vec<(u32, Vec<(String, Pos2, Domain, bool, Vec2)>)> =
        project.components.iter().map(|c| (c.id, interface_positions(c))).collect();
    for (id, ps) in &interfaces {
        for (n, p, _, _, dir) in ps {
            interface_info.insert((*id, n.as_str()), (*p, *dir));
        }
    }
    let mut out: Vec<Option<(Pos2, Side, Pos2, Side)>> = vec![None; project.connections.len()];
    // auto-side ends: (comp, side) → [(connection, end, sort key)]
    let mut groups: HashMap<(u32, u8), Vec<(usize, usize, f32)>> = HashMap::new();
    let mut sides: Vec<Option<(Side, Side)>> = vec![None; project.connections.len()];
    for (i, c) in project.connections.iter().enumerate() {
        let (Some(ra), Some(rb)) = (rects.get(&c.a.comp), rects.get(&c.b.comp)) else { continue };
        let (Some((pa, dira)), Some((pb, dirb))) = (
            interface_info.get(&(c.a.comp, c.a.interface.as_str())),
            interface_info.get(&(c.b.comp, c.b.interface.as_str())),
        ) else {
            continue;
        };
        if c.auto_sides {
            // with bend points, each end faces its nearest bend point
            let (sa, ta_center) = match c.pts.first() {
                Some(p) => {
                    let q = Pos2::new(p[0], p[1]);
                    (side_toward_pt(*ra, q), q)
                }
                None => (facing_sides(*ra, *rb).0, rb.center()),
            };
            let (sb, tb_center) = match c.pts.last() {
                Some(p) => {
                    let q = Pos2::new(p[0], p[1]);
                    (side_toward_pt(*rb, q), q)
                }
                None => (facing_sides(*rb, *ra).0, ra.center()),
            };
            sides[i] = Some((sa, sb));
            let key =
                |side: Side, other: Pos2| if matches!(side, Side::Left | Side::Right) { other.y } else { other.x };
            groups.entry((c.a.comp, sa as u8)).or_default().push((i, 0, key(sa, ta_center)));
            groups.entry((c.b.comp, sb as u8)).or_default().push((i, 1, key(sb, tb_center)));
            out[i] = Some((ra.center(), sa, rb.center(), sb));
        } else if let Some([ea, eb]) = c.ends {
            out[i] = Some((side_point(*ra, ea.side, ea.order), ea.side, side_point(*rb, eb.side, eb.order), eb.side));
        } else {
            let sa = dir_to_side(*dira, *ra, *pa);
            let sb = dir_to_side(*dirb, *rb, *pb);
            out[i] = Some((*pa, sa, *pb, sb));
        }
    }
    for ((comp, _), mut v) in groups {
        v.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        let n = v.len();
        let r = rects[&comp];
        for (k, (i, end, _)) in v.into_iter().enumerate() {
            let Some((sa, sb)) = sides[i] else { continue };
            let side = if end == 0 { sa } else { sb };
            let pt = side_point(r, side, (k as f32 + 1.0) / (n as f32 + 1.0));
            if let Some(o) = out[i].as_mut() {
                if end == 0 {
                    o.0 = pt;
                    o.1 = side;
                } else {
                    o.2 = pt;
                    o.3 = side;
                }
            }
        }
    }
    out
}

/// Canvas points where each connection leaves its two boxes: at the interfaces, at the stored side
/// anchors, or (auto sides) on the facing sides, spread evenly when several lines share a side.
pub fn conn_points(project: &Project) -> Vec<Option<(Pos2, Pos2)>> {
    conn_ends_and_sides(project).into_iter().map(|e| e.map(|(pa, _, pb, _)| (pa, pb))).collect()
}

/// Resolved connection polyline in both canvas and screen coordinates.
struct ConnPath {
    /// Full polyline in canvas coordinates `[pa, ..., pb]`.
    canvas: Vec<Pos2>,
    /// Full polyline in screen coordinates `[pa, ..., pb]`.
    screen: Vec<Pos2>,
    /// True when interior vertices were auto-routed because `c.pts` was empty (not yet materialized).
    is_virtual: bool,
    domain: Domain,
    sa: Side,
    sb: Side,
}

/// Removes duplicate and collinear H/V interior points from a freshly routed orthogonal polyline.
fn clean_ortho_raw(pa: Pos2, pts: Vec<[f32; 2]>, pb: Pos2) -> Vec<[f32; 2]> {
    let mut full: Vec<[f32; 2]> = Vec::with_capacity(pts.len() + 2);
    full.push([pa.x, pa.y]);
    for q in pts {
        let prev = *full.last().unwrap();
        if (q[0] - prev[0]).abs() + (q[1] - prev[1]).abs() >= 0.5 {
            full.push(q);
        }
    }
    let prev = *full.last().unwrap();
    if (pb.x - prev[0]).abs() + (pb.y - prev[1]).abs() >= 0.5 || full.len() == 1 {
        full.push([pb.x, pb.y]);
    } else {
        *full.last_mut().unwrap() = [pb.x, pb.y];
    }
    let mut changed = true;
    while changed && full.len() > 2 {
        changed = false;
        let mut next: Vec<[f32; 2]> = Vec::with_capacity(full.len());
        next.push(full[0]);
        for i in 1..full.len() - 1 {
            let p0 = *next.last().unwrap();
            let p1 = full[i];
            let p2 = full[i + 1];
            let same_x = (p0[0] - p1[0]).abs() < 0.5 && (p1[0] - p2[0]).abs() < 0.5;
            let same_y = (p0[1] - p1[1]).abs() < 0.5 && (p1[1] - p2[1]).abs() < 0.5;
            if same_x || same_y {
                changed = true;
            } else {
                next.push(p1);
            }
        }
        next.push(*full.last().unwrap());
        full = next;
    }
    if full.len() <= 2 { vec![] } else { full[1..full.len() - 1].to_vec() }
}

/// Minimum clearance drop (canvas units) when routing wires out of a box's bottom edge
/// so horizontal runs clear the component name label rendered underneath the box.
const BOTTOM_WIRE_CLEARANCE: f32 = 34.0;

/// Computes clean 90° right-angle interior waypoints from `(pa, sa)` to `(pb, sb)` without diagonals.
fn ortho_route(pa: Pos2, sa: Side, pb: Pos2, sb: Side, ra: Rect, rb: Rect) -> Vec<[f32; 2]> {
    const STUB: f32 = 20.0;
    const EPS: f32 = 0.5;
    if pa.distance(pb) < EPS {
        return vec![];
    }
    let stub_for = |side: Side| if side == Side::Bottom { BOTTOM_WIRE_CLEARANCE } else { STUB };
    let da = side_outward(sa);
    let db = side_outward(sb);
    let ah = side_is_h(sa);
    let bh = side_is_h(sb);

    let raw = if ah && bh {
        if sa != sb && (pb.x - pa.x) * da.x > EPS {
            if (pa.y - pb.y).abs() <= EPS {
                vec![]
            } else {
                let mx = 0.5 * (pa.x + pb.x);
                vec![[mx, pa.y], [mx, pb.y]]
            }
        } else if sa == sb {
            let ext_x = if sa == Side::Right { pa.x.max(pb.x) + STUB } else { pa.x.min(pb.x) - STUB };
            vec![[ext_x, pa.y], [ext_x, pb.y]]
        } else {
            // Opposite horizontal sides facing backward: detour cleanly around boxes and bottom labels
            let x1 = pa.x + da.x * STUB;
            let x2 = pb.x + db.x * STUB;
            let mid_y = if ra.bottom() + BOTTOM_WIRE_CLEARANCE + 4.0 < rb.top() {
                0.5 * (ra.bottom() + BOTTOM_WIRE_CLEARANCE + rb.top())
            } else if rb.bottom() + BOTTOM_WIRE_CLEARANCE + 4.0 < ra.top() {
                0.5 * (rb.bottom() + BOTTOM_WIRE_CLEARANCE + ra.top())
            } else {
                let top_y = ra.top().min(rb.top()) - STUB;
                let bot_y = ra.bottom().max(rb.bottom()) + BOTTOM_WIRE_CLEARANCE;
                let my = 0.5 * (pa.y + pb.y);
                if (my - top_y).abs() <= (my - bot_y).abs() { top_y } else { bot_y }
            };
            vec![[x1, pa.y], [x1, mid_y], [x2, mid_y], [x2, pb.y]]
        }
    } else if !ah && !bh {
        let y1_stub = pa.y + da.y * stub_for(sa);
        let y2_stub = pb.y + db.y * stub_for(sb);
        if sa != sb && (pb.y - pa.y) * da.y > EPS {
            if (pa.x - pb.x).abs() <= EPS {
                vec![]
            } else {
                // Ensure horizontal runs clear the component name label beneath a bottom-edge exit
                let bot_min_y = if sa == Side::Bottom {
                    Some(pa.y + BOTTOM_WIRE_CLEARANCE)
                } else if sb == Side::Bottom {
                    Some(pb.y + BOTTOM_WIRE_CLEARANCE)
                } else {
                    None
                };
                let hi_y = pa.y.max(pb.y);
                if bot_min_y.is_none_or(|bmin| bmin <= hi_y - 4.0) {
                    let mut my = 0.5 * (pa.y + pb.y);
                    if let Some(bmin) = bot_min_y {
                        my = my.max(bmin).min(hi_y - 4.0);
                    }
                    vec![[pa.x, my], [pb.x, my]]
                } else {
                    let mid_x = if ra.right() + 4.0 < rb.left() {
                        0.5 * (ra.right() + rb.left())
                    } else if rb.right() + 4.0 < ra.left() {
                        0.5 * (rb.right() + ra.left())
                    } else {
                        let left_x = ra.left().min(rb.left()) - STUB;
                        let right_x = ra.right().max(rb.right()) + STUB;
                        let mx = 0.5 * (pa.x + pb.x);
                        if (mx - left_x).abs() <= (mx - right_x).abs() { left_x } else { right_x }
                    };
                    vec![[pa.x, y1_stub], [mid_x, y1_stub], [mid_x, y2_stub], [pb.x, y2_stub]]
                }
            }
        } else if sa == sb {
            let ext_y = if sa == Side::Bottom {
                pa.y.max(pb.y) + BOTTOM_WIRE_CLEARANCE
            } else {
                pa.y.min(pb.y) - STUB
            };
            vec![[pa.x, ext_y], [pb.x, ext_y]]
        } else {
            // Opposite vertical sides facing backward: detour cleanly around boxes
            let mid_x = if ra.right() + 4.0 < rb.left() {
                0.5 * (ra.right() + rb.left())
            } else if rb.right() + 4.0 < ra.left() {
                0.5 * (rb.right() + ra.left())
            } else {
                let left_x = ra.left().min(rb.left()) - STUB;
                let right_x = ra.right().max(rb.right()) + STUB;
                let mx = 0.5 * (pa.x + pb.x);
                if (mx - left_x).abs() <= (mx - right_x).abs() { left_x } else { right_x }
            };
            vec![[pa.x, y1_stub], [mid_x, y1_stub], [mid_x, y2_stub], [pb.x, y2_stub]]
        }
    } else if ah {
        // A exits horizontally, B exits vertically
        let a_fwd = (pb.x - pa.x) * da.x > EPS;
        let b_fwd = if sb == Side::Bottom {
            pa.y >= pb.y + BOTTOM_WIRE_CLEARANCE - EPS
        } else {
            (pa.y - pb.y) * db.y > EPS
        };
        let stub_b = stub_for(sb);
        if a_fwd && b_fwd {
            vec![[pb.x, pa.y]]
        } else if a_fwd {
            let y2 = pb.y + db.y * stub_b;
            let x_turn = if da.x > 0.0 && pa.x + 4.0 < rb.left() {
                0.5 * (pa.x + rb.left())
            } else if da.x < 0.0 && pa.x - 4.0 > rb.right() {
                0.5 * (pa.x + rb.right())
            } else if da.x > 0.0 {
                pa.x.max(rb.right()) + STUB
            } else {
                pa.x.min(rb.left()) - STUB
            };
            vec![[x_turn, pa.y], [x_turn, y2], [pb.x, y2]]
        } else if b_fwd {
            let x1 = pa.x + da.x * STUB;
            let y_turn = if db.y > 0.0 && pb.y + BOTTOM_WIRE_CLEARANCE + 4.0 < ra.top() {
                0.5 * (pb.y + BOTTOM_WIRE_CLEARANCE + ra.top())
            } else if db.y < 0.0 && pb.y - 4.0 > ra.bottom() + BOTTOM_WIRE_CLEARANCE {
                0.5 * (pb.y + ra.bottom() + BOTTOM_WIRE_CLEARANCE)
            } else if db.y > 0.0 {
                (pb.y + BOTTOM_WIRE_CLEARANCE).max(ra.bottom() + BOTTOM_WIRE_CLEARANCE)
            } else {
                pb.y.min(ra.top()) - STUB
            };
            vec![[x1, pa.y], [x1, y_turn], [pb.x, y_turn]]
        } else {
            let x1 = pa.x + da.x * STUB;
            let y2 = pb.y + db.y * stub_b;
            vec![[x1, pa.y], [x1, y2], [pb.x, y2]]
        }
    } else {
        // A exits vertically, B exits horizontally: compute reversed and flip
        let mut rev = ortho_route(pb, sb, pa, sa, rb, ra);
        rev.reverse();
        return rev;
    };

    clean_ortho_raw(pa, raw, pb)
}

/// Determines whether the segment `p0 -> p1` is closer to horizontal than vertical.
fn is_seg_horiz_pts(p0: Pos2, p1: Pos2, fallback_side: Side) -> bool {
    let dx = (p1.x - p0.x).abs();
    let dy = (p1.y - p0.y).abs();
    if dx + dy < 1.0 { side_is_h(fallback_side) } else { dy < dx }
}

/// Materializes an auto-routed virtual orthogonal path into `c.pts` before editing.
fn materialize_virtual(c: &mut Connection, path: &ConnPath) {
    if path.is_virtual && c.pts.is_empty() && path.canvas.len() > 2 {
        c.pts = path.canvas[1..path.canvas.len() - 1].iter().map(|p| [p.x, p.y]).collect();
    }
}

/// Materializes a connection (and inserts clean orthogonal exit/entry stubs if dragging a terminal segment)
/// returning the pair `(pt_a, pt_b)` of interior `c.pts` indices to slide along the orthogonal axis.
fn prepare_ortho_seg_drag(c: &mut Connection, path: &ConnPath, seg: usize, horizontal: bool) -> Option<(usize, usize)> {
    materialize_virtual(c, path);
    let pa = *path.canvas.first()?;
    let pb = *path.canvas.last()?;
    let n = c.pts.len();
    if seg > n {
        return None;
    }
    if seg > 0 && seg < n {
        // Interior segment: move both bend endpoints directly
        Some((seg - 1, seg))
    } else if n == 0 {
        // Single straight segment from pa to pb: create symmetric orthogonal dog-leg bridge
        if horizontal {
            let len = pb.x - pa.x;
            let (sx_a, sx_b) = if len.abs() > 44.0 {
                (pa.x + len.signum() * 16.0, pb.x - len.signum() * 16.0)
            } else {
                (pa.x + len * 0.25, pb.x - len * 0.25)
            };
            let y = 0.5 * (pa.y + pb.y);
            c.pts = vec![[sx_a, pa.y], [sx_a, y], [sx_b, y], [sx_b, pb.y]];
        } else {
            let len = pb.y - pa.y;
            let (sy_a, sy_b) = if len.abs() > 44.0 {
                (pa.y + len.signum() * 16.0, pb.y - len.signum() * 16.0)
            } else {
                (pa.y + len * 0.25, pb.y - len * 0.25)
            };
            let x = 0.5 * (pa.x + pb.x);
            c.pts = vec![[pa.x, sy_a], [x, sy_a], [x, sy_b], [pb.x, sy_b]];
        }
        Some((1, 2))
    } else if seg == 0 {
        // First segment (attached to pa): insert a 2-point dog-leg stub exiting pa
        for s in &mut c.free_segs {
            *s += 2;
        }
        if horizontal {
            let len = c.pts[0][0] - pa.x;
            let sx = if len.abs() > 28.0 {
                pa.x + len.signum() * 16.0
            } else if len.abs() >= 2.0 {
                pa.x + len * 0.4
            } else {
                pa.x + side_outward(path.sa).x * 16.0
            };
            c.pts.insert(0, [sx, pa.y]);
            c.pts.insert(1, [sx, pa.y]);
        } else {
            let len = c.pts[0][1] - pa.y;
            let sy = if len.abs() > 28.0 {
                pa.y + len.signum() * 16.0
            } else if len.abs() >= 2.0 {
                pa.y + len * 0.4
            } else {
                pa.y + side_outward(path.sa).y * 16.0
            };
            c.pts.insert(0, [pa.x, sy]);
            c.pts.insert(1, [pa.x, sy]);
        }
        Some((1, 2))
    } else {
        // Last segment (attached to pb): insert a 2-point dog-leg stub entering pb
        if horizontal {
            let len = c.pts[n - 1][0] - pb.x;
            let sx = if len.abs() > 28.0 {
                pb.x + len.signum() * 16.0
            } else if len.abs() >= 2.0 {
                pb.x + len * 0.4
            } else {
                pb.x + side_outward(path.sb).x * 16.0
            };
            c.pts.push([sx, pb.y]);
            c.pts.push([sx, pb.y]);
        } else {
            let len = c.pts[n - 1][1] - pb.y;
            let sy = if len.abs() > 28.0 {
                pb.y + len.signum() * 16.0
            } else if len.abs() >= 2.0 {
                pb.y + len * 0.4
            } else {
                pb.y + side_outward(path.sb).y * 16.0
            };
            c.pts.push([pb.x, sy]);
            c.pts.push([pb.x, sy]);
        }
        Some((n - 1, n))
    }
}

/// Removes zero-length and collinear interior bends whose incident segments are both orthogonal,
/// keeping `c.free_segs` indices consistent.
fn clean_ortho_connection(c: &mut Connection, pa: Pos2, pb: Pos2) {
    loop {
        let n = c.pts.len();
        if n == 0 {
            break;
        }
        let mut remove_idx = None;
        for k in 0..n {
            if c.is_seg_free(k) || c.is_seg_free(k + 1) {
                continue;
            }
            let prev = if k == 0 { pa } else { Pos2::new(c.pts[k - 1][0], c.pts[k - 1][1]) };
            let cur = Pos2::new(c.pts[k][0], c.pts[k][1]);
            let next = if k + 1 == n { pb } else { Pos2::new(c.pts[k + 1][0], c.pts[k + 1][1]) };
            let dup_prev = (cur.x - prev.x).abs() + (cur.y - prev.y).abs() < 1.0;
            let dup_next = (next.x - cur.x).abs() + (next.y - cur.y).abs() < 1.0;
            let same_x = (prev.x - cur.x).abs() < 0.5 && (cur.x - next.x).abs() < 0.5;
            let same_y = (prev.y - cur.y).abs() < 0.5 && (cur.y - next.y).abs() < 0.5;
            if dup_prev || dup_next || same_x || same_y {
                remove_idx = Some(k);
                break;
            }
        }
        if let Some(k) = remove_idx {
            c.remove_pt(k);
        } else {
            break;
        }
    }
    c.prune_free_segs();
}

/// Keeps materialized orthogonal connections orthogonal when one or more components move or resize.
fn sync_ortho_after_box_change(
    project: &mut Project,
    old_ends: &[Option<(Pos2, Side, Pos2, Side)>],
    new_ends: &[Option<(Pos2, Side, Pos2, Side)>],
    moved_ids: &[u32],
    group_delta: Option<Vec2>,
    clean: bool,
) {
    for (ci, c) in project.connections.iter_mut().enumerate() {
        if c.pts.is_empty() {
            continue;
        }
        let a_moved = moved_ids.contains(&c.a.comp);
        let b_moved = moved_ids.contains(&c.b.comp);
        if !a_moved && !b_moved {
            continue;
        }
        if a_moved
            && b_moved
            && let Some(d) = group_delta
        {
            for p in &mut c.pts {
                p[0] += d.x;
                p[1] += d.y;
            }
            continue;
        }
        let (Some((old_pa, old_sa, old_pb, old_sb)), Some((new_pa, _, new_pb, _))) =
            (old_ends.get(ci).copied().flatten(), new_ends.get(ci).copied().flatten())
        else {
            continue;
        };
        if a_moved && !c.is_seg_free(0) {
            let p0 = Pos2::new(c.pts[0][0], c.pts[0][1]);
            let dx0 = (p0.x - old_pa.x).abs();
            let dy0 = (p0.y - old_pa.y).abs();
            let seg0_h = if dx0 + dy0 >= 1.5 {
                dy0 < dx0
            } else if c.pts.len() >= 2 {
                let p1 = Pos2::new(c.pts[1][0], c.pts[1][1]);
                let dx1 = (p1.x - p0.x).abs();
                let dy1 = (p1.y - p0.y).abs();
                if dx1 + dy1 >= 1.5 { dx1 < dy1 } else { side_is_h(old_sa) }
            } else {
                side_is_h(old_sa)
            };
            if seg0_h {
                c.pts[0][1] = new_pa.y;
            } else {
                c.pts[0][0] = new_pa.x;
            }
        }
        let last = c.pts.len() - 1;
        if b_moved && !c.is_seg_free(c.pts.len()) {
            let pl = Pos2::new(c.pts[last][0], c.pts[last][1]);
            let dxl = (pl.x - old_pb.x).abs();
            let dyl = (pl.y - old_pb.y).abs();
            let segl_h = if dxl + dyl >= 1.5 {
                dyl < dxl
            } else if c.pts.len() >= 2 {
                let pp = Pos2::new(c.pts[last - 1][0], c.pts[last - 1][1]);
                let dxp = (pl.x - pp.x).abs();
                let dyp = (pl.y - pp.y).abs();
                if dxp + dyp >= 1.5 { dxp < dyp } else { side_is_h(old_sb) }
            } else {
                side_is_h(old_sb)
            };
            if segl_h {
                c.pts[last][1] = new_pb.y;
            } else {
                c.pts[last][0] = new_pb.x;
            }
        }
        if clean {
            clean_ortho_connection(c, new_pa, new_pb);
        }
    }
}

/// Moves control point `k` in Edit Connections mode while preserving every adjacent non-free
/// segment's horizontal/vertical orientation (moving freely along axes incident to free segments).
fn move_ctrl_point(
    c: &mut Connection,
    k: usize,
    dx: f32,
    dy: f32,
    prev_horiz: bool,
    next_horiz: bool,
    pa: Pos2,
    pb: Pos2,
) {
    let n = c.pts.len();
    if k >= n {
        return;
    }
    let full_pt = |c: &Connection, idx: usize| -> Pos2 {
        if idx == 0 {
            pa
        } else if idx > c.pts.len() {
            pb
        } else {
            Pos2::new(c.pts[idx - 1][0], c.pts[idx - 1][1])
        }
    };
    let seg_is_h = |c: &Connection, seg: usize| -> bool {
        if seg == k {
            prev_horiz
        } else if seg == k + 1 {
            next_horiz
        } else {
            let p0 = full_pt(c, seg);
            let p1 = full_pt(c, seg + 1);
            (p1.y - p0.y).abs() < (p1.x - p0.x).abs()
        }
    };

    // Axis 0 (x) is constrained by vertical orthogonal segments (`want_horiz = false`).
    // Axis 1 (y) is constrained by horizontal orthogonal segments (`want_horiz = true`).
    for (coord, delta, want_horiz) in [(0usize, dx, false), (1usize, dy, true)] {
        if delta == 0.0 {
            continue;
        }
        let prev_constr = !c.is_seg_free(k) && prev_horiz == want_horiz;
        let next_constr = !c.is_seg_free(k + 1) && next_horiz == want_horiz;
        if !prev_constr && !next_constr {
            c.pts[k][coord] += delta;
            continue;
        }
        let mut lo = k;
        let mut hi = k;
        let mut anchored = false;
        if prev_constr {
            let mut j = k;
            loop {
                if j == 0 {
                    anchored = true;
                    break;
                }
                lo = j - 1;
                if !c.is_seg_free(j - 1) && seg_is_h(c, j - 1) == want_horiz {
                    j -= 1;
                } else {
                    break;
                }
            }
        }
        if next_constr {
            let mut j = k;
            loop {
                if j + 1 >= n {
                    anchored = true;
                    break;
                }
                hi = j + 1;
                if !c.is_seg_free(j + 2) && seg_is_h(c, j + 2) == want_horiz {
                    j += 1;
                } else {
                    break;
                }
            }
        }
        if !anchored {
            for idx in lo..=hi {
                c.pts[idx][coord] += delta;
            }
        }
    }
}

/// Locks segment `seg` back to horizontal or vertical (whichever is closer) without breaking
/// any adjacent orthogonal segments.
fn snap_segment_orthogonal(c: &mut Connection, seg: usize, pa: Pos2, pb: Pos2) {
    c.set_seg_free(seg, false);
    let n = c.pts.len();
    if n == 0 || seg > n {
        // Single segment with empty `pts`: auto-orthogonal routing takes over automatically.
        c.prune_free_segs();
        return;
    }
    let full_pt = |pts: &[[f32; 2]], idx: usize| -> Pos2 {
        if idx == 0 {
            pa
        } else if idx > pts.len() {
            pb
        } else {
            Pos2::new(pts[idx - 1][0], pts[idx - 1][1])
        }
    };
    let p0 = full_pt(&c.pts, seg);
    let p1 = full_pt(&c.pts, seg + 1);
    let snap_horiz = (p1.x - p0.x).abs() >= (p1.y - p0.y).abs();

    if seg == 0 {
        // First segment: pa is fixed, move c.pts[0]
        let next_pt = full_pt(&c.pts, 2);
        let old_p1 = p1;
        if snap_horiz {
            c.pts[0][1] = pa.y;
            if !c.is_seg_free(1) && (c.pts[0][0] - next_pt.x).abs() > 0.5 && (c.pts[0][1] - next_pt.y).abs() > 0.5 {
                c.insert_pt(1, [old_p1.x, next_pt.y]);
            }
        } else {
            c.pts[0][0] = pa.x;
            if !c.is_seg_free(1) && (c.pts[0][0] - next_pt.x).abs() > 0.5 && (c.pts[0][1] - next_pt.y).abs() > 0.5 {
                c.insert_pt(1, [next_pt.x, old_p1.y]);
            }
        }
    } else if seg == n {
        // Last segment: pb is fixed, move c.pts[n - 1]
        let prev_pt = full_pt(&c.pts, n - 1);
        let old_p0 = p0;
        if snap_horiz {
            c.pts[n - 1][1] = pb.y;
            if !c.is_seg_free(n - 1)
                && (c.pts[n - 1][0] - prev_pt.x).abs() > 0.5
                && (c.pts[n - 1][1] - prev_pt.y).abs() > 0.5
            {
                c.insert_pt(n - 1, [old_p0.x, prev_pt.y]);
            }
        } else {
            c.pts[n - 1][0] = pb.x;
            if !c.is_seg_free(n - 1)
                && (c.pts[n - 1][0] - prev_pt.x).abs() > 0.5
                && (c.pts[n - 1][1] - prev_pt.y).abs() > 0.5
            {
                c.insert_pt(n - 1, [prev_pt.x, old_p0.y]);
            }
        }
    } else {
        // Interior segment: move both c.pts[seg - 1] and c.pts[seg]
        let prev_pt = full_pt(&c.pts, seg - 1);
        let next_pt = full_pt(&c.pts, seg + 2);
        let prev_ortho = !c.is_seg_free(seg - 1);
        let next_ortho = !c.is_seg_free(seg + 1);
        if snap_horiz {
            let mut ty = ((0.5 * (p0.y + p1.y)) / 5.0).round() * 5.0;
            if prev_ortho && (p0.y - prev_pt.y).abs() < 0.5 {
                ty = prev_pt.y;
            } else if next_ortho && (p1.y - next_pt.y).abs() < 0.5 {
                ty = next_pt.y;
            }
            c.pts[seg - 1][1] = ty;
            c.pts[seg][1] = ty;
            // Insert elbows if an adjacent orthogonal segment was collinear on the snapped axis
            let mut shifted = 0usize;
            if prev_ortho && (c.pts[seg - 1][0] - prev_pt.x).abs() > 0.5 && (c.pts[seg - 1][1] - prev_pt.y).abs() > 0.5
            {
                c.insert_pt(seg - 1, [p0.x, prev_pt.y]);
                shifted = 1;
            }
            let s_after = seg + shifted;
            if next_ortho && (c.pts[s_after][0] - next_pt.x).abs() > 0.5 && (c.pts[s_after][1] - next_pt.y).abs() > 0.5
            {
                c.insert_pt(s_after + 1, [p1.x, next_pt.y]);
            }
        } else {
            let mut tx = ((0.5 * (p0.x + p1.x)) / 5.0).round() * 5.0;
            if prev_ortho && (p0.x - prev_pt.x).abs() < 0.5 {
                tx = prev_pt.x;
            } else if next_ortho && (p1.x - next_pt.x).abs() < 0.5 {
                tx = next_pt.x;
            }
            c.pts[seg - 1][0] = tx;
            c.pts[seg][0] = tx;
            let mut shifted = 0usize;
            if prev_ortho && (c.pts[seg - 1][0] - prev_pt.x).abs() > 0.5 && (c.pts[seg - 1][1] - prev_pt.y).abs() > 0.5
            {
                c.insert_pt(seg - 1, [prev_pt.x, p0.y]);
                shifted = 1;
            }
            let s_after = seg + shifted;
            if next_ortho && (c.pts[s_after][0] - next_pt.x).abs() > 0.5 && (c.pts[s_after][1] - next_pt.y).abs() > 0.5
            {
                c.insert_pt(s_after + 1, [next_pt.x, p1.y]);
            }
        }
    }
    clean_ortho_connection(c, pa, pb);
}

/// Removes control point `k` and keeps the `free_segs` invariant honest (if the merged segment
/// becomes diagonal between remaining vertices, mark it free; if `pts` becomes empty, return to auto-ortho).
fn delete_control_point(c: &mut Connection, k: usize, pa: Pos2, pb: Pos2) {
    if k >= c.pts.len() {
        return;
    }
    c.remove_pt(k);
    if c.pts.is_empty() {
        c.free_segs.clear();
        return;
    }
    let p0 = if k == 0 { pa } else { Pos2::new(c.pts[k - 1][0], c.pts[k - 1][1]) };
    let p1 = if k >= c.pts.len() { pb } else { Pos2::new(c.pts[k][0], c.pts[k][1]) };
    if !c.is_seg_free(k) && (p1.x - p0.x).abs() > 1.0 && (p1.y - p0.y).abs() > 1.0 {
        c.set_seg_free(k, true);
    }
}

/// Paints a small diamond marker centered at `center` with half-diagonal `radius`.
fn paint_diamond(painter: &egui::Painter, center: Pos2, radius: f32, fill: Color32, stroke: Stroke) {
    let pts = vec![
        center + Vec2::new(0.0, -radius),
        center + Vec2::new(radius, 0.0),
        center + Vec2::new(0.0, radius),
        center + Vec2::new(-radius, 0.0),
    ];
    painter.add(egui::Shape::convex_polygon(pts, fill, stroke));
}

/// Screen-space snap capture radius [px] for component alignment guides.
const SNAP_THRESHOLD_PX: f32 = 7.0;

/// Minimum box size when resizing a component (canvas units).
const MIN_BOX_W: f32 = 36.0;
const MIN_BOX_H: f32 = 30.0;

/// Perpendicular gap between two axis-aligned rects along the axis orthogonal to `vertical`.
fn snap_perp_gap(a: Rect, b: Rect, vertical: bool) -> f32 {
    if vertical {
        (a.top() - b.bottom()).max(b.top() - a.bottom()).max(0.0)
    } else {
        (a.left() - b.right()).max(b.left() - a.right()).max(0.0)
    }
}

/// Collects alignment guides for every anchor in `src_anchors` that matches any target's
/// `[min, mid, max]` on the chosen axis within `match_eps`, spanning to the nearest matching part.
fn collect_snap_guides(snapped: Rect, targets: &[Rect], vertical: bool, src_anchors: &[f32], out: &mut Vec<SnapGuide>) {
    const MATCH_EPS: f32 = 0.25;
    let mut emitted: Vec<f32> = Vec::new();
    for &coord in src_anchors {
        if emitted.iter().any(|&c| (c - coord).abs() < MATCH_EPS) {
            continue;
        }
        let mut best_perp = f32::INFINITY;
        let mut best_target: Option<Rect> = None;
        for &t in targets {
            let t_anchors =
                if vertical { [t.left(), t.center().x, t.right()] } else { [t.top(), t.center().y, t.bottom()] };
            if t_anchors.iter().any(|&ta| (ta - coord).abs() <= MATCH_EPS) {
                let perp = snap_perp_gap(snapped, t, vertical);
                if perp < best_perp {
                    best_perp = perp;
                    best_target = Some(t);
                }
            }
        }
        if let Some(t) = best_target {
            let (span_min, span_max) = if vertical {
                (snapped.top().min(t.top()), snapped.bottom().max(t.bottom()))
            } else {
                (snapped.left().min(t.left()), snapped.right().max(t.right()))
            };
            out.push(SnapGuide { vertical, coord, span_min, span_max });
            emitted.push(coord);
        }
    }
}

/// Snaps `raw` (when moving or placing) so its left, middle, right, top, or bottom aligns with the
/// left, middle, right, top, or bottom of the nearest part within `tol` (canvas units).
/// Returns `(dx, dy, snapped_x, snapped_y, guides)`.
fn snap_move_rect(raw: Rect, targets: &[Rect], tol: f32) -> (f32, f32, bool, bool, Vec<SnapGuide>) {
    let src_x = [raw.left(), raw.center().x, raw.right()];
    let src_y = [raw.top(), raw.center().y, raw.bottom()];

    let mut best_x: Option<(f32, f32, f32)> = None; // (score, perp, dx)
    let mut best_y: Option<(f32, f32, f32)> = None; // (score, perp, dy)

    for &t in targets {
        let perp_x = snap_perp_gap(raw, t, true);
        let tx_arr = [t.left(), t.center().x, t.right()];
        for sx in src_x {
            for tx in tx_arr {
                let dx = tx - sx;
                let err = dx.abs();
                if err <= tol {
                    let score = err + 0.002 * perp_x.min(1000.0);
                    if best_x.is_none_or(|(bs, bp, _)| score < bs || ((score - bs).abs() < 1e-4 && perp_x < bp)) {
                        best_x = Some((score, perp_x, dx));
                    }
                }
            }
        }

        let perp_y = snap_perp_gap(raw, t, false);
        let ty_arr = [t.top(), t.center().y, t.bottom()];
        for sy in src_y {
            for ty in ty_arr {
                let dy = ty - sy;
                let err = dy.abs();
                if err <= tol {
                    let score = err + 0.002 * perp_y.min(1000.0);
                    if best_y.is_none_or(|(bs, bp, _)| score < bs || ((score - bs).abs() < 1e-4 && perp_y < bp)) {
                        best_y = Some((score, perp_y, dy));
                    }
                }
            }
        }
    }

    let (dx, snapped_x) = match best_x {
        Some((_, _, d)) => (d, true),
        None => (0.0, false),
    };
    let (dy, snapped_y) = match best_y {
        Some((_, _, d)) => (d, true),
        None => (0.0, false),
    };

    let mut guides = Vec::new();
    if snapped_x || snapped_y {
        let snapped = raw.translate(Vec2::new(dx, dy));
        if snapped_x {
            collect_snap_guides(
                snapped,
                targets,
                true,
                &[snapped.left(), snapped.center().x, snapped.right()],
                &mut guides,
            );
        }
        if snapped_y {
            collect_snap_guides(
                snapped,
                targets,
                false,
                &[snapped.top(), snapped.center().y, snapped.bottom()],
                &mut guides,
            );
        }
    }
    (dx, dy, snapped_x, snapped_y, guides)
}

/// Snaps a box resized from its bottom-right corner (`top_left` fixed) so its moving right edge,
/// bottom edge, horizontal center, or vertical center aligns with the left, middle, right, top, or
/// bottom of the nearest part within `tol` (canvas units).
/// Returns `(size, snapped_x, snapped_y, guides)`.
fn snap_resize_rect(top_left: Pos2, raw_size: Vec2, targets: &[Rect], tol: f32) -> (Vec2, bool, bool, Vec<SnapGuide>) {
    let raw_w = raw_size.x.max(MIN_BOX_W);
    let raw_h = raw_size.y.max(MIN_BOX_H);
    let raw = Rect::from_min_size(top_left, Vec2::new(raw_w, raw_h));

    let mut best_w: Option<(f32, f32, f32)> = None; // (score, perp, cand_w)
    let mut best_h: Option<(f32, f32, f32)> = None; // (score, perp, cand_h)

    for &t in targets {
        let perp_x = snap_perp_gap(raw, t, true);
        for tx in [t.left(), t.center().x, t.right()] {
            // Right edge -> tx, or horizontal middle -> tx
            for cand_w in [tx - top_left.x, 2.0 * (tx - top_left.x)] {
                if cand_w < MIN_BOX_W {
                    continue;
                }
                let err = (cand_w - raw_w).abs();
                if err <= tol {
                    let score = err + 0.002 * perp_x.min(1000.0);
                    if best_w.is_none_or(|(bs, bp, _)| score < bs || ((score - bs).abs() < 1e-4 && perp_x < bp)) {
                        best_w = Some((score, perp_x, cand_w));
                    }
                }
            }
        }

        let perp_y = snap_perp_gap(raw, t, false);
        for ty in [t.top(), t.center().y, t.bottom()] {
            // Bottom edge -> ty, or vertical middle -> ty
            for cand_h in [ty - top_left.y, 2.0 * (ty - top_left.y)] {
                if cand_h < MIN_BOX_H {
                    continue;
                }
                let err = (cand_h - raw_h).abs();
                if err <= tol {
                    let score = err + 0.002 * perp_y.min(1000.0);
                    if best_h.is_none_or(|(bs, bp, _)| score < bs || ((score - bs).abs() < 1e-4 && perp_y < bp)) {
                        best_h = Some((score, perp_y, cand_h));
                    }
                }
            }
        }
    }

    let (w, snapped_x) = match best_w {
        Some((_, _, cw)) => (cw, true),
        None => (raw_w, false),
    };
    let (h, snapped_y) = match best_h {
        Some((_, _, ch)) => (ch, true),
        None => (raw_h, false),
    };

    let mut guides = Vec::new();
    if snapped_x || snapped_y {
        let snapped = Rect::from_min_size(top_left, Vec2::new(w, h));
        if snapped_x {
            collect_snap_guides(snapped, targets, true, &[snapped.center().x, snapped.right()], &mut guides);
        }
        if snapped_y {
            collect_snap_guides(snapped, targets, false, &[snapped.center().y, snapped.bottom()], &mut guides);
        }
    }
    (Vec2::new(w, h), snapped_x, snapped_y, guides)
}

/// Paints a dashed overlay along segment `a -> b`.
fn paint_dashed_seg(painter: &egui::Painter, a: Pos2, b: Pos2, stroke: Stroke, dash: f32, gap: f32) {
    let dash = dash.max(1.0);
    let gap = gap.max(1.0);
    if !dash.is_finite() || !gap.is_finite() {
        return;
    }
    let v = b - a;
    let len = v.length();
    if !len.is_finite() || len < 1.0 {
        return;
    }
    let dir = v / len;
    let period = dash + gap;
    let mut s = 0.0_f32;
    while s < len {
        let e = (s + dash).min(len);
        painter.line_segment([a + dir * s, a + dir * e], stroke);
        let next_s = s + period;
        if next_s <= s {
            break;
        }
        s = next_s;
    }
}

/// Emits dash segments along a polyline while preserving dash/gap phase across corners.
///
/// Uses an explicit two-state `(in_dash, rem)` stepper instead of `phase % period` so non-dyadic
/// `f32` dash/gap lengths (e.g. `7.5 * zoom.sqrt()`) can never stall on ULP rounding.
fn for_each_dashed_polyline_seg(pts: &[Pos2], dash: f32, gap: f32, mut emit: impl FnMut(Pos2, Pos2)) {
    let dash = dash.max(1.0);
    let gap = gap.max(1.0);
    if !dash.is_finite() || !gap.is_finite() {
        return;
    }
    let mut in_dash = true;
    let mut rem = dash;
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let v = b - a;
        let len = v.length();
        if !len.is_finite() || len < 0.5 {
            continue;
        }
        let dir = v / len;
        let mut s = 0.0_f32;
        while s < len {
            let left = len - s;
            let take = rem.min(left);
            if in_dash && take > 0.0 {
                emit(a + dir * s, a + dir * (s + take));
            }
            if rem <= left {
                let next_s = s + rem;
                if next_s <= s {
                    break;
                }
                s = next_s;
                in_dash = !in_dash;
                rem = if in_dash { dash } else { gap };
            } else {
                rem -= left;
                break;
            }
        }
    }
}

/// Paints a dashed polyline while preserving dash/gap phase across corners.
fn paint_dashed_polyline(painter: &egui::Painter, pts: &[Pos2], stroke: Stroke, dash: f32, gap: f32) {
    for_each_dashed_polyline_seg(pts, dash, gap, |p0, p1| {
        painter.line_segment([p0, p1], stroke);
    });
}

/// Paints a `canvas_fill` crossing under-stroke beneath a wire polyline, trimming slightly at both
/// endpoints so wires fanning out from the same interface dot do not erase one another.
fn paint_wire_understroke(painter: &egui::Painter, pts: &[Pos2], width: f32, bg: Color32, zoom: f32) {
    if pts.len() < 2 {
        return;
    }
    let mut trimmed = pts.to_vec();
    let inset = 7.0 * zoom.clamp(0.5, 2.0);
    let first_v = trimmed[1] - trimmed[0];
    let first_len = first_v.length();
    if first_len > 1.0 {
        let d = inset.min(first_len * 0.35);
        trimmed[0] += first_v * (d / first_len);
    }
    let n = trimmed.len();
    let last_v = trimmed[n - 2] - trimmed[n - 1];
    let last_len = last_v.length();
    if last_len > 1.0 {
        let d = inset.min(last_len * 0.35);
        trimmed[n - 1] += last_v * (d / last_len);
    }
    painter.add(egui::Shape::line(trimmed, Stroke::new(width, bg)));
}

/// Arc-length midpoint and total screen length of a polyline.
fn polyline_midpoint(pts: &[Pos2]) -> Option<(Pos2, f32)> {
    if pts.len() < 2 {
        return None;
    }
    let total: f32 = pts.windows(2).map(|w| w[0].distance(w[1])).sum();
    if total < 1.0 {
        return None;
    }
    let half = 0.5 * total;
    let mut acc = 0.0_f32;
    for w in pts.windows(2) {
        let seg = w[0].distance(w[1]);
        if acc + seg >= half && seg > 1e-4 {
            let t = (half - acc) / seg;
            return Some((w[0] + (w[1] - w[0]) * t, total));
        }
        acc += seg;
    }
    pts.last().copied().map(|p| (p, total))
}

impl Canvas {
    /// Toggles automatic facing-side attachment ("Tidy lines").
    /// Turning it on attaches all connections to their facing sides; turning it off freezes
    /// any `auto_sides` connections at their current box sides so moving boxes won't re-side them.
    pub fn set_tidy_lines(&mut self, project: &mut Project, on: bool) -> bool {
        self.tidy_lines = on;
        let mut changed = false;
        if on {
            let old_ends = conn_ends_and_sides(project);
            for c in &mut project.connections {
                if !c.auto_sides || c.ends.is_some() {
                    c.auto_sides = true;
                    c.ends = None;
                    changed = true;
                }
            }
            if changed {
                let new_ends = conn_ends_and_sides(project);
                let all_ids: Vec<u32> = project.components.iter().map(|c| c.id).collect();
                sync_ortho_after_box_change(project, &old_ends, &new_ends, &all_ids, None, true);
            }
        } else {
            let ends = conn_points(project);
            let boxes: HashMap<u32, Rect> = project
                .components
                .iter()
                .map(|c| (c.id, Rect::from_center_size(Pos2::new(c.pos[0], c.pos[1]), comp_size(c))))
                .collect();
            for (ci, c) in project.connections.iter_mut().enumerate() {
                if c.auto_sides {
                    if let (Some((pa, pb)), Some(&ra), Some(&rb)) =
                        (ends.get(ci).copied().flatten(), boxes.get(&c.a.comp), boxes.get(&c.b.comp))
                    {
                        c.ends = Some([nearest_side(ra, pa), nearest_side(rb, pb)]);
                    }
                    c.auto_sides = false;
                    changed = true;
                }
            }
        }
        changed
    }

    /// Aligns the multi-selected components into a vertical column (when `y_span > x_span`) or a
    /// horizontal row (when `x_span >= y_span`), separating overlapping boxes and keeping attached
    /// orthogonal wire routes in sync. Returns true if any component moved.
    pub(super) fn align_selected(&mut self, project: &mut Project) -> bool {
        if self.multi.len() < 2 {
            return false;
        }
        let ids: Vec<u32> = self.multi.clone();
        let entries: Vec<(u32, [f32; 2], Vec2)> = project
            .components
            .iter()
            .filter(|c| ids.contains(&c.id))
            .map(|c| (c.id, c.pos, comp_size(c)))
            .collect();
        if entries.len() < 2 {
            return false;
        }
        let min_x = entries.iter().map(|e| e.1[0]).fold(f32::INFINITY, f32::min);
        let max_x = entries.iter().map(|e| e.1[0]).fold(f32::NEG_INFINITY, f32::max);
        let min_y = entries.iter().map(|e| e.1[1]).fold(f32::INFINITY, f32::min);
        let max_y = entries.iter().map(|e| e.1[1]).fold(f32::NEG_INFINITY, f32::max);
        let x_span = max_x - min_x;
        let y_span = max_y - min_y;
        let old_ends = conn_ends_and_sides(project);
        let gap = 24.0;
        let mut order: Vec<(u32, [f32; 2], Vec2)> = entries;
        if y_span > x_span {
            // Vertical column: align X centers
            let avg_x = (order.iter().map(|e| e.1[0]).sum::<f32>() / order.len() as f32 / 10.0).round() * 10.0;
            order.sort_by(|a, b| a.1[1].total_cmp(&b.1[1]).then_with(|| a.0.cmp(&b.0)));
            let mut prev_bottom = f32::NEG_INFINITY;
            for (id, pos, sz) in &order {
                let mut ny = pos[1];
                let min_center_y = prev_bottom + gap + sz.y * 0.5;
                if ny < min_center_y {
                    ny = (min_center_y / 10.0).ceil() * 10.0;
                }
                if let Some(c) = project.comp_mut(*id) {
                    c.pos = [avg_x, ny];
                }
                prev_bottom = ny + sz.y * 0.5;
            }
        } else {
            // Horizontal row: align Y centers
            let avg_y = (order.iter().map(|e| e.1[1]).sum::<f32>() / order.len() as f32 / 10.0).round() * 10.0;
            order.sort_by(|a, b| a.1[0].total_cmp(&b.1[0]).then_with(|| a.0.cmp(&b.0)));
            let mut prev_right = f32::NEG_INFINITY;
            for (id, pos, sz) in &order {
                let mut nx = pos[0];
                let min_center_x = prev_right + gap + sz.x * 0.5;
                if nx < min_center_x {
                    nx = (min_center_x / 10.0).ceil() * 10.0;
                }
                if let Some(c) = project.comp_mut(*id) {
                    c.pos = [nx, avg_y];
                }
                prev_right = nx + sz.x * 0.5;
            }
        }
        let new_ends = conn_ends_and_sides(project);
        sync_ortho_after_box_change(project, &old_ends, &new_ends, &ids, None, true);
        true
    }

    /// Connects `a` and `b` (optionally with fixed interfaces): directly when the interface pair is
    /// obvious, else through the interface-choice popup. Returns true if the project changed.
    pub fn request_connection(
        &mut self,
        project: &mut Project,
        a: u32,
        pa: Option<&str>,
        b: u32,
        pb: Option<&str>,
        ends: Option<[InterfacePlace; 2]>,
        auto_sides: bool,
    ) -> bool {
        let (ends, auto_sides) = if self.tidy_lines { (None, true) } else { (ends, auto_sides) };
        let mut pairs = omp::validate::interface_pairs(project, a, pa, b, pb);
        if pairs.is_empty() {
            // explain with the reason of the most likely pair and the interface domains of each side
            let why = match (pa, pb) {
                (Some(x), Some(y)) => omp::validate::check_connection(
                    project,
                    &InterfaceRef { comp: a, interface: x.into() },
                    &InterfaceRef { comp: b, interface: y.into() },
                )
                .err(),
                _ => None,
            };
            let doms = mismatch_description(project, a, pa, b, pb);
            self.message = Some(match why {
                Some(e) => format!("connection refused: {e} ({doms})"),
                None => format!(
                    "connection refused: no compatible interfaces for {doms} (or already connected)"
                ),
            });
            return false;
        }
        if let Some((x, y)) = omp::validate::obvious_pair(project, a, pa, b, pb) {
            self.message = None;
            return finish_connection(project, a, &x, b, &y, ends, auto_sides);
        }
        let ifaces_a = project.comp(a).map(library::interfaces_of).unwrap_or_default();
        let ifaces_b = project.comp(b).map(library::interfaces_of).unwrap_or_default();
        let pair_rank = |(x, y): &(String, String)| -> (u8, u8) {
            let dir = match (x.as_str(), y.as_str()) {
                ("out", "in") | ("p", "n") | ("pos", "neg") | ("a", "b") | ("A", "B") => 0,
                ("in", "out") | ("n", "p") | ("neg", "pos") | ("b", "a") | ("B", "A") => 1,
                _ => 2,
            };
            let dom_a = ifaces_a.iter().find(|it| it.name == *x).map(|it| it.domain);
            let dom_b = ifaces_b.iter().find(|it| it.name == *y).map(|it| it.domain);
            let secondary = matches!(x.as_str(), "heat" | "thermal" | "sense")
                || matches!(y.as_str(), "heat" | "thermal" | "sense")
                || matches!(dom_a, Some(Domain::Heat))
                || matches!(dom_b, Some(Domain::Heat));
            let sec_rank = if secondary { 1 } else { 0 };
            (sec_rank, dir)
        };
        pairs.sort_by_key(pair_rank);
        let (x, y) = pairs[0].clone();
        self.pending = Some(PendingConn { a, b, pairs, pa: x, pb: y, ends, auto_sides });
        self.message = None;
        false
    }

    /// Interface-choice modal of a pending connection. Returns true if the project changed.
    fn pending_window(&mut self, ctx: &egui::Context, project: &mut Project) -> bool {
        let Some(pc) = self.pending.as_mut() else { return false };
        let name = |id: u32| project.comp(id).map(|c| c.name.clone()).unwrap_or_default();
        let (na, nb) = (name(pc.a), name(pc.b));
        let ifaces_a = project.comp(pc.a).map(library::interfaces_of).unwrap_or_default();
        let ifaces_b = project.comp(pc.b).map(library::interfaces_of).unwrap_or_default();
        let info_of = |list: &[library::InterfaceDef], ifname: &str| -> (Domain, bool) {
            list.iter().find(|x| x.name == ifname).map(|x| (x.domain, x.owner)).unwrap_or((Domain::Mech, false))
        };
        let paint_port_glyph = |ui: &mut egui::Ui, dom: Domain, owner: bool, dark: bool| {
            let col = super::theme::domain_color(dom, dark);
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(12.0), Sense::hover());
            let p = ui.painter();
            if owner {
                p.rect_filled(Rect::from_center_size(rect.center(), Vec2::splat(8.5)), 1.5, col);
            } else {
                p.circle_filled(rect.center(), 4.5, col);
            }
        };
        let mut done: Option<bool> = None;
        let closed = super::detach::styled_modal(ctx, "pending_conn_modal", "Connect interfaces", 420.0, |ui| {
            let dark = ui.visuals().dark_mode;
            ui.label(
                egui::RichText::new(format!(
                    "Multiple compatible interfaces exist between {na} and {nb}. Choose the pair to wire:"
                ))
                .small()
                .weak(),
            );
            ui.add_space(super::theme::SP_SM);

            let mut a_interfaces: Vec<String> = vec![];
            for (x, _) in &pc.pairs {
                if !a_interfaces.contains(x) {
                    a_interfaces.push(x.clone());
                }
            }
            egui::Grid::new("pending_interfaces").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                let (dom_a, own_a) = info_of(&ifaces_a, &pc.pa);
                let col_a = super::theme::domain_color(dom_a, dark);
                ui.label(egui::RichText::new(format!("{na} interface")).strong());
                ui.horizontal(|ui| {
                    paint_port_glyph(ui, dom_a, own_a, dark);
                    egui::ComboBox::from_id_salt("pa")
                        .selected_text(format!("{} · {}", pc.pa, dom_a.name()))
                        .width(220.0)
                        .show_ui(ui, |ui| {
                            for x in &a_interfaces {
                                let (dx, ox) = info_of(&ifaces_a, x);
                                let dc = super::theme::domain_color(dx, dark);
                                let role = if ox { "owner" } else { "connector" };
                                ui.horizontal(|ui| {
                                    paint_port_glyph(ui, dx, ox, dark);
                                    if ui
                                        .selectable_label(pc.pa == *x, egui::RichText::new(x))
                                        .on_hover_text(format!("{} ({role})", dx.name()))
                                        .clicked()
                                    {
                                        pc.pa = x.clone();
                                    }
                                    ui.label(egui::RichText::new(dx.name()).small().color(dc));
                                });
                            }
                        });
                });
                ui.end_row();

                let b_interfaces: Vec<String> =
                    pc.pairs.iter().filter(|(x, _)| *x == pc.pa).map(|(_, y)| y.clone()).collect();
                if !b_interfaces.contains(&pc.pb) {
                    pc.pb = b_interfaces.first().cloned().unwrap_or_default();
                }
                let (dom_b, own_b) = info_of(&ifaces_b, &pc.pb);
                let col_b = super::theme::domain_color(dom_b, dark);
                ui.label(egui::RichText::new(format!("{nb} interface")).strong());
                ui.horizontal(|ui| {
                    paint_port_glyph(ui, dom_b, own_b, dark);
                    egui::ComboBox::from_id_salt("pb")
                        .selected_text(format!("{} · {}", pc.pb, dom_b.name()))
                        .width(220.0)
                        .show_ui(ui, |ui| {
                            for y in &b_interfaces {
                                let (dy, oy) = info_of(&ifaces_b, y);
                                let dc = super::theme::domain_color(dy, dark);
                                let role = if oy { "owner" } else { "connector" };
                                ui.horizontal(|ui| {
                                    paint_port_glyph(ui, dy, oy, dark);
                                    if ui
                                        .selectable_label(pc.pb == *y, egui::RichText::new(y))
                                        .on_hover_text(format!("{} ({role})", dy.name()))
                                        .clicked()
                                    {
                                        pc.pb = y.clone();
                                    }
                                    ui.label(egui::RichText::new(dy.name()).small().color(dc));
                                });
                            }
                        });
                });
                ui.end_row();

                // Domain description summary row
                ui.label("");
                ui.horizontal_wrapped(|ui| {
                    let role_a = if own_a { "owner" } else { "connector" };
                    let role_b = if own_b { "owner" } else { "connector" };
                    ui.label(egui::RichText::new(format!("{} ({role_a})", dom_a.name())).small().color(col_a));
                    ui.label(egui::RichText::new("↔").small().weak());
                    ui.label(egui::RichText::new(format!("{} ({role_b})", dom_b.name())).small().color(col_b));
                });
                ui.end_row();
            });

            ui.add_space(super::theme::SP_MD);
            ui.horizontal(|ui| {
                let accent_bg = super::theme::solid_accent_bg(dark);
                let ink = super::theme::on_solid(accent_bg);
                if ui
                    .add(egui::Button::new(super::theme::semibold("Connect").color(ink)).fill(accent_bg))
                    .clicked()
                    || ui.input(|i| i.key_pressed(egui::Key::Enter))
                {
                    done = Some(true);
                }
                if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    done = Some(false);
                }
            });
        });
        if closed && done.is_none() {
            done = Some(false);
        }
        match done {
            Some(true) => {
                let pc = self.pending.take().unwrap();
                let (ends, auto_sides) = if self.tidy_lines { (None, true) } else { (pc.ends, pc.auto_sides) };
                finish_connection(project, pc.a, &pc.pa, pc.b, &pc.pb, ends, auto_sides)
            }
            Some(false) => {
                self.pending = None;
                false
            }
            None => false,
        }
    }

    fn to_screen(&self, origin: Pos2, p: Pos2) -> Pos2 {
        origin + (p.to_vec2() * self.zoom) + self.pan
    }
    fn to_canvas(&self, origin: Pos2, s: Pos2) -> Pos2 {
        ((s - origin - self.pan) / self.zoom).to_pos2()
    }

    /// Visible map viewport in canvas coordinates.
    pub fn view_world_rect(&self, rect: Rect) -> Rect {
        let z = self.zoom.max(1e-3);
        let min = Pos2::new(-self.pan.x / z, -self.pan.y / z);
        let max = Pos2::new((rect.width() - self.pan.x) / z, (rect.height() - self.pan.y) / z);
        Rect::from_min_max(min, max)
    }

    /// Clamps `self.pan` so the visible viewport cannot move more than 1x the viewport
    /// resolution in x and y in each direction beyond the bounding rectangle of all
    /// model components.
    pub fn clamp_pan(&mut self, project: &Project, rect: Rect) {
        let Some(b) = components_bounds(project) else { return };
        if !rect.is_positive() || self.zoom <= 0.0 {
            return;
        }
        let min_x = -b.max.x * self.zoom;
        let max_x = rect.width() - b.min.x * self.zoom;
        let min_y = -b.max.y * self.zoom;
        let max_y = rect.height() - b.min.y * self.zoom;
        self.pan.x = self.pan.x.clamp(min_x, max_x);
        self.pan.y = self.pan.y.clamp(min_y, max_y);
    }

    /// Recenters the map viewport onto a canvas-coordinate point and enforces pan bounds.
    pub fn center_on_world(&mut self, world: Pos2, project: &Project, rect: Rect) {
        let view_center = rect.size() * 0.5;
        self.pan = view_center - world.to_vec2() * self.zoom;
        self.clamp_pan(project, rect);
    }

    fn fit(&mut self, project: &Project, rect: Rect, free: Rect) {
        if project.components.is_empty() && project.notes.is_empty() {
            self.pan = (free.min - rect.min) + Vec2::new(40.0, 40.0);
            self.zoom = 1.0;
            return;
        }
        let mut lo = Pos2::new(f32::INFINITY, f32::INFINITY);
        let mut hi = Pos2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
        for c in &project.components {
            let z = comp_size(c);
            lo = lo.min(Pos2::new(c.pos[0] - z.x, c.pos[1] - z.y));
            hi = hi.max(Pos2::new(c.pos[0] + z.x, c.pos[1] + z.y + 20.0));
        }
        for n in &project.notes {
            lo = lo.min(Pos2::new(n.pos[0], n.pos[1]));
            let w = (n.text.chars().count() as f32 * 6.4).min(omp::demos::layout::NOTE_WRAP);
            hi = hi.max(Pos2::new(n.pos[0] + w, n.pos[1] + omp::demos::layout::note_lines(&n.text) as f32 * 16.0));
        }
        for c in &project.connections {
            for p in &c.pts {
                lo = lo.min(Pos2::new(p[0], p[1]));
                hi = hi.max(Pos2::new(p[0], p[1]));
            }
        }
        // margin: a line bend or a note at the edge of the content keeps clear of the panel border
        let (lo, hi) = (lo - Vec2::splat(24.0), hi + Vec2::splat(24.0));
        let size = (hi - lo).max(Vec2::splat(1.0));
        let avail_w = free.width().max(120.0);
        let avail_h = free.height().max(80.0);
        self.zoom = (avail_w / size.x).min(avail_h / size.y).clamp(0.3, 1.6);
        let center = (lo.to_vec2() + hi.to_vec2()) * 0.5;
        let view_center = free.center() - rect.min;
        self.pan = view_center - center * self.zoom;
    }

    /// Draws and edits the model map. Returns true if the project changed.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        project: &mut Project,
        issues: &[Issue],
        clipboard: &mut Option<ComponentClipboard>,
    ) -> bool {
        self.out = CanvasOut::default();
        let mut changed = false;
        let avail = ui.available_size();
        let (resp, painter) = ui.allocate_painter(avail, Sense::click_and_drag());
        let rect = resp.rect;
        self.last_rect = rect;
        let origin = rect.min;
        let free_rect = ui
            .ctx()
            .data(|m| m.get_temp::<egui::Rect>(egui::Id::unique("omp_free_canvas_rect")))
            .map(|fr| fr.intersect(rect))
            .filter(|r| r.is_positive() && r.width() >= 120.0 && r.height() >= 80.0)
            .unwrap_or(rect);
        if self.fit_request {
            self.fit(project, rect, free_rect);
            self.fit_request = false;
        }
        if let Some(fid) = self.focus_comp.take()
            && let Some(c) = project.comp(fid)
        {
            let vis_rect = free_rect;
            let cur_screen = self.to_screen(origin, Pos2::new(c.pos[0], c.pos[1]));
            if !self.focus_if_offscreen || !vis_rect.shrink(32.0).contains(cur_screen) {
                self.zoom = self.zoom.max(0.85);
                let target_center = vis_rect.center() - origin;
                self.pan = target_center - Vec2::new(c.pos[0], c.pos[1]) * self.zoom;
            }
            self.focus_if_offscreen = false;
        }
        self.clamp_pan(project, rect);
        let dark = ui.visuals().dark_mode;
        let bg = super::theme::canvas_fill(dark);
        let text_col = super::theme::ink_primary(dark);
        painter.rect_filled(rect, 0.0, bg);
        let painter = painter.with_clip_rect(rect);

        // grid
        let g = 40.0 * self.zoom;
        if g > 8.0 {
            let gc = super::theme::vp_grid_minor(dark);
            let ox = (self.pan.x % g + g) % g;
            let oy = (self.pan.y % g + g) % g;
            let mut x = rect.left() + ox;
            while x < rect.right() {
                painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], Stroke::new(1.0, gc));
                x += g;
            }
            let mut y = rect.top() + oy;
            while y < rect.bottom() {
                painter.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], Stroke::new(1.0, gc));
                y += g;
            }
        }

        // Read drag-and-drop release payloads once (taking consumes the payload)
        let dnd_released = resp.dnd_release_payload::<&'static str>().map(|k| *k);
        let dnd_stdcell_released = resp.dnd_release_payload::<StdCellDrag>().map(|c| c.0);
        let dnd_hover =
            if dnd_released.is_some() { None } else { resp.dnd_hover_payload::<&'static str>().map(|k| *k) };
        let dnd_stdcell_hover =
            if dnd_stdcell_released.is_some() { None } else { resp.dnd_hover_payload::<StdCellDrag>().map(|c| c.0) };
        let dnd_active = dnd_hover.is_some()
            || dnd_released.is_some()
            || dnd_stdcell_hover.is_some()
            || dnd_stdcell_released.is_some();
        let pointer = if resp.hovered() || !matches!(self.drag, Drag::None) || dnd_active {
            resp.hover_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or(i.pointer.hover_pos())))
        } else {
            None
        };
        let shift = ui.input(|i| i.modifiers.shift);
        // ⌘ on macOS, Ctrl elsewhere: toggles single components and adds a selection rectangle to the selection
        let toggle_mod = ui.input(|i| i.modifiers.command);
        let mut action: Option<Action> = None;
        if !self.edit_conn {
            self.bend = None;
        }

        // connection attachment points + exit sides (canvas), computed first so rearranged interfaces
        // live at their actual attachment location(s) instead of leaving orphaned default-side dots
        let ends_and_sides = conn_ends_and_sides(project);
        let canvas_rects: HashMap<u32, Rect> = project.components.iter().map(|c| (c.id, comp_rect(c))).collect();
        // interface screen positions
        let mut interfaces: Vec<(InterfaceRef, Pos2, Domain, bool, Vec2)> = vec![];
        {
            let mut has_default_conn: std::collections::HashSet<(u32, &str)> = Default::default();
            let mut rearranged_pts: HashMap<(u32, &str), Vec<Pos2>> = HashMap::new();
            for (c, e) in project.connections.iter().zip(&ends_and_sides) {
                let Some((pa, _, pb, _)) = *e else { continue };
                if c.auto_sides || c.ends.is_some() {
                    for (r, pt) in [(&c.a, pa), (&c.b, pb)] {
                        let pts = rearranged_pts.entry((r.comp, r.interface.as_str())).or_default();
                        if !pts.iter().any(|q| q.distance(pt) < 0.5) {
                            pts.push(pt);
                        }
                    }
                } else {
                    has_default_conn.insert((c.a.comp, c.a.interface.as_str()));
                    has_default_conn.insert((c.b.comp, c.b.interface.as_str()));
                }
            }
            for c in &project.components {
                let cr = comp_rect(c);
                for (name, p_def, d, owner, dir_def) in interface_positions(c) {
                    let key = (c.id, name.as_str());
                    if let Some(pts) = rearranged_pts.get(&key)
                        && !pts.is_empty()
                    {
                        let keep_def = has_default_conn.contains(&key);
                        if keep_def {
                            interfaces.push((
                                InterfaceRef { comp: c.id, interface: name.clone() },
                                self.to_screen(origin, p_def),
                                d,
                                owner,
                                dir_def,
                            ));
                        }
                        for &pt in pts {
                            if keep_def && pt.distance(p_def) < 0.5 {
                                continue;
                            }
                            let dir = side_outward(nearest_side(cr, pt).side);
                            interfaces.push((
                                InterfaceRef { comp: c.id, interface: name.clone() },
                                self.to_screen(origin, pt),
                                d,
                                owner,
                                dir,
                            ));
                        }
                    } else {
                        interfaces.push((
                            InterfaceRef { comp: c.id, interface: name },
                            self.to_screen(origin, p_def),
                            d,
                            owner,
                            dir_def,
                        ));
                    }
                }
            }
        }
        // Constant size in canvas units so connection dots stay proportional to components at all zoom levels
        let interface_r = 6.0 * self.zoom;
        // generous pick radius: starting a connection should not need pixel precision
        let interface_hit = (interface_r + 7.0).max(10.0);
        let hit_interface = |p: Pos2| -> Option<usize> {
            interfaces
                .iter()
                .enumerate()
                .filter(|(_, x)| x.1.distance(p) < interface_hit)
                .min_by(|a, b| a.1.1.distance(p).partial_cmp(&b.1.1.distance(p)).unwrap())
                .map(|(i, _)| i)
        };
        let comp_rects: Vec<(u32, Rect)> = project
            .components
            .iter()
            .map(|c| {
                (
                    c.id,
                    Rect::from_center_size(
                        self.to_screen(origin, Pos2::new(c.pos[0], c.pos[1])),
                        comp_size(c) * self.zoom,
                    ),
                )
            })
            .collect();
        let hit_comp =
            |p: Pos2| -> Option<u32> { comp_rects.iter().rev().find(|(_, r)| r.contains(p)).map(|(id, _)| *id) };
        // the border band of a box: dragging from it starts a connection (any side)
        let hit_edge = |p: Pos2| -> Option<u32> {
            comp_rects
                .iter()
                .rev()
                .find(|(_, r)| r.expand(6.0).contains(p) && !r.shrink(7.0).contains(p))
                .map(|(id, _)| *id)
        };
        // bottom-right corner handle of a box
        let hit_corner = |p: Pos2| -> Option<u32> {
            comp_rects.iter().rev().find(|(_, r)| r.right_bottom().distance(p) < 9.0).map(|(id, _)| *id)
        };
        let find_interface = |r: &InterfaceRef| interfaces.iter().find(|x| &x.0 == r);
        // connection polylines (canvas + screen): strictly orthogonal by default when `pts` is empty
        let paths: Vec<Option<ConnPath>> = project
            .connections
            .iter()
            .zip(&ends_and_sides)
            .map(|(c, e)| {
                let a = find_interface(&c.a)?;
                find_interface(&c.b)?;
                let (pa, sa, pb, sb) = (*e)?;
                let (ra, rb) = (*canvas_rects.get(&c.a.comp)?, *canvas_rects.get(&c.b.comp)?);
                let is_virtual = c.pts.is_empty() && !c.is_seg_free(0);
                let mut canvas = Vec::with_capacity(c.pts.len() + 6);
                canvas.push(pa);
                if is_virtual {
                    for p in ortho_route(pa, sa, pb, sb, ra, rb) {
                        canvas.push(Pos2::new(p[0], p[1]));
                    }
                } else {
                    for p in &c.pts {
                        canvas.push(Pos2::new(p[0], p[1]));
                    }
                }
                canvas.push(pb);
                let screen: Vec<Pos2> = canvas.iter().map(|&q| self.to_screen(origin, q)).collect();
                Some(ConnPath { canvas, screen, is_virtual, domain: a.2, sa, sb })
            })
            .collect();
        let edit_conn_now = self.edit_conn;
        let hit_ctrl = |p: Pos2| -> Option<(usize, usize)> {
            if !edit_conn_now {
                return None;
            }
            paths.iter().enumerate().find_map(|(i, c)| {
                let cp = c.as_ref()?;
                if cp.screen.len() <= 2 {
                    return None;
                }
                (1..cp.screen.len() - 1).find(|&k| cp.screen[k].distance(p) < 7.5).map(|k| (i, k - 1))
            })
        };
        let hit_conn = |p: Pos2| -> Option<(usize, usize, f32)> {
            paths.iter().enumerate().find_map(|(i, c)| {
                let cp = c.as_ref()?;
                cp.screen.windows(2).enumerate().find_map(|(s, w)| {
                    let (d, t) = seg_dist(p, w[0], w[1]);
                    (d < 6.5).then_some((i, s, t))
                })
            })
        };
        // notes wrap at a fixed width of the map (the example layouts reserve room for the wrapped text)
        let note_font = FontId::proportional((13.0 * self.zoom).clamp(super::theme::FONT_MIN, 20.0));
        let note_wrap = omp::demos::layout::NOTE_WRAP * self.zoom;
        let note_rects: Vec<Rect> = project
            .notes
            .iter()
            .map(|n| {
                let sz = painter.layout(n.text.clone(), note_font.clone(), text_col, note_wrap).size();
                Rect::from_min_size(
                    self.to_screen(origin, Pos2::new(n.pos[0], n.pos[1])),
                    sz.max(Vec2::new(18.0, 18.0)),
                )
            })
            .collect();
        let hit_note = |p: Pos2| -> Option<usize> { note_rects.iter().position(|r| r.contains(p)) };

        // ---------------------------------------------------------------- interaction
        let snap_active = self.snap && !ui.input(|i| i.modifiers.alt);
        let snap_tol = SNAP_THRESHOLD_PX / self.zoom.max(0.1);
        if matches!(self.drag, Drag::None) {
            self.snap_guides.clear();
        }
        if resp.drag_started_by(egui::PointerButton::Primary)
            && let Some(p) = resp.interact_pointer_pos()
        {
            self.bend = None;
            self.snap_guides.clear();
            if let Some(i) = hit_interface(p) {
                self.drag = Drag::Wire(interfaces[i].0.clone(), interfaces[i].1);
            } else if let Some(id) = hit_corner(p).filter(|_| !self.edit_conn) {
                self.select_quiet(Selection::Comp(id));
                if let Some(c) = project.comp(id) {
                    let start_size = comp_size(c);
                    let top_left = Pos2::new(c.pos[0] - start_size.x * 0.5, c.pos[1] - start_size.y * 0.5);
                    self.drag = Drag::Resize {
                        id,
                        top_left,
                        start_size,
                        raw_delta: Vec2::ZERO,
                        snapped_x: false,
                        snapped_y: false,
                    };
                }
            } else if let Some(id) = hit_comp(p).filter(|_| self.edit_conn).or_else(|| hit_edge(p)) {
                // edit-connections mode: drag from anywhere on a box; otherwise from its border
                self.drag = Drag::WireComp(id, p);
            } else if let Some((ci, k)) = hit_ctrl(p) {
                // edit-connections mode only: grab an existing control point handle
                self.select_quiet(Selection::Conn(ci));
                self.bend = Some((ci, k));
                if let Some(cp) = paths.get(ci).and_then(|x| x.as_ref())
                    && k + 2 < cp.canvas.len()
                {
                    let prev_horiz = is_seg_horiz_pts(cp.canvas[k], cp.canvas[k + 1], cp.sa);
                    let next_horiz = is_seg_horiz_pts(cp.canvas[k + 1], cp.canvas[k + 2], cp.sb);
                    self.drag = Drag::Ctrl { ci, k, prev_horiz, next_horiz, moved: false };
                }
            } else if let Some(id) = hit_comp(p) {
                self.select_quiet(Selection::Comp(id));
                if !self.multi.contains(&id) {
                    self.multi.clear();
                }
                let ids: Vec<u32> = if self.multi.contains(&id) { self.multi.clone() } else { vec![id] };
                let starts: Vec<(u32, [f32; 2])> =
                    ids.iter().filter_map(|&cid| project.comp(cid).map(|c| (cid, c.pos))).collect();
                self.drag = Drag::Move { ids, starts, raw_delta: Vec2::ZERO, snapped_x: false, snapped_y: false };
            } else if let Some((ci, seg, _)) = hit_conn(p) {
                self.select_quiet(Selection::Conn(ci));
                if self.edit_conn {
                    // edit-connections mode: dragging a segment inserts and pulls a new control point
                    self.drag = Drag::InsertCtrl { ci, seg, start_screen: p, inserted: None };
                } else if !project.connections[ci].is_seg_free(seg)
                    && let Some(cp) = paths.get(ci).and_then(|x| x.as_ref())
                    && seg + 1 < cp.canvas.len()
                {
                    // default right-angle mode: slide orthogonal segment up/down or left/right
                    let fallback = if seg == 0 { cp.sa } else { cp.sb };
                    let horizontal = is_seg_horiz_pts(cp.canvas[seg], cp.canvas[seg + 1], fallback);
                    self.drag = Drag::Seg { ci, seg, pts_pair: None, horizontal, moved: false };
                }
            } else if let Some(i) = hit_note(p) {
                self.select_quiet(Selection::Note(i));
                self.drag = Drag::MoveNote(i);
            } else if shift {
                self.drag = Drag::Band(p);
            } else {
                self.drag = Drag::Pan;
            }
        }
        if resp.dragged_by(egui::PointerButton::Middle) || resp.dragged_by(egui::PointerButton::Secondary) {
            self.pan += resp.drag_delta();
            self.clamp_pan(project, rect);
        }
        if resp.dragged_by(egui::PointerButton::Primary) {
            let d = resp.drag_delta();
            let zoom = self.zoom;
            let pan = self.pan;
            let mut cur_drag = std::mem::replace(&mut self.drag, Drag::None);
            match &mut cur_drag {
                Drag::Pan => {
                    self.pan += d;
                    self.clamp_pan(project, rect);
                }
                Drag::Move { ids, starts, raw_delta, snapped_x, snapped_y } => {
                    *raw_delta += Vec2::new(d.x / zoom, d.y / zoom);
                    if !starts.is_empty() {
                        // Combined raw bounding box of the moved component(s)
                        let mut raw_rect = Rect::NOTHING;
                        for &(cid, s0) in starts.iter() {
                            if let Some(c) = project.comp(cid) {
                                let center = Pos2::new(s0[0] + raw_delta.x, s0[1] + raw_delta.y);
                                raw_rect = raw_rect.union(Rect::from_center_size(center, comp_size(c)));
                            }
                        }
                        let (sx, sy, gx, gy, guides) = if snap_active && raw_rect.is_finite() {
                            let targets: Vec<Rect> =
                                project.components.iter().filter(|c| !ids.contains(&c.id)).map(comp_rect).collect();
                            snap_move_rect(raw_rect, &targets, snap_tol)
                        } else {
                            (0.0, 0.0, false, false, Vec::new())
                        };
                        *snapped_x = gx;
                        *snapped_y = gy;
                        self.snap_guides = guides;
                        let applied = *raw_delta + Vec2::new(sx, sy);
                        let mut frame_delta = Vec2::ZERO;
                        let mut any_moved = false;
                        for &(cid, s0) in starts.iter() {
                            if let Some(c) = project.comp_mut(cid) {
                                let nx = s0[0] + applied.x;
                                let ny = s0[1] + applied.y;
                                let step = Vec2::new(nx - c.pos[0], ny - c.pos[1]);
                                if step.x.abs() > 1e-5 || step.y.abs() > 1e-5 {
                                    frame_delta = step;
                                    c.pos[0] = nx;
                                    c.pos[1] = ny;
                                    any_moved = true;
                                }
                            }
                        }
                        if any_moved {
                            changed = true;
                            let new_ends = conn_ends_and_sides(project);
                            sync_ortho_after_box_change(
                                project,
                                &ends_and_sides,
                                &new_ends,
                                ids,
                                Some(frame_delta),
                                false,
                            );
                        }
                    }
                }
                Drag::Resize { id, top_left, start_size, raw_delta, snapped_x, snapped_y } => {
                    // the box keeps its top-left corner; width and height change independently
                    *raw_delta += Vec2::new(d.x / zoom, d.y / zoom);
                    let raw_size = *start_size + *raw_delta;
                    let (new_size, gx, gy, guides) = if snap_active {
                        let targets: Vec<Rect> =
                            project.components.iter().filter(|c| c.id != *id).map(comp_rect).collect();
                        snap_resize_rect(*top_left, raw_size, &targets, snap_tol)
                    } else {
                        (Vec2::new(raw_size.x.max(MIN_BOX_W), raw_size.y.max(MIN_BOX_H)), false, false, Vec::new())
                    };
                    *snapped_x = gx;
                    *snapped_y = gy;
                    self.snap_guides = guides;
                    if let Some(c) = project.comp_mut(*id) {
                        let prev = comp_size(c);
                        if (new_size.x - prev.x).abs() > 1e-5 || (new_size.y - prev.y).abs() > 1e-5 {
                            c.pos[0] = top_left.x + new_size.x * 0.5;
                            c.pos[1] = top_left.y + new_size.y * 0.5;
                            c.size = Some([new_size.x, new_size.y]);
                            changed = true;
                            let new_ends = conn_ends_and_sides(project);
                            sync_ortho_after_box_change(project, &ends_and_sides, &new_ends, &[*id], None, false);
                        }
                    }
                }
                Drag::MoveNote(i) => {
                    if let Some(n) = project.notes.get_mut(*i) {
                        n.pos[0] += d.x / zoom;
                        n.pos[1] += d.y / zoom;
                        changed = true;
                    }
                }
                Drag::Seg { ci, seg, pts_pair, horizontal, moved } => {
                    if d != Vec2::ZERO {
                        if pts_pair.is_none()
                            && let (Some(c), Some(cp)) =
                                (project.connections.get_mut(*ci), paths.get(*ci).and_then(|x| x.as_ref()))
                        {
                            *pts_pair = prepare_ortho_seg_drag(c, cp, *seg, *horizontal);
                        }
                        if let Some((pa_i, pb_i)) = *pts_pair
                            && let Some(c) = project.connections.get_mut(*ci)
                            && pa_i < c.pts.len()
                            && pb_i < c.pts.len()
                        {
                            if *horizontal {
                                let ny = c.pts[pa_i][1] + d.y / zoom;
                                c.pts[pa_i][1] = ny;
                                c.pts[pb_i][1] = ny;
                            } else {
                                let nx = c.pts[pa_i][0] + d.x / zoom;
                                c.pts[pa_i][0] = nx;
                                c.pts[pb_i][0] = nx;
                            }
                            *moved = true;
                            changed = true;
                        }
                    }
                }
                Drag::Ctrl { ci, k, prev_horiz, next_horiz, moved } => {
                    if d != Vec2::ZERO
                        && let (Some(c), Some(cp)) =
                            (project.connections.get_mut(*ci), paths.get(*ci).and_then(|x| x.as_ref()))
                    {
                        materialize_virtual(c, cp);
                        if let (Some(&pa), Some(&pb)) = (cp.canvas.first(), cp.canvas.last()) {
                            move_ctrl_point(c, *k, d.x / zoom, d.y / zoom, *prev_horiz, *next_horiz, pa, pb);
                            *moved = true;
                            changed = true;
                        }
                    }
                }
                Drag::InsertCtrl { ci, seg, start_screen, inserted } => {
                    if let Some(p) = pointer {
                        if inserted.is_none() && p.distance(*start_screen) > 3.0 {
                            if let (Some(c), Some(cp)) =
                                (project.connections.get_mut(*ci), paths.get(*ci).and_then(|x| x.as_ref()))
                            {
                                materialize_virtual(c, cp);
                                let cur_cp = ((p - origin - pan) / zoom).to_pos2();
                                let idx = (*seg).min(c.pts.len());
                                c.insert_pt(idx, [cur_cp.x, cur_cp.y]);
                                c.set_seg_free(idx, true);
                                c.set_seg_free(idx + 1, true);
                                *inserted = Some(idx);
                                self.bend = Some((*ci, idx));
                                changed = true;
                            }
                        } else if let Some(k) = *inserted
                            && d != Vec2::ZERO
                            && let Some(pt) = project.connections.get_mut(*ci).and_then(|c| c.pts.get_mut(k))
                        {
                            pt[0] += d.x / zoom;
                            pt[1] += d.y / zoom;
                            changed = true;
                        }
                    }
                }
                _ => {}
            }
            self.drag = cur_drag;
        }
        if resp.drag_stopped() {
            let start_drag = std::mem::replace(&mut self.drag, Drag::None);
            match &start_drag {
                Drag::Wire(_, _) | Drag::WireComp(_, _) if pointer.is_some() => {
                    let p = pointer.unwrap();
                    let (from_comp, from_interface, start) = match &start_drag {
                        Drag::Wire(f, s0) => (f.comp, Some(f.interface.clone()), *s0),
                        Drag::WireComp(c, s0) => (*c, None, *s0),
                        _ => unreachable!(),
                    };
                    let own = comp_rects.iter().find(|(id, _)| *id == from_comp).map(|x| x.1);
                    // releasing on another interface of the same box moves the interface, except when
                    // wiring two distinct Electrical interfaces on the same component
                    let on_interface = hit_interface(p).filter(|i| {
                        let tgt = &interfaces[*i];
                        if tgt.0.comp != from_comp {
                            return true;
                        }
                        if let Some(ref fi) = from_interface
                            && fi != &tgt.0.interface
                            && tgt.2 == Domain::Electric
                            && interfaces.iter().any(|x| {
                                x.0.comp == from_comp && x.0.interface == *fi && x.2 == Domain::Electric
                            })
                        {
                            return true;
                        }
                        false
                    });
                    let target = hit_comp(p).filter(|id| *id != from_comp);
                    if let (Some(interface), None, None, Some(r)) =
                        (&from_interface, on_interface, target, own.filter(|r| r.expand(18.0 * self.zoom).contains(p)))
                    {
                        // released on (or next to) its own box: move the interface to the nearest side
                        let wire_old_ends = conn_ends_and_sides(project);
                        let pl = nearest_side(r, p);
                        if let Some(c) = project.comp_mut(from_comp) {
                            c.interface_places
                                .insert(interface.clone(), InterfacePlace { side: pl.side, order: pl.order });
                            changed = true;
                        }
                        // keep any rearranged connections attached to this interface in sync with the new side
                        let comp_box: HashMap<u32, Rect> =
                            project.components.iter().map(|c| (c.id, comp_rect(c))).collect();
                        for (ci, conn) in project.connections.iter_mut().enumerate() {
                            let a_match = conn.a.comp == from_comp && conn.a.interface == *interface;
                            let b_match = conn.b.comp == from_comp && conn.b.interface == *interface;
                            if !a_match && !b_match {
                                continue;
                            }
                            if conn.auto_sides {
                                if let (Some((pa, _, pb, _)), Some(&ra), Some(&rb)) = (
                                    ends_and_sides.get(ci).copied().flatten(),
                                    comp_box.get(&conn.a.comp),
                                    comp_box.get(&conn.b.comp),
                                ) {
                                    let ea = if a_match { pl } else { nearest_side(ra, pa) };
                                    let eb = if b_match { pl } else { nearest_side(rb, pb) };
                                    conn.auto_sides = false;
                                    conn.ends = Some([ea, eb]);
                                    changed = true;
                                }
                            } else if let Some([ea, eb]) = conn.ends.as_mut() {
                                if a_match {
                                    *ea = pl;
                                }
                                if b_match {
                                    *eb = pl;
                                }
                                changed = true;
                            }
                        }
                        let wire_new_ends = conn_ends_and_sides(project);
                        sync_ortho_after_box_change(project, &wire_old_ends, &wire_new_ends, &[from_comp], None, true);
                        self.message = None;
                    } else if let Some(i) = on_interface {
                        // dropped on an interface: that interface is the other end
                        let to = interfaces[i].0.clone();
                        let to_pos = interfaces[i].1;
                        let ends = if self.edit_conn || self.tidy_lines {
                            None
                        } else if from_interface.is_some() {
                            // preserve exact attachment sides if either interface dot was rearranged
                            let a_rearranged = project
                                .comp(from_comp)
                                .and_then(|c| {
                                    interface_positions(c)
                                        .into_iter()
                                        .find(|x| Some(x.0.as_str()) == from_interface.as_deref())
                                })
                                .is_some_and(|(_, p0, ..)| self.to_canvas(origin, start).distance(p0) > 0.5);
                            let b_rearranged = project
                                .comp(to.comp)
                                .and_then(|c| interface_positions(c).into_iter().find(|x| x.0 == to.interface))
                                .is_some_and(|(_, p0, ..)| self.to_canvas(origin, to_pos).distance(p0) > 0.5);
                            if a_rearranged || b_rearranged {
                                match (project.comp(from_comp).map(comp_rect), project.comp(to.comp).map(comp_rect)) {
                                    (Some(ra), Some(rb)) => Some([
                                        nearest_side(ra, self.to_canvas(origin, start)),
                                        nearest_side(rb, self.to_canvas(origin, to_pos)),
                                    ]),
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        } else {
                            let ra = own.unwrap();
                            let a_place = nearest_side(
                                Rect::from_min_max(self.to_canvas(origin, ra.min), self.to_canvas(origin, ra.max)),
                                self.to_canvas(origin, start),
                            );
                            project
                                .comp(to.comp)
                                .map(|c| [a_place, nearest_side(comp_rect(c), self.to_canvas(origin, to_pos))])
                        };
                        changed |= self.request_connection(
                            project,
                            from_comp,
                            from_interface.as_deref(),
                            to.comp,
                            Some(&to.interface),
                            ends,
                            self.edit_conn,
                        );
                    } else if let Some(b) = target {
                        // dropped anywhere on another box: the line attaches where it was drawn
                        let crect = |id: u32| project.comp(id).map(comp_rect);
                        let ends = match (crect(from_comp), crect(b)) {
                            (Some(ra), Some(rb)) if !self.edit_conn && !self.tidy_lines => {
                                let a_place = nearest_side(ra, self.to_canvas(origin, start));
                                Some([a_place, nearest_side(rb, self.to_canvas(origin, p))])
                            }
                            _ => None,
                        };
                        changed |= self.request_connection(
                            project,
                            from_comp,
                            from_interface.as_deref(),
                            b,
                            None,
                            ends,
                            self.edit_conn,
                        );
                    }
                }
                Drag::Band(s0) => {
                    if let Some(p) = pointer {
                        let band = Rect::from_two_pos(*s0, p);
                        let boxed: Vec<u32> =
                            comp_rects.iter().filter(|(_, r)| band.intersects(*r)).map(|(id, _)| *id).collect();
                        // ⌘/Ctrl held on release: the rectangle adds to the present selection
                        let single = match self.selected {
                            Some(Selection::Comp(c)) => Some(c),
                            _ => None,
                        };
                        let ids = merge_band_selection(&self.multi, single, boxed, toggle_mod);
                        match ids.len() {
                            0 => {
                                self.multi.clear();
                                self.selected = None;
                            }
                            1 => {
                                self.multi.clear();
                                self.select_quiet(Selection::Comp(ids[0]));
                            }
                            _ => {
                                self.multi = ids;
                                self.selected = None;
                            }
                        }
                        // a rectangle selects quietly: it never opens the properties
                        self.props_decided = true;
                    }
                }
                _ => {}
            }
            match start_drag {
                Drag::Move { ids, snapped_x, snapped_y, .. } => {
                    let snap_old_ends = conn_ends_and_sides(project);
                    if snap_active {
                        for &i in &ids {
                            if let Some(c) = project.comp_mut(i) {
                                if !snapped_x {
                                    c.pos[0] = (c.pos[0] / 2.0).round() * 2.0;
                                }
                                if !snapped_y {
                                    c.pos[1] = (c.pos[1] / 2.0).round() * 2.0;
                                }
                            }
                        }
                    }
                    let snap_new_ends = conn_ends_and_sides(project);
                    sync_ortho_after_box_change(project, &snap_old_ends, &snap_new_ends, &ids, None, true);
                }
                Drag::Resize { id, top_left, snapped_x, snapped_y, .. } => {
                    let snap_old_ends = conn_ends_and_sides(project);
                    if snap_active
                        && let Some(c) = project.comp_mut(id)
                        && let Some(z) = c.size.as_mut()
                    {
                        if !snapped_x {
                            z[0] = ((z[0] / 2.0).round() * 2.0).max(MIN_BOX_W);
                        }
                        if !snapped_y {
                            z[1] = ((z[1] / 2.0).round() * 2.0).max(MIN_BOX_H);
                        }
                        c.pos[0] = top_left.x + z[0] * 0.5;
                        c.pos[1] = top_left.y + z[1] * 0.5;
                    }
                    let snap_new_ends = conn_ends_and_sides(project);
                    sync_ortho_after_box_change(project, &snap_old_ends, &snap_new_ends, &[id], None, true);
                }
                Drag::Seg { ci, pts_pair: Some((pa_i, pb_i)), horizontal, moved: true, .. } => {
                    let cur_ends = conn_ends_and_sides(project);
                    if let (Some(c), Some((pa, _, pb, _))) =
                        (project.connections.get_mut(ci), cur_ends.get(ci).copied().flatten())
                        && pa_i < c.pts.len()
                        && pb_i < c.pts.len()
                    {
                        let axis = if horizontal { 1 } else { 0 };
                        let cur = c.pts[pa_i][axis];
                        let mut target = (cur / 5.0).round() * 5.0;
                        let port_a = if horizontal { pa.y } else { pa.x };
                        let port_b = if horizontal { pb.y } else { pb.x };
                        if (cur - port_a).abs() < 4.0 {
                            target = port_a;
                        } else if (cur - port_b).abs() < 4.0 {
                            target = port_b;
                        }
                        c.pts[pa_i][axis] = target;
                        c.pts[pb_i][axis] = target;
                        clean_ortho_connection(c, pa, pb);
                        changed = true;
                    }
                }
                Drag::Ctrl { ci, k, prev_horiz, next_horiz, moved: true } => {
                    let cur_ends = conn_ends_and_sides(project);
                    if let (Some(c), Some((pa, _, pb, _))) =
                        (project.connections.get_mut(ci), cur_ends.get(ci).copied().flatten())
                        && k < c.pts.len()
                    {
                        let sx = (c.pts[k][0] / 5.0).round() * 5.0;
                        let sy = (c.pts[k][1] / 5.0).round() * 5.0;
                        move_ctrl_point(c, k, sx - c.pts[k][0], sy - c.pts[k][1], prev_horiz, next_horiz, pa, pb);
                        clean_ortho_connection(c, pa, pb);
                        changed = true;
                    }
                }
                Drag::InsertCtrl { ci, inserted: Some(k), .. } => {
                    if let Some(p) = project.connections.get_mut(ci).and_then(|c| c.pts.get_mut(k)) {
                        p[0] = (p[0] / 5.0).round() * 5.0;
                        p[1] = (p[1] / 5.0).round() * 5.0;
                        changed = true;
                    }
                }
                _ => {}
            }
            self.drag = Drag::None;
            self.snap_guides.clear();
        }
        if resp.double_clicked()
            && let Some(p) = resp.interact_pointer_pos()
        {
            if let Some((ci, k)) = hit_ctrl(p) {
                // edit-connections mode only: double-click handle deletes control point
                if let (Some(c), Some(cp)) = (project.connections.get_mut(ci), paths.get(ci).and_then(|x| x.as_ref())) {
                    materialize_virtual(c, cp);
                    if let (Some(&pa), Some(&pb)) = (cp.canvas.first(), cp.canvas.last()) {
                        delete_control_point(c, k, pa, pb);
                        self.bend = None;
                        changed = true;
                    }
                }
            } else if self.edit_conn
                && hit_comp(p).is_none()
                && let Some((ci, seg, t)) = hit_conn(p)
            {
                // edit-connections mode: double-click a segment inserts a control point right on it
                if let (Some(c), Some(cp)) = (project.connections.get_mut(ci), paths.get(ci).and_then(|x| x.as_ref()))
                    && seg + 1 < cp.canvas.len()
                {
                    materialize_virtual(c, cp);
                    let w0 = cp.canvas[seg];
                    let w1 = cp.canvas[seg + 1];
                    let proj = w0 + (w1 - w0) * t;
                    let pt = if c.is_seg_free(seg) {
                        [(proj.x / 5.0).round() * 5.0, (proj.y / 5.0).round() * 5.0]
                    } else if is_seg_horiz_pts(w0, w1, cp.sa) {
                        [(proj.x / 5.0).round() * 5.0, w0.y]
                    } else {
                        [w0.x, (proj.y / 5.0).round() * 5.0]
                    };
                    let idx = seg.min(c.pts.len());
                    c.insert_pt(idx, pt);
                    self.selected = Some(Selection::Conn(ci));
                    self.bend = Some((ci, idx));
                    changed = true;
                }
            } else if let Some(id) = hit_comp(p).filter(|id| project.comp(*id).is_some_and(|c| c.sub.is_some())) {
                // double-click on a subassembly block: open its inside
                action = Some(Action::Enter(id));
            }
        }
        // Helper for snapping a newly placed default-size component box
        let place_pos = |cp: Pos2, project: &Project| -> ([f32; 2], Vec<SnapGuide>) {
            if snap_active {
                let raw = Rect::from_center_size(cp, Vec2::new(BOX_W, BOX_H));
                let targets: Vec<Rect> = project.components.iter().map(comp_rect).collect();
                let (dx, dy, sx, sy, guides) = snap_move_rect(raw, &targets, snap_tol);
                let x = if sx { cp.x + dx } else { (cp.x / 10.0).round() * 10.0 };
                let y = if sy { cp.y + dy } else { (cp.y / 10.0).round() * 10.0 };
                ([x, y], guides)
            } else {
                ([cp.x, cp.y], Vec::new())
            }
        };
        // Spiral/step right-down nudge so dropped components never overlap existing boxes or labels.
        let nudge_free_pos = |pos: [f32; 2], project: &Project| -> [f32; 2] {
            let size = Vec2::new(BOX_W, BOX_H);
            let margin = 12.0;
            let targets: Vec<Rect> = project.components.iter().map(comp_rect).collect();
            let overlaps = |x: f32, y: f32| {
                let cand = Rect::from_center_size(Pos2::new(x, y), size).expand(margin);
                targets.iter().any(|r| r.intersects(cand))
            };
            if !overlaps(pos[0], pos[1]) {
                return pos;
            }
            let step_x = ((size.x + 24.0) / 10.0).ceil() * 10.0;
            let step_y = ((size.y + 24.0) / 10.0).ceil() * 10.0;
            for ring in 1..=16i32 {
                for dy in 0..=ring {
                    for dx in 0..=ring {
                        if dx != ring && dy != ring {
                            continue;
                        }
                        let candidates = [
                            (pos[0] + dx as f32 * step_x, pos[1] + dy as f32 * step_y),
                            (pos[0] + dx as f32 * step_x, pos[1] - dy as f32 * step_y),
                            (pos[0] - dx as f32 * step_x, pos[1] + dy as f32 * step_y),
                            (pos[0] - dx as f32 * step_x, pos[1] - dy as f32 * step_y),
                        ];
                        for (cx, cy) in candidates {
                            let gx = (cx / 10.0).round() * 10.0;
                            let gy = (cy / 10.0).round() * 10.0;
                            if !overlaps(gx, gy) {
                                return [gx, gy];
                            }
                        }
                    }
                }
            }
            [pos[0] + step_x, pos[1] + step_y]
        };
        // components dragged from the library
        if let Some(kind) = dnd_released
            && let Some(p) = pointer.filter(|p| rect.contains(*p))
        {
            let cp = self.to_canvas(origin, p);
            let (pos, _) = place_pos(cp, project);
            let pos = nudge_free_pos(pos, project);
            let id = project.add(kind, pos);
            self.selected = Some(Selection::Comp(id));
            self.props_decided = true;
            self.placing = None;
            self.snap_guides.clear();
            changed = true;
        }
        if let Some(name) = dnd_stdcell_released
            && let Some(p) = pointer.filter(|p| rect.contains(*p))
        {
            let cp = self.to_canvas(origin, p);
            let (pos, _) = place_pos(cp, project);
            let pos = nudge_free_pos(pos, project);
            match omp::circuit::stdcells::ensure_stdcell(project, name) {
                Ok(def_name) => match omp::subassembly::add_instance(project, &def_name, pos, None) {
                    Ok(id) => {
                        self.selected = Some(Selection::Comp(id));
                        self.multi.clear();
                        self.props_decided = true;
                        self.placing = None;
                        self.placing_sub = None;
                        self.message = None;
                        self.info = Some(format!("Placed '{def_name}' standard-cell instance on the map"));
                        self.snap_guides.clear();
                        changed = true;
                    }
                    Err(e) => self.message = Some(e),
                },
                Err(e) => self.message = Some(e),
            }
        }
        // single-clicking a component, connection, or note opens its Properties panel immediately
        let open_props = resp.clicked() || resp.secondary_clicked() || resp.double_clicked();
        if (resp.clicked() || resp.secondary_clicked())
            && let Some(p) = resp.interact_pointer_pos()
        {
            self.bend = None;
            if resp.secondary_clicked() {
                self.ctx_seg = None;
                self.ctx_pos = Some(self.to_canvas(origin, p));
            }
            if resp.clicked() {
                self.info = None;
            }
            if let Some(def) = self.placing_sub.take().filter(|_| resp.clicked()) {
                // an instance of a subassembly
                let cp = self.to_canvas(origin, p);
                let (pos, _) = place_pos(cp, project);
                let pos = nudge_free_pos(pos, project);
                match omp::subassembly::add_instance(project, &def, pos, None) {
                    Ok(id) => {
                        self.selected = Some(Selection::Comp(id));
                        self.props_decided = true;
                        self.message = None;
                        changed = true;
                    }
                    Err(e) => self.message = Some(e),
                }
            } else if let Some(kind) = self.placing.take().filter(|_| resp.clicked()) {
                let cp = self.to_canvas(origin, p);
                let (pos, _) = place_pos(cp, project);
                let pos = nudge_free_pos(pos, project);
                let id = project.add(kind, pos);
                self.selected = Some(Selection::Comp(id));
                self.props_decided = true;
                self.message = None;
                changed = true;
            } else if let Some(id) = hit_comp(p).filter(|_| self.edit_conn && resp.clicked()) {
                // edit-connections mode: first click picks, second click connects
                match self.pick {
                    Some(a) if a != id => {
                        changed |= self.request_connection(project, a, None, id, None, None, true);
                        self.pick = None;
                        self.select_quiet(Selection::Comp(id));
                    }
                    Some(_) => self.pick = None,
                    None => {
                        self.pick = Some(id);
                        self.select_quiet(Selection::Comp(id));
                    }
                }
            } else if let Some(id) = hit_comp(p) {
                if (shift || toggle_mod) && resp.clicked() {
                    // shift or ⌘/Ctrl + click: add the component to (or take it from) the multiple selection
                    if self.multi.is_empty()
                        && let Some(Selection::Comp(first)) = self.selected
                    {
                        self.multi.push(first);
                    }
                    match self.multi.iter().position(|x| *x == id) {
                        Some(k) => {
                            self.multi.remove(k);
                        }
                        None => self.multi.push(id),
                    }
                    match self.multi.len() {
                        0 => self.selected = None,
                        1 => {
                            let only = self.multi[0];
                            self.multi.clear();
                            self.select_quiet(Selection::Comp(only));
                        }
                        _ => {
                            self.selected = None;
                        }
                    }
                    // adding to or taking from the selection is quiet too
                    self.props_decided = true;
                } else {
                    // right-click inside a multiple selection keeps it (its menu groups the components)
                    if !(resp.secondary_clicked() && self.multi.contains(&id)) {
                        self.multi.clear();
                    }
                    let open = open_props && !(resp.secondary_clicked() && self.multi.len() >= 2);
                    self.select_click(Selection::Comp(id), open);
                }
            } else if let Some(i) = hit_note(p) {
                self.select_click(Selection::Note(i), open_props);
            } else if let Some((ci, k)) = hit_ctrl(p) {
                self.select_click(Selection::Conn(ci), open_props);
                // a double-click has just removed the point under the pointer
                self.bend = Some((ci, k)).filter(|_| !resp.double_clicked());
            } else if let Some((i, seg, t)) = hit_conn(p) {
                self.select_click(Selection::Conn(i), open_props);
                if resp.secondary_clicked()
                    && let Some(cp) = paths.get(i).and_then(|x| x.as_ref())
                    && seg + 1 < cp.canvas.len()
                {
                    let proj = cp.canvas[seg] + (cp.canvas[seg + 1] - cp.canvas[seg]) * t;
                    self.ctx_seg = Some((i, seg, proj));
                }
            } else if resp.clicked() {
                self.selected = None;
                self.multi.clear();
                self.message = None;
                if !self.props_pinned {
                    self.props_open = false;
                    self.show_info = false;
                }
                self.pick = None;
            }
        }
        if resp.hovered() {
            let (scroll, zd) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            let z = if zd != 1.0 {
                zd
            } else if ui.input(|i| i.modifiers.command) {
                (scroll.y * 0.003).exp()
            } else {
                1.0
            };
            if z != 1.0 {
                if let Some(p) = pointer {
                    let before = self.to_canvas(origin, p);
                    self.zoom = (self.zoom * z).clamp(0.25, 3.0);
                    let after = self.to_screen(origin, before);
                    self.pan += p - after;
                    self.clamp_pan(project, rect);
                }
            } else if scroll != Vec2::ZERO {
                self.pan += scroll;
                self.clamp_pan(project, rect);
            }
        }
        let kb_free = !ui.ctx().egui_wants_keyboard_input()
            && !egui::Popup::is_any_open(ui.ctx())
            && !super::detach::blocks_shortcuts(ui.ctx())
            && self.pending.is_none();
        let has_sel_or_mode = self.selected.is_some()
            || !self.multi.is_empty()
            || self.placing.is_some()
            || self.placing_sub.is_some()
            || self.edit_conn
            || self.pick.is_some();
        if kb_free && (resp.hovered() || has_sel_or_mode) && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.message = None;
            if self.pick.is_some() {
                self.pick = None;
            } else if self.edit_conn {
                self.edit_conn = false;
                self.bend = None;
                self.ctx_seg = None;
            } else {
                self.placing = None;
                self.placing_sub = None;
                self.selected = None;
                self.multi.clear();
            }
        }
        let del = kb_free && ui.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace));
        // removals shift the connection indices used by the geometry above: applied after drawing
        let mut delete_bend = None;
        let mut delete = false;
        let mut disconnect = None;
        if del && (resp.hovered() || self.selected.is_some() || !self.multi.is_empty()) {
            delete_bend = self.selected_bend_in(project, &paths);
            delete = delete_bend.is_none();
        }
        let key = |letter: &str| format!("{}{letter}", super::viewkit::cmd_key());
        resp.context_menu(|ui| match self.selected.clone() {
            Some(Selection::Comp(id)) => {
                if self.multi.len() >= 2 && self.multi.contains(&id) {
                    let group = format!("Create sub-assembly from the {} selected components", self.multi.len());
                    if ui
                        .add(egui::Button::new(group).shortcut_text(format!("{}G", super::viewkit::cmd_key())))
                        .on_hover_text(
                            "Group them into one block; the connections that leave the group become its interfaces",
                        )
                        .clicked()
                    {
                        action = Some(Action::Group(self.multi.clone()));
                        ui.close();
                    }
                    ui.separator();
                }
                if ui.button("Properties").clicked() {
                    self.props_open = true;
                    self.props_clicked = true;
                    ui.close();
                }
                ui.separator();
                if project.comp(id).is_some_and(|c| c.sub.is_some()) {
                    if ui
                        .button("Enter sub-assembly")
                        .on_hover_text("Edit the inside (double-click the block)")
                        .clicked()
                    {
                        action = Some(Action::Enter(id));
                        ui.close();
                    }
                    if ui.button("Explode (ungroup)").on_hover_text("Replace the block by its components").clicked() {
                        action = Some(Action::Explode(id));
                        ui.close();
                    }
                    if ui
                        .button("Save to the library")
                        .on_hover_text("Store this sub-assembly in your library to insert it into other models")
                        .clicked()
                    {
                        action = Some(Action::SaveLibrary(id));
                        ui.close();
                    }
                    if ui.button("Save to a file…").clicked() {
                        action = Some(Action::SaveFile(id));
                        ui.close();
                    }
                    ui.separator();
                }
                let multi_sel = self.multi.len() >= 2 && self.multi.contains(&id);
                let n_sel = if multi_sel { self.multi.len() } else { 1 };
                let copy_lbl = if n_sel > 1 { format!("Copy ({n_sel})") } else { "Copy".into() };
                if ui.add(egui::Button::new(copy_lbl).shortcut_text(key("C"))).clicked() {
                    if let Some(clip) = self.copy_selected(project) {
                        let n = clip.components.len();
                        *clipboard = Some(clip);
                        self.info =
                            Some(if n == 1 { "Copied 1 component".into() } else { format!("Copied {n} components") });
                    }
                    ui.close();
                }
                if clipboard.is_some() && ui.add(egui::Button::new("Paste").shortcut_text(key("V"))).clicked() {
                    action = Some(Action::Paste(None));
                    ui.close();
                }
                let dup_lbl = if n_sel > 1 { format!("Duplicate ({n_sel})") } else { "Duplicate".into() };
                if ui.add(egui::Button::new(dup_lbl).shortcut_text(key("D"))).clicked() {
                    action = Some(Action::Duplicate);
                    ui.close();
                }
                if project.comp(id).map(|c| !c.interface_places.is_empty()).unwrap_or(false)
                    && ui.button("Reset interface positions").clicked()
                {
                    if let Some(c) = project.comp_mut(id) {
                        c.interface_places.clear();
                        changed = true;
                    }
                    ui.close();
                }
                if ui
                    .button("Set image…")
                    .on_hover_text("PNG or JPEG shown in the box (embedded in the model)")
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new().add_filter("Image", &["png", "jpg", "jpeg"]).pick_file()
                    {
                        match std::fs::read(&path) {
                            Ok(bytes) if image::load_from_memory(&bytes).is_ok() => {
                                if let Some(c) = project.comp_mut(id) {
                                    c.image = Some(omp::model::base64_encode(&bytes));
                                    changed = true;
                                }
                            }
                            Ok(_) => self.message = Some("not a PNG / JPEG image".into()),
                            Err(e) => self.message = Some(format!("cannot read the image: {e}")),
                        }
                    }
                    ui.close();
                }
                if project.comp(id).map(|c| c.image.is_some()).unwrap_or(false) && ui.button("Remove image").clicked() {
                    if let Some(c) = project.comp_mut(id) {
                        c.image = None;
                        changed = true;
                    }
                    ui.close();
                }
                if project.comp(id).map(|c| c.size.is_some()).unwrap_or(false) && ui.button("Reset size").clicked() {
                    if let Some(c) = project.comp_mut(id) {
                        c.size = None;
                        changed = true;
                    }
                    ui.close();
                }
                if ui.button("Disconnect all interfaces").clicked() {
                    disconnect = Some(id);
                    ui.close();
                }
                if ui.add(egui::Button::new("Delete").shortcut_text(DELETE_KEY)).clicked() {
                    delete = true;
                    ui.close();
                }
            }
            Some(Selection::Conn(i)) => {
                if self.edit_conn {
                    if let Some(b) = self.selected_bend_in(project, &paths)
                        && b.0 == i
                        && ui.button("Delete control point").clicked()
                    {
                        delete_bend = Some(b);
                        ui.close();
                    }
                    if let Some((ci, seg, proj)) = self.ctx_seg
                        && ci == i
                    {
                        let is_free = project.connections.get(i).is_some_and(|c| c.is_seg_free(seg));
                        let toggle_lbl = if is_free {
                            "Snap segment to horizontal/vertical"
                        } else {
                            "Allow non-orthogonal (free angle)"
                        };
                        if ui.button(toggle_lbl).clicked() {
                            if let (Some(c), Some(cp)) =
                                (project.connections.get_mut(i), paths.get(i).and_then(|x| x.as_ref()))
                            {
                                materialize_virtual(c, cp);
                                if is_free {
                                    if let (Some(&pa), Some(&pb)) = (cp.canvas.first(), cp.canvas.last()) {
                                        snap_segment_orthogonal(c, seg, pa, pb);
                                    }
                                } else {
                                    c.set_seg_free(seg, true);
                                }
                                self.ctx_seg = None;
                                changed = true;
                            }
                            ui.close();
                        }
                        if ui.button("Add control point here").clicked() {
                            if let (Some(c), Some(cp)) =
                                (project.connections.get_mut(i), paths.get(i).and_then(|x| x.as_ref()))
                                && seg + 1 < cp.canvas.len()
                            {
                                materialize_virtual(c, cp);
                                let w0 = cp.canvas[seg];
                                let w1 = cp.canvas[seg + 1];
                                let pt = if c.is_seg_free(seg) {
                                    [(proj.x / 5.0).round() * 5.0, (proj.y / 5.0).round() * 5.0]
                                } else if is_seg_horiz_pts(w0, w1, cp.sa) {
                                    [(proj.x / 5.0).round() * 5.0, w0.y]
                                } else {
                                    [w0.x, (proj.y / 5.0).round() * 5.0]
                                };
                                let idx = seg.min(c.pts.len());
                                c.insert_pt(idx, pt);
                                self.bend = Some((i, idx));
                                self.ctx_seg = None;
                                changed = true;
                            }
                            ui.close();
                        }
                        ui.separator();
                    }
                    if ui.button("Reset connection to right-angle").clicked() {
                        if let Some(c) = project.connections.get_mut(i) {
                            c.pts.clear();
                            c.free_segs.clear();
                            self.bend = None;
                            self.ctx_seg = None;
                            changed = true;
                        }
                        ui.close();
                    }
                    if ui.add(egui::Button::new("Delete connection").shortcut_text(DELETE_KEY)).clicked() {
                        delete = true;
                        ui.close();
                    }
                } else {
                    if project.connections.get(i).is_some_and(|c| !c.pts.is_empty() || !c.free_segs.is_empty())
                        && ui.button("Reset connection to right-angle").clicked()
                    {
                        if let Some(c) = project.connections.get_mut(i) {
                            c.pts.clear();
                            c.free_segs.clear();
                            changed = true;
                        }
                        ui.close();
                    }
                    if ui.add(egui::Button::new("Delete connection").shortcut_text(DELETE_KEY)).clicked() {
                        delete = true;
                        ui.close();
                    }
                }
            }
            Some(Selection::Note(_)) => {
                if ui.add(egui::Button::new("Delete").shortcut_text(DELETE_KEY)).clicked() {
                    delete = true;
                    ui.close();
                }
            }
            None => {
                if self.multi.len() >= 2 {
                    let group = format!("Create sub-assembly from the {} selected components", self.multi.len());
                    if ui
                        .add(egui::Button::new(group).shortcut_text(format!("{}G", super::viewkit::cmd_key())))
                        .clicked()
                    {
                        action = Some(Action::Group(self.multi.clone()));
                        ui.close();
                    }
                    let copy_lbl = format!("Copy ({})", self.multi.len());
                    if ui.add(egui::Button::new(copy_lbl).shortcut_text(key("C"))).clicked() {
                        if let Some(clip) = self.copy_selected(project) {
                            let n = clip.components.len();
                            *clipboard = Some(clip);
                            self.info = Some(format!("Copied {n} components"));
                        }
                        ui.close();
                    }
                    let dup_lbl = format!("Duplicate ({})", self.multi.len());
                    if ui.add(egui::Button::new(dup_lbl).shortcut_text(key("D"))).clicked() {
                        action = Some(Action::Duplicate);
                        ui.close();
                    }
                    ui.separator();
                }
                if clipboard.is_some() && ui.add(egui::Button::new("Paste here").shortcut_text(key("V"))).clicked() {
                    let cp = self.ctx_pos.unwrap_or_else(|| {
                        let p = ui.ctx().input(|i| i.pointer.interact_pos()).unwrap_or(rect.center());
                        self.to_canvas(origin, p)
                    });
                    action = Some(Action::Paste(Some([cp.x, cp.y])));
                    ui.close();
                }
                if ui.button("Add text note").clicked() {
                    let cp = self.ctx_pos.unwrap_or_else(|| {
                        let p = ui.ctx().input(|i| i.pointer.interact_pos()).unwrap_or(rect.center());
                        self.to_canvas(origin, p)
                    });
                    project.notes.push(omp::model::Note { pos: [cp.x, cp.y], text: "note".into() });
                    self.selected = Some(Selection::Note(project.notes.len() - 1));
                    changed = true;
                    ui.close();
                }
                if ui.add(egui::Button::new("Fit").shortcut_text("F")).clicked() {
                    self.fit_request = true;
                    ui.close();
                }
            }
        });

        // ---------------------------------------------------------------- drawing
        let query_lc = self.search.trim().to_lowercase();
        let search_active = !query_lc.is_empty();
        let matched_ids: std::collections::HashSet<u32> = if search_active {
            project.components.iter().filter(|c| comp_matches_search(c, project, &query_lc)).map(|c| c.id).collect()
        } else {
            Default::default()
        };

        let bad_conn: Vec<usize> = issues.iter().filter(|i| i.error).filter_map(|i| i.conn).collect();
        let hover_ctrl =
            pointer.and_then(|p| if hit_interface(p).is_none() && hit_comp(p).is_none() { hit_ctrl(p) } else { None });
        let hover_seg = pointer.and_then(|p| {
            if hit_interface(p).is_none() && hit_comp(p).is_none() && hover_ctrl.is_none() { hit_conn(p) } else { None }
        });
        let hover_conn = hover_ctrl.map(|x| x.0).or_else(|| hover_seg.map(|x| x.0));
        // cursor hints for active drags or segment/handle/wiring-border hover
        let mut hover_wire_edge: Option<u32> = None;
        match &self.drag {
            Drag::Seg { horizontal, .. } => {
                ui.ctx().set_cursor_icon(if *horizontal {
                    egui::CursorIcon::ResizeVertical
                } else {
                    egui::CursorIcon::ResizeHorizontal
                });
            }
            Drag::Ctrl { .. } | Drag::InsertCtrl { .. } => {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            }
            Drag::Wire(_, _) | Drag::WireComp(_, _) => {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            }
            Drag::None => {
                if let Some(p) = pointer {
                    if hit_interface(p).is_some() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                    } else if !self.edit_conn
                        && hit_corner(p).is_none()
                        && let Some(eid) = hit_edge(p)
                    {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                        hover_wire_edge = Some(eid);
                    } else if self.edit_conn {
                        if hover_ctrl.is_some() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                        } else if hover_seg.is_some() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        } else if hit_comp(p).is_some() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                        }
                    } else if let Some((ci, seg, _)) = hover_seg
                        && project.connections.get(ci).is_some_and(|c| !c.is_seg_free(seg))
                        && let Some(cp) = paths.get(ci).and_then(|x| x.as_ref())
                        && seg + 1 < cp.canvas.len()
                    {
                        let fallback = if seg == 0 { cp.sa } else { cp.sb };
                        let horiz = is_seg_horiz_pts(cp.canvas[seg], cp.canvas[seg + 1], fallback);
                        ui.ctx().set_cursor_icon(if horiz {
                            egui::CursorIcon::ResizeVertical
                        } else {
                            egui::CursorIcon::ResizeHorizontal
                        });
                    }
                }
            }
            _ => {}
        }
        let free_accent = super::theme::ctx_caution(dark);
        let active_drag_seg = match &self.drag {
            Drag::Seg { ci, seg, pts_pair, .. } => Some((*ci, pts_pair.map(|(a, _)| a + 1).unwrap_or(*seg))),
            _ => None,
        };
        // Midpoint badges for import-only wires (painted after all wires/boxes so they remain legible)
        // (midpoint, wire color, dimmed, connection index, hover tooltip text)
        let mut import_badges: Vec<(Pos2, Color32, bool, usize, String)> = Vec::new();
        let mut import_hover_tip: Option<(Pos2, String)> = None;
        for (i, c) in paths.iter().enumerate() {
            let Some(cp) = c else { continue };
            let pts = &cp.screen;
            let dom = cp.domain;
            let sel = self.selected == Some(Selection::Conn(i));
            let conn = &project.connections[i];
            let import_only = omp::validate::is_import_only_connection(project, conn);
            let a_match = !search_active || matched_ids.contains(&conn.a.comp);
            let b_match = !search_active || matched_ids.contains(&conn.b.comp);
            let (conn_dim_t, width_scale) = if !search_active || sel || (a_match && b_match) {
                (0.0_f32, 1.0_f32)
            } else if a_match || b_match {
                (0.50_f32, 0.85_f32)
            } else {
                (0.80_f32, 0.65_f32)
            };
            let w = if sel { 3.5 } else { 2.2 * width_scale } * self.zoom.sqrt();
            let base_col = if bad_conn.contains(&i) {
                super::theme::error(dark)
            } else if sel {
                super::theme::accent(dark)
            } else {
                super::theme::domain_color(dom, dark)
            };
            let col = if conn_dim_t > 0.0 { dim_color(base_col, bg, conn_dim_t) } else { base_col };
            let dash_len = (7.5 * self.zoom.sqrt()).max(4.5);
            let gap_len = (4.5 * self.zoom.sqrt()).max(3.0);
            // 6 px canvas-colored crossing under-stroke separates crossing wires cleanly
            let under_w = (6.0 * self.zoom.sqrt()).max(w + 3.0);
            paint_wire_understroke(&painter, pts, under_w, bg, self.zoom);
            if import_only {
                paint_dashed_polyline(&painter, pts, Stroke::new(w, col), dash_len, gap_len);
                let na = project.comp(conn.a.comp).map(|c| c.name.as_str()).unwrap_or("?");
                let nb = project.comp(conn.b.comp).map(|c| c.name.as_str()).unwrap_or("?");
                let tip_txt = format!(
                    "Imports values ({na} : {} ↔ {nb} : {})\nParameters, geometry, or boundary values are read once before running standalone (no live step-by-step exchange).",
                    conn.a.interface, conn.b.interface
                );
                if hover_conn == Some(i)
                    && matches!(self.drag, Drag::None)
                    && let Some(pp) = pointer
                {
                    import_hover_tip = Some((pp, tip_txt.clone()));
                }
                if let Some((mid, total_len)) = polyline_midpoint(pts)
                    && (total_len >= 38.0 || sel || hover_conn == Some(i))
                {
                    import_badges.push((mid, col, conn_dim_t > 0.0, i, tip_txt));
                }
            } else {
                painter.add(egui::Shape::line(pts.clone(), Stroke::new(w, col)));
            }
            // subtle hover highlight on draggable orthogonal segment in default mode
            if !self.edit_conn {
                let hl_seg = active_drag_seg
                    .filter(|(ci, _)| *ci == i)
                    .map(|(_, s)| s)
                    .or_else(|| hover_seg.filter(|(ci, s, _)| *ci == i && !conn.is_seg_free(*s)).map(|(_, s, _)| s));
                if let Some(s) = hl_seg
                    && s + 1 < pts.len()
                {
                    if import_only {
                        paint_dashed_seg(&painter, pts[s], pts[s + 1], Stroke::new(w + 1.4, col), dash_len, gap_len);
                    } else {
                        painter.line_segment([pts[s], pts[s + 1]], Stroke::new(w + 1.4, col));
                    }
                }
            }
            // Edit Connections mode visual cues: free-angle segment badges + control-point handles
            if self.edit_conn {
                // Free-angle segment indicators (subtle dashed overlay on hover/select + diamond midpoint badge)
                for &s in &conn.free_segs {
                    if s + 1 < pts.len() {
                        let seg_hov = hover_seg.is_some_and(|(ci, hs, _)| ci == i && hs == s);
                        if sel || seg_hov {
                            paint_dashed_seg(
                                &painter,
                                pts[s],
                                pts[s + 1],
                                Stroke::new((w * 0.75).max(1.5), free_accent),
                                6.0,
                                4.0,
                            );
                        }
                        let mid = pts[s] + (pts[s + 1] - pts[s]) * 0.5;
                        let rad = if seg_hov || sel { 4.8 } else { 3.6 };
                        paint_diamond(&painter, mid, rad, free_accent, Stroke::new(1.0, bg));
                    }
                }
                if sel || hover_conn == Some(i) {
                    // Hover preview dot on a segment indicating drag/double-click to insert a control point
                    if let Some((ci, hs, t)) = hover_seg
                        && ci == i
                        && hs + 1 < pts.len()
                    {
                        let p_ins = pts[hs] + (pts[hs + 1] - pts[hs]) * t;
                        painter.circle_filled(p_ins, 4.0, bg);
                        painter.circle_stroke(p_ins, 4.0, Stroke::new(1.5, col));
                    }
                    let bend = self.selected_bend_in(project, &paths);
                    for (k, p) in pts[1..pts.len() - 1].iter().enumerate() {
                        let picked = bend == Some((i, k));
                        let adj_free = !cp.is_virtual && (conn.is_seg_free(k) || conn.is_seg_free(k + 1));
                        if adj_free {
                            let rad = if picked { 6.5 } else { 4.8 };
                            let fill = if picked { super::theme::panel_fill(dark) } else { free_accent };
                            let edge = if picked { super::theme::accent(dark) } else { bg };
                            paint_diamond(&painter, *p, rad, fill, Stroke::new(if picked { 2.0 } else { 1.2 }, edge));
                        } else {
                            let sz = if picked { 10.0 } else { 7.5 };
                            let r = Rect::from_center_size(*p, Vec2::splat(sz));
                            let fill = if picked {
                                super::theme::panel_fill(dark)
                            } else if cp.is_virtual {
                                bg
                            } else {
                                col
                            };
                            let edge = if picked {
                                super::theme::accent(dark)
                            } else if cp.is_virtual {
                                col
                            } else {
                                bg
                            };
                            painter.rect_filled(r, 1.0, fill);
                            painter.rect_stroke(
                                r,
                                1.0,
                                Stroke::new(if picked || cp.is_virtual { 1.8 } else { 1.0 }, edge),
                                StrokeKind::Inside,
                            );
                        }
                    }
                }
            }
        }
        // signal links of PID controllers (no interfaces: the measured channel and the driven input are named in the
        // attributes): thin dashed arrows plant -> controller and controller -> plant, under the boxes
        {
            let sig_col = super::theme::domain_color(Domain::Signal, dark);
            for (a, b) in signal_links(project) {
                let (Some(ra), Some(rb)) = (
                    comp_rects.iter().find(|x| x.0 == a).map(|x| x.1),
                    comp_rects.iter().find(|x| x.0 == b).map(|x| x.1),
                ) else {
                    continue;
                };
                let col = if search_active && !(matched_ids.contains(&a) && matched_ids.contains(&b)) {
                    dim_color(sig_col, bg, 0.78)
                } else {
                    sig_col
                };
                paint_signal_link(&painter, ra, rb, col, self.zoom);
            }
        }
        // named rigid-body links (MPM, VBD, peridynamics, hydroelastic): dashed tinted lines with
        // a subtle "named link" badge so users can visually see attribute-referenced body couplings
        {
            let link_col = super::theme::domain_color(Domain::Mech, dark).gamma_multiply(0.78);
            for (a, b, label) in omp::mpm::named_body_links(project) {
                let (Some(ra), Some(rb)) = (
                    comp_rects.iter().find(|x| x.0 == a).map(|x| x.1),
                    comp_rects.iter().find(|x| x.0 == b).map(|x| x.1),
                ) else {
                    continue;
                };
                let col = if search_active && !(matched_ids.contains(&a) && matched_ids.contains(&b)) {
                    dim_color(link_col, bg, 0.78)
                } else {
                    link_col
                };
                paint_named_body_link(&painter, ra, rb, col, bg, self.zoom, &label);
            }
        }
        if let Drag::Wire(from, start) = &self.drag {
            if let Some(r) = comp_rects.iter().find(|(id, _)| *id == from.comp).map(|x| x.1)
                && pointer
                    .map(|p| {
                        r.expand(18.0 * self.zoom).contains(p)
                            && hit_interface(p).is_none()
                            && hit_comp(p).is_none_or(|c| c == from.comp)
                    })
                    .unwrap_or(false)
            {
                let cr = CornerRadius::same(super::theme::r_md().saturating_add(2));
                painter.rect_stroke(
                    r.expand(3.0),
                    cr,
                    Stroke::new(1.5, super::theme::accent(dark)),
                    StrokeKind::Outside,
                );
            }
            if let Some(p) = pointer {
                let dom = interfaces.iter().find(|x| x.0 == *from).map(|x| x.2).unwrap_or(Domain::Mech);
                painter.line_segment(
                    [*start, p],
                    Stroke::new(2.0, super::theme::domain_color(dom, dark).gamma_multiply(0.75)),
                );
            }
        }
        let (wiring_from, wiring_iface): (Option<u32>, Option<&str>) = match &self.drag {
            Drag::Wire(f, _) => (Some(f.comp), Some(f.interface.as_str())),
            Drag::WireComp(c, _) => (Some(*c), None),
            _ => (None, None),
        };
        let mut compat_comps: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut compat_ports: std::collections::HashSet<InterfaceRef> = std::collections::HashSet::new();
        let mut wire_mismatch_tip: Option<(Pos2, String)> = None;
        if let Some(src_id) = wiring_from {
            for c in &project.components {
                if c.id == src_id {
                    // Sibling distinct Electrical interfaces on the same component are valid targets.
                    if let Some(fi) = wiring_iface {
                        let pairs = omp::validate::interface_pairs(project, src_id, Some(fi), c.id, None);
                        for (_, tgt_if) in pairs {
                            if tgt_if != fi {
                                compat_ports.insert(InterfaceRef { comp: c.id, interface: tgt_if });
                            }
                        }
                    }
                    continue;
                }
                let pairs = omp::validate::interface_pairs(project, src_id, wiring_iface, c.id, None);
                if !pairs.is_empty() {
                    compat_comps.insert(c.id);
                    for (_, tgt_if) in pairs {
                        compat_ports.insert(InterfaceRef { comp: c.id, interface: tgt_if });
                    }
                }
            }
        }
        if let Drag::WireComp(_, start) = &self.drag
            && let Some(p) = pointer
        {
            painter.line_segment([*start, p], Stroke::new(2.0, super::theme::accent(dark)));
        }
        // target box / port feedback of a connection being drawn
        if let (Some(from), Some(p)) = (wiring_from, pointer) {
            if let Some(i) = hit_interface(p) {
                let tgt = &interfaces[i].0;
                let same_port = tgt.comp == from && wiring_iface == Some(tgt.interface.as_str());
                if !same_port && !compat_ports.contains(tgt) {
                    let doms = mismatch_description(project, from, wiring_iface, tgt.comp, Some(&tgt.interface));
                    wire_mismatch_tip = Some((p, format!("Incompatible: {doms}")));
                }
            }
            if let Some((tid, r)) =
                hit_comp(p).filter(|c| *c != from).and_then(|c| comp_rects.iter().find(|x| x.0 == c)).copied()
            {
                let ok = compat_comps.contains(&tid);
                let col = if ok { super::theme::success(dark) } else { super::theme::error(dark).gamma_multiply(0.75) };
                painter.rect_stroke(
                    r.expand(3.0),
                    CornerRadius::same(super::theme::r_md().saturating_add(2)),
                    Stroke::new(2.0, col),
                    StrokeKind::Outside,
                );
                if !ok && wire_mismatch_tip.is_none() {
                    let doms = mismatch_description(project, from, wiring_iface, tid, None);
                    wire_mismatch_tip = Some((p, format!("Incompatible: {doms}")));
                }
            }
        }
        // component picked in edit-connections mode
        if let Some(r) = self.pick.and_then(|c| comp_rects.iter().find(|x| x.0 == c)).map(|x| x.1) {
            painter.rect_stroke(
                r.expand(4.0),
                CornerRadius::same(super::theme::r_md().saturating_add(3)),
                Stroke::new(2.5, super::theme::success(dark)),
                StrokeKind::Outside,
            );
            if let Some(p) = pointer.filter(|p| !r.contains(*p)) {
                painter
                    .line_segment([r.center(), p], Stroke::new(1.5, super::theme::success(dark).gamma_multiply(0.6)));
            }
        }
        let fs = (12.0 * self.zoom).clamp(super::theme::FONT_MIN, 18.0);
        let mut issue_tip: Option<(Rect, Vec<(bool, String)>, bool)> = None;
        let mut legend_items: Vec<(&'static str, Color32)> = Vec::new();
        // component name labels are collected here and painted AFTER all connection lines and interface dots
        // so component names are never obscured by bottom-edge dots or outgoing wires
        let mut comp_labels: Vec<(Rect, std::sync::Arc<egui::Galley>, Color32)> = Vec::new();
        // RLT overlay: visible min/max in display units and deferred value badges painted over wires/dots
        let rlt_active = self.rlt_overlay && self.rlt_has_results;
        let mut rlt_vis_lo = f64::INFINITY;
        let mut rlt_vis_hi = f64::NEG_INFINITY;
        let mut rlt_vis_unit: Option<String> = None;
        let mut rlt_vis_unit_mixed = false;
        let mut rlt_matched_count = 0usize;
        if rlt_active {
            for c in &project.components {
                if let Some(rv) = self.rlt_values.get(&c.name) {
                    let usel = super::viewkit::UnitSel::get(ui.ctx(), &rv.unit);
                    let v = usel.v(rv.value);
                    if v.is_finite() {
                        rlt_vis_lo = rlt_vis_lo.min(v);
                        rlt_vis_hi = rlt_vis_hi.max(v);
                        rlt_matched_count += 1;
                        match &rlt_vis_unit {
                            None => rlt_vis_unit = Some(usel.shown),
                            Some(u) if u != &usel.shown => rlt_vis_unit_mixed = true,
                            _ => {}
                        }
                    }
                }
            }
        }
        let rlt_scale = if rlt_vis_lo.is_finite() && rlt_vis_hi.is_finite() {
            Some((rlt_vis_lo, rlt_vis_hi))
        } else {
            self.rlt_range
        };
        let node_style = super::theme::prefs().map_node;
        // box edges that a wire leaves from, so names are placed clear of the wires
        let mut wired_edges: HashMap<u32, [bool; 4]> = HashMap::new();
        let connected: std::collections::HashSet<&InterfaceRef> =
            project.connections.iter().flat_map(|c| [&c.a, &c.b]).collect();
        for (pr, _, _, _, dir) in &interfaces {
            if connected.contains(pr) {
                let side = if dir.y > 0.5 {
                    0
                } else if dir.y < -0.5 {
                    1
                } else if dir.x > 0.0 {
                    2
                } else {
                    3
                };
                wired_edges.entry(pr.comp).or_default()[side] = true;
            }
        }
        let card_r = super::theme::r_md();
        let chip_r = super::theme::r_sm();
        let panel_col = super::theme::panel_fill(dark);
        let border_def = super::theme::border_default(dark);
        let base_shadow = super::theme::shadow_ctl(dark).color;
        // (anchor pos right-bottom, badge text, badge color, dimmed, hover tooltip text)
        let mut rlt_badges: Vec<(Pos2, String, Color32, bool, String)> = Vec::new();
        for c in &project.components {
            let def = library::def(&c.kind);
            // a subassembly block has its own colour and legend label
            let (base_dc, _tag, legend_lbl) = match (&c.sub, def) {
                (Some(_), _) => (super::theme::subassembly(dark), "SUBASSEMBLY", "Sub-assembly"),
                (None, Some(d)) => comp_color_and_tag(self.color_mode, c, d, project, issues, dark),
                (None, None) => continue,
            };
            if !legend_items.iter().any(|(l, _)| *l == legend_lbl) {
                legend_items.push((legend_lbl, base_dc));
            }
            let r =
                Rect::from_center_size(self.to_screen(origin, Pos2::new(c.pos[0], c.pos[1])), comp_size(c) * self.zoom);
            let sel = self.selected == Some(Selection::Comp(c.id)) || self.multi.contains(&c.id);
            let is_match = !search_active || matched_ids.contains(&c.id);
            let wire_dim = wiring_from.is_some_and(|src| c.id != src && !compat_comps.contains(&c.id));
            let dimmed = (search_active && !is_match) || wire_dim;
            let search_hl = search_active && is_match;
            let rlt_hit = if rlt_active {
                self.rlt_values.get(&c.name).and_then(|rv| {
                    let usel = super::viewkit::UnitSel::get(ui.ctx(), &rv.unit);
                    let v = usel.v(rv.value);
                    if !v.is_finite() {
                        return None;
                    }
                    let t = match rlt_scale {
                        Some((lo, hi)) if (hi - lo).abs() > 1e-12 => ((v - lo) / (hi - lo)).clamp(0.0, 1.0) as f32,
                        _ => 0.5,
                    };
                    Some((v, usel.shown, rv.channel.clone(), rlt_colormap(t)))
                })
            } else {
                None
            };
            let style_fill = match node_style {
                super::theme::MapNodeStyle::Band | super::theme::MapNodeStyle::Outline => panel_col,
                super::theme::MapNodeStyle::Tile => {
                    super::viewkit::mix(panel_col, base_dc, if dark { 0.14 } else { 0.09 })
                }
            };
            let tinted_fill = match &rlt_hit {
                Some((_, _, _, rcol)) => super::viewkit::mix(style_fill, *rcol, if dark { 0.22 } else { 0.16 }),
                None => style_fill,
            };
            let fill = if dimmed { dim_color(tinted_fill, bg, 0.74) } else { tinted_fill };
            let dc = if dimmed { dim_color(base_dc, bg, 0.76) } else { base_dc };
            let label_col = if dimmed { dim_color(text_col, bg, 0.76) } else { text_col };
            let sub_label_col = if dimmed {
                dim_color(super::theme::ink_secondary(dark), bg, 0.76)
            } else {
                super::theme::ink_secondary(dark)
            };
            let shadow_col = Color32::from_rgba_unmultiplied(
                base_shadow.r(),
                base_shadow.g(),
                base_shadow.b(),
                if dimmed { base_shadow.a() / 3 } else { base_shadow.a() },
            );

            if search_hl {
                painter.rect_filled(
                    r.expand(5.0),
                    CornerRadius::same(card_r.saturating_add(3)),
                    super::theme::sel_bg(dark),
                );
            }
            if c.sub.is_some() {
                // stacked sheets behind the block
                for k in [2.0_f32, 1.0] {
                    let sr = r.translate(Vec2::new(4.0 * k, 4.0 * k));
                    painter.rect_filled(sr, CornerRadius::same(card_r), fill);
                    painter.rect_stroke(
                        sr,
                        CornerRadius::same(card_r),
                        Stroke::new(1.0, dc.gamma_multiply(0.6)),
                        StrokeKind::Outside,
                    );
                }
            }
            painter.rect_filled(r.translate(Vec2::new(0.0, 1.5)), CornerRadius::same(card_r), shadow_col);
            painter.rect_filled(r, CornerRadius::same(card_r), fill);
            let body = match node_style {
                super::theme::MapNodeStyle::Band => {
                    let band_h = (5.0 * self.zoom).clamp(3.5, 8.0).min(r.height() * 0.25);
                    let band = Rect::from_min_max(r.min, Pos2::new(r.max.x, r.min.y + band_h));
                    painter.rect_filled(band, CornerRadius { nw: card_r, ne: card_r, sw: 0, se: 0 }, dc);
                    Rect::from_min_max(
                        Pos2::new(r.left() + 4.0, band.bottom() + 2.0),
                        Pos2::new(r.right() - 4.0, r.bottom() - 4.0),
                    )
                }
                super::theme::MapNodeStyle::Tile | super::theme::MapNodeStyle::Outline => r.shrink(4.0),
            };
            match self.texture(ui.ctx(), c) {
                Some(tex) => {
                    // fit the image into the box, keeping its own aspect ratio
                    let ts = tex.size_vec2();
                    let k = (body.width() / ts.x).min(body.height() / ts.y);
                    let ir = Rect::from_center_size(body.center(), ts * k);
                    let tint = if dimmed { Color32::from_white_alpha(65) } else { Color32::WHITE };
                    painter.image(tex.id(), ir, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), tint);
                }
                None => {
                    if let Some(s) = &c.sub {
                        // definition name and interface count of the block, truncated cleanly inside `body`
                        let max_bw = (body.width() - 6.0).max(16.0);
                        let mut title_job = egui::text::LayoutJob::simple_singleline(
                            s.def.clone(),
                            super::theme::font_semibold((12.0 * self.zoom).clamp(super::theme::FONT_MIN, 18.0)),
                            dc,
                        );
                        title_job.wrap = egui::text::TextWrapping::truncate_at_width(max_bw);
                        let tg = painter.layout_job(title_job);
                        let iface_noun = if s.ports.len() == 1 { "interface" } else { "interfaces" };
                        let sub = format!(
                            "{} {iface_noun}{}",
                            s.ports.len(),
                            if c.params.is_empty() {
                                String::new()
                            } else {
                                format!(" · {}", super::viewkit::plural(c.params.len(), "parameter"))
                            }
                        );
                        let mut sub_job = egui::text::LayoutJob::simple_singleline(
                            sub,
                            FontId::proportional((10.5 * self.zoom).clamp(super::theme::FONT_MIN, 13.0)),
                            sub_label_col,
                        );
                        sub_job.wrap = egui::text::TextWrapping::truncate_at_width(max_bw);
                        let sg = painter.layout_job(sub_job);
                        let bp = painter.with_clip_rect(body);
                        let tc = body.center() + Vec2::new(0.0, -5.0 * self.zoom);
                        bp.galley(Pos2::new(tc.x - tg.size().x * 0.5, tc.y - tg.size().y * 0.5), tg, dc);
                        let sc = body.center() + Vec2::new(0.0, 9.0 * self.zoom);
                        bp.galley(Pos2::new(sc.x - sg.size().x * 0.5, sc.y - sg.size().y * 0.5), sg, sub_label_col);
                    } else if let Some(def) = def {
                        let base_body_h =
                            if node_style == super::theme::MapNodeStyle::Band { BOX_H - 9.0 } else { BOX_H - 8.0 };
                        let scale = (body.height() / base_body_h / self.zoom.max(1e-3))
                            .min(body.width() / (BOX_W - 8.0) / self.zoom.max(1e-3))
                            .clamp(0.6, 4.0);
                        let icon_side = (28.0 * self.zoom * scale).max(8.0);
                        let icon_rect = Rect::from_center_size(body.center(), Vec2::splat(icon_side));
                        match node_style {
                            super::theme::MapNodeStyle::Tile => {
                                super::icons::paint_duotone(&painter, icon_rect, super::icons::kind(def.kind), dc);
                            }
                            super::theme::MapNodeStyle::Band | super::theme::MapNodeStyle::Outline => {
                                super::icons::paint(&painter, icon_rect, super::icons::kind(def.kind), dc);
                            }
                        }
                    }
                }
            }
            let (stroke_w, stroke_col) = if sel {
                (2.0, super::theme::accent(dark))
            } else if hover_wire_edge == Some(c.id) || search_hl {
                (2.0, super::theme::accent(dark))
            } else if let Some((_, _, _, rcol)) = &rlt_hit {
                let rc = if dimmed { dim_color(*rcol, bg, 0.72) } else { *rcol };
                (2.0, rc)
            } else {
                match node_style {
                    super::theme::MapNodeStyle::Band => {
                        let bc = if dimmed { dim_color(border_def, bg, 0.72) } else { border_def };
                        (1.0, bc)
                    }
                    super::theme::MapNodeStyle::Tile => {
                        let bc = super::viewkit::mix(border_def, dc, if dark { 0.35 } else { 0.28 });
                        (1.0, if dimmed { dim_color(bc, bg, 0.72) } else { bc })
                    }
                    super::theme::MapNodeStyle::Outline => (1.5, dc),
                }
            };
            painter.rect_stroke(r, CornerRadius::same(card_r), Stroke::new(stroke_w, stroke_col), StrokeKind::Outside);
            if sel {
                painter.rect_stroke(
                    r.expand(2.5),
                    CornerRadius::same(card_r.saturating_add(2)),
                    Stroke::new(2.0, super::theme::sel_line(dark)),
                    StrokeKind::Outside,
                );
            }
            // resize handle (selected box or hovered corner)
            let corner_hover = pointer.map(|p| r.right_bottom().distance(p) < 9.0).unwrap_or(false);
            if sel || corner_hover {
                let q = r.right_bottom();
                for k in [4.0, 8.0] {
                    painter.line_segment([q + Vec2::new(-k, -2.0), q + Vec2::new(-2.0, -k)], Stroke::new(1.2, dc));
                }
                if corner_hover {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeNwSe);
                }
            }
            // defer name painting until after interface dots so bottom-side dots never cover the label
            let name_galley = painter.layout_no_wrap(c.name.clone(), super::theme::font_medium(fs), label_col);
            let wired = wired_edges.get(&c.id).copied().unwrap_or_default();
            let name_rect = name_label_rect(r, name_galley.size(), wired);
            comp_labels.push((name_rect, name_galley, label_col));
            // validation badge
            let mine: Vec<&Issue> = issues.iter().filter(|i| i.comp == Some(c.id)).collect();
            let has_issue_badge = !mine.is_empty();
            if let Some((v, unit, ch_name, rcol)) = rlt_hit {
                let badge_txt = fmt_rlt_value(v, &unit);
                let x_shift = if has_issue_badge { -14.0 } else { 2.0 };
                let anchor = Pos2::new(r.right() + x_shift, r.top() - 3.0);
                let tip_txt = format!(
                    "{}\n{} ({}): {}",
                    c.name,
                    ch_name,
                    self.rlt_stat.name(),
                    super::viewkit::fmt_unit(v, &unit)
                );
                rlt_badges.push((anchor, badge_txt, rcol, dimmed, tip_txt));
            }
            if has_issue_badge {
                let err = mine.iter().any(|i| i.error);
                let base_col = if err { super::theme::error(dark) } else { super::theme::warn(dark) };
                let col = if dimmed { dim_color(base_col, bg, 0.74) } else { base_col };
                let badge_ink = if dimmed {
                    dim_color(super::theme::contrast_ink(base_col), bg, 0.72)
                } else {
                    super::theme::contrast_ink(base_col)
                };
                let bc = Pos2::new(r.right() - 2.0, r.top() + 2.0);
                painter.circle_filled(bc, 8.0, col);
                painter.text(bc, Align2::CENTER_CENTER, "!", FontId::proportional(12.0), badge_ink);
                if pointer.map(|p| p.distance(bc) < 10.0 || r.contains(p)).unwrap_or(false)
                    && matches!(self.drag, Drag::None)
                {
                    // painted last (over every box, line and interface) once all boxes are drawn
                    let t = mine.iter().map(|i| (i.error, i.msg.clone())).collect::<Vec<_>>();
                    issue_tip = Some((r, t, err));
                }
            }
        }
        if let (Drag::Band(s0), Some(p)) = (&self.drag, pointer) {
            let band = Rect::from_two_pos(*s0, p);
            painter.rect_filled(band, 0.0, super::theme::sel_box_fill_for(dark));
            painter.rect_stroke(
                band,
                0.0,
                Stroke::new(1.0, super::theme::sel_box_stroke_for(dark)),
                StrokeKind::Inside,
            );
        }
        // interfaces (interface name callouts are shown only on hover, active wire creation, or selection)
        let hovered_comp: Option<u32> = pointer.and_then(|p| {
            hit_comp(p).or_else(|| hit_edge(p)).or_else(|| hit_interface(p).map(|i| interfaces[i].0.comp))
        });
        let wiring_active = wiring_from.is_some() || self.pick.is_some();
        let sel_conn_ref = match self.selected {
            Some(Selection::Conn(ci)) => project.connections.get(ci),
            _ => None,
        };
        let hover_conn_ref = hover_conn.and_then(|ci| project.connections.get(ci));
        let mut hovered_interface: Option<String> = None;
        let mut iface_callouts: Vec<(Pos2, Vec2, String, Color32, bool)> = Vec::new();
        for (pr, p, dom, owner, dir) in &interfaces {
            let wire_dim = wiring_from.is_some_and(|src| pr.comp != src && !compat_ports.contains(pr));
            let iface_dim = (search_active && !matched_ids.contains(&pr.comp)) || wire_dim;
            let wire_ok = wiring_from.is_some() && compat_ports.contains(pr);
            let dom_col = super::theme::domain_color(*dom, dark);
            let col = if iface_dim { dim_color(dom_col, bg, 0.78) } else { dom_col };
            let is_con = connected.contains(pr);
            let iface_stroke = (1.5 * self.zoom).max(0.6);
            if wire_ok {
                let ok_col = super::theme::success(dark);
                painter.circle_stroke(
                    *p,
                    interface_r + 3.5 * self.zoom.max(0.5),
                    Stroke::new((1.8 * self.zoom).max(1.0), ok_col),
                );
            }
            if *owner {
                let r = Rect::from_center_size(*p, Vec2::splat(interface_r * 1.8));
                painter.rect_filled(r, (1.0 * self.zoom).max(0.5), if is_con { col } else { bg });
                painter.rect_stroke(r, (1.0 * self.zoom).max(0.5), Stroke::new(iface_stroke, col), StrokeKind::Inside);
            } else {
                painter.circle_filled(*p, interface_r, if is_con { col } else { bg });
                painter.circle_stroke(*p, interface_r, Stroke::new(iface_stroke, col));
            }
            let comp_sel = self.selected == Some(Selection::Comp(pr.comp)) || self.multi.contains(&pr.comp);
            let show_callout = self.zoom > 0.45
                && (hovered_comp == Some(pr.comp)
                    || comp_sel
                    || (wiring_active
                        && (wiring_from == Some(pr.comp)
                            || self.pick == Some(pr.comp)
                            || pointer.is_some_and(|pp| pp.distance(*p) < 160.0)))
                    || sel_conn_ref.is_some_and(|cn| &cn.a == pr || &cn.b == pr)
                    || hover_conn_ref.is_some_and(|cn| &cn.a == pr || &cn.b == pr));
            if show_callout {
                iface_callouts.push((*p, *dir, pr.interface.clone(), dom_col, iface_dim));
            }
            if let Some(pp) = pointer {
                if pp.distance(*p) < interface_hit && matches!(self.drag, Drag::None) {
                    painter.circle_stroke(
                        *p,
                        interface_r + 3.0 * self.zoom.max(0.5),
                        Stroke::new(iface_stroke, col.gamma_multiply(0.6)),
                    );
                }
                if pp.distance(*p) < interface_hit {
                    let cname = project.comp(pr.comp).map(|c| c.name.clone()).unwrap_or_default();
                    hovered_interface = Some(format!(
                        "{cname} : {}\n{} · {}",
                        pr.interface,
                        dom.name(),
                        if *owner { "owner interface (body / shaft / node set)" } else { "connector interface" }
                    ));
                }
            }
        }
        // component name labels painted after all lines and interface dots so they stay cleanly readable
        let label_pill_bg = Color32::from_rgba_unmultiplied(bg.r(), bg.g(), bg.b(), 228);
        for (name_rect, name_galley, label_col) in comp_labels {
            painter.rect_filled(name_rect.expand2(Vec2::new(4.0, 1.0)), CornerRadius::same(chip_r), label_pill_bg);
            painter.galley(name_rect.min, name_galley, label_col);
        }
        // On-demand interface callout pills (painted over dots and boxes for clarity)
        if !iface_callouts.is_empty() {
            let cfont = FontId::proportional((10.5 * self.zoom.sqrt()).clamp(super::theme::FONT_MIN, 12.0));
            let cfill = super::theme::popover_fill(dark);
            for (p, dir, label, dom_col, iface_dim) in iface_callouts {
                let tcol = if iface_dim { dim_color(text_col, bg, 0.72) } else { text_col };
                let g = painter.layout_no_wrap(label, cfont.clone(), tcol);
                let sz = g.size() + Vec2::new(8.0, 3.0);
                let gap = interface_r + 4.0;
                let pr = if dir.x < -0.5 {
                    Rect::from_min_size(Pos2::new(p.x - gap - sz.x, p.y - sz.y * 0.5), sz)
                } else if dir.x > 0.5 {
                    Rect::from_min_size(Pos2::new(p.x + gap, p.y - sz.y * 0.5), sz)
                } else if dir.y < -0.5 {
                    Rect::from_min_size(Pos2::new(p.x - sz.x * 0.5, p.y - gap - sz.y), sz)
                } else {
                    // Bottom edge: keep callout just inside the bottom edge so it never overlaps the name label below
                    Rect::from_min_size(Pos2::new(p.x - sz.x * 0.5, p.y - gap - sz.y + 1.0), sz)
                };
                let cstroke = super::viewkit::mix(border_def, dom_col, 0.45);
                painter.rect_filled(pr, CornerRadius::same(chip_r), cfill);
                painter.rect_stroke(pr, CornerRadius::same(chip_r), Stroke::new(1.0, cstroke), StrokeKind::Inside);
                painter.galley(pr.min + Vec2::new(4.0, 1.5), g, tcol);
            }
        }
        // Import-only wire midpoint badges ("imports values")
        if !import_badges.is_empty() {
            let badge_font = FontId::proportional((9.5 * self.zoom.sqrt()).clamp(super::theme::FONT_MIN, 11.5));
            let badge_bg = Color32::from_rgba_unmultiplied(bg.r(), bg.g(), bg.b(), 236);
            for (mid, wcol, bdim, ci, tip_txt) in import_badges {
                let active = self.selected == Some(Selection::Conn(ci)) || hover_conn == Some(ci);
                if self.zoom < 0.45 && !active {
                    continue;
                }
                let tcol = if bdim { dim_color(text_col, bg, 0.72) } else { text_col.gamma_multiply(0.85) };
                let g = painter.layout_no_wrap("imports values".to_string(), badge_font.clone(), tcol);
                let sz = g.size() + Vec2::new(8.0, 3.0);
                let pr = Rect::from_center_size(mid, sz);
                painter.rect_filled(pr, CornerRadius::same(4), badge_bg);
                painter.rect_stroke(pr, CornerRadius::same(4), Stroke::new(1.0, wcol.gamma_multiply(0.85)), StrokeKind::Inside);
                painter.galley(pr.min + Vec2::new(4.0, 1.5), g, tcol);
                if let Some(pp) = pointer
                    && matches!(self.drag, Drag::None)
                    && pr.contains(pp)
                {
                    import_hover_tip = Some((pp, tip_txt));
                }
            }
        }
        // RLT overlay value pills painted cleanly over boxes/wires
        let mut rlt_hover_tip: Option<(Pos2, String)> = None;
        if !rlt_badges.is_empty() {
            let bfont = FontId::proportional((11.0 * self.zoom.sqrt()).clamp(super::theme::FONT_MIN, 13.0));
            for (anchor, text, rcol, bdim, tip_txt) in rlt_badges {
                let col = if bdim { dim_color(rcol, bg, 0.72) } else { rcol };
                let tcol = if bdim { dim_color(rlt_contrast_text(rcol), bg, 0.65) } else { rlt_contrast_text(rcol) };
                let g = painter.layout_no_wrap(text, bfont.clone(), tcol);
                let sz = g.size() + Vec2::new(10.0, 3.0);
                let pr = Rect::from_min_size(Pos2::new(anchor.x - sz.x, anchor.y - sz.y), sz);
                painter.rect_filled(pr, CornerRadius::same(chip_r), col);
                painter.rect_stroke(pr, CornerRadius::same(chip_r), Stroke::new(1.0, bg), StrokeKind::Outside);
                painter.galley(pr.min + Vec2::new(5.0, 1.5), g, tcol);
                if let Some(pp) = pointer
                    && matches!(self.drag, Drag::None)
                    && pr.contains(pp)
                {
                    rlt_hover_tip = Some((pp, tip_txt));
                }
            }
        }
        for (i, n) in project.notes.iter().enumerate() {
            let s = self.to_screen(origin, Pos2::new(n.pos[0], n.pos[1]));
            let sel = self.selected == Some(Selection::Note(i));
            let note_dim = search_active && !sel && !n.text.to_lowercase().contains(&query_lc);
            let ncol = if sel {
                super::theme::iface_active(dark)
            } else if note_dim {
                dim_color(text_col, bg, 0.80)
            } else {
                text_col.gamma_multiply(0.75)
            };
            let galley = painter.layout(n.text.clone(), note_font.clone(), ncol, note_wrap);
            painter.galley(s, galley, ncol);
        }
        if let Some(t) = hovered_interface
            && let Some(p) = pointer
        {
            super::viewkit::tip(&painter, rect, p, &t, dark);
        } else if issue_tip.is_none()
            && rlt_hover_tip.is_none()
            && let Some((pp, tip_txt)) = import_hover_tip
        {
            super::viewkit::tip(&painter, rect, pp, &tip_txt, dark);
        }
        let mut placement_guides: Vec<SnapGuide> = Vec::new();
        if let Some(k) = dnd_hover
            && let Some(p) = pointer.filter(|p| rect.contains(*p))
        {
            let cp = self.to_canvas(origin, p);
            let center_s = if snap_active {
                let raw = Rect::from_center_size(cp, Vec2::new(BOX_W, BOX_H));
                let targets: Vec<Rect> = project.components.iter().map(comp_rect).collect();
                let (dx, dy, _, _, guides) = snap_move_rect(raw, &targets, snap_tol);
                placement_guides = guides;
                self.to_screen(origin, Pos2::new(cp.x + dx, cp.y + dy))
            } else {
                p
            };
            let r = Rect::from_center_size(center_s, Vec2::new(BOX_W, BOX_H) * self.zoom);
            let dnd_stroke = super::theme::sel_box_stroke_for(dark);
            painter.rect_filled(r, CornerRadius::same(card_r), super::theme::sel_box_fill_for(dark));
            painter.rect_stroke(r, CornerRadius::same(card_r), Stroke::new(1.5, dnd_stroke), StrokeKind::Inside);
            super::icons::paint(
                &painter,
                Rect::from_center_size(r.center(), Vec2::splat(27.0 * self.zoom)),
                super::icons::kind(k),
                dnd_stroke,
            );
        }
        if dnd_stdcell_hover.is_some()
            && dnd_hover.is_none()
            && let Some(p) = pointer.filter(|p| rect.contains(*p))
        {
            let cp = self.to_canvas(origin, p);
            let center_s = if snap_active {
                let raw = Rect::from_center_size(cp, Vec2::new(BOX_W, BOX_H));
                let targets: Vec<Rect> = project.components.iter().map(comp_rect).collect();
                let (dx, dy, _, _, guides) = snap_move_rect(raw, &targets, snap_tol);
                placement_guides = guides;
                self.to_screen(origin, Pos2::new(cp.x + dx, cp.y + dy))
            } else {
                p
            };
            let r = Rect::from_center_size(center_s, Vec2::new(BOX_W, BOX_H) * self.zoom);
            let dnd_stroke = super::theme::sel_box_stroke_for(dark);
            painter.rect_filled(r, CornerRadius::same(card_r), super::theme::sel_box_fill_for(dark));
            painter.rect_stroke(r, CornerRadius::same(card_r), Stroke::new(1.5, dnd_stroke), StrokeKind::Inside);
            super::icons::paint(
                &painter,
                Rect::from_center_size(r.center(), Vec2::splat(27.0 * self.zoom)),
                super::icons::physics(omp::library::Physics::Electric),
                dnd_stroke,
            );
        }
        if (self.placing.is_some() || self.placing_sub.is_some())
            && dnd_hover.is_none()
            && dnd_stdcell_hover.is_none()
            && let Some(p) = pointer.filter(|p| rect.contains(*p))
        {
            let cp = self.to_canvas(origin, p);
            let center_s = if snap_active {
                let raw = Rect::from_center_size(cp, Vec2::new(BOX_W, BOX_H));
                let targets: Vec<Rect> = project.components.iter().map(comp_rect).collect();
                let (dx, dy, _, _, guides) = snap_move_rect(raw, &targets, snap_tol);
                placement_guides = guides;
                self.to_screen(origin, Pos2::new(cp.x + dx, cp.y + dy))
            } else {
                p
            };
            painter.rect_stroke(
                Rect::from_center_size(center_s, Vec2::new(BOX_W, BOX_H) * self.zoom),
                CornerRadius::same(card_r),
                Stroke::new(1.0, super::theme::border_strong(dark)),
                StrokeKind::Inside,
            );
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        // Smart alignment guides (snap lines for moving, resizing, or placing components)
        let active_guides: &[SnapGuide] =
            if !self.snap_guides.is_empty() { &self.snap_guides } else { &placement_guides };
        if !active_guides.is_empty() {
            let guide_col = super::theme::domain_color(Domain::Duct, dark);
            let stroke = Stroke::new(1.25, guide_col);
            let ext = 10.0;
            for g in active_guides {
                let (a, b, e0, e1) = if g.vertical {
                    let s0 = self.to_screen(origin, Pos2::new(g.coord, g.span_min));
                    let s1 = self.to_screen(origin, Pos2::new(g.coord, g.span_max));
                    (Pos2::new(s0.x, s0.y - ext), Pos2::new(s1.x, s1.y + ext), s0, s1)
                } else {
                    let s0 = self.to_screen(origin, Pos2::new(g.span_min, g.coord));
                    let s1 = self.to_screen(origin, Pos2::new(g.span_max, g.coord));
                    (Pos2::new(s0.x - ext, s0.y), Pos2::new(s1.x + ext, s1.y), s0, s1)
                };
                paint_dashed_seg(&painter, a, b, stroke, 5.0, 3.0);
                painter.circle_filled(e0, 2.5, guide_col);
                painter.circle_filled(e1, 2.5, guide_col);
            }
        }
        // validation messages of the hovered component, on top of everything and kept inside the map
        if let Some((r, t, err)) = issue_tip {
            let galleys: Vec<_> =
                t.iter().map(|(_, m)| painter.layout(m.clone(), FontId::proportional(12.0), text_col, 340.0)).collect();
            let size = Vec2::new(
                galleys.iter().map(|g| g.size().x).fold(0.0, f32::max) + 16.0,
                galleys.iter().map(|g| g.size().y).sum::<f32>(),
            ) + Vec2::splat(8.0);
            let mut min = r.right_top() + Vec2::new(10.0, -4.0);
            if min.x + size.x > rect.right() - 4.0 {
                // no room on the right: put it to the left of the box
                min.x = r.left() - 10.0 - size.x;
            }
            min.x = min.x.clamp(rect.left() + 4.0, (rect.right() - size.x - 4.0).max(rect.left() + 4.0));
            min.y = min.y.clamp(rect.top() + 4.0, (rect.bottom() - size.y - 4.0).max(rect.top() + 4.0));
            let tr = Rect::from_min_size(min, size);
            let (fill, edge) = if err {
                (super::theme::error_bg(dark), super::theme::error(dark))
            } else {
                (super::theme::warn_bg(dark), super::theme::warn(dark))
            };
            painter.rect_filled(
                tr.translate(Vec2::new(2.0, 3.0)),
                CornerRadius::same(chip_r),
                super::theme::shadow_card(dark).color,
            );
            painter.rect_filled(tr, CornerRadius::same(chip_r), fill);
            painter.rect_stroke(tr, CornerRadius::same(chip_r), Stroke::new(1.0, edge), StrokeKind::Inside);
            let mut y = tr.min.y + 4.0;
            for ((is_err, _), galley) in t.iter().zip(galleys) {
                let icon = if *is_err { super::icons::ui::ERROR } else { super::icons::ui::WARNING };
                super::icons::paint(
                    &painter,
                    Rect::from_min_size(Pos2::new(tr.min.x + 3.0, y + 0.5), Vec2::splat(12.0)),
                    icon,
                    edge,
                );
                let h = galley.size().y;
                painter.galley(Pos2::new(tr.min.x + 4.0 + 14.0, y), galley, text_col);
                y += h;
            }
        }
        changed |= self.pending_window(ui.ctx(), project);
        // Transient active-mode or feedback toast only (permanent keyboard shortcuts live in the bottom status bar)
        // Render errors (self.message) above active modes so refused-connection errors are never masked.
        let active_banner: Option<(String, bool)> = if let Some(m) = &self.message {
            Some((m.clone(), true))
        } else if self.edit_conn {
            let msg = if let Some(a) = self.pick.and_then(|c| project.comp(c)) {
                format!("Edit connections: click a component to connect {} to (Esc to cancel)", a.name)
            } else {
                "Edit connections: click or drag between components · drag or double-click a wire for control points · Esc to finish"
                    .into()
            };
            Some((msg, false))
        } else if let Some(k) = self.placing {
            Some((
                format!("Click on the map to place {} (Esc to cancel)", library::def(k).map(|d| d.name).unwrap_or(k)),
                false,
            ))
        } else if let Some(k) = &self.placing_sub {
            Some((format!("Click on the map to place an instance of '{k}' (Esc to cancel)"), false))
        } else if let Some(m) = &self.info {
            Some((m.clone(), false))
        } else {
            None
        };
        let mut banner_rect: Option<Rect> = None;
        if let Some((text, is_err)) = active_banner {
            let hc = if is_err { super::theme::error(dark) } else { super::theme::ink_secondary(dark) };
            let max_w = (free_rect.width() - 24.0).max(120.0);
            let hg = painter.layout(text, FontId::proportional(11.5), hc, max_w);
            let bsz = hg.size() + Vec2::new(14.0, 8.0);
            let br = Rect::from_min_size(
                Pos2::new(free_rect.center().x - bsz.x * 0.5, free_rect.bottom() - bsz.y - 10.0),
                bsz,
            );
            painter.rect_filled(
                br,
                CornerRadius::same(chip_r),
                if is_err { super::theme::error_bg(dark) } else { super::theme::popover_fill(dark) },
            );
            painter.rect_stroke(
                br,
                CornerRadius::same(chip_r),
                Stroke::new(1.0, if is_err { hc } else { super::theme::popover_stroke(dark) }),
                StrokeKind::Inside,
            );
            painter.galley(br.min + Vec2::new(7.0, 4.0), hg, hc);
            self.last_hint_h = br.height() + 14.0;
            banner_rect = Some(br);
        } else {
            self.last_hint_h = 0.0;
        }

        // Compact color legend pill in top-right corner of the unobstructed map area
        if !legend_items.is_empty() && free_rect.width() > 260.0 {
            let lfont = FontId::proportional(super::theme::FONT_MIN);
            let ltc = super::theme::ink_primary(dark);
            let swatches: Vec<(Color32, std::sync::Arc<egui::Galley>)> = legend_items
                .iter()
                .map(|(lbl, col)| (*col, painter.layout_no_wrap((*lbl).to_string(), lfont.clone(), ltc)))
                .collect();
            let mut total_w = 10.0;
            for (_, g) in &swatches {
                total_w += 10.0 + 4.0 + g.size().x + 10.0;
            }
            if total_w < free_rect.width() - 16.0 {
                let lh = 24.0;
                let left = (free_rect.right() - total_w - 8.0).max(free_rect.left() + 8.0);
                let lr = Rect::from_min_size(Pos2::new(left, free_rect.top() + 8.0), Vec2::new(total_w, lh));
                painter.rect_filled(lr, CornerRadius::same(card_r), super::theme::scrim_fill(dark));
                painter.rect_stroke(
                    lr,
                    CornerRadius::same(card_r),
                    Stroke::new(1.0, super::theme::popover_stroke(dark)),
                    StrokeKind::Inside,
                );
                let mut x = lr.left() + 8.0;
                let cy = lr.center().y;
                for (col, g) in swatches {
                    let sr = Rect::from_center_size(Pos2::new(x + 4.5, cy), Vec2::splat(9.0));
                    painter.rect_filled(sr, CornerRadius::same(2), col);
                    x += 13.0;
                    painter.galley(Pos2::new(x, cy - g.size().y * 0.5), g.clone(), ltc);
                    x += g.size().x + 10.0;
                }
            }
        }
        // Floating RLT colorbar legend in bottom-right corner of the unobstructed map area
        if rlt_active && free_rect.width() > 240.0 && free_rect.height() > 120.0 {
            let lbg = super::theme::scrim_fill(dark);
            let lstroke = super::theme::popover_stroke(dark);
            let ltc = super::theme::ink_primary(dark);
            let lweak = super::theme::ink_muted(dark);
            let q_lbl = RLT_QUANTITY_PRESETS
                .iter()
                .find(|(k, _)| *k == self.rlt_quantity.as_str())
                .map(|(_, l)| *l)
                .unwrap_or_else(|| if self.rlt_quantity.is_empty() { "Auto" } else { self.rlt_quantity.as_str() });
            let hdr = if self.rlt_multi_case && !self.rlt_case_name.is_empty() {
                format!("RLT: {q_lbl} · {} ({})", self.rlt_stat.name(), self.rlt_case_name)
            } else {
                format!("RLT: {q_lbl} · {}", self.rlt_stat.name())
            };
            if let Some((lo, hi)) = rlt_scale
                && rlt_matched_count > 0
            {
                let unit_str = if rlt_vis_unit_mixed { "" } else { rlt_vis_unit.as_deref().unwrap_or("") };
                let bar_w = 200.0_f32.min((free_rect.width() - 40.0).max(120.0));
                let card_w = (bar_w + 20.0).max(220.0);
                let card_h = 60.0;
                let mut y_bot = free_rect.bottom() - 10.0;
                if let Some(br) = banner_rect
                    && free_rect.right() - card_w - 10.0 < br.right() + 8.0
                {
                    y_bot = (br.top() - 8.0).max(free_rect.top() + card_h + 36.0);
                }
                let cr = Rect::from_min_size(
                    Pos2::new(free_rect.right() - card_w - 10.0, y_bot - card_h),
                    Vec2::new(card_w, card_h),
                );
                painter.rect_filled(cr, CornerRadius::same(card_r), lbg);
                painter.rect_stroke(cr, CornerRadius::same(card_r), Stroke::new(1.0, lstroke), StrokeKind::Inside);
                let tick_font = FontId::proportional(super::theme::FONT_MIN);
                let count_txt = format!("{rlt_matched_count}/{}", project.components.len());
                let count_g = painter.layout_no_wrap(count_txt, tick_font.clone(), lweak);
                let hdr_max_w = (cr.width() - 20.0 - count_g.size().x - 8.0).max(40.0);
                let mut hdr_job = egui::text::LayoutJob::simple_singleline(hdr, tick_font.clone(), ltc);
                hdr_job.wrap = egui::text::TextWrapping::truncate_at_width(hdr_max_w);
                let hdr_g = painter.layout_job(hdr_job);
                painter.galley(Pos2::new(cr.left() + 10.0, cr.top() + 7.0), hdr_g, ltc);
                painter.galley(Pos2::new(cr.right() - 10.0 - count_g.size().x, cr.top() + 7.0), count_g, lweak);
                let bar = Rect::from_min_size(
                    Pos2::new(cr.left() + 10.0, cr.top() + 26.0),
                    Vec2::new(cr.width() - 20.0, 11.0),
                );
                let n_seg = 48usize;
                for i in 0..n_seg {
                    let t0 = i as f32 / n_seg as f32;
                    let t1 = (i + 1) as f32 / n_seg as f32;
                    let x0 = bar.left() + t0 * bar.width();
                    let x1 = bar.left() + t1 * bar.width();
                    painter.rect_filled(
                        Rect::from_min_max(Pos2::new(x0, bar.top()), Pos2::new(x1, bar.bottom())),
                        0.0,
                        rlt_colormap(0.5 * (t0 + t1)),
                    );
                }
                painter.rect_stroke(bar, 1.0, Stroke::new(1.0, lstroke), StrokeKind::Outside);
                let lo_s = fmt_rlt_value(lo, unit_str);
                let hi_s = fmt_rlt_value(hi, unit_str);
                let mid_s = fmt_rlt_value(0.5 * (lo + hi), unit_str);
                let tick_y = bar.bottom() + 3.0;
                painter.text(Pos2::new(bar.left(), tick_y), Align2::LEFT_TOP, lo_s, tick_font.clone(), ltc);
                if bar.width() >= 165.0 {
                    painter.text(
                        Pos2::new(bar.center().x, tick_y),
                        Align2::CENTER_TOP,
                        mid_s,
                        tick_font.clone(),
                        lweak,
                    );
                }
                painter.text(Pos2::new(bar.right(), tick_y), Align2::RIGHT_TOP, hi_s, tick_font, ltc);
            } else {
                let msg = format!("{hdr} — no matching component channels");
                let mg = painter.layout_no_wrap(msg, FontId::proportional(super::theme::FONT_MIN), lweak);
                let card_w = mg.size().x + 18.0;
                let card_h = mg.size().y + 12.0;
                let mut y_bot = free_rect.bottom() - 10.0;
                if let Some(br) = banner_rect
                    && free_rect.right() - card_w - 10.0 < br.right() + 8.0
                {
                    y_bot = (br.top() - 8.0).max(free_rect.top() + card_h + 36.0);
                }
                let cr = Rect::from_min_size(
                    Pos2::new(free_rect.right() - card_w - 10.0, y_bot - card_h),
                    Vec2::new(card_w, card_h),
                );
                painter.rect_filled(cr, CornerRadius::same(card_r), lbg);
                painter.rect_stroke(cr, CornerRadius::same(card_r), Stroke::new(1.0, lstroke), StrokeKind::Inside);
                painter.galley(cr.min + Vec2::new(9.0, 6.0), mg, lweak);
            }
        }
        if let Some((pp, tip_txt)) = wire_mismatch_tip {
            super::viewkit::tip(&painter, rect, pp, &tip_txt, dark);
        } else if let Some((pp, tip_txt)) = rlt_hover_tip {
            super::viewkit::tip(&painter, rect, pp, &tip_txt, dark);
        }
        // Empty-canvas welcome overlay with quick-start actions
        if project.components.is_empty()
            && project.nav.is_empty()
            && self.placing.is_none()
            && self.placing_sub.is_none()
            && free_rect.width() >= 220.0
            && free_rect.height() >= 180.0
        {
            let card_w = 460.0_f32.min((free_rect.width() - 32.0).max(220.0));
            egui::Area::new(egui::Id::unique("omp_empty_canvas_welcome"))
                .order(egui::Order::Middle)
                .pivot(Align2::CENTER_CENTER)
                .fixed_pos(free_rect.center())
                .show(ui.ctx(), |ui| {
                    egui::Frame::new()
                        .fill(super::theme::panel_fill(dark))
                        .stroke(Stroke::new(1.0, super::theme::border_default(dark)))
                        .corner_radius(super::theme::r_lg())
                        .shadow(super::theme::shadow_card(dark))
                        .inner_margin(egui::Margin::symmetric(24, 20))
                        .show(ui, |ui| {
                            ui.set_max_width((card_w - 48.0).max(160.0));
                            ui.vertical_centered(|ui| {
                                let icon_rect = ui.allocate_exact_size(Vec2::splat(30.0), Sense::hover()).0;
                                super::icons::paint_duotone(
                                    ui.painter(),
                                    icon_rect,
                                    super::icons::ui::MAP,
                                    super::theme::accent(dark),
                                );
                                ui.add_space(6.0);
                                ui.label(
                                    super::theme::semibold("Start building your model")
                                        .size(15.0)
                                        .color(super::theme::ink_primary(dark)),
                                );
                                ui.add_space(4.0);
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(
                                            "Drag components from the library onto the map, or choose a starting point below.",
                                        )
                                        .small()
                                        .color(super::theme::ink_muted(dark)),
                                    )
                                    .wrap(),
                                );
                                ui.add_space(12.0);
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
                                    let acc = super::theme::accent(dark);
                                    if ui
                                        .add(
                                            egui::Button::new((
                                                super::icons::atom_colored(
                                                    super::icons::ui::LIBRARY,
                                                    14.0,
                                                    super::theme::on_solid(acc),
                                                ),
                                                egui::RichText::new("Open component library")
                                                    .strong()
                                                    .color(super::theme::on_solid(acc)),
                                            ))
                                            .fill(acc),
                                        )
                                        .clicked()
                                    {
                                        self.out.open_library = true;
                                    }
                                    if ui
                                        .add(super::icons::button(super::icons::GEOM, "Add geometry"))
                                        .on_hover_text("Open the Geometry workspace to sketch, build, or import CAD")
                                        .clicked()
                                    {
                                        self.out.add_geometry = true;
                                    }
                                    if ui
                                        .add(super::icons::button(super::icons::ui::BOOK, "Browse examples"))
                                        .on_hover_text("Open the example model library")
                                        .clicked()
                                    {
                                        self.out.open_examples = true;
                                    }
                                    if ui
                                        .add(super::icons::button(super::icons::ui::IMPORT, "Import robot"))
                                        .on_hover_text("Import a URDF or MJCF robot description")
                                        .clicked()
                                    {
                                        self.out.import_robot = true;
                                    }
                                    if ui
                                        .add(super::icons::button(super::icons::ui::CHECK, "PCB review"))
                                        .on_hover_text("Open KiCad / IPC-2581 PCB review")
                                        .clicked()
                                    {
                                        self.out.open_pcb_review = true;
                                    }
                                });
                            });
                        });
                });
        }
        if let Some(a) = action {
            // the geometry above refers to the components and connections of this level
            self.drag = Drag::None;
            self.bend = None;
            changed |= self.apply_action(project, a, clipboard);
            ui.ctx().request_repaint();
            return changed;
        }
        if delete || delete_bend.is_some() || disconnect.is_some() {
            // a drag in progress holds indices into the lists that change here
            self.drag = Drag::None;
            self.bend = None;
            self.ctx_seg = None;
            if let Some((ci, k)) = delete_bend
                && let (Some(c), Some(cp)) = (project.connections.get_mut(ci), paths.get(ci).and_then(|x| x.as_ref()))
            {
                materialize_virtual(c, cp);
                if let (Some(&pa), Some(&pb)) = (cp.canvas.first(), cp.canvas.last()) {
                    delete_control_point(c, k, pa, pb);
                    changed = true;
                }
            }
            if let Some(id) = disconnect {
                project.connections.retain(|c| c.a.comp != id && c.b.comp != id);
                changed = true;
            }
            if delete {
                changed |= self.delete_selected(project);
            }
            ui.ctx().request_repaint();
        } else if changed {
            ui.ctx().request_repaint();
        }
        changed
    }

    /// The clicked bend point, if Edit Connections mode is active, its connection is selected, and the vertex exists.
    fn selected_bend_in(&self, project: &Project, paths: &[Option<ConnPath>]) -> Option<(usize, usize)> {
        self.bend.filter(|&(ci, k)| {
            self.edit_conn
                && self.selected == Some(Selection::Conn(ci))
                && project.connections.get(ci).is_some()
                && paths.get(ci).and_then(|p| p.as_ref()).is_some_and(|p| k + 2 < p.canvas.len())
        })
    }

    /// Texture of a component's user image (decoded once, refreshed when the image changes).
    fn texture(&mut self, ctx: &egui::Context, c: &omp::model::Component) -> Option<egui::TextureHandle> {
        let Some(data) = &c.image else {
            self.textures.remove(&c.id);
            return None;
        };
        let key = super::viewkit::hash_value(data);
        if let Some((k, t)) = self.textures.get(&c.id)
            && *k == key
        {
            return t.clone();
        }
        let tex = omp::model::base64_decode(data).and_then(|b| image::load_from_memory(&b).ok()).map(|img| {
            let img = img.thumbnail(256, 256).to_rgba8();
            let ci =
                egui::ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw());
            ctx.load_texture(format!("comp_img_{}", c.id), ci, egui::TextureOptions::LINEAR)
        });
        self.textures.insert(c.id, (key, tex.clone()));
        tex
    }

    pub fn delete_selected(&mut self, project: &mut Project) -> bool {
        if self.multi.len() >= 2 {
            for id in std::mem::take(&mut self.multi) {
                project.remove(id);
            }
            self.selected = None;
            return true;
        }
        match self.selected.take() {
            Some(Selection::Comp(id)) => {
                project.remove(id);
                true
            }
            Some(Selection::Conn(i)) if i < project.connections.len() => {
                project.connections.remove(i);
                true
            }
            Some(Selection::Note(i)) if i < project.notes.len() => {
                project.notes.remove(i);
                true
            }
            _ => false,
        }
    }

    /// Selects every component on the current map level (Cmd/Ctrl+A).
    pub fn select_all(&mut self, project: &Project) {
        let ids: Vec<u32> = project.components.iter().map(|c| c.id).collect();
        match ids.len() {
            0 => {
                self.selected = None;
                self.multi.clear();
            }
            1 => {
                self.multi.clear();
                self.selected = Some(Selection::Comp(ids[0]));
            }
            _ => {
                self.selected = None;
                self.multi = ids;
            }
        }
        self.props_decided = true;
    }

    /// Groups the current component selection into a subassembly (Cmd/Ctrl+G).
    pub fn group_selected(&mut self, project: &mut Project) -> bool {
        let ids: Vec<u32> = if self.multi.len() >= 2 {
            self.multi.clone()
        } else if let Some(Selection::Comp(id)) = self.selected
            && project.comp(id).is_some_and(|c| c.sub.is_none())
        {
            vec![id]
        } else {
            return false;
        };
        let ok = self.group(project, &ids);
        if ok {
            self.multi.retain(|id| project.comp(*id).is_some());
        }
        ok
    }

    /// Whether one or more components are currently selected on the map.
    pub fn has_component_selection(&self) -> bool {
        self.multi.len() >= 2 || matches!(self.selected, Some(Selection::Comp(_)))
    }

    fn selected_comp_ids(&self) -> Vec<u32> {
        if self.multi.len() >= 2 {
            let mut ids = Vec::with_capacity(self.multi.len());
            for &id in &self.multi {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            ids
        } else if let Some(Selection::Comp(id)) = self.selected {
            vec![id]
        } else {
            Vec::new()
        }
    }

    /// Copies the currently selected component(s), their internal connections (connections whose
    /// both endpoints belong to the selection), and any referenced geometry assets or subassembly
    /// definitions into a [`ComponentClipboard`] snapshot (`Cmd/Ctrl+C`).
    pub fn copy_selected(&self, project: &Project) -> Option<ComponentClipboard> {
        let src_ids = self.selected_comp_ids();
        if src_ids.is_empty() {
            return None;
        }
        let mut components = Vec::with_capacity(src_ids.len());
        let mut src_set = std::collections::HashSet::with_capacity(src_ids.len());
        let mut geometries: HashMap<u32, omp::geom::GeometryAsset> = HashMap::new();
        let mut subs: Vec<omp::subassembly::SubDef> = Vec::new();
        for id in src_ids {
            let Some(c) = project.comp(id) else { continue };
            src_set.insert(c.id);
            if let Some(gr) = &c.geom
                && !geometries.contains_key(&gr.asset_id)
                && let Some(asset) = project.geometry(gr.asset_id)
            {
                geometries.insert(gr.asset_id, asset.clone());
            }
            if let Some(sr) = &c.sub
                && !subs.iter().any(|s| s.name == sr.def)
                && let Some(def) = project.subs.iter().find(|s| s.name == sr.def)
            {
                subs.push(def.clone());
            }
            components.push(c.clone());
        }
        if components.is_empty() {
            return None;
        }
        let connections = project
            .connections
            .iter()
            .filter(|conn| src_set.contains(&conn.a.comp) && src_set.contains(&conn.b.comp))
            .cloned()
            .collect();
        Some(ComponentClipboard { components, connections, geometries, subs, paste_count: 0 })
    }

    /// Pastes a [`ComponentClipboard`] into `project` (`Cmd/Ctrl+V`), offsetting positions cleanly,
    /// assigning unique component names, cloning bound geometry assets, recreating all internal
    /// connections between the newly created copies, and selecting the pasted components.
    ///
    /// When `at` is `Some([x, y])`, the bounding-box center of the pasted components is placed at
    /// `(x, y)`. When `at` is `None`, repeated pastes cascade by `(+30, +30)` per paste.
    pub fn paste_clipboard(
        &mut self,
        project: &mut Project,
        clip: &mut ComponentClipboard,
        at: Option<[f32; 2]>,
    ) -> bool {
        if clip.components.is_empty() {
            return false;
        }
        // Bring along any subassembly definitions missing from the target project (cross-tab paste).
        for def in &clip.subs {
            if !project.subs.iter().any(|s| s.name == def.name) {
                project.subs.push(def.clone());
            }
        }
        let [dx, dy] = if let Some(target) = at {
            let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
            let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
            for c in &clip.components {
                min_x = min_x.min(c.pos[0]);
                max_x = max_x.max(c.pos[0]);
                min_y = min_y.min(c.pos[1]);
                max_y = max_y.max(c.pos[1]);
            }
            let cx = 0.5 * (min_x + max_x);
            let cy = 0.5 * (min_y + max_y);
            [target[0] - cx, target[1] - cy]
        } else {
            clip.paste_count = clip.paste_count.saturating_add(1);
            let step = 30.0 * clip.paste_count as f32;
            [step, step]
        };
        let mut id_map: HashMap<u32, u32> = HashMap::with_capacity(clip.components.len());
        let mut new_ids: Vec<u32> = Vec::with_capacity(clip.components.len());
        for c in &clip.components {
            let desired_name = unique_copy_name(project, &c.name);
            let nid = project.add(&c.kind, [c.pos[0] + dx, c.pos[1] + dy]);
            let auto_aid = project.comp(nid).and_then(|n| n.geom.as_ref().map(|g| g.asset_id));
            let cloned_geom = c.geom.as_ref().map(|gr| {
                if let Some(mut asset_copy) =
                    clip.geometries.get(&gr.asset_id).or_else(|| project.geometry(gr.asset_id)).cloned()
                {
                    asset_copy.name = project.unique_geometry_name(&format!("{} Copy", asset_copy.name));
                    let new_aid = project.add_geometry(asset_copy);
                    omp::geom::GeomRef {
                        asset_id: new_aid,
                        region: gr.region.clone(),
                        profile: gr.profile.clone(),
                        interfaces: Vec::new(),
                    }
                } else {
                    gr.clone()
                }
            });
            if let Some(n) = project.comp_mut(nid) {
                if let Some(name) = desired_name {
                    n.name = name;
                }
                n.params = c.params.clone();
                n.note = c.note.clone();
                n.interface_places = c.interface_places.clone();
                n.size = c.size;
                n.image = c.image.clone();
                n.units = c.units.clone();
                n.fn_exprs = c.fn_exprs.clone();
                n.geom = cloned_geom;
                n.mag_regions = c.mag_regions.clone();
                n.material = c.material.clone();
                n.table_links = c.table_links.clone();
                if c.sub.is_some() {
                    n.sub = c.sub.clone();
                }
            }
            if let Some(aid) = auto_aid
                && project.comp(nid).is_none_or(|n| n.geom.as_ref().is_none_or(|g| g.asset_id != aid))
                && !project.components.iter().any(|x| x.geom.as_ref().is_some_and(|g| g.asset_id == aid))
            {
                project.geometries.retain(|g| g.id != aid);
            }
            id_map.insert(c.id, nid);
            new_ids.push(nid);
        }
        if new_ids.is_empty() {
            return false;
        }
        omp::geom::sync::sync_geometries(project);
        // Recreate connections whose both endpoints belong to the copied set.
        for conn in &clip.connections {
            if let (Some(&na), Some(&nb)) = (id_map.get(&conn.a.comp), id_map.get(&conn.b.comp))
                && project.connect((na, &conn.a.interface), (nb, &conn.b.interface))
                && let Some(added) = project.connections.last_mut()
            {
                added.pts = conn.pts.iter().map(|&[x, y]| [x + dx, y + dy]).collect();
                added.ends = conn.ends;
                added.auto_sides = conn.auto_sides;
                added.free_segs = conn.free_segs.clone();
            }
        }
        if new_ids.len() == 1 {
            self.multi.clear();
            self.selected = Some(Selection::Comp(new_ids[0]));
            self.props_open = true;
        } else {
            self.selected = None;
            self.multi = new_ids;
        }
        self.props_decided = true;
        true
    }

    /// Duplicates the currently selected component(s) offset by (+30, +30) (Cmd/Ctrl+D),
    /// preserving any connections whose both endpoints are in the selection.
    pub fn duplicate_selected(&mut self, project: &mut Project) -> bool {
        let Some(mut clip) = self.copy_selected(project) else {
            return false;
        };
        self.paste_clipboard(project, &mut clip, None)
    }
}

/// Picks a unique component name in `project` based on `src_name` (returns `None` if `src_name` is
/// blank so callers keep `Project::add`'s auto-generated name).
fn unique_copy_name(project: &Project, src_name: &str) -> Option<String> {
    let trimmed = src_name.trim();
    if trimmed.is_empty() {
        return None;
    }
    if !project.components.iter().any(|c| c.name == trimmed) {
        return Some(trimmed.to_string());
    }
    if let Some((stem, num_str)) = trimmed.rsplit_once('-')
        && !stem.is_empty()
        && !num_str.is_empty()
        && num_str.bytes().all(|b| b.is_ascii_digit())
        && let Ok(start) = num_str.parse::<usize>()
    {
        let mut n = start.saturating_add(1).max(1);
        loop {
            let cand = format!("{stem}-{n}");
            if !project.components.iter().any(|c| c.name == cand) {
                return Some(cand);
            }
            n += 1;
        }
    }
    let mut n = 2usize;
    loop {
        let cand = format!("{trimmed}-{n}");
        if !project.components.iter().any(|c| c.name == cand) {
            return Some(cand);
        }
        n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BOTTOM_WIRE_CLEARANCE, Pos2, Rect, Vec2, for_each_dashed_polyline_seg, merge_band_selection, name_label_rect,
        ortho_route,
    };

    #[test]
    fn name_label_moves_off_a_wired_edge() {
        let r = Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(100.0, 60.0));
        let size = Vec2::new(40.0, 12.0);
        assert!(name_label_rect(r, size, [false; 4]).top() > r.bottom());
        assert!(name_label_rect(r, size, [true, false, false, false]).bottom() < r.top());
        assert!(name_label_rect(r, size, [true, true, false, false]).left() > r.right());
        assert!(name_label_rect(r, size, [true, true, true, false]).right() < r.left());
        assert!(name_label_rect(r, size, [true; 4]).top() > r.bottom());
    }
    use omp::library::Side;

    #[test]
    fn bottom_exit_wires_keep_label_clearance_drop() {
        let ra = Rect::from_center_size(Pos2::new(100.0, 100.0), Vec2::new(76.0, 60.0));
        let rb = Rect::from_center_size(Pos2::new(260.0, 145.0), Vec2::new(76.0, 60.0));
        let pa = Pos2::new(ra.center().x, ra.bottom());
        let pb = Pos2::new(rb.left(), rb.center().y);
        let pts = ortho_route(pa, Side::Bottom, pb, Side::Left, ra, rb);
        assert!(!pts.is_empty());
        // First horizontal bend out of ra's bottom must be at least 34 px below ra.bottom()
        assert!(
            pts[0][1] >= pa.y + BOTTOM_WIRE_CLEARANCE - 1e-3,
            "expected >= {}, got {}",
            pa.y + BOTTOM_WIRE_CLEARANCE,
            pts[0][1]
        );

        let pts_same = ortho_route(
            Pos2::new(ra.center().x, ra.bottom()),
            Side::Bottom,
            Pos2::new(rb.center().x, rb.bottom()),
            Side::Bottom,
            ra,
            rb,
        );
        assert!(pts_same[0][1] >= ra.bottom().max(rb.bottom()) + BOTTOM_WIRE_CLEARANCE - 1e-3);
    }

    #[test]
    fn without_the_modifier_the_rectangle_replaces_the_selection() {
        assert_eq!(merge_band_selection(&[1, 2], Some(9), vec![5, 6], false), [5, 6]);
        assert_eq!(merge_band_selection(&[], Some(9), vec![5], false), [5]);
        assert!(merge_band_selection(&[1, 2], None, vec![], false).is_empty(), "an empty rectangle clears");
    }

    #[test]
    fn with_the_modifier_the_rectangle_adds_to_the_multi_selection() {
        assert_eq!(merge_band_selection(&[1, 2], None, vec![5, 6], true), [1, 2, 5, 6]);
        // a component both selected and boxed stays once, in its place
        assert_eq!(merge_band_selection(&[1, 2], None, vec![2, 7, 1, 8], true), [1, 2, 7, 8]);
        // the multi-selection wins over a stale single selection
        assert_eq!(merge_band_selection(&[1, 2], Some(9), vec![5], true), [1, 2, 5]);
    }

    #[test]
    fn with_the_modifier_a_single_selected_component_is_kept() {
        assert_eq!(merge_band_selection(&[], Some(9), vec![5, 6], true), [9, 5, 6]);
        assert_eq!(merge_band_selection(&[], Some(9), vec![9, 6], true), [9, 6], "already selected and boxed");
        // an empty rectangle keeps the single selection
        assert_eq!(merge_band_selection(&[], Some(9), vec![], true), [9]);
    }

    #[test]
    fn with_the_modifier_and_nothing_selected_it_is_the_rectangle() {
        assert_eq!(merge_band_selection(&[], None, vec![3, 4], true), [3, 4]);
        assert!(merge_band_selection(&[], None, vec![], true).is_empty());
        // a duplicate inside the rectangle list is not repeated either
        assert_eq!(merge_band_selection(&[], None, vec![3, 3, 4], true), [3, 4]);
    }

    #[test]
    fn dashed_polyline_terminates_for_non_dyadic_zooms() {
        let pts = [Pos2::new(0.0, 0.0), Pos2::new(240.0, 0.0), Pos2::new(240.0, 180.0)];
        let total_len = 420.0_f32;
        for iz in 30..=160 {
            let zoom = iz as f32 * 0.01;
            let dash = (7.5 * zoom.sqrt()).max(4.5);
            let gap = (4.5 * zoom.sqrt()).max(3.0);
            let max_expected = (total_len / (dash + gap)).ceil() as usize + pts.len() + 2;
            let mut count = 0usize;
            for_each_dashed_polyline_seg(&pts, dash, gap, |_, _| {
                count += 1;
                assert!(count <= max_expected, "dash count exceeded bound at zoom={zoom}");
            });
            assert!(count > 0, "expected at least one dash at zoom={zoom}");
        }
        // Non-finite inputs must not loop
        let mut bad = 0usize;
        for_each_dashed_polyline_seg(&[Pos2::new(0.0, 0.0), Pos2::new(f32::INFINITY, 0.0)], 7.5, 4.5, |_, _| {
            bad += 1;
        });
        assert_eq!(bad, 0);
    }
}
