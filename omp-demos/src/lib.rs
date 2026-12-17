//! Example models: one file per example, registered in [`demos`]. Most are interfaces of the
//! Project Chrono demo programs (named in `Demo::chrono`) built from library components.

use omp_core::fe::ElemShape;
use omp_core::geom::{
    BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset, MeshSpec,
    ParamNum, v2_num, v3_num,
};
use omp_core::model::{FnSpec, Note, Project, Value};

/// How demanding an example is to follow: component count, physics coupling and study type.
/// Entries of the registry that carry no tag are [`Complexity::Intermediate`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Complexity {
    /// one concept, few components, usually an analytic check
    Simple,
    /// a realistic single-domain model or a small coupling
    Intermediate,
    /// coupled multiphysics, control, uncertainty / optimization studies or large models
    Advanced,
    /// flagship-level multiphysics showcases for demonstrations and presentations
    Flagship,
}

impl Complexity {
    pub const ALL: [Complexity; 4] =
        [Complexity::Simple, Complexity::Intermediate, Complexity::Advanced, Complexity::Flagship];
    pub fn name(self) -> &'static str {
        match self {
            Complexity::Simple => "Simple",
            Complexity::Intermediate => "Intermediate",
            Complexity::Advanced => "Advanced",
            Complexity::Flagship => "Flagship",
        }
    }
}

pub struct Demo {
    /// stable identifier (file name)
    pub id: &'static str,
    /// dimensions of the model, "0D", "3D", "0D+3D", ...
    pub dim: &'static str,
    pub topic: &'static str,
    pub name: &'static str,
    /// Project Chrono demo the example is based on ("" if none)
    pub chrono: &'static str,
    pub complexity: Complexity,
    pub build: fn() -> Project,
}

impl Demo {
    /// Whether the model has a `0D` / `1D` / `2D` / `3D` part (`dim` lists them joined by "+").
    pub fn has_dim(&self, d: &str) -> bool {
        self.dim.split('+').any(|x| x.trim() == d)
    }
}

/// Static metadata and builder pair for one registered example model, declared per domain folder
/// via [`demo_group!`] and concatenated into the crate-wide registry.
pub(crate) struct DemoEntry {
    pub id: &'static str,
    pub dim: &'static str,
    pub topic: &'static str,
    pub name: &'static str,
    pub chrono: &'static str,
    pub complexity: Complexity,
    pub build_raw: fn() -> Project,
    pub build: fn() -> Project,
}

macro_rules! demo_group {
    (@cx) => {
        crate::Complexity::Intermediate
    };
    (@cx $c:ident) => {
        crate::Complexity::$c
    };
    (pub; $($m:ident : $dim:literal, $topic:literal, $name:literal, $chrono:literal $(, $cx:ident)?;)*) => {
        $(pub mod $m;)*
        pub(crate) const ENTRIES: &[crate::DemoEntry] = &[
            $(crate::DemoEntry {
                id: stringify!($m),
                dim: $dim,
                topic: $topic,
                name: $name,
                chrono: $chrono,
                complexity: crate::demo_group!(@cx $($cx)?),
                build_raw: $m::build,
                build: {
                    fn arranged() -> omp_core::model::Project {
                        crate::cad_designs::link(stringify!($m), crate::layout::arrange_demo(stringify!($m), $m::build()))
                    }
                    arranged
                },
            }),*
        ];
    };
    ($($m:ident : $dim:literal, $topic:literal, $name:literal, $chrono:literal $(, $cx:ident)?;)*) => {
        $(pub(crate) mod $m;)*
        pub(crate) const ENTRIES: &[crate::DemoEntry] = &[
            $(crate::DemoEntry {
                id: stringify!($m),
                dim: $dim,
                topic: $topic,
                name: $name,
                chrono: $chrono,
                complexity: crate::demo_group!(@cx $($cx)?),
                build_raw: $m::build,
                build: {
                    fn arranged() -> omp_core::model::Project {
                        crate::cad_designs::link(stringify!($m), crate::layout::arrange_demo(stringify!($m), $m::build()))
                    }
                    arranged
                },
            }),*
        ];
    };
}
pub(crate) use demo_group;

/// CAD designs of the parts of the examples.
pub mod cad_designs;
/// Building blocks of the examples that are CAD assemblies.
pub mod cad_kit;
/// Tidy model-map layout of the examples.
pub mod layout;
/// Common imports shared by example models.
pub(crate) mod prelude;
/// Acoustics (WBM) examples and their helpers.
pub mod wbm;
/// Flow layout engine of the example maps (lanes, sizes, line routing).
// model-map layout, in the library root because the result viewers use it too
pub use omp_core::layout_flow;
/// Building blocks of the ECU-controlled engine examples.
pub mod engine_kit;
/// Expected values of example results (analytic or published), checked by one generic test.
pub mod expected;
/// Hand-tuned layouts of a few examples.
pub mod layout_hand;
/// Building blocks of the reduced-order-model examples (plane wall RC ladder and its ROM).
pub mod rom_kit;

mod acoustics;
mod cfd;
mod chem;
mod circuit;
mod contact;
mod control;
mod fea;
mod gas;
mod hydraulics;
mod life;
mod magnetics;
mod manufacturing;
mod mechanics;
mod opt;
mod pcb;
mod refrig;
mod robotics;
mod thermal;
mod topopt;
mod vehicle;
mod verticals;

const GROUPS: &[&[DemoEntry]] = &[
    mechanics::ENTRIES,
    fea::ENTRIES,
    contact::ENTRIES,
    robotics::ENTRIES,
    vehicle::ENTRIES,
    circuit::ENTRIES,
    pcb::ENTRIES,
    magnetics::ENTRIES,
    thermal::ENTRIES,
    gas::ENTRIES,
    chem::ENTRIES,
    refrig::ENTRIES,
    hydraulics::ENTRIES,
    cfd::ENTRIES,
    acoustics::ENTRIES,
    wbm::ENTRIES,
    control::ENTRIES,
    life::ENTRIES,
    opt::ENTRIES,
    topopt::ENTRIES,
    manufacturing::ENTRIES,
    verticals::ENTRIES,
];

static ALL_ENTRIES: std::sync::OnceLock<Box<[&'static DemoEntry]>> = std::sync::OnceLock::new();

fn all_entries() -> &'static [&'static DemoEntry] {
    ALL_ENTRIES.get_or_init(|| GROUPS.iter().flat_map(|g| g.iter()).collect::<Vec<_>>().into_boxed_slice())
}

/// All example models, in library order.
pub fn demos() -> Vec<Demo> {
    all_entries()
        .iter()
        .map(|e| Demo {
            id: e.id,
            dim: e.dim,
            topic: e.topic,
            name: e.name,
            chrono: e.chrono,
            complexity: e.complexity,
            build: e.build,
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// physics groups: first tier of the example browser (second tier: `Demo::topic`)
// ---------------------------------------------------------------------------------------------

/// Physics groups a model simulates, derived from its components (a model belongs to every
/// group it uses): the library's component physics, refined per instance. Electrical components
/// count as mechanics / thermal only when a connection reaches their mechanical / heat interface, and
/// an FE solid part follows its Physics attribute. `gas_setup` (global settings) is ignored.
pub fn physics_of(p: &Project) -> Vec<omp_core::library::Physics> {
    use omp_core::library::{Domain, Physics};
    let mut set = std::collections::BTreeSet::new();
    for c in &p.components {
        let Some(def) = omp_core::library::def(&c.kind) else { continue };
        match c.kind.as_str() {
            "gas_setup" => {}
            // reaction kinetics in the heat network
            "th_reaction" => {
                set.insert(Physics::Thermal);
                set.insert(Physics::Chemistry);
            }
            "fe_solid" => {
                let ph = match c.params.get("physics") {
                    Some(Value::Choice(s)) => s.to_lowercase(),
                    _ => String::new(),
                };
                if ph.contains("heat") || ph.starts_with("thermal") {
                    set.insert(Physics::Thermal);
                } else if ph.contains("electrostatic") {
                    set.insert(Physics::Electric);
                } else {
                    set.insert(Physics::Mechanics);
                    if ph.contains("thermo") {
                        set.insert(Physics::Thermal);
                    }
                }
            }
            k if omp_core::gas::is_gas(k) => {
                // chemistry only where the component runs it; acoustics only where the model has an acoustic device
                let mut v = def.physics();
                v.retain(|x| !matches!(x, Physics::Acoustics | Physics::Chemistry));
                set.extend(v);
                let chem = match c.params.get("chem") {
                    Some(Value::Choice(s)) => Some(s.clone()),
                    _ => match def.param("chem").map(|d| &d.default) {
                        Some(Value::Choice(s)) => Some(s.clone()),
                        _ => None,
                    },
                };
                if matches!(k, "gas_cylinder" | "gas_rotary_rotor" | "gas_combustor")
                    || chem.is_some_and(|s| !s.starts_with("None"))
                {
                    set.insert(Physics::Chemistry);
                }
                if matches!(k, "gas_mic" | "gas_source" | "gas_helmholtz" | "gas_quarter_wave" | "gas_muffler") {
                    set.insert(Physics::Acoustics);
                }
            }
            k if omp_core::refrig::is_refrig(k) => {
                set.insert(Physics::Fluids);
                set.insert(Physics::Thermal);
                if k == "ref_compressor"
                    && p.connections.iter().any(|x| {
                        (x.a.comp == c.id && x.a.interface == "shaft") || (x.b.comp == c.id && x.b.interface == "shaft")
                    })
                {
                    set.insert(Physics::Mechanics);
                }
            }
            k if omp_core::sph::is_sph(k) => {
                set.insert(Physics::Cfd);
                let get = |key: &str| match c.params.get(key) {
                    Some(Value::Choice(s)) => s.clone(),
                    Some(Value::Bool(b)) => b.to_string(),
                    _ => String::new(),
                };
                let wired = |interface: &str| {
                    p.connections.iter().any(|x| {
                        (x.a.comp == c.id && x.a.interface == interface)
                            || (x.b.comp == c.id && x.b.interface == interface)
                    })
                };
                match k {
                    "sph_domain" if get("thermal") == "true" => {
                        set.insert(Physics::Thermal);
                    }
                    "sph_body" => {
                        if wired("body") {
                            set.insert(Physics::Mechanics);
                        }
                        if !get("heat").is_empty() && get("heat") != "Adiabatic" {
                            set.insert(Physics::Thermal);
                        }
                    }
                    _ => {}
                }
            }
            k if omp_core::cfd::is_cfd(k) => {
                set.insert(Physics::Cfd);
                let get = |key: &str| match c.params.get(key) {
                    Some(Value::Choice(s)) => s.clone(),
                    Some(Value::Bool(b)) => b.to_string(),
                    _ => String::new(),
                };
                let wired = |interface: &str| {
                    p.connections.iter().any(|x| {
                        (x.a.comp == c.id && x.a.interface == interface)
                            || (x.b.comp == c.id && x.b.interface == interface)
                    })
                };
                match k {
                    "cfd_domain" if get("thermal") == "true" => {
                        set.insert(Physics::Thermal);
                    }
                    "cfd_body" => {
                        if wired("body") {
                            set.insert(Physics::Mechanics);
                        }
                        if !get("heat").is_empty() && get("heat") != "Adiabatic" {
                            set.insert(Physics::Thermal);
                        }
                    }
                    "cfd_rotor" => {
                        set.insert(Physics::Acoustics);
                        if wired("shaft") || wired("mount") {
                            set.insert(Physics::Mechanics);
                        }
                    }
                    _ => {}
                }
            }
            // control blocks belong to the physics of the inputs they drive
            k if omp_core::control::is_control(k) => {}
            k if k.starts_with("el_") => {
                set.insert(Physics::Electric);
                if matches!(k, "el_saturable_inductor" | "el_solenoid") {
                    set.insert(Physics::Magnetic);
                }
                // self-heating switched on (junction models that are on by default do not count)
                if matches!(c.params.get("thermal"), Some(Value::Bool(true)))
                    && matches!(def.param("thermal").map(|d| &d.default), Some(Value::Bool(false)))
                {
                    set.insert(Physics::Thermal);
                }
                let interfaces = omp_core::library::interfaces_of(c);
                for cn in &p.connections {
                    for me in [&cn.a, &cn.b] {
                        if me.comp != c.id {
                            continue;
                        }
                        let dom = |r: &omp_core::model::InterfaceRef| {
                            interfaces.iter().find(|x| x.name == r.interface).map(|x| x.domain)
                        };
                        match dom(me) {
                            Some(Domain::Mech | Domain::Shaft | Domain::Vehicle) => {
                                set.insert(Physics::Mechanics);
                            }
                            Some(Domain::Heat) => {
                                set.insert(Physics::Thermal);
                            }
                            _ => {}
                        }
                    }
                }
            }
            k if omp_core::pde::fvm::model::is_fvm(k) => {
                set.insert(Physics::Cfd);
                if matches!(c.params.get("energy"), Some(Value::Bool(true))) {
                    set.insert(Physics::Thermal);
                }
            }
            k if omp_core::pde::fvm::twofluid_model::is_twofluid(k) => {
                set.insert(Physics::Cfd);
                if matches!(c.params.get("boiling"), Some(Value::Bool(true))) {
                    set.insert(Physics::Thermal);
                }
            }
            _ => set.extend(def.physics()),
        }
    }
    if set.is_empty() {
        // Standalone control / reliability-monitor models without plant components: assign the
        // physics group represented by their monitors or signal-processing blocks so every
        // registered demo belongs to a meaningful group without altering coupled models.
        for c in &p.components {
            match c.kind.as_str() {
                "ctl_life_fatigue" | "ctl_life_bearing" | "ctl_life_crack" | "ctl_life_gear" | "ctl_life_wear" => {
                    set.insert(Physics::Mechanics);
                }
                "ctl_life_creep" => {
                    set.insert(Physics::Mechanics);
                    set.insert(Physics::Thermal);
                }
                "ctl_life_battery"
                | "ctl_life_bondwire"
                | "ctl_life_solder"
                | "ctl_life_aging"
                | "ctl_life_alt"
                | "ctl_life_power_module"
                | "ctl_life_semiconductor"
                | "ctl_life_capacitor"
                | "ctl_life_mission" => {
                    set.insert(Physics::Electric);
                    set.insert(Physics::Thermal);
                }
                "ctl_dq0" | "ctl_pll" | "ctl_grid_fault" => {
                    set.insert(Physics::Electric);
                }
                _ => {}
            }
        }
        if set.is_empty() && p.components.iter().any(|c| omp_core::control::is_control(&c.kind)) {
            set.insert(Physics::Mechanics);
        }
    }
    set.into_iter().collect()
}

/// Physics the components cannot tell: models that are an acoustic problem although built from
/// plain gas-dynamics components (no acoustic source or microphone).
const PHYSICS_EXTRA: &[(&str, omp_core::library::Physics)] =
    &[("gas_helmholtz", omp_core::library::Physics::Acoustics)];

/// Fast O(1) lookup of the primary physics group(s) associated with a demo `topic`, without
/// constructing any demo models.
///
/// Returns an empty slice for cross-domain `"Applications"` or unrecognized topics so callers
/// know to inspect exact per-demo physics via [`demo_physics_for`] or [`demo_physics`].
pub fn topic_default_physics(topic: &str) -> &'static [omp_core::library::Physics] {
    use omp_core::library::Physics;
    match topic {
        "Acoustics" | "Acoustics (WBM)" | "Exhaust acoustics" => &[Physics::Acoustics],
        "Vibro-acoustics" => &[Physics::Acoustics, Physics::Mechanics],
        "Combustion" | "Flames" | "Ignition" | "Reactors" | "Thermodynamic properties" | "Transport properties" => {
            &[Physics::Chemistry]
        }
        "Reactive heat transfer" => &[Physics::Thermal, Physics::Chemistry],
        "Electrical circuits" | "Electrostatics" | "Semiconductors" => &[Physics::Electric],
        "Electrical drives" => &[Physics::Electric, Physics::Mechanics],
        "Magnetics" => &[Physics::Magnetic],
        "Flow past bodies"
        | "Free surface and particles"
        | "Internal flow (finite volume)"
        | "Propellers and rotors" => &[Physics::Cfd],
        "Fluid–structure interaction" => &[Physics::Cfd, Physics::Mechanics],
        "Convective heat transfer" => &[Physics::Cfd, Physics::Thermal],
        "Gas dynamics" | "Hydraulics" | "Propulsion" => &[Physics::Fluids],
        "Engines" => &[Physics::Fluids, Physics::Mechanics],
        "Refrigeration" => &[Physics::Fluids, Physics::Thermal],
        "Heat transfer" => &[Physics::Thermal],
        "Thermo-elastic" => &[Physics::Mechanics, Physics::Thermal],
        "Composites"
        | "Contact"
        | "Control systems"
        | "Equilibrium"
        | "FEA beams"
        | "FEA shells"
        | "FEA solids"
        | "Frequency response"
        | "Joints"
        | "Mechanisms"
        | "Modal"
        | "Peridynamics"
        | "Power-train"
        | "Reliability & fatigue"
        | "Robotics"
        | "Springs"
        | "Vehicle" => &[Physics::Mechanics],
        _ => &[],
    }
}

/// Lazily computed metadata for a single demo (skips model-map layout).
struct SingleDemoMeta {
    physics: Vec<omp_core::library::Physics>,
    description: String,
    component_kinds: std::collections::HashSet<String>,
}

/// Builds demo `idx` without running the 2D model-map auto-layout pass.
/// Useful for metadata inspection and 3D thumbnail previews that do not depend on canvas coordinates.
pub fn build_raw(idx: usize) -> Option<Project> {
    all_entries().get(idx).map(|e| (e.build_raw)())
}

fn collect_components_slice(
    comps: &[omp_core::model::Component],
    subs: &[omp_core::subassembly::SubDef],
    visited_subs: &mut std::collections::HashSet<String>,
    out: &mut std::collections::HashSet<String>,
) {
    for c in comps {
        if let Some(sref) = &c.sub {
            if omp_core::circuit::stdcells::STDCELL_NAMES.contains(&sref.def.as_str()) {
                out.insert(format!("stdcell:{}", sref.def));
            }
            collect_subdef_by_name(&sref.def, subs, visited_subs, out);
        } else if !c.kind.is_empty() && c.kind != omp_core::subassembly::KIND {
            out.insert(c.kind.clone());
        }
    }
}

fn collect_subdef_by_name(
    name: &str,
    subs: &[omp_core::subassembly::SubDef],
    visited_subs: &mut std::collections::HashSet<String>,
    out: &mut std::collections::HashSet<String>,
) {
    if !visited_subs.insert(name.to_string()) {
        return;
    }
    if let Some(def) = subs.iter().find(|s| s.name == name) {
        if omp_core::circuit::stdcells::STDCELL_NAMES.contains(&def.name.as_str()) {
            out.insert(format!("stdcell:{}", def.name));
        }
        collect_components_slice(&def.components, subs, visited_subs, out);
        for var in def.variants.values() {
            collect_components_slice(&var.components, subs, visited_subs, out);
        }
    }
}

/// Collects all component `kind` strings used anywhere in `project` (including nested subassemblies
/// and built-in CMOS standard cells under `"stdcell:<name>"`).
pub fn collect_component_kinds(project: &Project) -> std::collections::HashSet<String> {
    let mut out = std::collections::HashSet::new();
    let mut visited_subs = std::collections::HashSet::new();
    collect_components_slice(&project.components, &project.subs, &mut visited_subs, &mut out);
    for frame in &project.nav {
        collect_components_slice(&frame.components, &project.subs, &mut visited_subs, &mut out);
    }
    for sub in &project.subs {
        collect_subdef_by_name(&sub.name, &project.subs, &mut visited_subs, &mut out);
    }
    out
}

static PER_DEMO_META: std::sync::OnceLock<Box<[std::sync::OnceLock<SingleDemoMeta>]>> = std::sync::OnceLock::new();
static DEMO_INDEX_BY_ID: std::sync::OnceLock<std::collections::HashMap<&'static str, usize>> =
    std::sync::OnceLock::new();

fn demo_index(id: &str) -> Option<usize> {
    DEMO_INDEX_BY_ID.get_or_init(|| all_entries().iter().enumerate().map(|(i, e)| (e.id, i)).collect()).get(id).copied()
}

fn demo_meta_at(idx: usize) -> &'static SingleDemoMeta {
    let entries = all_entries();
    let slots = PER_DEMO_META
        .get_or_init(|| (0..entries.len()).map(|_| std::sync::OnceLock::new()).collect::<Vec<_>>().into_boxed_slice());
    slots[idx].get_or_init(|| {
        let e = entries[idx];
        let p = (e.build_raw)();
        let mut v = physics_of(&p);
        for (extra_id, ph) in PHYSICS_EXTRA {
            if *extra_id == e.id && !v.contains(ph) {
                v.push(*ph);
            }
        }
        v.sort();
        let component_kinds = collect_component_kinds(&p);
        SingleDemoMeta { physics: v, description: p.description.to_lowercase(), component_kinds }
    })
}

/// Lazily computes and caches the physics groups of a single demo by id (skips layout and does
/// not construct any other demo).
pub fn demo_physics_for(id: &str) -> Option<&'static [omp_core::library::Physics]> {
    demo_index(id).map(|i| demo_meta_at(i).physics.as_slice())
}

/// Lazily computes and caches the lower-case model description of a single demo by id (skips
/// layout and does not construct any other demo).
pub fn demo_description_for(id: &str) -> Option<&'static str> {
    demo_index(id).map(|i| demo_meta_at(i).description.as_str())
}

/// Per-demo data derived from the built models: physics groups, descriptions, and component kinds.
struct DemoInfo {
    physics: Vec<Vec<omp_core::library::Physics>>,
    /// model descriptions, lower case (for the text search of the example library)
    descriptions: Vec<String>,
    /// component kinds used by each demo (for the component filter tree)
    component_kinds: Vec<std::collections::HashSet<String>>,
}

static DEMO_INFO: std::sync::OnceLock<DemoInfo> = std::sync::OnceLock::new();

fn demo_info() -> &'static DemoInfo {
    DEMO_INFO.get_or_init(|| {
        let n = all_entries().len();
        let mut physics = Vec::with_capacity(n);
        let mut descriptions = Vec::with_capacity(n);
        let mut component_kinds = Vec::with_capacity(n);
        for idx in 0..n {
            let m = demo_meta_at(idx);
            physics.push(m.physics.clone());
            descriptions.push(m.description.clone());
            component_kinds.push(m.component_kinds.clone());
        }
        DemoInfo { physics, descriptions, component_kinds }
    })
}

/// Component kinds used by every demo (same order as [`demos`]), sharing the layout-free metadata
/// pass with [`demo_physics`].
pub fn demo_component_kinds() -> &'static [std::collections::HashSet<String>] {
    &demo_info().component_kinds
}

/// Physics groups of every demo (same order as [`demos`]). Builds each uncached demo's raw model
/// once without layout; use [`demo_physics_for`] for single-demo lookup, [`topic_default_physics`]
/// for O(1) topic filtering, or [`demo_physics_ready`] + [`demo_physics_prefetch`] from the GUI.
pub fn demo_physics() -> &'static [Vec<omp_core::library::Physics>] {
    &demo_info().physics
}

/// The physics groups if they have been computed already.
pub fn demo_physics_ready() -> Option<&'static [Vec<omp_core::library::Physics>]> {
    DEMO_INFO.get().map(|i| i.physics.as_slice())
}

/// Lower-case model descriptions of every demo (same order as [`demos`]) if they have been
/// computed already (together with the physics groups).
pub fn demo_descriptions_ready() -> Option<&'static [String]> {
    DEMO_INFO.get().map(|i| i.descriptions.as_slice())
}

/// Starts computing the physics groups, descriptions, and component kinds in a low-priority
/// background thread (once).
pub fn demo_physics_prefetch() {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        let _ = std::thread::Builder::new().name("omp-demo-meta".into()).stack_size(64 << 20).spawn(|| {
            #[cfg(target_os = "macos")]
            {
                unsafe extern "C" {
                    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
                }
                unsafe {
                    pthread_set_qos_class_self_np(0x09, 0);
                }
            }
            demo_physics();
        });
    });
}

/// Problem types (topics) of the demos in physics group `ph` (all demos for `None`), in registry
/// order, with the number of demos of each. `phys[i]` are the physics groups of demo `i`.
pub fn topics_in(
    demos: &[Demo],
    phys: &[Vec<omp_core::library::Physics>],
    ph: Option<omp_core::library::Physics>,
) -> Vec<(&'static str, usize)> {
    let mut out: Vec<(&'static str, usize)> = vec![];
    for (i, d) in demos.iter().enumerate() {
        if ph.is_some_and(|p| !phys.get(i).is_some_and(|v| v.contains(&p))) {
            continue;
        }
        match out.iter_mut().find(|t| t.0 == d.topic) {
            Some(t) => t.1 += 1,
            None => out.push((d.topic, 1)),
        }
    }
    out
}

pub fn n(v: f64) -> Value {
    Value::Num(v)
}
pub fn v3(a: f64, b: f64, c: f64) -> Value {
    Value::Vec3([a, b, c])
}
pub fn ch(s: &str) -> Value {
    Value::Choice(s.into())
}
pub fn f(spec: FnSpec) -> Value {
    Value::Func(spec)
}
pub fn i(v: i64) -> Value {
    Value::Int(v)
}
pub fn b(v: bool) -> Value {
    Value::Bool(v)
}
/// Text attribute value.
pub fn txt(s: &str) -> Value {
    Value::Text(s.into())
}
/// Boolean attribute value `true` (`b` is taken by the builder variable in most examples).
pub fn yes() -> Value {
    Value::Bool(true)
}
/// Boolean attribute value `false`.
pub fn no() -> Value {
    Value::Bool(false)
}
/// Function attribute with a constant value.
pub fn fc(v: f64) -> Value {
    Value::Func(FnSpec::Const { v })
}
/// Minimum-jerk blend of a move from rest to rest: 0 at s = 0, 1 at s = 1, zero velocity and acceleration at both ends.
pub fn min_jerk(s: f64) -> f64 {
    s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
}

/// Builder used by the examples.
pub struct B {
    pub p: Project,
}

impl B {
    pub fn new(name: &str, desc: &str) -> B {
        B { p: Project { name: name.into(), description: desc.into(), ..Default::default() } }
    }
    /// Adds a component; joints given a `pos` are placed in absolute coordinates, bodies
    /// given a `mass` use it (scaled inertia).
    pub fn add(&mut self, kind: &str, name: &str, x: f32, y: f32, params: &[(&str, Value)]) -> u32 {
        let id = self.p.add(kind, [x, y]);
        self.p.rename(id, name);
        for (k, v) in params {
            self.p.set(id, k, v.clone());
        }
        let has = |k: &str| params.iter().any(|(x, _)| *x == k);
        let def = omp_core::library::def(kind);
        if def.map(|d| d.has_location()).unwrap_or(false) && has("pos") && !has("loc_mode") {
            self.p.set(id, "loc_mode", ch("Absolute"));
        }
        if kind == "body" && has("mass") && !has("mass_mode") {
            self.p.set(id, "mass_mode", ch("Given mass (scaled inertia)"));
        }
        if kind == "body"
            && params.iter().any(|(k, v)| *k == "mass_mode" && matches!(v, Value::Choice(s) if s == "Point mass"))
        {
            if let Some(aid) = self.p.comp(id).and_then(|c| c.geom.as_ref().map(|g| g.asset_id)) {
                if let Some(c) = self.p.comp_mut(id) {
                    c.geom = None;
                }
                if !self.p.is_geometry_referenced(aid) {
                    self.p.geometries.retain(|g| g.id != aid);
                }
            }
        }
        id
    }
    pub fn con(&mut self, a: u32, pa: &str, b: u32, pb: &str) {
        self.p.connect((a, pa), (b, pb));
    }
    pub fn note(&mut self, x: f32, y: f32, text: &str) {
        self.p.notes.push(Note { pos: [x, y], text: text.into() });
    }
    /// Fixed support wired to `interface` of component `c`.
    pub fn fix(&mut self, c: u32, interface: &str, x: f32, y: f32) -> u32 {
        let s = self.add("fixed_support", &format!("Support{}", self.p.components.len()), x, y, &[]);
        self.con(s, "to", c, interface);
        s
    }
    /// Adds a [`GeometryAsset`] to the project and returns its ID.
    pub fn add_geom(&mut self, asset: GeometryAsset) -> u32 {
        self.p.add_geometry(asset)
    }

    /// Binds component `comp_id` to an existing `GeometryAsset` (`asset_id`), pruning any orphaned auto-default asset.
    pub fn bind_geom(&mut self, comp_id: u32, asset_id: u32) {
        self.bind_geom_ext(comp_id, asset_id, None, None);
    }

    /// Binds component `comp_id` to an existing `GeometryAsset` with optional multi-region tag and 2D open profile name.
    pub fn bind_geom_ext(&mut self, comp_id: u32, asset_id: u32, region: Option<&str>, profile: Option<&str>) {
        let prev = self.p.comp(comp_id).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
        self.p.bind_geometry(comp_id, asset_id, region.map(str::to_string), profile.map(str::to_string));
        if let Some(old_id) = prev
            && old_id != asset_id
        {
            let still_used = self.p.components.iter().any(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == old_id));
            if !still_used {
                self.p.geometries.retain(|a| a.id != old_id);
            }
        }
    }

    /// Adds `asset` to the project, binds it to `comp_id`, syncs interfaces, and returns the new asset ID.
    pub fn set_geom(&mut self, comp_id: u32, asset: GeometryAsset) -> u32 {
        let id = self.add_geom(asset);
        self.bind_geom(comp_id, id);
        id
    }

    /// Adds `asset` with explicit mesh settings, binds it to `comp_id`, and returns the new asset ID.
    pub fn set_geom_mesh(
        &mut self,
        comp_id: u32,
        mut asset: GeometryAsset,
        shape: ElemShape,
        size: f64,
        min_size: f64,
        growth: f64,
    ) -> u32 {
        asset.mesh_spec = Some(MeshSpec { enabled: true, shape, size, min_size, growth, ..Default::default() });
        self.set_geom(comp_id, asset)
    }

    /// Updates the mesh sizing on the `GeometryAsset` currently bound to `comp_id`.
    pub fn set_geom_size(&mut self, comp_id: u32, size: f64, min_size: f64, growth: f64) {
        let Some(aid) = self.p.comp(comp_id).and_then(|c| c.geom.as_ref().map(|g| g.asset_id)) else { return };
        if let Some(a) = self.p.geometry_mut(aid) {
            let spec = a.mesh_spec.get_or_insert_with(MeshSpec::default);
            spec.enabled = true;
            spec.size = size;
            spec.min_size = min_size;
            spec.growth = growth;
        }
    }
}

pub fn geom_union(shape: GeomOp) -> GeomFeature {
    GeomFeature { id: 0, name: String::new(), enabled: true, op: BoolOpOrMod::Union, region: None, shape }
}

pub fn geom_sub(shape: GeomOp) -> GeomFeature {
    GeomFeature { id: 0, name: String::new(), enabled: true, op: BoolOpOrMod::Subtract, region: None, shape }
}

pub fn geom_inter(shape: GeomOp) -> GeomFeature {
    GeomFeature { id: 0, name: String::new(), enabled: true, op: BoolOpOrMod::Intersect, region: None, shape }
}

pub fn geom_iface(name: &str, entity_kind: GeomEntityKind, sel: GeomSelector) -> GeomInterfaceDef {
    GeomInterfaceDef {
        name: name.into(),
        entity_kind,
        selectors: vec![sel],
        surface_only: true,
        frame_axis: None,
        default_domain: None,
    }
}

pub fn plane_iface(name: &str, point: [f64; 3], normal: [f64; 3]) -> GeomInterfaceDef {
    geom_iface(name, GeomEntityKind::Face, GeomSelector::Plane { point, normal, tol: 1e-6 })
}

pub fn near_iface(name: &str, point: [f64; 3]) -> GeomInterfaceDef {
    geom_iface(name, GeomEntityKind::Point, GeomSelector::Nearest { point })
}

pub fn box_iface(name: &str, min: [f64; 3], max: [f64; 3]) -> GeomInterfaceDef {
    geom_iface(name, GeomEntityKind::Face, GeomSelector::Box { min, max })
}

pub fn all_iface(name: &str) -> GeomInterfaceDef {
    GeomInterfaceDef {
        name: name.into(),
        entity_kind: GeomEntityKind::Volume,
        selectors: vec![GeomSelector::All],
        surface_only: false,
        frame_axis: None,
        default_domain: None,
    }
}

pub fn point_iface(name: &str, pt: [f64; 3], axis: Option<[f64; 3]>) -> GeomInterfaceDef {
    GeomInterfaceDef {
        name: name.into(),
        entity_kind: GeomEntityKind::Point,
        selectors: vec![GeomSelector::Nearest { point: pt }],
        surface_only: true,
        frame_axis: axis,
        default_domain: None,
    }
}

pub fn cad_face_iface(name: &str, feature: u32, face: u32) -> GeomInterfaceDef {
    geom_iface(name, GeomEntityKind::Face, GeomSelector::CadFace { feature, face })
}

/// 3D solid box `[lo, hi]` with named interfaces and mesh size.
pub fn solid_box_asset(lo: [f64; 3], hi: [f64; 3], ifaces: Vec<GeomInterfaceDef>, size: f64) -> GeometryAsset {
    let center = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let sz = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    GeometryAsset {
        name: "SolidBox".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box { center: v3_num(center), size: v3_num(sz), rot_deg: v3_num([0.0; 3]) })],
        interfaces: ifaces,
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Tet4,
            size,
            min_size: size,
            growth: 1.3,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// 1D polyline part with `"end A"` and `"end B"` interfaces plus mesh size.
pub fn line_asset(pts: Vec<[f64; 3]>, mut ifaces: Vec<GeomInterfaceDef>, size: f64) -> GeometryAsset {
    let (a, z) = (pts[0], pts[pts.len() - 1]);
    let mut v = vec![near_iface("end A", a), near_iface("end B", z)];
    v.append(&mut ifaces);
    let shape = if pts.len() == 2 {
        GeomOp::Line { a: v3_num(a), b: v3_num(z) }
    } else {
        GeomOp::Polyline { pts: pts.into_iter().map(v3_num).collect(), closed: false }
    };
    GeometryAsset {
        name: "Line".into(),
        dim: GeomDim::D1,
        features: vec![geom_union(shape)],
        interfaces: v,
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Seg2,
            size,
            min_size: size,
            growth: 1.3,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// 2D planar shell in the XY plane with named interfaces and mesh size.
pub fn shell_asset(features: Vec<GeomFeature>, ifaces: Vec<GeomInterfaceDef>, size: f64) -> GeometryAsset {
    GeometryAsset {
        name: "Shell".into(),
        dim: GeomDim::D2,
        features,
        interfaces: ifaces,
        mesh_spec: Some(MeshSpec {
            enabled: true,
            shape: ElemShape::Quad4,
            size,
            min_size: size,
            growth: 1.3,
            ..Default::default()
        }),
        ..Default::default()
    }
}

pub fn box_asset(name: &str, center: [f64; 3], size: [f64; 3], rot: [f64; 3]) -> GeometryAsset {
    let mut a = omp_core::geom::convert::box3d(name, center, size, rot);
    a.mesh_spec = None;
    a
}

pub fn sphere_asset(name: &str, center: [f64; 3], r: f64) -> GeometryAsset {
    let mut a = omp_core::geom::convert::sphere(name, center, r);
    a.mesh_spec = None;
    a
}

pub fn cyl_asset(name: &str, a: [f64; 3], b: [f64; 3], r: f64) -> GeometryAsset {
    let mut asset = omp_core::geom::convert::cylinder(name, a, b, r);
    asset.mesh_spec = None;
    asset
}

pub fn cone_asset(name: &str, a: [f64; 3], b: [f64; 3], ra: f64, rb: f64) -> GeometryAsset {
    let mut asset = omp_core::geom::convert::cone(name, a, b, ra, rb);
    asset.mesh_spec = None;
    asset
}

pub fn rect_asset(name: &str, center: [f64; 2], size: [f64; 2], angle: f64) -> GeometryAsset {
    let mut a = omp_core::geom::convert::rect2d(name, center, size, angle);
    a.mesh_spec = None;
    a
}

pub fn circle_asset(name: &str, center: [f64; 2], r: f64) -> GeometryAsset {
    let mut a = omp_core::geom::convert::circle2d(name, center, r);
    a.mesh_spec = None;
    a
}

pub fn poly_asset(name: &str, pts: Vec<[f64; 2]>) -> GeometryAsset {
    let mut a = omp_core::geom::convert::polygon2d(name, &pts);
    a.mesh_spec = None;
    a
}

pub fn pnum(v: f64) -> ParamNum {
    ParamNum::num(v)
}

pub fn pv2(v: [f64; 2]) -> [ParamNum; 2] {
    v2_num(v)
}

pub fn pv3(v: [f64; 3]) -> [ParamNum; 3] {
    v3_num(v)
}

/// Registers the built-in example library with `omp_core::demo_registry`.
pub fn register() {
    omp_core::demo_registry::register_demo_provider(omp_core::demo_registry::DemoProvider {
        build_by_id_or_index: |id| {
            let all = demos();
            if let Ok(i) = id.parse::<usize>()
                && let Some(d) = all.get(i)
            {
                return Ok((d.build)());
            }
            all.iter()
                .find(|d| d.id == id)
                .map(|d| (d.build)())
                .ok_or_else(|| format!("no example '{id}' (see GET /api/v1/examples)"))
        },
        list_examples_json: |q, dim, want| {
            demo_physics_prefetch();
            let phys = demo_physics_ready();
            let q = q.map(|s| s.to_lowercase());
            demos()
                .iter()
                .enumerate()
                .filter(|(i, d)| {
                    q.as_ref().is_none_or(|q| {
                        d.id.to_lowercase().contains(q)
                            || d.name.to_lowercase().contains(q)
                            || d.topic.to_lowercase().contains(q)
                    }) && dim.is_none_or(|x| d.has_dim(x))
                        && want.is_none_or(|w| phys.and_then(|p| p.get(*i)).is_some_and(|v| v.contains(&w)))
                })
                .map(|(i, d)| {
                    serde_json::json!({
                        "index": i, "id": d.id, "name": d.name, "topic": d.topic, "dim": d.dim,
                        "complexity": format!("{:?}", d.complexity),
                        "physics": phys.and_then(|p| p.get(i)).map(|v| v.iter().map(|x| x.name()).collect::<Vec<_>>()).unwrap_or_default(),
                    })
                })
                .collect()
        },
        example_meta: |id| {
            let all = demos();
            all.iter()
                .enumerate()
                .find(|(i, d)| d.id == id || i.to_string() == id)
                .map(|(i, d)| (i, d.id, d.topic, d.dim))
        },
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use omp_core::library::Physics;

    #[test]
    fn topic_default_physics_and_lazy_single_demo_lookup() {
        assert_eq!(topic_default_physics("Electrical circuits"), &[Physics::Electric]);
        assert_eq!(topic_default_physics("Heat transfer"), &[Physics::Thermal]);
        assert_eq!(topic_default_physics("Acoustics (WBM)"), &[Physics::Acoustics]);
        assert_eq!(topic_default_physics("Refrigeration"), &[Physics::Fluids, Physics::Thermal]);
        assert_eq!(topic_default_physics("Fluid–structure interaction"), &[Physics::Cfd, Physics::Mechanics]);
        assert_eq!(topic_default_physics("Power-train"), &[Physics::Mechanics]);
        assert!(topic_default_physics("Applications").is_empty());

        let phys = demo_physics_for("el_rlc_step").expect("el_rlc_step registered");
        assert!(phys.contains(&Physics::Electric));
        let desc = demo_description_for("el_rlc_step").expect("el_rlc_step description");
        assert!(!desc.is_empty());
        assert!(demo_physics_for("__unknown_demo__").is_none());
        assert!(demo_description_for("__unknown_demo__").is_none());
    }
}
