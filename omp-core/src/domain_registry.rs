//! Static and runtime registry of physics domains ([`DomainDescriptor`]).
//!
//! Migrated physics domains expose a single [`DomainDescriptor`] holding their component
//! definitions, model validation hook, per-attribute help overrides, component documentation
//! notes, and optional schema migration hook. Built-in domains live in [`builtin_domains`];
//! external or extension crates register additional domains at runtime via [`register_domain`] so
//! out-of-tree component kinds enter the library, validator, and documentation through the exact
//! same path as built-in domains.
//!
//! `engine` layer: depends on `kernel` (`issue`), `schema` (`comp_def`, `model`), and migrated
//! `domains` modules.

use crate::comp_def::{CompChannelSpec, CompDef, Physics};
use crate::issue::Issue;
use crate::model::Project;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{OnceLock, RwLock};

/// Predicate selecting whether a registered domain's standalone runner handles `project`.
pub type StandaloneMatchFn = fn(&Project) -> bool;

/// Standalone solver callback invoked by [`crate::run`] when no Chrono system is required.
pub type StandaloneRunFn = fn(
    &Project,
    usize,
    &AtomicBool,
    &mut dyn FnMut(f32),
    &mut dyn FnMut(&str),
) -> Result<crate::run::CaseResult, String>;

/// Optional assembly hook invoked with the mutable assembly context [`crate::assemble::Ctx`].
pub type AssembleHookFn = fn(&mut crate::assemble::Ctx, &Project) -> Result<(), String>;

/// Static metadata and lifecycle hooks for one physics domain.
#[derive(Clone, Copy)]
pub struct DomainDescriptor {
    /// Stable lowercase domain identifier (e.g. `"valvetrain"`, `"tendon"`, `"hydroelastic"`).
    pub id: &'static str,
    /// Component kind prefixes (or exact kind names) owned by this domain (e.g. `&["vt_"]`).
    pub kind_prefixes: &'static [&'static str],
    /// Component library definitions contributed by this domain.
    pub defs: fn() -> Vec<CompDef>,
    /// Optional model-validation hook invoked by [`crate::validate::check`].
    pub validate: Option<fn(&Project, &mut Vec<Issue>)>,
    /// Optional per-attribute help lookup `(kind, param_key) -> Option<&'static str>` consulted
    /// by [`crate::docs::param_help`].
    pub specific_help: Option<fn(&str, &str) -> Option<&'static str>>,
    /// Optional component documentation notes lookup `kind -> Option<&'static str>` consulted by
    /// [`crate::docs::component_doc`].
    pub channel_notes: Option<fn(&str) -> Option<&'static str>>,
    /// Optional project migration hook called during schema upgrades.
    pub migrate: Option<fn(&mut Project, &mut Vec<String>)>,
    /// Optional physics classification hook replacing central branches in [`crate::library::CompDef::physics`].
    pub physics: Option<fn(&CompDef) -> Option<Vec<Physics>>>,
    /// Optional import-only component description override (`kind -> description`).
    pub import_only_desc: Option<fn(&str) -> Option<&'static str>>,
    /// Optional structured result-channel catalog for a component kind (`kind -> specs`).
    pub channels: Option<fn(&str) -> &'static [CompChannelSpec]>,
    /// Optional Chrono assembly hook for out-of-tree or migrated domains.
    pub assemble: Option<AssembleHookFn>,
    /// Optional predicate matching projects that this domain can solve standalone.
    pub standalone_matches: Option<StandaloneMatchFn>,
    /// Optional standalone solver entrypoint matching `standalone_matches`.
    pub standalone_run: Option<StandaloneRunFn>,
    /// Optional domain modeling guidance fragment for assistant prompts / documentation.
    pub prompt_guide: Option<&'static str>,
}

impl DomainDescriptor {
    /// Returns `true` if `kind` matches any prefix in [`Self::kind_prefixes`].
    pub fn matches_kind(&self, kind: &str) -> bool {
        self.kind_prefixes.iter().any(|p| !p.is_empty() && kind.starts_with(p))
    }
}

static BUILTIN_DOMAINS: &[DomainDescriptor] = &[
    DomainDescriptor {
        id: "valvetrain",
        kind_prefixes: &["vt_"],
        defs: crate::valvetrain::defs,
        validate: Some(crate::valvetrain::validate),
        specific_help: Some(crate::valvetrain::specific_help),
        channel_notes: Some(crate::valvetrain::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "tendon",
        kind_prefixes: &["spatial_tendon", "mimic_joint"],
        defs: crate::tendon::defs,
        validate: Some(crate::tendon::validate),
        specific_help: Some(crate::tendon::specific_help),
        channel_notes: Some(crate::tendon::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "hydroelastic",
        kind_prefixes: &["hydroelastic_contact"],
        defs: crate::hydroelastic::defs,
        validate: Some(crate::hydroelastic::validate),
        specific_help: Some(crate::hydroelastic::specific_help),
        channel_notes: Some(crate::hydroelastic::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "bearing",
        kind_prefixes: &["bearing_"],
        defs: crate::bearing::defs,
        validate: Some(crate::bearing::validate),
        specific_help: Some(crate::bearing::specific_help),
        channel_notes: Some(crate::bearing::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "hyd",
        kind_prefixes: &["hyd_"],
        defs: crate::hyd::defs,
        validate: None,
        specific_help: Some(crate::hyd::specific_help),
        channel_notes: Some(crate::hyd::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "refrig",
        kind_prefixes: &["ref_"],
        defs: crate::refrig::defs,
        validate: Some(crate::refrig::validate),
        specific_help: Some(crate::refrig::specific_help),
        channel_notes: Some(crate::refrig::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "mpm",
        kind_prefixes: &["mpm_"],
        defs: crate::mpm::defs,
        validate: Some(crate::mpm::validate),
        specific_help: Some(crate::mpm::specific_help),
        channel_notes: Some(crate::mpm::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "robotics",
        kind_prefixes: &["ctl_lidar_localize"],
        defs: crate::robotics::defs,
        validate: None,
        specific_help: Some(crate::robotics::specific_help),
        channel_notes: Some(crate::robotics::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "soft",
        kind_prefixes: &["soft_"],
        defs: crate::soft::defs,
        validate: Some(crate::soft::validate),
        specific_help: Some(crate::soft::specific_help),
        channel_notes: Some(crate::soft::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "life",
        kind_prefixes: &["ctl_life_"],
        defs: crate::life::defs,
        validate: Some(crate::life::validate),
        specific_help: Some(crate::life::specific_help),
        channel_notes: Some(crate::life::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "rotordyn",
        kind_prefixes: &["rotor_dynamics"],
        defs: crate::rotordyn::defs,
        validate: Some(crate::rotordyn::validate),
        specific_help: Some(crate::rotordyn::specific_help),
        channel_notes: Some(crate::rotordyn::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "vbd",
        kind_prefixes: &["vbd_"],
        defs: crate::vbd::defs,
        validate: Some(crate::vbd::validate),
        specific_help: Some(crate::vbd::specific_help),
        channel_notes: Some(crate::vbd::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "hydro",
        kind_prefixes: &["hydro_body"],
        defs: crate::hydro::defs,
        validate: Some(crate::hydro::validate),
        specific_help: Some(crate::hydro::specific_help),
        channel_notes: Some(crate::hydro::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "sensors",
        kind_prefixes: &["sens_", "sensor_", "ctl_vision_measure"],
        defs: crate::sensors::defs,
        validate: Some(crate::sensors::validate),
        specific_help: Some(crate::sensors::specific_help),
        channel_notes: Some(crate::sensors::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "am",
        kind_prefixes: &["am_", "weld_process", "heat_source_moving"],
        defs: crate::am::defs,
        validate: Some(crate::am::validate),
        specific_help: Some(crate::am::specific_help),
        channel_notes: Some(crate::am::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "electrochem",
        kind_prefixes: &["echem_"],
        defs: crate::electrochem::defs,
        validate: Some(crate::electrochem::validate),
        specific_help: Some(crate::electrochem::specific_help),
        channel_notes: Some(crate::electrochem::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "mhd",
        kind_prefixes: &["mhd_", "th_point_kinetics"],
        defs: crate::mhd::defs,
        validate: Some(crate::mhd::validate),
        specific_help: Some(crate::mhd::specific_help),
        channel_notes: Some(crate::mhd::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "rf",
        kind_prefixes: &[
            "rf_cavity_3d",
            "rf_fdtd_3d",
            "rf_em_2d",
            "rf_antenna",
            "rf_tline",
            "rf_microwave_heating",
        ],
        defs: crate::rf::defs,
        validate: Some(crate::rf::validate),
        specific_help: Some(crate::rf::specific_help),
        channel_notes: Some(crate::rf::channel_notes),
        migrate: None,
        physics: Some(crate::rf::physics),
        import_only_desc: Some(crate::rf::import_only_desc),
        channels: None,
        assemble: None,
        standalone_matches: Some(crate::rf::rf_only),
        standalone_run: Some(crate::rf::standalone_run),
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "acoustics1d",
        kind_prefixes: &["duct_", "rayl_radiator"],
        defs: crate::acoustics1d::defs,
        validate: Some(crate::acoustics1d::validate),
        specific_help: Some(crate::acoustics1d::specific_help),
        channel_notes: Some(crate::acoustics1d::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "aero",
        kind_prefixes: &["wind_rotor"],
        defs: crate::aero::defs,
        validate: Some(crate::aero::validate),
        specific_help: Some(crate::aero::specific_help),
        channel_notes: Some(crate::aero::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "sph",
        kind_prefixes: &["sph_"],
        defs: crate::sph::defs,
        validate: Some(crate::sph::validate),
        specific_help: Some(crate::sph::specific_help),
        channel_notes: Some(crate::sph::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "chem",
        kind_prefixes: &["chem_"],
        defs: crate::chem::defs,
        validate: Some(crate::chem::validate),
        specific_help: Some(crate::chem::specific_help),
        channel_notes: Some(crate::chem::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "plc",
        kind_prefixes: &["ctl_plc"],
        defs: crate::plc::defs,
        validate: Some(crate::plc::validate),
        specific_help: Some(crate::plc::specific_help),
        channel_notes: Some(crate::plc::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "rom",
        kind_prefixes: &["rom_"],
        defs: crate::rom::defs,
        validate: Some(crate::rom::validate),
        specific_help: Some(crate::rom::specific_help),
        channel_notes: Some(crate::rom::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "wbm",
        kind_prefixes: &["wbm_", "ac_"],
        defs: crate::wbm_link::defs,
        validate: None,
        specific_help: Some(crate::wbm_link::specific_help),
        channel_notes: Some(crate::wbm_link::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "vehicle",
        kind_prefixes: &["vehicle_", "veh_"],
        defs: crate::vehicle::defs,
        validate: None,
        specific_help: Some(crate::vehicle::specific_help),
        channel_notes: Some(crate::vehicle::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "fe",
        kind_prefixes: &["fe_"],
        defs: crate::fe::defs,
        validate: None,
        specific_help: Some(crate::fe::specific_help),
        channel_notes: Some(crate::fe::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "pde",
        kind_prefixes: &["pde_", "vibroacoustic_cavity", "fvm_", "solid_", "rf_waveguide_2d", "topopt_simp_2d"],
        defs: crate::pde::defs,
        validate: Some(crate::pde::validate),
        specific_help: Some(crate::pde::specific_help),
        channel_notes: Some(crate::pde::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "topopt",
        kind_prefixes: &[
            "topopt_ipm_motor",
            "topopt_implicit_housing",
            "topopt_fluid_cht",
            "topopt_solid_adv",
            "topopt_solid_3d",
            "topopt_wave",
        ],
        defs: crate::topopt::defs,
        validate: Some(crate::topopt::validate),
        specific_help: Some(crate::topopt::specific_help),
        channel_notes: Some(crate::topopt::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "circuit",
        kind_prefixes: &["el_"],
        defs: crate::circuit::defs,
        validate: None,
        specific_help: Some(crate::circuit::specific_help),
        channel_notes: Some(crate::circuit::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "mag",
        kind_prefixes: &["mag_"],
        defs: crate::mag::defs,
        validate: None,
        specific_help: Some(crate::mag::specific_help),
        channel_notes: Some(crate::mag::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "control",
        kind_prefixes: &["ctl_"],
        defs: crate::control::all_defs,
        validate: Some(crate::control::validate_all),
        specific_help: Some(crate::control::specific_help),
        channel_notes: Some(crate::control::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "thermal",
        kind_prefixes: &["th_"],
        defs: crate::thermal::all_defs,
        validate: None,
        specific_help: Some(crate::thermal::specific_help),
        channel_notes: Some(crate::thermal::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "gas",
        kind_prefixes: &["gas_"],
        defs: crate::gas::defs,
        validate: None,
        specific_help: Some(crate::gas::specific_help),
        channel_notes: Some(crate::gas::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
    DomainDescriptor {
        id: "cfd",
        kind_prefixes: &["cfd_"],
        defs: crate::cfd::defs,
        validate: None,
        specific_help: Some(crate::cfd::specific_help),
        channel_notes: Some(crate::cfd::channel_notes),
        migrate: None,
        physics: None,
        import_only_desc: None,
        channels: None,
        assemble: None,
        standalone_matches: None,
        standalone_run: None,
        prompt_guide: None,
    },
];

static HAS_EXTRA: AtomicBool = AtomicBool::new(false);

fn extra_store() -> &'static RwLock<Vec<DomainDescriptor>> {
    static EXTRA: OnceLock<RwLock<Vec<DomainDescriptor>>> = OnceLock::new();
    EXTRA.get_or_init(|| RwLock::new(Vec::new()))
}

fn extra_defs_index() -> &'static RwLock<HashMap<&'static str, (&'static str, &'static CompDef)>> {
    static EXTRA_DEFS: OnceLock<RwLock<HashMap<&'static str, (&'static str, &'static CompDef)>>> = OnceLock::new();
    EXTRA_DEFS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Returns the statically registered built-in physics domains.
pub fn builtin_domains() -> &'static [DomainDescriptor] {
    BUILTIN_DOMAINS
}

/// Registers an additional physics domain process-wide so out-of-tree crates can contribute
/// component definitions, validation, documentation, and migrations through the same path as
/// built-in domains.
///
/// Built-in domain ids cannot be replaced (calls with an empty `id` or a built-in `id` are
/// ignored). Re-registering an existing dynamic `id` replaces its previous descriptor.
pub fn register_domain(desc: DomainDescriptor) {
    if desc.id.is_empty() || BUILTIN_DOMAINS.iter().any(|d| d.id == desc.id) {
        return;
    }
    let new_defs: &'static [CompDef] = Box::leak((desc.defs)().into_boxed_slice());
    {
        let mut idx = extra_defs_index().write().unwrap_or_else(|e| e.into_inner());
        idx.retain(|_, (dom_id, _)| *dom_id != desc.id);
        for d in new_defs {
            idx.insert(d.kind, (desc.id, d));
        }
    }
    {
        let mut guard = extra_store().write().unwrap_or_else(|e| e.into_inner());
        guard.retain(|d| d.id != desc.id);
        guard.push(desc);
    }
    HAS_EXTRA.store(true, Ordering::Release);
}

/// Returns a snapshot of every registered domain: all [`builtin_domains`] followed by any
/// domains registered at runtime via [`register_domain`].
pub fn all_domains() -> Vec<DomainDescriptor> {
    if !HAS_EXTRA.load(Ordering::Acquire) {
        return BUILTIN_DOMAINS.to_vec();
    }
    let guard = extra_store().read().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::with_capacity(BUILTIN_DOMAINS.len() + guard.len());
    out.extend_from_slice(BUILTIN_DOMAINS);
    out.extend_from_slice(&guard);
    out
}

/// Looks up a component definition contributed by a dynamically registered domain (used by
/// [`crate::library::def`] when [`register_domain`] is called after [`crate::library::library`]
/// has already initialized its static slice).
pub fn extra_def(kind: &str) -> Option<&'static CompDef> {
    if !HAS_EXTRA.load(Ordering::Acquire) {
        return None;
    }
    extra_defs_index().read().unwrap_or_else(|e| e.into_inner()).get(kind).map(|(_, d)| *d)
}

/// Resolves the [`DomainDescriptor::id`] owning `kind`, consulting [`builtin_domains`] first and
/// then any runtime-registered domains.
pub fn domain_id_for_kind(kind: &str) -> Option<&'static str> {
    for d in BUILTIN_DOMAINS {
        if d.matches_kind(kind) {
            return Some(d.id);
        }
    }
    if !HAS_EXTRA.load(Ordering::Acquire) {
        return None;
    }
    {
        let guard = extra_store().read().unwrap_or_else(|e| e.into_inner());
        for d in guard.iter() {
            if d.matches_kind(kind) {
                return Some(d.id);
            }
        }
    }
    extra_defs_index().read().unwrap_or_else(|e| e.into_inner()).get(kind).map(|(id, _)| *id)
}

/// Looks up per-attribute help text across all built-in and registered domains.
pub fn specific_help(kind: &str, key: &str) -> Option<&'static str> {
    for d in BUILTIN_DOMAINS {
        if let Some(f) = d.specific_help
            && (d.matches_kind(kind) || d.kind_prefixes.is_empty())
            && let Some(h) = f(kind, key)
        {
            return Some(h);
        }
    }
    if !HAS_EXTRA.load(Ordering::Acquire) {
        return None;
    }
    let snapshot: Vec<DomainDescriptor> = extra_store().read().unwrap_or_else(|e| e.into_inner()).clone();
    for d in snapshot {
        if let Some(f) = d.specific_help
            && (d.matches_kind(kind) || d.kind_prefixes.is_empty())
            && let Some(h) = f(kind, key)
        {
            return Some(h);
        }
    }
    None
}

/// Looks up component reference-page notes across all built-in and registered domains.
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    for d in BUILTIN_DOMAINS {
        if let Some(f) = d.channel_notes
            && (d.matches_kind(kind) || d.kind_prefixes.is_empty())
            && let Some(n) = f(kind)
        {
            return Some(n);
        }
    }
    if !HAS_EXTRA.load(Ordering::Acquire) {
        return None;
    }
    let snapshot: Vec<DomainDescriptor> = extra_store().read().unwrap_or_else(|e| e.into_inner()).clone();
    for d in snapshot {
        if let Some(f) = d.channel_notes
            && (d.matches_kind(kind) || d.kind_prefixes.is_empty())
            && let Some(n) = f(kind)
        {
            return Some(n);
        }
    }
    None
}

/// Runs the `validate` hook of every built-in and dynamically registered domain.
pub fn validate_all(p: &Project, out: &mut Vec<Issue>) {
    for d in all_domains() {
        if let Some(v) = d.validate {
            v(p, out);
        }
    }
}

/// Runs the `migrate` hook of every built-in and dynamically registered domain.
pub fn migrate_all(p: &mut Project, notes: &mut Vec<String>) {
    for d in all_domains() {
        if let Some(m) = d.migrate {
            m(p, notes);
        }
    }
}

/// Resolves physics classifications across built-in and dynamically registered domains.
pub fn physics_for(def: &CompDef) -> Option<Vec<Physics>> {
    for d in BUILTIN_DOMAINS {
        if let Some(f) = d.physics
            && (d.matches_kind(def.kind) || d.kind_prefixes.is_empty())
            && let Some(p) = f(def)
        {
            return Some(p);
        }
    }
    if !HAS_EXTRA.load(Ordering::Acquire) {
        return None;
    }
    let snapshot: Vec<DomainDescriptor> = extra_store().read().unwrap_or_else(|e| e.into_inner()).clone();
    for d in snapshot {
        if let Some(f) = d.physics
            && (d.matches_kind(def.kind) || d.kind_prefixes.is_empty())
            && let Some(p) = f(def)
        {
            return Some(p);
        }
    }
    None
}

/// Looks up an import-only standalone component description override across registered domains.
pub fn import_only_description(kind: &str) -> Option<&'static str> {
    for d in BUILTIN_DOMAINS {
        if let Some(f) = d.import_only_desc
            && (d.matches_kind(kind) || d.kind_prefixes.is_empty())
            && let Some(desc) = f(kind)
        {
            return Some(desc);
        }
    }
    if !HAS_EXTRA.load(Ordering::Acquire) {
        return None;
    }
    let snapshot: Vec<DomainDescriptor> = extra_store().read().unwrap_or_else(|e| e.into_inner()).clone();
    for d in snapshot {
        if let Some(f) = d.import_only_desc
            && (d.matches_kind(kind) || d.kind_prefixes.is_empty())
            && let Some(desc) = f(kind)
        {
            return Some(desc);
        }
    }
    None
}

/// Returns structured result-channel metadata for `kind`, or `&[]` if none is registered.
pub fn channels_for(kind: &str) -> &'static [CompChannelSpec] {
    for d in BUILTIN_DOMAINS {
        if let Some(f) = d.channels
            && (d.matches_kind(kind) || d.kind_prefixes.is_empty())
        {
            let ch = f(kind);
            if !ch.is_empty() {
                return ch;
            }
        }
    }
    if !HAS_EXTRA.load(Ordering::Acquire) {
        return &[];
    }
    let snapshot: Vec<DomainDescriptor> = extra_store().read().unwrap_or_else(|e| e.into_inner()).clone();
    for d in snapshot {
        if let Some(f) = d.channels
            && (d.matches_kind(kind) || d.kind_prefixes.is_empty())
        {
            let ch = f(kind);
            if !ch.is_empty() {
                return ch;
            }
        }
    }
    &[]
}

/// Collects `(domain_id, prompt_guide)` pairs from all domains that publish prompt guidance.
pub fn prompt_guides() -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::new();
    for d in all_domains() {
        if let Some(guide) = d.prompt_guide {
            out.push((d.id, guide));
        }
    }
    out
}

/// Attempts to dispatch `project` to a registered domain's standalone solver hook.
pub fn try_run_standalone(
    project: &Project,
    case: usize,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
    live: &mut dyn FnMut(&str),
) -> Option<Result<crate::run::CaseResult, String>> {
    for d in all_domains() {
        if let (Some(matches_fn), Some(run_fn)) = (d.standalone_matches, d.standalone_run)
            && matches_fn(project)
        {
            return Some(run_fn(project, case, cancel, progress, live));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comp_def::{Cat, Dim, num};

    #[test]
    fn builtin_domains_cover_pilot_kinds() {
        let builtins = builtin_domains();
        assert!(builtins.iter().any(|d| d.id == "valvetrain"));
        assert!(builtins.iter().any(|d| d.id == "tendon"));
        assert!(builtins.iter().any(|d| d.id == "hydroelastic"));

        assert_eq!(domain_id_for_kind("vt_cam"), Some("valvetrain"));
        assert_eq!(domain_id_for_kind("vt_spring"), Some("valvetrain"));
        assert_eq!(domain_id_for_kind("spatial_tendon"), Some("tendon"));
        assert_eq!(domain_id_for_kind("mimic_joint"), Some("tendon"));
        assert_eq!(domain_id_for_kind("hydroelastic_contact"), Some("hydroelastic"));

        for kind in ["vt_cam", "vt_pushrod", "vt_spring", "spatial_tendon", "mimic_joint", "hydroelastic_contact"] {
            assert!(channel_notes(kind).is_some_and(|n| !n.trim().is_empty()), "missing channel_notes for {kind}");
            assert!(crate::library::def(kind).is_some(), "missing library::def for {kind}");
        }
    }

    fn ext_defs() -> Vec<CompDef> {
        vec![CompDef {
            kind: "__test_ext_block",
            name: "Test Extension Block",
            dim: Dim::D0,
            cat: Cat::Connection,
            also: &[],
            icon: "T",
            chrono: "Extension test",
            description: "Synthetic component for domain_registry runtime registration test.",
            interfaces: vec![],
            params: vec![num("gain", "Gain", "Main", "-", 1.0)],
        }]
    }

    fn ext_validate(p: &Project, out: &mut Vec<Issue>) {
        for c in p.components.iter().filter(|c| c.kind == "__test_ext_block") {
            out.push(Issue { error: false, comp: Some(c.id), conn: None, msg: "ext_validate_triggered".into() });
        }
    }

    fn ext_help(kind: &str, key: &str) -> Option<&'static str> {
        match (kind, key) {
            ("__test_ext_block", "gain") => Some("Extension gain parameter help."),
            _ => None,
        }
    }

    fn ext_notes(kind: &str) -> Option<&'static str> {
        if kind == "__test_ext_block" { Some("Extension block notes.") } else { None }
    }

    #[test]
    fn runtime_register_domain_roundtrip() {
        // Attempting to overwrite a built-in domain is ignored.
        register_domain(DomainDescriptor {
            id: "tendon",
            kind_prefixes: &["__ignored_"],
            defs: ext_defs,
            validate: None,
            specific_help: None,
            channel_notes: None,
            migrate: None,
            physics: None,
            import_only_desc: None,
            channels: None,
            assemble: None,
            standalone_matches: None,
            standalone_run: None,
            prompt_guide: None,
        });
        assert!(crate::library::def("__ignored_x").is_none());

        fn ext_physics(_d: &CompDef) -> Option<Vec<Physics>> {
            Some(vec![Physics::Thermal])
        }
        fn ext_import(_k: &str) -> Option<&'static str> {
            Some("Extension standalone description.")
        }
        fn ext_channels(_k: &str) -> &'static [CompChannelSpec] {
            &[CompChannelSpec { name: "gain_out", unit: "-", summary: "Gain output" }]
        }

        register_domain(DomainDescriptor {
            id: "__test_ext_domain",
            kind_prefixes: &["__test_ext_"],
            defs: ext_defs,
            validate: Some(ext_validate),
            specific_help: Some(ext_help),
            channel_notes: Some(ext_notes),
            migrate: None,
            physics: Some(ext_physics),
            import_only_desc: Some(ext_import),
            channels: Some(ext_channels),
            assemble: None,
            standalone_matches: None,
            standalone_run: None,
            prompt_guide: Some("Use __test_ext_block for synthetic domain checks."),
        });

        assert_eq!(domain_id_for_kind("__test_ext_block"), Some("__test_ext_domain"));
        assert!(crate::library::is_kind_family("__test_ext_block", "__test_ext_domain"));
        let d = crate::library::def("__test_ext_block").expect("registered def reachable via library::def");
        assert_eq!(d.name, "Test Extension Block");
        assert_eq!(d.physics(), vec![Physics::Thermal]);
        assert_eq!(import_only_description("__test_ext_block"), Some("Extension standalone description."));
        assert_eq!(crate::library::channels_of("__test_ext_block").len(), 1);
        assert!(prompt_guides().iter().any(|(id, _)| *id == "__test_ext_domain"));
        assert_eq!(crate::docs::param_help("__test_ext_block", "gain"), "Extension gain parameter help.");
        assert_eq!(crate::docs::component_doc(d).notes, "Extension block notes.");

        let mut proj = Project::default();
        proj.add("__test_ext_block", [0.0, 0.0]);
        let mut issues = Vec::new();
        validate_all(&proj, &mut issues);
        assert!(issues.iter().any(|i| i.msg == "ext_validate_triggered"));
    }
}
