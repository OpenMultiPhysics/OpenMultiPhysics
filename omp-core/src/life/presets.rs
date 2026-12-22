//! User-defined and built-in reusable lifecycle presets (operating duty profiles and component
//! technology curves), stored either in the user library (`~/.openmultiphysics/life_presets.json`,
//! overridable via `OMP_LIFE_PRESETS_PATH`) or embedded inline via JSON (`preset_json`) so models
//! remain 100 % portable when shared.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Built-in operating-profile preset choices exposed in the `"Projection"` parameter group.
/// Index 0 (`"Custom (use parameters below)"`) preserves every explicit numeric attribute unchanged
/// for full backward compatibility with existing models.
pub const OPERATING_PRESETS: &[&str] = &[
    "Custom (use parameters below)",
    "24/7 Continuous (8760 h/yr)",
    "Industrial 1-Shift (2000 h/yr)",
    "Automotive EV (800 h/yr)",
    "Aerospace / Mission (1500 h/yr)",
    "User preset (from library / JSON)",
];

/// Operating-duty / Weibull projection preset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectionPreset {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// Annual operating hours [h/yr] (default 8760).
    #[serde(default = "default_op_hours")]
    pub op_hours_per_year: f64,
    /// Active duty factor in (0, 1] (default 1.0).
    #[serde(default = "default_one")]
    pub duty_factor: f64,
    /// Target design service life [yr] (0 = disabled).
    #[serde(default)]
    pub design_life_years: f64,
    /// Weibull shape parameter $\beta$ (0 = mechanism default).
    #[serde(default)]
    pub weibull_beta: f64,
    /// Reference failure quantile $q_{\text{ref}}$ in (0, 1) (0 = mechanism default).
    #[serde(default)]
    pub ref_quantile: f64,
    /// Optional window mode name (`"Full run (after t_skip)"`, `"Last steady-state period"`, `"Startup + steady state"`).
    #[serde(default)]
    pub window_mode: String,
    /// Optional steady-state cycle period [s] (0 = auto).
    #[serde(default)]
    pub cycle_period_s: f64,
}

impl Default for ProjectionPreset {
    fn default() -> Self {
        Self {
            name: String::new(),
            description: String::new(),
            op_hours_per_year: 8760.0,
            duty_factor: 1.0,
            design_life_years: 0.0,
            weibull_beta: 0.0,
            ref_quantile: 0.0,
            window_mode: String::new(),
            cycle_period_s: 0.0,
        }
    }
}

/// Custom power-module technology preset for `ctl_life_power_module`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PowerModulePreset {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// Technology multiplier on Bayerer CIPS 2008 life (1.0 = Si IGBT, 0.35 = SiC Al, 3.0 = Cu/Ag, 5.0 = DSC, 8.0 = Press-Pack).
    #[serde(default = "default_one")]
    pub k_tech: f64,
    /// Optional override of Bayerer pre-factor $K$ (default $9.34\times 10^{14}$).
    #[serde(default)]
    pub bayerer_k: Option<f64>,
    #[serde(default)]
    pub beta1: Option<f64>,
    #[serde(default)]
    pub beta2: Option<f64>,
    #[serde(default)]
    pub beta3: Option<f64>,
    #[serde(default)]
    pub beta4: Option<f64>,
    #[serde(default)]
    pub beta5: Option<f64>,
    #[serde(default)]
    pub beta6: Option<f64>,
    /// Optional solder model overrides.
    #[serde(default)]
    pub solder_n_ref: Option<f64>,
    #[serde(default)]
    pub solder_dt_ref: Option<f64>,
    #[serde(default)]
    pub solder_dnp_mm: Option<f64>,
    #[serde(default)]
    pub solder_d_cte_ppm: Option<f64>,
    #[serde(default)]
    pub solder_thick_mm: Option<f64>,
    #[serde(default)]
    pub solder_crack_mm: Option<f64>,
    /// When true (e.g. bondwire-free Press-Pack), die-attach solder fatigue is bypassed/exempt.
    #[serde(default)]
    pub solder_exempt: bool,
    /// Optional DBC / AMB ceramic delamination overrides.
    #[serde(default)]
    pub dbc_n_ref: Option<f64>,
    #[serde(default)]
    pub dbc_dt_ref: Option<f64>,
    #[serde(default)]
    pub dbc_exp: Option<f64>,
    /// Multiplier on substrate thermal swing $\Delta T_c$ (e.g. 0.75 for symmetric Double-Sided Cooling).
    #[serde(default)]
    pub dbc_peel_factor: Option<f64>,
    /// Optional Weibull shape override for interconnect fatigue.
    #[serde(default)]
    pub weibull_beta: Option<f64>,
}

impl Default for PowerModulePreset {
    fn default() -> Self {
        Self {
            name: String::new(),
            description: String::new(),
            k_tech: 1.0,
            bayerer_k: None,
            beta1: None,
            beta2: None,
            beta3: None,
            beta4: None,
            beta5: None,
            beta6: None,
            solder_n_ref: None,
            solder_dt_ref: None,
            solder_dnp_mm: None,
            solder_d_cte_ppm: None,
            solder_thick_mm: None,
            solder_crack_mm: None,
            solder_exempt: false,
            dbc_n_ref: None,
            dbc_dt_ref: None,
            dbc_exp: None,
            dbc_peel_factor: None,
            weibull_beta: None,
        }
    }
}

/// Custom S–N / Strain-Life fatigue preset for `ctl_life_fatigue`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnCustomPreset {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub sf: f64,
    pub b: f64,
    #[serde(default)]
    pub su: f64,
    #[serde(default)]
    pub sy: f64,
    #[serde(default)]
    pub se: f64,
    #[serde(default)]
    pub e_mod: Option<f64>,
    #[serde(default)]
    pub ef: Option<f64>,
    #[serde(default)]
    pub c_exp: Option<f64>,
    #[serde(default)]
    pub k_prime: Option<f64>,
    #[serde(default)]
    pub n_prime: Option<f64>,
}

/// Custom thermal aging preset for `ctl_life_aging`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgingCustomPreset {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub l_ref_h: f64,
    pub t_ref_c: f64,
    #[serde(default = "default_one")]
    pub ea_ev: f64,
    #[serde(default = "default_ten")]
    pub doubling_k: f64,
    #[serde(default)]
    pub v_exp: f64,
}

/// Custom DC-link capacitor preset for `ctl_life_capacitor`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapacitorCustomPreset {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub use_arrhenius: bool,
    pub l_ref_h: f64,
    pub t_ref_c: f64,
    #[serde(default = "default_cap_ea")]
    pub ea_ev: f64,
    #[serde(default = "default_ten")]
    pub doubling_k: f64,
    pub v_rated: f64,
    #[serde(default = "default_three")]
    pub v_exp: f64,
    #[serde(default)]
    pub esr: Option<f64>,
    #[serde(default)]
    pub r_th_ca: Option<f64>,
    #[serde(default)]
    pub rh_exp: Option<f64>,
}

/// Custom creep alloy preset for `ctl_life_creep`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreepCustomPreset {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_twenty")]
    pub c_lm: f64,
    pub lmp_a0: f64,
    pub lmp_a1: f64,
    #[serde(default)]
    pub norton_a: f64,
    #[serde(default)]
    pub norton_n: f64,
    #[serde(default)]
    pub norton_q: f64,
    #[serde(default)]
    pub c_mg: f64,
}

fn default_op_hours() -> f64 {
    8760.0
}
fn default_one() -> f64 {
    1.0
}
fn default_three() -> f64 {
    3.0
}
fn default_ten() -> f64 {
    10.0
}
fn default_twenty() -> f64 {
    20.0
}
fn default_cap_ea() -> f64 {
    0.85
}

/// Polymorphic entry accepted by [`save_user_preset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum LifePresetEntry {
    Projection(ProjectionPreset),
    PowerModule(PowerModulePreset),
    Sn(SnCustomPreset),
    Aging(AgingCustomPreset),
    Capacitor(CapacitorCustomPreset),
    Creep(CreepCustomPreset),
}

/// Portable JSON library holding user-defined lifecycle presets across all domains.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LifePresetLibrary {
    #[serde(default)]
    pub projection: Vec<ProjectionPreset>,
    #[serde(default)]
    pub power_module: Vec<PowerModulePreset>,
    #[serde(default)]
    pub sn: Vec<SnCustomPreset>,
    #[serde(default)]
    pub aging: Vec<AgingCustomPreset>,
    #[serde(default)]
    pub capacitor: Vec<CapacitorCustomPreset>,
    #[serde(default)]
    pub creep: Vec<CreepCustomPreset>,
}

impl LifePresetLibrary {
    /// Insert or replace an entry matching by case-insensitive `name`.
    pub fn upsert(&mut self, entry: LifePresetEntry) {
        fn put<T>(v: &mut Vec<T>, item: T, name_of: impl Fn(&T) -> &str) {
            let target = name_of(&item).trim().to_lowercase();
            if let Some(slot) = v.iter_mut().find(|x| name_of(x).trim().to_lowercase() == target) {
                *slot = item;
            } else {
                v.push(item);
            }
        }
        match entry {
            LifePresetEntry::Projection(x) => put(&mut self.projection, x, |e| &e.name),
            LifePresetEntry::PowerModule(x) => put(&mut self.power_module, x, |e| &e.name),
            LifePresetEntry::Sn(x) => put(&mut self.sn, x, |e| &e.name),
            LifePresetEntry::Aging(x) => put(&mut self.aging, x, |e| &e.name),
            LifePresetEntry::Capacitor(x) => put(&mut self.capacitor, x, |e| &e.name),
            LifePresetEntry::Creep(x) => put(&mut self.creep, x, |e| &e.name),
        }
    }

    /// Delete any preset matching `name` (case-insensitive). Returns `true` if at least one was removed.
    pub fn delete(&mut self, name: &str) -> bool {
        let key = name.trim().to_lowercase();
        let before = self.projection.len()
            + self.power_module.len()
            + self.sn.len()
            + self.aging.len()
            + self.capacitor.len()
            + self.creep.len();
        self.projection.retain(|e| e.name.trim().to_lowercase() != key);
        self.power_module.retain(|e| e.name.trim().to_lowercase() != key);
        self.sn.retain(|e| e.name.trim().to_lowercase() != key);
        self.aging.retain(|e| e.name.trim().to_lowercase() != key);
        self.capacitor.retain(|e| e.name.trim().to_lowercase() != key);
        self.creep.retain(|e| e.name.trim().to_lowercase() != key);
        let after = self.projection.len()
            + self.power_module.len()
            + self.sn.len()
            + self.aging.len()
            + self.capacitor.len()
            + self.creep.len();
        after < before
    }

    pub fn find_projection(&self, name: &str) -> Option<&ProjectionPreset> {
        let k = name.trim();
        self.projection.iter().find(|e| e.name.trim().eq_ignore_ascii_case(k))
    }
    pub fn find_power_module(&self, name: &str) -> Option<&PowerModulePreset> {
        let k = name.trim();
        self.power_module.iter().find(|e| e.name.trim().eq_ignore_ascii_case(k))
    }
    pub fn find_sn(&self, name: &str) -> Option<&SnCustomPreset> {
        let k = name.trim();
        self.sn.iter().find(|e| e.name.trim().eq_ignore_ascii_case(k))
    }
    pub fn find_aging(&self, name: &str) -> Option<&AgingCustomPreset> {
        let k = name.trim();
        self.aging.iter().find(|e| e.name.trim().eq_ignore_ascii_case(k))
    }
    pub fn find_capacitor(&self, name: &str) -> Option<&CapacitorCustomPreset> {
        let k = name.trim();
        self.capacitor.iter().find(|e| e.name.trim().eq_ignore_ascii_case(k))
    }
    pub fn find_creep(&self, name: &str) -> Option<&CreepCustomPreset> {
        let k = name.trim();
        self.creep.iter().find(|e| e.name.trim().eq_ignore_ascii_case(k))
    }
}

/// Built-in operating projection preset matching one of [`OPERATING_PRESETS`].
pub fn builtin_operating_preset(choice: &str) -> Option<ProjectionPreset> {
    if choice == OPERATING_PRESETS[1] {
        Some(ProjectionPreset {
            name: OPERATING_PRESETS[1].into(),
            description: "Continuous 24/7 industrial / grid operation".into(),
            op_hours_per_year: 8760.0,
            duty_factor: 1.0,
            design_life_years: 10.0,
            ..Default::default()
        })
    } else if choice == OPERATING_PRESETS[2] {
        Some(ProjectionPreset {
            name: OPERATING_PRESETS[2].into(),
            description: "Single-shift industrial equipment (~40 h/wk × 50 wk/yr)".into(),
            op_hours_per_year: 2000.0,
            duty_factor: 1.0,
            design_life_years: 15.0,
            ..Default::default()
        })
    } else if choice == OPERATING_PRESETS[3] {
        Some(ProjectionPreset {
            name: OPERATING_PRESETS[3].into(),
            description: "Passenger EV traction duty (~800 driving h/yr, 15 yr / 12 000 h)".into(),
            op_hours_per_year: 800.0,
            duty_factor: 1.0,
            design_life_years: 15.0,
            ..Default::default()
        })
    } else if choice == OPERATING_PRESETS[4] {
        Some(ProjectionPreset {
            name: OPERATING_PRESETS[4].into(),
            description: "Aerospace / mission actuator & avionics duty (~1500 flight h/yr, 20 yr)".into(),
            op_hours_per_year: 1500.0,
            duty_factor: 1.0,
            design_life_years: 20.0,
            ..Default::default()
        })
    } else {
        None
    }
}

/// Default path for the persistent user preset library:
/// `OMP_LIFE_PRESETS_PATH` environment variable if set, otherwise `~/.openmultiphysics/life_presets.json`.
pub fn default_presets_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("OMP_LIFE_PRESETS_PATH") {
        let p = p.trim();
        if !p.is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    let home = std::env::var("HOME").ok().or_else(|| std::env::var("USERPROFILE").ok())?;
    if home.trim().is_empty() {
        return None;
    }
    Some(PathBuf::from(home).join(".openmultiphysics").join("life_presets.json"))
}

/// Load a [`LifePresetLibrary`] from an explicit file path.
pub fn load_presets_from(path: &Path) -> Result<LifePresetLibrary, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("invalid life preset JSON in {}: {e}", path.display()))
}

/// Save a [`LifePresetLibrary`] to an explicit file path (creating parent directories as needed).
pub fn save_presets_to(path: &Path, lib: &LifePresetLibrary) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
        }
    }
    let text = serde_json::to_string_pretty(lib).map_err(|e| format!("failed serializing life presets: {e}"))?;
    std::fs::write(path, text).map_err(|e| format!("failed writing {}: {e}", path.display()))
}

/// Load the user's persistent preset library from [`default_presets_path`] (returns an empty library
/// if the file does not exist yet or cannot be read).
pub fn load_user_presets() -> LifePresetLibrary {
    default_presets_path().and_then(|p| load_presets_from(&p).ok()).unwrap_or_default()
}

/// Insert or replace `entry` in the persistent user preset library and save it to disk.
pub fn save_user_preset(entry: LifePresetEntry) -> Result<PathBuf, String> {
    let path = default_presets_path()
        .ok_or_else(|| "cannot determine home directory for ~/.openmultiphysics/life_presets.json".to_string())?;
    let mut lib = if path.exists() { load_presets_from(&path)? } else { LifePresetLibrary::default() };
    lib.upsert(entry);
    save_presets_to(&path, &lib)?;
    Ok(path)
}

/// Remove any preset matching `name` (case-insensitive) from the persistent user preset library.
pub fn delete_user_preset(name: &str) -> Result<bool, String> {
    let path = default_presets_path()
        .ok_or_else(|| "cannot determine home directory for ~/.openmultiphysics/life_presets.json".to_string())?;
    if !path.exists() {
        return Ok(false);
    }
    let mut lib = load_presets_from(&path)?;
    let removed = lib.delete(name);
    if removed {
        save_presets_to(&path, &lib)?;
    }
    Ok(removed)
}

/// Keys that only a [`PowerModulePreset`] object carries.
const POWER_MODULE_PRESET_KEYS: &[&str] = &[
    "k_tech",
    "bayerer_k",
    "beta1",
    "beta2",
    "beta3",
    "beta4",
    "beta5",
    "beta6",
    "solder_n_ref",
    "solder_dt_ref",
    "solder_dnp_mm",
    "solder_d_cte_ppm",
    "solder_thick_mm",
    "solder_crack_mm",
    "solder_exempt",
    "dbc_n_ref",
    "dbc_dt_ref",
    "dbc_exp",
    "dbc_peel_factor",
];

/// Keys that only a [`ProjectionPreset`] object carries.
const PROJECTION_PRESET_KEYS: &[&str] =
    &["op_hours_per_year", "duty_factor", "design_life_years", "ref_quantile", "window_mode", "cycle_period_s"];

/// Whether the JSON text `pj` is an object that has at least one of `keys`.
fn json_has_any_key(pj: &str, keys: &[&str]) -> bool {
    match serde_json::from_str::<serde_json::Value>(pj) {
        Ok(serde_json::Value::Object(o)) => keys.iter().any(|k| o.contains_key(*k)),
        _ => false,
    }
}

/// Resolve a projection preset from inline `preset_json` (takes priority for portability) or
/// named lookup `user_preset` in `~/.openmultiphysics/life_presets.json`.
///
/// Every field of a projection preset except `name` has a default, so a bare object of another preset type would
/// also parse as one; a bare object is read as a projection preset only when it has none of the keys of a
/// power-module technology preset (`preset_json` is shared by both kinds of preset).
pub fn resolve_projection_preset(user_preset: &str, preset_json: &str) -> Option<ProjectionPreset> {
    let pj = preset_json.trim();
    if !pj.is_empty() {
        if !json_has_any_key(pj, POWER_MODULE_PRESET_KEYS)
            && let Ok(p) = serde_json::from_str::<ProjectionPreset>(pj)
        {
            return Some(p);
        }
        if let Ok(LifePresetEntry::Projection(p)) = serde_json::from_str::<LifePresetEntry>(pj) {
            return Some(p);
        }
        if let Ok(lib) = serde_json::from_str::<LifePresetLibrary>(pj) {
            if !user_preset.trim().is_empty() {
                if let Some(p) = lib.find_projection(user_preset) {
                    return Some(p.clone());
                }
            }
            if let Some(p) = lib.projection.first() {
                return Some(p.clone());
            }
        }
    }
    if !user_preset.trim().is_empty() {
        let lib = load_user_presets();
        if let Some(p) = lib.find_projection(user_preset) {
            return Some(p.clone());
        }
    }
    None
}

/// Resolve a custom power-module technology preset from inline `preset_json` or user library.
///
/// Every field of a power-module preset except `name` has a default, so an operating-profile object (a
/// [`ProjectionPreset`] in the same `preset_json`) would also parse as one, with the technology factor 1 that then
/// replaces the one of the chosen interconnect technology. A bare object is read as a power-module preset only
/// when it has a key of that preset (`weibull_beta` alone counts when it has no operating-profile key).
pub fn resolve_power_module_preset(user_preset: &str, preset_json: &str) -> Option<PowerModulePreset> {
    let pj = preset_json.trim();
    if !pj.is_empty() {
        let is_pm = json_has_any_key(pj, POWER_MODULE_PRESET_KEYS)
            || (json_has_any_key(pj, &["weibull_beta"]) && !json_has_any_key(pj, PROJECTION_PRESET_KEYS));
        if is_pm && let Ok(p) = serde_json::from_str::<PowerModulePreset>(pj) {
            return Some(p);
        }
        if let Ok(LifePresetEntry::PowerModule(p)) = serde_json::from_str::<LifePresetEntry>(pj) {
            return Some(p);
        }
        if let Ok(lib) = serde_json::from_str::<LifePresetLibrary>(pj) {
            if !user_preset.trim().is_empty() {
                if let Some(p) = lib.find_power_module(user_preset) {
                    return Some(p.clone());
                }
            }
            if let Some(p) = lib.power_module.first() {
                return Some(p.clone());
            }
        }
    }
    if !user_preset.trim().is_empty() {
        let lib = load_user_presets();
        if let Some(p) = lib.find_power_module(user_preset) {
            return Some(p.clone());
        }
    }
    None
}

/// Resolve a custom S–N / LCF fatigue preset from inline `preset_json` or user library.
pub fn resolve_sn_preset(user_preset: &str, preset_json: &str) -> Option<SnCustomPreset> {
    let pj = preset_json.trim();
    if !pj.is_empty() {
        if let Ok(p) = serde_json::from_str::<SnCustomPreset>(pj) {
            return Some(p);
        }
        if let Ok(LifePresetEntry::Sn(p)) = serde_json::from_str::<LifePresetEntry>(pj) {
            return Some(p);
        }
        if let Ok(lib) = serde_json::from_str::<LifePresetLibrary>(pj) {
            if !user_preset.trim().is_empty() {
                if let Some(p) = lib.find_sn(user_preset) {
                    return Some(p.clone());
                }
            }
            if let Some(p) = lib.sn.first() {
                return Some(p.clone());
            }
        }
    }
    if !user_preset.trim().is_empty() {
        let lib = load_user_presets();
        if let Some(p) = lib.find_sn(user_preset) {
            return Some(p.clone());
        }
    }
    None
}

/// Resolve a custom thermal aging preset from inline `preset_json` or user library.
pub fn resolve_aging_preset(user_preset: &str, preset_json: &str) -> Option<AgingCustomPreset> {
    let pj = preset_json.trim();
    if !pj.is_empty() {
        if let Ok(p) = serde_json::from_str::<AgingCustomPreset>(pj) {
            return Some(p);
        }
        if let Ok(LifePresetEntry::Aging(p)) = serde_json::from_str::<LifePresetEntry>(pj) {
            return Some(p);
        }
        if let Ok(lib) = serde_json::from_str::<LifePresetLibrary>(pj) {
            if !user_preset.trim().is_empty() {
                if let Some(p) = lib.find_aging(user_preset) {
                    return Some(p.clone());
                }
            }
            if let Some(p) = lib.aging.first() {
                return Some(p.clone());
            }
        }
    }
    if !user_preset.trim().is_empty() {
        let lib = load_user_presets();
        if let Some(p) = lib.find_aging(user_preset) {
            return Some(p.clone());
        }
    }
    None
}

/// Resolve a custom DC-link capacitor preset from inline `preset_json` or user library.
pub fn resolve_capacitor_preset(user_preset: &str, preset_json: &str) -> Option<CapacitorCustomPreset> {
    let pj = preset_json.trim();
    if !pj.is_empty() {
        if let Ok(p) = serde_json::from_str::<CapacitorCustomPreset>(pj) {
            return Some(p);
        }
        if let Ok(LifePresetEntry::Capacitor(p)) = serde_json::from_str::<LifePresetEntry>(pj) {
            return Some(p);
        }
        if let Ok(lib) = serde_json::from_str::<LifePresetLibrary>(pj) {
            if !user_preset.trim().is_empty() {
                if let Some(p) = lib.find_capacitor(user_preset) {
                    return Some(p.clone());
                }
            }
            if let Some(p) = lib.capacitor.first() {
                return Some(p.clone());
            }
        }
    }
    if !user_preset.trim().is_empty() {
        let lib = load_user_presets();
        if let Some(p) = lib.find_capacitor(user_preset) {
            return Some(p.clone());
        }
    }
    None
}

/// Resolve a custom creep alloy preset from inline `preset_json` or user library.
pub fn resolve_creep_preset(user_preset: &str, preset_json: &str) -> Option<CreepCustomPreset> {
    let pj = preset_json.trim();
    if !pj.is_empty() {
        if let Ok(p) = serde_json::from_str::<CreepCustomPreset>(pj) {
            return Some(p);
        }
        if let Ok(LifePresetEntry::Creep(p)) = serde_json::from_str::<LifePresetEntry>(pj) {
            return Some(p);
        }
        if let Ok(lib) = serde_json::from_str::<LifePresetLibrary>(pj) {
            if !user_preset.trim().is_empty() {
                if let Some(p) = lib.find_creep(user_preset) {
                    return Some(p.clone());
                }
            }
            if let Some(p) = lib.creep.first() {
                return Some(p.clone());
            }
        }
    }
    if !user_preset.trim().is_empty() {
        let lib = load_user_presets();
        if let Some(p) = lib.find_creep(user_preset) {
            return Some(p.clone());
        }
    }
    None
}
