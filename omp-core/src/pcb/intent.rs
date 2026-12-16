//! PCB `DesignIntent` JSON schema: captures net-class impedance/skew/length budgets, power-rail
//! current/ripple/`Z_target` budgets, RF via-fence keepouts, analog/digital zones, component
//! thermal limits, mechanical keepouts, and datasheet provenance (`confirmed` flag).
//!
//! Each board type provides a default engineering checklist so incomplete design intent is
//! surfaced explicitly in `review_pcb` instead of silently passing unchecked constraints.

use super::board::{BBox2, BoardModel, Point2};
use serde::{Deserialize, Serialize};

/// Board application archetype driving default design-intent checklists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoardType {
    #[default]
    General,
    MixedSignal,
    Power,
    Rf,
    HighSpeedDigital,
}

impl BoardType {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "mixed" | "mixed_signal" | "mixed-signal" | "adc_fpga" => Self::MixedSignal,
            "power" | "buck" | "smps" | "converter" => Self::Power,
            "rf" | "microwave" | "antenna" => Self::Rf,
            "hs" | "high_speed" | "high-speed" | "digital" => Self::HighSpeedDigital,
            _ => Self::General,
        }
    }
}

/// Provenance tracking for design rules derived from datasheets or engineering specs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    /// Document or datasheet identifier (e.g., `"Manufacturer Datasheet Rev B"` or `"Board Checklist"`).
    pub source: String,
    /// Optional page or section reference.
    #[serde(default)]
    pub page: String,
    /// Must be explicitly confirmed by the engineer; unconfirmed entries are flagged in reviews.
    #[serde(default)]
    pub confirmed: bool,
}

/// Impedance, skew, length, and crosstalk budget for a net class.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NetClassIntent {
    pub class_name: String,
    /// Single-ended target characteristic impedance `Z_0` [Ω] (optional).
    #[serde(default)]
    pub z0_ohm: Option<f64>,
    /// Differential target impedance `Z_diff` [Ω] (optional).
    #[serde(default)]
    pub zdiff_ohm: Option<f64>,
    /// Allowed impedance tolerance [%] (typical 10 % standard, 5–7 % strict).
    #[serde(default = "default_z_tol")]
    pub z_tol_pct: f64,
    /// Maximum intra-pair or bus skew [ps].
    #[serde(default)]
    pub max_skew_ps: Option<f64>,
    /// Maximum routed net length [mm].
    #[serde(default)]
    pub max_length_mm: Option<f64>,
    /// Maximum coupled-line NEXT/FEXT crosstalk [dB] (negative, e.g., `-30.0` dB).
    #[serde(default = "default_xtalk_db")]
    pub max_crosstalk_db: f64,
    /// Signal rise time `t_r` (10–90 %) [ns] for edge-rate and FEXT checks.
    #[serde(default = "default_rise_ns")]
    pub rise_time_ns: f64,
    /// Expected continuous current [A] for ampacity / temperature-rise checks.
    #[serde(default)]
    pub max_current_a: f64,
    #[serde(default)]
    pub provenance: Provenance,
}

fn default_z_tol() -> f64 {
    10.0
}
fn default_xtalk_db() -> f64 {
    -30.0
}
fn default_rise_ns() -> f64 {
    0.5
}

/// Power rail PI/IR-drop/ripple budget.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RailIntent {
    pub net: String,
    /// Nominal rail voltage [V].
    pub v_nom_v: f64,
    /// Maximum DC load current [A].
    pub i_max_a: f64,
    /// Transient step current `ΔI_transient` [A] used to compute `Z_target`.
    pub i_transient_a: f64,
    /// Allowed ripple/droop voltage `ΔV_allowed` [mV].
    pub v_ripple_mv: f64,
    /// Maximum allowable DC IR drop [mV].
    #[serde(default = "default_ir_mv")]
    pub max_ir_drop_mv: f64,
    /// Optional explicit target impedance `Z_target` [Ω]; if `None`, computed as `(v_ripple_mv*1e-3)/i_transient_a`.
    #[serde(default)]
    pub z_target_ohm: Option<f64>,
    /// Maximum frequency up to which `Z_target` applies [Hz] (default 100 MHz).
    #[serde(default = "default_pdn_fmax")]
    pub f_max_hz: f64,
    #[serde(default)]
    pub provenance: Provenance,
}

fn default_ir_mv() -> f64 {
    50.0
}
fn default_pdn_fmax() -> f64 {
    100.0e6
}

impl RailIntent {
    /// Target PDN impedance `Z_target = ΔV_allowed / ΔI_transient` [Ω].
    pub fn effective_z_target_ohm(&self) -> f64 {
        if let Some(z) = self.z_target_ohm
            && z > 0.0
        {
            return z;
        }
        let dv = (self.v_ripple_mv * 1e-3).max(1e-4);
        let di = self.i_transient_a.max(1e-3);
        dv / di
    }
}

/// RF connector keepout / Faraday-cage via-fence requirement.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RfKeepout {
    pub name: String,
    pub center_mm: Point2,
    pub radius_mm: f64,
    /// Maximum via-fence stitching pitch [mm] (typically `<= λ_g / 20`).
    pub max_via_fence_pitch_mm: f64,
    /// Highest RF operating frequency [Hz].
    pub f_max_hz: f64,
    #[serde(default)]
    pub provenance: Provenance,
}

/// Functional board partition zone (Analog, Digital, Power, RF).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FunctionalZoneKind {
    Analog,
    Digital,
    Power,
    Rf,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FunctionalZone {
    pub name: String,
    pub kind: FunctionalZoneKind,
    pub bbox_mm: BBox2,
    /// Minimum separation [mm] from incompatible domains (e.g. Digital-to-Analog).
    #[serde(default = "default_zone_sep")]
    pub min_separation_mm: f64,
    #[serde(default)]
    pub provenance: Provenance,
}

fn default_zone_sep() -> f64 {
    5.0
}

/// Component thermal limit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalLimit {
    pub refdes: String,
    /// Maximum allowable junction/case temperature [°C].
    pub t_max_c: f64,
    /// Expected steady-state power dissipation [W].
    pub power_w: f64,
    /// Junction-to-board thermal resistance `θ_JB` [K/W].
    #[serde(default = "default_theta_jb")]
    pub theta_jb_k_w: f64,
    #[serde(default)]
    pub provenance: Provenance,
}

fn default_theta_jb() -> f64 {
    15.0
}

/// Mechanical keepout (mounting holes, connectors, heatsink clearance).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MechanicalKeepout {
    pub name: String,
    pub bbox_mm: BBox2,
    /// Maximum component height allowed inside the region [mm] (`0.0` = no parts).
    pub max_height_mm: f64,
    #[serde(default)]
    pub provenance: Provenance,
}

/// Complete design-intent specification linked to PCB physics KPIs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignIntent {
    pub board_type: BoardType,
    /// Ambient temperature [°C] (default 25 °C).
    #[serde(default = "default_t_amb")]
    pub ambient_c: f64,
    /// Maximum allowed trace temperature rise `ΔT` [K] (default 20 K).
    #[serde(default = "default_trace_dt")]
    pub max_trace_dt_k: f64,
    /// Maximum allowable switching hot-loop inductance [nH] (default 15 nH).
    #[serde(default = "default_hot_loop_nh")]
    pub max_hot_loop_nh: f64,
    /// Maximum allowable decoupling capacitor mounting inductance [nH] (default 2.0 nH).
    #[serde(default = "default_decap_l_nh")]
    pub max_decap_mount_nh: f64,
    /// Maximum allowed distance from a layer-transition via to a return stitching via [mm].
    #[serde(default = "default_stitch_mm")]
    pub max_stitch_via_dist_mm: f64,
    #[serde(default)]
    pub net_classes: Vec<NetClassIntent>,
    #[serde(default)]
    pub rails: Vec<RailIntent>,
    #[serde(default)]
    pub rf_keepouts: Vec<RfKeepout>,
    #[serde(default)]
    pub zones: Vec<FunctionalZone>,
    #[serde(default)]
    pub thermal_limits: Vec<ThermalLimit>,
    #[serde(default)]
    pub mechanical_keepouts: Vec<MechanicalKeepout>,
    /// Required checklist topics for this board type (used to report missing intent entries).
    #[serde(default)]
    pub required_checklist: Vec<String>,
}

fn default_t_amb() -> f64 {
    25.0
}
fn default_trace_dt() -> f64 {
    20.0
}
fn default_hot_loop_nh() -> f64 {
    15.0
}
fn default_decap_l_nh() -> f64 {
    2.0
}
fn default_stitch_mm() -> f64 {
    3.0
}

impl Default for DesignIntent {
    fn default() -> Self {
        Self::checklist_for(BoardType::General)
    }
}

impl DesignIntent {
    /// Creates a starter `DesignIntent` populated with board-type checklist requirements.
    pub fn checklist_for(board_type: BoardType) -> Self {
        let required_checklist = match board_type {
            BoardType::MixedSignal => vec![
                "stackup_reference_planes".into(),
                "analog_digital_partition".into(),
                "pdn_target_impedance".into(),
                "high_speed_impedance".into(),
                "crosstalk_budget".into(),
                "thermal_limits".into(),
            ],
            BoardType::Power => vec![
                "stackup_reference_planes".into(),
                "hot_loop_inductance".into(),
                "trace_ampacity_dt".into(),
                "pdn_ir_drop".into(),
                "thermal_limits".into(),
            ],
            BoardType::Rf => vec![
                "stackup_reference_planes".into(),
                "high_speed_impedance".into(),
                "rf_via_fence_keepouts".into(),
                "via_stub_resonance".into(),
                "pdn_target_impedance".into(),
            ],
            BoardType::HighSpeedDigital => vec![
                "stackup_reference_planes".into(),
                "high_speed_impedance".into(),
                "return_path_continuity".into(),
                "via_stub_resonance".into(),
                "crosstalk_budget".into(),
                "pdn_target_impedance".into(),
            ],
            BoardType::General => {
                vec!["stackup_reference_planes".into(), "trace_ampacity_dt".into(), "pdn_ir_drop".into()]
            }
        };
        Self {
            board_type,
            ambient_c: 25.0,
            max_trace_dt_k: 20.0,
            max_hot_loop_nh: 15.0,
            max_decap_mount_nh: 2.0,
            max_stitch_via_dist_mm: 3.0,
            net_classes: vec![],
            rails: vec![],
            rf_keepouts: vec![],
            zones: vec![],
            thermal_limits: vec![],
            mechanical_keepouts: vec![],
            required_checklist,
        }
    }

    /// Infers starter intent entries from a loaded `BoardModel` (marked `confirmed: false` so the
    /// engineer is prompted to verify datasheet values).
    pub fn from_board_defaults(board: &BoardModel, board_type: BoardType) -> Self {
        let mut intent = Self::checklist_for(board_type);
        let inferred_prov = Provenance {
            source: "Inferred from ECAD net classes & footprints (unconfirmed)".into(),
            page: String::new(),
            confirmed: false,
        };

        for nc in &board.net_classes {
            let is_diff = nc.diff_pair_width_mm.is_some() || nc.name.to_ascii_lowercase().contains("diff");
            intent.net_classes.push(NetClassIntent {
                class_name: nc.name.clone(),
                z0_ohm: if !is_diff { Some(50.0) } else { None },
                zdiff_ohm: if is_diff { Some(90.0) } else { None },
                z_tol_pct: 10.0,
                max_skew_ps: if is_diff { Some(15.0) } else { None },
                max_length_mm: None,
                max_crosstalk_db: -30.0,
                rise_time_ns: if is_diff { 0.3 } else { 0.8 },
                max_current_a: if nc.name.to_ascii_lowercase().contains("pow") { 3.0 } else { 0.2 },
                provenance: inferred_prov.clone(),
            });
        }

        for net in &board.nets {
            if net.is_power {
                let v_nom = infer_rail_voltage(&net.name);
                intent.rails.push(RailIntent {
                    net: net.name.clone(),
                    v_nom_v: v_nom,
                    i_max_a: 2.0,
                    i_transient_a: 1.0,
                    v_ripple_mv: (0.03 * v_nom * 1e3).clamp(15.0, 150.0),
                    max_ir_drop_mv: (0.02 * v_nom * 1e3).clamp(10.0, 100.0),
                    z_target_ohm: None,
                    f_max_hz: 100.0e6,
                    provenance: inferred_prov.clone(),
                });
            }
        }

        for fp in &board.footprints {
            if fp.power_w > 0.05 {
                intent.thermal_limits.push(ThermalLimit {
                    refdes: fp.refdes.clone(),
                    t_max_c: 105.0,
                    power_w: fp.power_w,
                    theta_jb_k_w: 15.0,
                    provenance: inferred_prov.clone(),
                });
            }
        }

        intent
    }

    /// Lists checklist items or unconfirmed datasheet entries that require engineer review.
    pub fn unchecked_items(&self) -> Vec<String> {
        let mut out = Vec::new();
        for item in &self.required_checklist {
            let covered = match item.as_str() {
                "analog_digital_partition" => {
                    self.zones.iter().any(|z| z.kind == FunctionalZoneKind::Analog)
                        && self.zones.iter().any(|z| z.kind == FunctionalZoneKind::Digital)
                }
                "pdn_target_impedance" | "pdn_ir_drop" => !self.rails.is_empty(),
                "high_speed_impedance" | "crosstalk_budget" => !self.net_classes.is_empty(),
                "rf_via_fence_keepouts" => !self.rf_keepouts.is_empty(),
                "thermal_limits" => !self.thermal_limits.is_empty(),
                _ => true,
            };
            if !covered {
                out.push(format!("Missing design-intent entry for checklist item '{item}'"));
            }
        }
        for nc in &self.net_classes {
            if !nc.provenance.confirmed {
                out.push(format!(
                    "Unconfirmed net-class intent '{}' (source: {})",
                    nc.class_name, nc.provenance.source
                ));
            }
        }
        for rail in &self.rails {
            if !rail.provenance.confirmed {
                out.push(format!("Unconfirmed power-rail intent '{}' (source: {})", rail.net, rail.provenance.source));
            }
        }
        for th in &self.thermal_limits {
            if !th.provenance.confirmed {
                out.push(format!("Unconfirmed thermal limit for '{}' (source: {})", th.refdes, th.provenance.source));
            }
        }
        out
    }

    /// Parses a `DesignIntent` from JSON text.
    pub fn from_json(text: &str) -> Result<Self, String> {
        serde_json::from_str(text).map_err(|e| format!("invalid DesignIntent JSON: {e}"))
    }

    /// Serializes `DesignIntent` to pretty JSON.
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("failed to serialize DesignIntent: {e}"))
    }
}

fn infer_rail_voltage(net_name: &str) -> f64 {
    let u = net_name.to_ascii_uppercase();
    if u.contains("24V") {
        24.0
    } else if u.contains("12V") {
        12.0
    } else if u.contains("5V") {
        5.0
    } else if u.contains("3V3") || u.contains("3.3") {
        3.3
    } else if u.contains("1V8") || u.contains("1.8") {
        1.8
    } else if u.contains("1V2") || u.contains("1.2") {
        1.2
    } else if u.contains("1V0") || u.contains("0V9") || u.contains("CORE") {
        1.0
    } else {
        3.3
    }
}
