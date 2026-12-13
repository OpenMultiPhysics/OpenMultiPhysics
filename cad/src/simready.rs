//! SimReady & PLC-Ready Parametric Asset Schema, Automated Physics Verification Report,
//! and Engineering Hook-Up Guide Generator (`omp-cad`).
//!
//! # Governing Equations & Verification Criteria
//!
//! All quantities are expressed in SI units (`m`, `kg`, `kg/m³`, `rad`, `ms`).
//!
//! - **Per-body polyhedral mass properties** (Tonon 2004 / Eberly 2002, via [`compute_mass_props`]):
//!   For each non-ignored [`PartInstance`] $i$ with evaluated watertight mesh $\mathcal{M}_i$,
//!   material density $\rho_i$ (`kg/m³`), and rigid world transform $\mathbf{T}_i = (\mathbf{p}_i, \mathbf{R}_i)$:
//!   $$V_i = \frac{1}{6} \sum_{t \in \mathcal{M}_i} \mathbf{q}_{0,t} \cdot (\mathbf{q}_{1,t} \times \mathbf{q}_{2,t}), \qquad
//!     m_i = \rho_i |V_i|, \qquad
//!     \mathbf{c}_{i,\text{world}} = \mathbf{p}_i + \mathbf{R}_i \mathbf{c}_{i,\text{loc}}.$$
//! - **Assembly total mass and center of mass:**
//!   $$M_{\text{tot}} = \sum_{i} m_i, \qquad
//!     \mathbf{c}_{\text{tot}} = \frac{1}{M_{\text{tot}}} \sum_{i} m_i \mathbf{c}_{i,\text{world}}, \qquad
//!     \varepsilon_m = \frac{|M_{\text{tot}} - M_{\text{target}}|}{M_{\text{target}}}.$$
//! - **Interference check:** Broad-phase AABB + narrow-phase Möller (1997) triangle-triangle
//!   intersection via [`measure_interference`]. Pairs exhibiting volumetric interpenetration
//!   (`penetration_depth > 1e-4` m, i.e. > 0.1 mm) are counted as solid interferences; zero-depth
//!   flush planar contacts are noted without flagging volumetric overlap.
//! - **Verification criteria:** Positive finite mass, relative mass error $\varepsilon_m \le 0.35$
//!   against the cited engineering target mass, all kinematic joints valid with initial coordinate
//!   within declared travel limits, and zero volumetric solid interferences. Reports use neutral
//!   verification wording ("meets criterion" / "does not meet criterion") and carry the standard
//!   V&V / PE sign-off disclaimer.

use crate::assembly::{AssemblyAsset, PhysicsRole, Transform3D, measure_interference};
use crate::brep::{EvaluatedSolid, compute_mass_props, evaluate_part};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

/// Standard V&V disclaimer stamped on every generated engineering hook-up guide.
pub const SIMREADY_VV_DISCLAIMER: &str = "Verification & validation benchmark report only; not a regulatory certification or substitute for independent physical testing and Professional Engineer (PE) sign-off.";

/// Discrete parametric sizing preset for industrial and mechanism kit assets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SizePreset {
    Small,
    #[default]
    Default,
    Large,
}

impl SizePreset {
    /// Parse a case-insensitive preset label (`"small"`, `"default"`, `"medium"`, `"large"`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "small" | "sm" | "s" | "compact" => Ok(Self::Small),
            "" | "default" | "medium" | "med" | "std" | "standard" | "m" => Ok(Self::Default),
            "large" | "lg" | "l" | "heavy" => Ok(Self::Large),
            other => Err(format!(
                "unknown size preset '{other}'; valid presets: Small, Default, Large"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Small => "Small",
            Self::Default => "Default",
            Self::Large => "Large",
        }
    }

    /// Standard geometric scaling multiplier for assets that scale proportionally across presets.
    pub fn scale_factor(self) -> f64 {
        match self {
            Self::Small => 0.80,
            Self::Default => 1.00,
            Self::Large => 1.25,
        }
    }
}

/// Parametric dimension or capacity range grounded in open engineering literature or standards.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CitedParamRange {
    pub name: String,
    pub default: f64,
    pub min: f64,
    pub max: f64,
    pub unit: String,
    pub description: String,
    pub source: String,
}

impl CitedParamRange {
    pub fn clamp(&self, value: f64) -> f64 {
        if !value.is_finite() {
            return self.default;
        }
        value.clamp(self.min, self.max)
    }

    /// Resolve a parameter value from `overrides` (clamped to `[min, max]`), or fall back to `base`.
    pub fn resolve_with_base(&self, base: f64, overrides: &BTreeMap<String, f64>) -> f64 {
        let raw = overrides.get(&self.name).copied().unwrap_or(base);
        self.clamp(raw)
    }
}

/// Functional classification of a mechanical, material-flow, sensor, or utility connection port.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PortKind {
    BaseMount,
    ToolFlange,
    WorkpieceOrigin,
    CableEntry,
    PowerInlet,
    ConveyorIn,
    ConveyorOut,
    SensorMount,
    CoolantIn,
    CoolantOut,
    ExhaustPort,
}

impl PortKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BaseMount => "BaseMount",
            Self::ToolFlange => "ToolFlange",
            Self::WorkpieceOrigin => "WorkpieceOrigin",
            Self::CableEntry => "CableEntry",
            Self::PowerInlet => "PowerInlet",
            Self::ConveyorIn => "ConveyorIn",
            Self::ConveyorOut => "ConveyorOut",
            Self::SensorMount => "SensorMount",
            Self::CoolantIn => "CoolantIn",
            Self::CoolantOut => "CoolantOut",
            Self::ExhaustPort => "ExhaustPort",
        }
    }
}

/// Oriented 3D mating or utility interface port on a SimReady assembly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConnectionPort {
    pub name: String,
    pub kind: PortKind,
    /// Port origin in assembly coordinates (`m`).
    pub pos_m: [f64; 3],
    /// Outward unit mating normal vector.
    pub normal: [f64; 3],
    /// Reference up/orientation unit vector orthogonal to `normal`.
    pub up: [f64; 3],
    /// Optional nominal bolt-circle, bore, or flange mating diameter (`m`).
    pub mating_diameter_m: Option<f64>,
}

impl ConnectionPort {
    /// Return a copy of this port transformed into a new frame via rigid transform `xf`.
    pub fn transformed(&self, xf: &Transform3D) -> Self {
        Self {
            name: self.name.clone(),
            kind: self.kind,
            pos_m: xf.transform_point(self.pos_m),
            normal: normalize3(xf.rotate_dir(self.normal)),
            up: normalize3(xf.rotate_dir(self.up)),
            mating_diameter_m: self.mating_diameter_m,
        }
    }
}

/// PLC I/O signal direction (IEC 61131-3 conventions).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlcIoDir {
    /// Digital input (plant/sensor -> PLC).
    Di,
    /// Digital output (PLC -> actuator/valve/contactor).
    Do,
    /// Analog input (plant/transducer -> PLC).
    Ai,
    /// Analog output (PLC -> drive/proportional valve setpoint).
    Ao,
}

impl PlcIoDir {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Di => "DI",
            Self::Do => "DO",
            Self::Ai => "AI",
            Self::Ao => "AO",
        }
    }
}

/// PLC I/O scalar data type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlcIoType {
    Bool,
    Int,
    Real,
}

impl PlcIoType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::Int => "INT",
            Self::Real => "REAL",
        }
    }
}

/// Single PLC-to-simulation I/O signal binding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlcIoSignal {
    pub tag: String,
    pub dir: PlcIoDir,
    pub data_type: PlcIoType,
    pub unit: String,
    pub default_val: f64,
    pub description: String,
    pub target_component: String,
    pub target_channel: String,
}

/// PLC scan-cycle and I/O contract for closed-loop hardware-in-the-loop or soft-PLC co-simulation.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct PlcIoProfile {
    pub plc_ready: bool,
    pub scan_ms: f64,
    pub signals: Vec<PlcIoSignal>,
    pub cycle_summary: String,
}

/// Complete SimReady & PLC-Ready metadata descriptor accompanying a parametric [`AssemblyAsset`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimReadyMetadata {
    pub asset_id: String,
    pub display_name: String,
    pub category: String,
    pub version: String,
    pub presets: Vec<String>,
    pub cited_params: Vec<CitedParamRange>,
    pub ports: Vec<ConnectionPort>,
    pub plc_io: PlcIoProfile,
    pub target_mass_kg: f64,
    pub mass_source: String,
    pub pbr_materials: BTreeMap<String, [f32; 4]>,
}

impl SimReadyMetadata {
    /// Find a connection port by exact or case-insensitive name.
    pub fn port(&self, name: &str) -> Option<&ConnectionPort> {
        let q = name.trim();
        self.ports
            .iter()
            .find(|p| p.name == q)
            .or_else(|| self.ports.iter().find(|p| p.name.eq_ignore_ascii_case(q)))
    }

    /// Return a copy of this metadata with all port frames transformed by `xf`.
    pub fn transformed(&self, xf: &Transform3D) -> Self {
        let mut out = self.clone();
        for p in &mut out.ports {
            *p = p.transformed(xf);
        }
        out
    }
}

/// Automated physical consistency and geometry verification report for a SimReady assembly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssetPhysicsReport {
    pub asset_id: String,
    pub total_mass_kg: f64,
    pub target_mass_kg: f64,
    pub mass_rel_err: f64,
    pub com_m: [f64; 3],
    pub body_masses_kg: Vec<(String, f64)>,
    pub bbox_min_m: [f64; 3],
    pub bbox_max_m: [f64; 3],
    pub lowest_z_m: f64,
    pub joint_count: usize,
    pub joints_within_limits: usize,
    pub interference_count: usize,
    pub meets_criteria: bool,
    pub notes: Vec<String>,
}

/// Look up a clean-room engineering density (`kg/m³`) for a material identifier.
///
/// Values follow standard materials-science references (Callister, *Materials Science and
/// Engineering*, and open engineering tables) with explicit effective bulk densities for
/// thin-walled enclosures, hollow aluminum extrusions, and packaged electromechanical bays.
pub fn material_density_kg_m3(material_id: Option<&str>) -> f64 {
    let Some(raw) = material_id.map(str::trim).filter(|s| !s.is_empty()) else {
        return 7850.0;
    };
    let key = raw.to_ascii_lowercase();
    match key.as_str() {
        "cast_iron" | "gray_cast_iron" | "ductile_iron" => 7200.0,
        "steel_s355" | "steel" | "carbon_steel" | "tool_steel" | "alloy_steel"
        | "structural_steel" => 7850.0,
        "steel_aisi304" | "stainless_steel" | "steel_304" | "steel_316" => 7930.0,
        "al_6061_t6" | "aluminum" | "aluminium" | "cast_aluminum" => 2700.0,
        "al_extrusion" | "al_hollow_frame" => 1150.0,
        "sheet_metal_enclosure" | "cabinet_steel" => 1180.0,
        "sheet_metal_guard" => 950.0,
        "safety_mesh" | "wire_mesh" => 620.0,
        "motor_housing" | "servo_actuator" => 4200.0,
        "electronics_bay" | "plc_module" => 1450.0,
        "ti_6al_4v" | "titanium" => 4430.0,
        "cu_c11000" | "copper" => 8960.0,
        "brass_c360" | "brass" => 8500.0,
        "granite" | "metrology_granite" => 2950.0,
        "polycarbonate" | "pc_glazing" | "safety_glass" | "led_red" | "led_amber"
        | "led_green" | "led_blue" => 1200.0,
        "nbk7" | "bk7" | "soda_lime_glass" | "fused_silica" | "glass" => 2510.0,
        "safety_yellow" | "safety_orange" => 2700.0,
        "abs" | "nylon_66" | "peek" | "polymer" | "hdpe" | "belt_pvc" => 1150.0,
        "natural_rubber_mr" | "rubber" | "urethane" | "elastomer" => 1180.0,
        "battery_cell_nmc" | "battery_module" => 2150.0,
        "cfrp_t300_epoxy" | "cfrp" => 1580.0,
        "fr4_tg170" | "pcb" => 1850.0,
        "concrete" => 2400.0,
        _ => {
            if key.contains("iron") {
                7200.0
            } else if key.contains("stainless") || key.contains("304") || key.contains("316") {
                7930.0
            } else if key.contains("steel") {
                7850.0
            } else if key.contains("extrusion") {
                1150.0
            } else if key.contains("alum") || key.starts_with("al_") {
                2700.0
            } else if key.contains("copper") || key.starts_with("cu_") {
                8960.0
            } else if key.contains("brass") {
                8500.0
            } else if key.contains("granite") {
                2950.0
            } else if key.contains("rubber") || key.contains("belt") || key.contains("poly")
                || key.contains("glass") || key.contains("abs") || key.contains("nylon")
            {
                1180.0
            } else if key.contains("enclosure") || key.contains("cabinet") {
                1180.0
            } else {
                7850.0
            }
        }
    }
}

/// Evaluate all part meshes in `asm` and compute an automated physical verification report.
///
/// Checks evaluated polyhedral mass, center of mass, world bounding box, lowest Z contact plane,
/// kinematic joint validity and travel-limit containment, and Möller triangle-triangle solid
/// interference.
pub fn verify_asset_physics_report(
    asm: &AssemblyAsset,
    meta: &SimReadyMetadata,
) -> AssetPhysicsReport {
    let mut notes: Vec<String> = Vec::new();
    let mut evaluated_solids: BTreeMap<String, EvaluatedSolid> = BTreeMap::new();
    let mut eval_failures = 0usize;

    for part in &asm.parts {
        match evaluate_part(part, &BTreeMap::new()) {
            Ok(solid) => {
                evaluated_solids.insert(part.id.clone(), solid);
            }
            Err(err) => {
                eval_failures += 1;
                notes.push(format!(
                    "Part '{}' evaluation failed ({err}); does not meet geometry criterion.",
                    part.id
                ));
            }
        }
    }

    let mut total_mass_kg = 0.0_f64;
    let mut com_num = [0.0_f64; 3];
    let mut body_masses_kg: Vec<(String, f64)> = Vec::new();
    let mut bbox_min_m = [f64::INFINITY; 3];
    let mut bbox_max_m = [f64::NEG_INFINITY; 3];
    let mut any_vert = false;

    for inst in &asm.instances {
        if inst.physics_role == PhysicsRole::Ignore {
            continue;
        }
        let Some(solid) = evaluated_solids.get(&inst.part_id) else {
            notes.push(format!(
                "Instance '{}' references missing or unevaluated part '{}'.",
                inst.id, inst.part_id
            ));
            continue;
        };
        let part_mat = asm
            .part(&inst.part_id)
            .and_then(|p| p.material_id.as_deref());
        let rho = material_density_kg_m3(inst.material_override.as_deref().or(part_mat));
        let mp = compute_mass_props(solid, rho);
        let mass = mp.mass.abs();
        let c_world = inst.transform.transform_point(mp.centroid);

        total_mass_kg += mass;
        for k in 0..3 {
            com_num[k] += mass * c_world[k];
        }
        body_masses_kg.push((inst.id.clone(), mass));

        for &v in &solid.verts {
            let vw = inst.transform.transform_point(v);
            for k in 0..3 {
                bbox_min_m[k] = bbox_min_m[k].min(vw[k]);
                bbox_max_m[k] = bbox_max_m[k].max(vw[k]);
            }
            any_vert = true;
        }
    }

    if !any_vert {
        bbox_min_m = [0.0; 3];
        bbox_max_m = [0.0; 3];
    }

    let com_m = if total_mass_kg > 1e-12 {
        [
            com_num[0] / total_mass_kg,
            com_num[1] / total_mass_kg,
            com_num[2] / total_mass_kg,
        ]
    } else {
        [0.0; 3]
    };
    let lowest_z_m = bbox_min_m[2];

    let mass_rel_err = if meta.target_mass_kg > 1e-12 {
        (total_mass_kg - meta.target_mass_kg).abs() / meta.target_mass_kg
    } else {
        0.0
    };

    // Joint validity and initial-pose limit containment check.
    let inst_ids: HashSet<&str> = asm.instances.iter().map(|i| i.id.as_str()).collect();
    let exposed_map: BTreeMap<&str, f64> = asm
        .exposed_params
        .iter()
        .map(|p| (p.name.as_str(), p.value))
        .collect();
    let joint_count = asm.joints.len();
    let mut joints_within_limits = 0usize;

    for j in &asm.joints {
        let mut ok = true;
        if !inst_ids.contains(j.part_b.as_str()) {
            ok = false;
            notes.push(format!(
                "Joint '{}' references unknown child instance '{}'.",
                j.id, j.part_b
            ));
        }
        if let Some(ref pa) = j.part_a {
            if !inst_ids.contains(pa.as_str()) {
                ok = false;
                notes.push(format!(
                    "Joint '{}' references unknown parent instance '{pa}'.",
                    j.id
                ));
            }
            if pa == &j.part_b {
                ok = false;
                notes.push(format!(
                    "Joint '{}' connects instance '{}' to itself.",
                    j.id, j.part_b
                ));
            }
        }
        let ax_len = (j.axis[0] * j.axis[0] + j.axis[1] * j.axis[1] + j.axis[2] * j.axis[2]).sqrt();
        if !ax_len.is_finite() || ax_len < 1e-9 {
            ok = false;
            notes.push(format!("Joint '{}' has degenerate axis vector.", j.id));
        }
        if let Some([lo, hi]) = j.limits {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                ok = false;
                notes.push(format!(
                    "Joint '{}' has invalid travel limits [{lo:.4}, {hi:.4}].",
                    j.id
                ));
            } else {
                let q0 = j
                    .offset_param
                    .as_deref()
                    .and_then(|k| exposed_map.get(k).copied())
                    .unwrap_or(0.0);
                if q0 < lo - 1e-9 || q0 > hi + 1e-9 {
                    ok = false;
                    notes.push(format!(
                        "Joint '{}' nominal coordinate {q0:.4} lies outside limits [{lo:.4}, {hi:.4}].",
                        j.id
                    ));
                }
            }
        }
        if ok {
            joints_within_limits += 1;
        }
    }

    // Interference check via exact Möller triangle-triangle intersection.
    let pairs = measure_interference(asm, &evaluated_solids);
    let mut interference_count = 0usize;
    let mut flush_touch_count = 0usize;
    for p in &pairs {
        if p.intersects {
            if p.penetration_depth > 1e-4 {
                interference_count += 1;
                if interference_count <= 8 {
                    notes.push(format!(
                        "Solid interference between '{}' and '{}' (est. depth {:.2} mm, {} tri pairs).",
                        p.instance_a,
                        p.instance_b,
                        p.penetration_depth * 1e3,
                        p.intersecting_tri_pairs
                    ));
                }
            } else {
                flush_touch_count += 1;
            }
        }
    }
    if interference_count > 8 {
        notes.push(format!(
            "... and {} additional volumetric interference pair(s).",
            interference_count - 8
        ));
    }
    if flush_touch_count > 0 {
        notes.push(format!(
            "{flush_touch_count} zero-depth flush planar contact pair(s) observed (not counted as volumetric interference)."
        ));
    }

    // Criterion verdicts (neutral wording per omp::attest guidelines).
    let mass_ok = total_mass_kg.is_finite()
        && total_mass_kg > 0.0
        && (meta.target_mass_kg <= 1e-12 || mass_rel_err <= 0.35);
    if mass_ok {
        notes.push(format!(
            "Mass budget meets criterion: evaluated {:.2} kg vs target {:.2} kg ({:.1}% relative diff).",
            total_mass_kg,
            meta.target_mass_kg,
            mass_rel_err * 100.0
        ));
    } else {
        notes.push(format!(
            "Mass budget does not meet criterion: evaluated {:.2} kg vs target {:.2} kg ({:.1}% relative diff > 35%).",
            total_mass_kg,
            meta.target_mass_kg,
            mass_rel_err * 100.0
        ));
    }

    let joints_ok = joints_within_limits == joint_count;
    if joints_ok {
        notes.push(format!(
            "Kinematic joints meet criterion: {joints_within_limits}/{joint_count} valid and within travel limits."
        ));
    } else {
        notes.push(format!(
            "Kinematic joints do not meet criterion: {joints_within_limits}/{joint_count} valid and within travel limits."
        ));
    }

    let interference_ok = interference_count == 0;
    if interference_ok {
        notes.push(
            "Interference check meets criterion: 0 volumetric solid overlaps (> 0.1 mm).".into(),
        );
    } else {
        notes.push(format!(
            "Interference check does not meet criterion: {interference_count} volumetric solid overlap(s) detected."
        ));
    }

    let meets_criteria = eval_failures == 0 && any_vert && mass_ok && joints_ok && interference_ok;

    AssetPhysicsReport {
        asset_id: meta.asset_id.clone(),
        total_mass_kg,
        target_mass_kg: meta.target_mass_kg,
        mass_rel_err,
        com_m,
        body_masses_kg,
        bbox_min_m,
        bbox_max_m,
        lowest_z_m,
        joint_count,
        joints_within_limits,
        interference_count,
        meets_criteria,
        notes,
    }
}

/// Generate a standalone `context.md`-style engineering and PLC hook-up guide for a SimReady asset.
pub fn generate_hookup_markdown(meta: &SimReadyMetadata, report: &AssetPhysicsReport) -> String {
    let mut md = String::with_capacity(4096);
    let _ = writeln!(md, "# {} (`{}`)\n", meta.display_name, meta.asset_id);
    let _ = writeln!(md, "- **Category:** `{}`", meta.category);
    let _ = writeln!(md, "- **Schema Version:** `{}`", meta.version);
    let _ = writeln!(md, "- **Size Presets:** {}", meta.presets.join(", "));
    let _ = writeln!(
        md,
        "- **PLC-Ready:** {}",
        if meta.plc_io.plc_ready {
            format!(
                "Yes ({} signals, nominal scan {:.1} ms)",
                meta.plc_io.signals.len(),
                meta.plc_io.scan_ms
            )
        } else {
            "No (passive / mechanical assembly)".into()
        }
    );
    let _ = writeln!(
        md,
        "- **Target Mass Reference:** {:.2} kg ({})\n",
        meta.target_mass_kg, meta.mass_source
    );

    // 1. Physics Verification Summary
    let _ = writeln!(md, "## 1. Automated Physics Verification Summary\n");
    let _ = writeln!(
        md,
        "- **Overall Criterion Status:** {}",
        if report.meets_criteria {
            "Meets criteria"
        } else {
            "Does not meet criteria"
        }
    );
    let _ = writeln!(
        md,
        "- **Evaluated Total Mass:** {:.2} kg (target {:.2} kg, relative error {:.1}%)",
        report.total_mass_kg,
        report.target_mass_kg,
        report.mass_rel_err * 100.0
    );
    let _ = writeln!(
        md,
        "- **Center of Mass (world):** `[{:.4}, {:.4}, {:.4}]` m",
        report.com_m[0], report.com_m[1], report.com_m[2]
    );
    let _ = writeln!(
        md,
        "- **Bounding Box:** `[{:.4}, {:.4}, {:.4}]` m to `[{:.4}, {:.4}, {:.4}]` m (span `{:.3} × {:.3} × {:.3}` m)",
        report.bbox_min_m[0],
        report.bbox_min_m[1],
        report.bbox_min_m[2],
        report.bbox_max_m[0],
        report.bbox_max_m[1],
        report.bbox_max_m[2],
        report.bbox_max_m[0] - report.bbox_min_m[0],
        report.bbox_max_m[1] - report.bbox_min_m[1],
        report.bbox_max_m[2] - report.bbox_min_m[2],
    );
    let _ = writeln!(md, "- **Lowest Z Plane:** `{:.4}` m", report.lowest_z_m);
    let _ = writeln!(
        md,
        "- **Kinematic Joints Within Limits:** {}/{}",
        report.joints_within_limits, report.joint_count
    );
    let _ = writeln!(
        md,
        "- **Volumetric Interferences (> 0.1 mm):** {}\n",
        report.interference_count
    );

    if !report.notes.is_empty() {
        let _ = writeln!(md, "### Verification Notes\n");
        for note in &report.notes {
            let _ = writeln!(md, "- {note}");
        }
        let _ = writeln!(md);
    }

    // 2. Parametric Design Envelope
    if !meta.cited_params.is_empty() {
        let _ = writeln!(md, "## 2. Parametric Design Ranges\n");
        let _ = writeln!(md, "| Parameter | Default | Min | Max | Unit | Description | Reference |");
        let _ = writeln!(md, "|---|---:|---:|---:|---|---|---|");
        for p in &meta.cited_params {
            let _ = writeln!(
                md,
                "| `{}` | {:.4} | {:.4} | {:.4} | {} | {} | {} |",
                p.name, p.default, p.min, p.max, p.unit, p.description, p.source
            );
        }
        let _ = writeln!(md);
    }

    // 3. Connection Ports
    if !meta.ports.is_empty() {
        let _ = writeln!(md, "## 3. Mechanical & Utility Connection Ports\n");
        let _ = writeln!(md, "| Port | Kind | Position [m] | Outward Normal | Up Vector | Mating Dia [m] |");
        let _ = writeln!(md, "|---|---|---|---|---|---:|");
        for p in &meta.ports {
            let dia = p
                .mating_diameter_m
                .map(|d| format!("{d:.4}"))
                .unwrap_or_else(|| "—".into());
            let _ = writeln!(
                md,
                "| `{}` | `{}` | `[{:.3}, {:.3}, {:.3}]` | `[{:.3}, {:.3}, {:.3}]` | `[{:.3}, {:.3}, {:.3}]` | {} |",
                p.name,
                p.kind.as_str(),
                p.pos_m[0],
                p.pos_m[1],
                p.pos_m[2],
                p.normal[0],
                p.normal[1],
                p.normal[2],
                p.up[0],
                p.up[1],
                p.up[2],
                dia
            );
        }
        let _ = writeln!(md);
    }

    // 4. PLC I/O Signal Map
    let _ = writeln!(md, "## 4. PLC I/O Signal Map & Cycle Sequence\n");
    if !meta.plc_io.cycle_summary.is_empty() {
        let _ = writeln!(md, "{}\n", meta.plc_io.cycle_summary);
    }
    if meta.plc_io.signals.is_empty() {
        let _ = writeln!(md, "_No PLC I/O signals declared (passive mechanical asset)._\n");
    } else {
        let _ = writeln!(
            md,
            "| Tag | Dir | Type | Unit | Default | OMP Binding | Description |"
        );
        let _ = writeln!(md, "|---|---|---|---|---:|---|---|");
        for s in &meta.plc_io.signals {
            let binding = if s.target_component.is_empty() {
                s.target_channel.clone()
            } else {
                format!("{}.{}", s.target_component, s.target_channel)
            };
            let _ = writeln!(
                md,
                "| `{}` | `{}` | `{}` | {} | {:.3} | `{}` | {} |",
                s.tag,
                s.dir.as_str(),
                s.data_type.as_str(),
                if s.unit.is_empty() { "—" } else { &s.unit },
                s.default_val,
                binding,
                s.description
            );
        }
        let _ = writeln!(md);
    }

    // 5. Per-Body Mass Breakdown
    if !report.body_masses_kg.is_empty() {
        let _ = writeln!(md, "## 5. Body Mass Breakdown\n");
        let _ = writeln!(md, "| Instance | Mass [kg] | Share [%] |");
        let _ = writeln!(md, "|---|---:|---:|");
        for (id, m) in &report.body_masses_kg {
            let pct = if report.total_mass_kg > 1e-12 {
                100.0 * (*m / report.total_mass_kg)
            } else {
                0.0
            };
            let _ = writeln!(md, "| `{id}` | {m:.3} | {pct:.1}% |");
        }
        let _ = writeln!(md);
    }

    let _ = writeln!(md, "---\n_{SIMREADY_VV_DISCLAIMER}_");
    md
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-12 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}
