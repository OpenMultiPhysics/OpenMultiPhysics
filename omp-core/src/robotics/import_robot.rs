//! Turnkey unified robot importer for MJCF (`.xml`), URDF (`.urdf`), and OpenUSD `UsdPhysics`
//! (`.usda`, `.usdc`, `.usdz`, and zipped USD asset packs) into validated OpenMultiPhysics
//! [`Project`]s.
//!
//! # Pipeline
//! 1. **Format detection** ([`detect_robot_format`]): infers MJCF, URDF, or `UsdPhysics` from the
//!    file extension and XML / ASCII-USDA header sniff.
//! 2. **Mechanism conversion**:
//!    * **MJCF** (`.xml`): parses via [`omp_cad::mjcf::import_mjcf_str`], converts bodies, geoms,
//!      synthesized/explicit inertias, joints, actuators, and equality constraints via
//!      [`omp_cad::mjcf::mjcf_to_assembly`] + [`crate::geom::cad_bridge::convert_assembly_to_project`],
//!      transfers `<option>` gravity/timestep, body collision/friction flags, `<worldbody>` ground
//!      planes (`floor`), `<tendon><spatial>` (`spatial_tendon`), and `<tendon><fixed>`
//!      (`mimic_joint`).
//!    * **URDF** (`.urdf`): parses via [`omp_cad::import_urdf`] and converts via
//!      [`crate::geom::cad_bridge::convert_assembly_to_project`], enabling collision on dynamic
//!      rigid links.
//!    * **`UsdPhysics`** (`.usda`): imports directly via [`crate::usd_import::import_usd_physics_str`]
//!      (pure-Rust `.usda` parser supporting `upAxis`, `metersPerUnit`, `kilogramsPerUnit`,
//!      `PhysicsRigidBodyAPI`, `PhysicsMassAPI`, `PhysicsCollisionAPI`, joints, and drives).
//! 3. **Optional contact sensors** (`add_contact_sensors`): discovers leaf dynamic rigid bodies
//!    (end-effectors, fingertips, or feet with degree $\le 1$ in the mechanical joint graph),
//!    ensures collision is enabled on them, and attaches `sensor_contact` components laid out
//!    cleanly beside each body.
//! 4. **Optional turnkey controller** (`controller`):
//!    * [`RobotControllerKind::Ik`]: extracts the longest serial chain of 1-DOF revolute/prismatic
//!      joints (up to [`crate::robotics::MAX_DOF`] = 8 DOF) from world ground / fixed base outward,
//!      ensures each joint has a Speed-mode actuator (`motor_rot` / `motor_lin`), synthesizes the
//!      world-aligned `SerialChain` JSON whose forward kinematics at $\mathbf{q} = \mathbf{0}$
//!      satisfies
//!      $$\mathbf{p}_{\mathrm{TCP}}(\mathbf{0}) = \mathbf{p}_{j,0} + \sum_{k=1}^{N-1}(\mathbf{p}_{j,k} - \mathbf{p}_{j,k-1}) + (\mathbf{p}_{b,N-1} - \mathbf{p}_{j,N-1}) = \mathbf{p}_{b,N-1},$$
//!      and wires constant target generators (`RefX`, `RefY`, `RefZ`) $\to$ `ctl_ik` $\to$
//!      `ctl_pid_gs` velocity servos (with `ctl_sensor` feedback) $\to$ `ctl_actuator`.
//!    * [`RobotControllerKind::Onnx`]: wires joint coordinate `ctl_sensor` blocks $\to$ a
//!      zero-action placeholder inline JSON MLP in `ctl_onnx` ($N_{\mathrm{in}} = N_{\mathrm{out}} = N$)
//!      $\to$ `ctl_actuator` blocks driving Torque/Force-mode motors.
//!
//! All quantities use SI units (`m`, `kg`, `s`, `rad`, `N`, `N·m`, `kg·m²`).

use crate::fmu_export::zipio;
use crate::geom::cad_bridge::{ConvertOptions, convert_assembly_to_project};
use crate::geom::convert::box3d;
use crate::model::{FnSpec, Note, Project, Value};
use crate::robotics::MAX_DOF;
use crate::tendon::{WaypointKind, WaypointSpec};
use crate::usd_import::{
    UsdStage, UsdValue, import_usd_from_zip_entries, import_usd_physics_file,
    import_usd_physics_str, is_zip_bytes,
};
use omp_cad::mjcf::{
    MjcfBody, MjcfGeomType, MjcfModel, MjcfTendon, MjcfTendonWaypoint, import_mjcf_str,
    is_mjcf_xml, mjcf_to_assembly,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::PI;
use std::path::Path;

/// Input robot description format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RobotFormat {
    /// Detect automatically from file extension and document contents.
    #[default]
    Auto,
    /// MuJoCo XML (`.xml` / `.mjcf`).
    Mjcf,
    /// Unified Robot Description Format (`.urdf`).
    Urdf,
    /// OpenUSD `UsdPhysics` layer or archive (`.usda`, `.usdc`, `.usdz`).
    UsdPhysics,
}

impl RobotFormat {
    /// Canonical lowercase identifier string.
    pub fn as_str(self) -> &'static str {
        match self {
            RobotFormat::Auto => "auto",
            RobotFormat::Mjcf => "mjcf",
            RobotFormat::Urdf => "urdf",
            RobotFormat::UsdPhysics => "usd_physics",
        }
    }

    /// Parses a format string (`"auto"`, `"mjcf"`, `"urdf"`, `"usda"` / `"usdc"` / `"usdz"` / `"usd"` / `"usd_physics"`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(RobotFormat::Auto),
            "mjcf" | "xml" | "mujoco" => Ok(RobotFormat::Mjcf),
            "urdf" => Ok(RobotFormat::Urdf),
            "usda" | "usdc" | "usdz" | "usd" | "usd_physics" | "usdphysics" => {
                Ok(RobotFormat::UsdPhysics)
            }
            other => Err(format!(
                "unknown robot format '{other}' (expected auto, mjcf, urdf, usda, usdc, or usdz)"
            )),
        }
    }
}

/// Optional turnkey controller scaffold attached to the imported robot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RobotControllerKind {
    /// Import the mechanism without adding a control lane.
    #[default]
    None,
    /// Attach a `ctl_ik` nonlinear inverse-kinematics block + joint servos wired to the discovered
    /// serial chain (up to 8 DOF).
    Ik,
    /// Attach a `ctl_onnx` inline placeholder MLP policy block wired to the discovered joint
    /// actuators (up to 8 DOF).
    Onnx,
}

impl RobotControllerKind {
    /// Canonical lowercase identifier string.
    pub fn as_str(self) -> &'static str {
        match self {
            RobotControllerKind::None => "none",
            RobotControllerKind::Ik => "ik",
            RobotControllerKind::Onnx => "onnx",
        }
    }

    /// Parses `"none"`, `"ik"`, or `"onnx"`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "none" => Ok(RobotControllerKind::None),
            "ik" => Ok(RobotControllerKind::Ik),
            "onnx" | "mlp" | "policy" => Ok(RobotControllerKind::Onnx),
            other => Err(format!(
                "unknown controller kind '{other}' (expected none, ik, or onnx)"
            )),
        }
    }
}

/// Options controlling [`import_robot_from_path`] and [`import_robot_from_str`].
#[derive(Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RobotImportOptions {
    /// Optional controller scaffold to auto-wire (`None`, `Ik`, or `Onnx`).
    pub controller: RobotControllerKind,
    /// When true, attach `sensor_contact` components to discovered leaf colliding bodies
    /// (end-effectors / feet).
    pub add_contact_sensors: bool,
    /// Optional override for `project.name`.
    pub model_name: Option<String>,
}

/// Structured summary returned alongside the imported [`Project`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RobotImportReport {
    /// Detected source format (`"mjcf"`, `"urdf"`, or `"usd_physics"`).
    pub format: String,
    /// Final model name assigned to `project.name`.
    pub model_name: String,
    /// Number of rigid `body` components in the imported project.
    pub bodies: usize,
    /// Number of kinematic joint components in the imported project.
    pub joints: usize,
    /// Number of `motor_rot` / `motor_lin` actuator components in the imported project.
    pub motors: usize,
    /// Number of `spatial_tendon` / `mimic_joint` components imported from MJCF `<tendon>`.
    pub tendons: usize,
    /// Names of auto-attached `sensor_contact` components.
    pub contact_sensors: Vec<String>,
    /// Attached controller kind (`"none"`, `"ik"`, or `"onnx"`).
    pub controller_kind: String,
    /// Ordered joint/motor names wired to the attached controller.
    pub controlled_joints: Vec<String>,
    /// Validation error count reported by [`crate::validate::validate`].
    pub validation_errors: usize,
    /// Validation warning count reported by [`crate::validate::validate`].
    pub validation_warnings: usize,
    /// Informational notes emitted during import.
    pub notes: Vec<String>,
}

/// Detects the robot description format from an optional file path extension and raw file bytes
/// (supports binary `.usdc` Crate and `.usdz` ZIP archives in addition to UTF-8 text formats).
pub fn detect_robot_format_bytes(path: Option<&Path>, bytes: &[u8]) -> Result<RobotFormat, String> {
    if crate::usd_crate::is_usdc_bytes(bytes) {
        return Ok(RobotFormat::UsdPhysics);
    }
    if let Some(ext) = path
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
    {
        if matches!(ext.as_str(), "usda" | "usdc" | "usdz") {
            return Ok(RobotFormat::UsdPhysics);
        }
        if ext == "usd" && (crate::usd_crate::is_usdc_bytes(bytes) || is_zip_bytes(bytes)) {
            return Ok(RobotFormat::UsdPhysics);
        }
    }
    if is_zip_bytes(bytes) {
        return Ok(RobotFormat::UsdPhysics);
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| "binary robot file is neither OpenUSD Crate (.usdc) nor USDZ archive (.usdz)".to_string())?;
    detect_robot_format(path, text)
}

/// Detects the robot description format from an optional file path extension and document text.
pub fn detect_robot_format(path: Option<&Path>, content: &str) -> Result<RobotFormat, String> {
    let trimmed = content.trim_start();
    if let Some(ext) = path
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
    {
        match ext.as_str() {
            "usda" | "usdc" | "usdz" => return Ok(RobotFormat::UsdPhysics),
            "usd" if trimmed.starts_with("#usda") => return Ok(RobotFormat::UsdPhysics),
            "urdf" => return Ok(RobotFormat::Urdf),
            "mjcf" => return Ok(RobotFormat::Mjcf),
            "xml" => {
                if is_mjcf_xml(content) {
                    return Ok(RobotFormat::Mjcf);
                }
                if trimmed.contains("<robot") {
                    return Ok(RobotFormat::Urdf);
                }
                return Err(
                    "XML file is neither MJCF (<mujoco>) nor URDF (<robot>)".to_string(),
                );
            }
            _ => {}
        }
    }

    if trimmed.starts_with("#usda") {
        return Ok(RobotFormat::UsdPhysics);
    }
    if is_mjcf_xml(content) {
        return Ok(RobotFormat::Mjcf);
    }
    if trimmed.contains("<robot") {
        return Ok(RobotFormat::Urdf);
    }
    Err(
        "could not detect robot format (supported: MJCF .xml, URDF .urdf, OpenUSD UsdPhysics .usda/.usdc/.usdz)"
            .to_string(),
    )
}

/// Reads a robot file (`.xml` MJCF, `.urdf` URDF, or `.usda`/`.usdc`/`.usdz` OpenUSD) from disk
/// and builds a turnkey validated OMP [`Project`].
pub fn import_robot_from_path(
    path: &Path,
    opts: &RobotImportOptions,
) -> Result<(Project, RobotImportReport), String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("cannot read robot file {}: {e}", path.display()))?;
    let format = detect_robot_format_bytes(Some(path), &bytes)?;
    let mut eff_opts = opts.clone();
    if eff_opts.model_name.is_none() {
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            let trimmed = stem.trim();
            if !trimmed.is_empty() {
                eff_opts.model_name = Some(trimmed.to_string());
            }
        }
    }
    if format == RobotFormat::UsdPhysics {
        let proj = import_usd_physics_file(path)?;
        return finalize_imported_robot(proj, format, 0, Vec::new(), &eff_opts);
    }
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("robot file {} is not valid UTF-8", path.display()))?;
    import_robot_from_str(&text, format, &eff_opts)
}

/// Convenience alias for [`import_robot_from_path`] supporting `.xml`, `.urdf`, `.usda`, `.usdc`,
/// and `.usdz` robot models.
pub fn import_robot_file(
    path: &Path,
    opts: &RobotImportOptions,
) -> Result<(Project, RobotImportReport), String> {
    import_robot_from_path(path, opts)
}

/// Imports a robot description from an in-memory string using the given [`RobotFormat`]
/// (or [`RobotFormat::Auto`] to sniff from content) and builds a turnkey OMP [`Project`].
pub fn import_robot_from_str(
    content: &str,
    format: RobotFormat,
    opts: &RobotImportOptions,
) -> Result<(Project, RobotImportReport), String> {
    let resolved = match format {
        RobotFormat::Auto => detect_robot_format(None, content)?,
        other => other,
    };

    let mut notes = Vec::new();
    let mut tendons_created = 0usize;

    let proj = match resolved {
        RobotFormat::Mjcf => {
            let mjcf = import_mjcf_str(content)?;
            let asm = mjcf_to_assembly(&mjcf);
            let rep = convert_assembly_to_project(&asm, &[], &ConvertOptions::default())?;
            let mut p = rep.project;
            notes.extend(rep.notes);
            apply_mjcf_extras(&mjcf, &mut p, &mut tendons_created, &mut notes);
            p
        }
        RobotFormat::Urdf => {
            let asm = omp_cad::import_urdf(content)?;
            let rep = convert_assembly_to_project(&asm, &[], &ConvertOptions::default())?;
            let mut p = rep.project;
            notes.extend(rep.notes);
            enable_dynamic_body_collisions(&mut p);
            p
        }
        RobotFormat::UsdPhysics => import_usd_physics_str(content)?,
        RobotFormat::Auto => unreachable!(),
    };

    finalize_imported_robot(proj, resolved, tendons_created, notes, opts)
}

fn finalize_imported_robot(
    mut proj: Project,
    resolved: RobotFormat,
    tendons_created: usize,
    mut notes: Vec<String>,
    opts: &RobotImportOptions,
) -> Result<(Project, RobotImportReport), String> {
    if let Some(name) = opts.model_name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        proj.name = name.to_string();
    } else if proj.name.trim().is_empty() || proj.name == "untitled" || proj.name == "World" {
        proj.name = format!("Imported {} Robot", resolved.as_str().to_uppercase());
    }

    let mut contact_sensors = Vec::new();
    if opts.add_contact_sensors {
        contact_sensors = attach_leaf_contact_sensors(&mut proj, &mut notes);
    }

    let controlled_joints = match opts.controller {
        RobotControllerKind::None => Vec::new(),
        RobotControllerKind::Ik => attach_ik_controller(&mut proj, &mut notes),
        RobotControllerKind::Onnx => attach_onnx_controller(&mut proj, &mut notes),
    };

    let issues = crate::validate::validate(&proj);
    let validation_errors = issues.iter().filter(|i| i.error).count();
    let validation_warnings = issues.iter().filter(|i| !i.error).count();

    let bodies = proj.components.iter().filter(|c| c.kind == "body").count();
    let joints = proj
        .components
        .iter()
        .filter(|c| is_kinematic_joint(&c.kind))
        .count();
    let motors = proj
        .components
        .iter()
        .filter(|c| matches!(c.kind.as_str(), "motor_rot" | "motor_lin"))
        .count();

    let report = RobotImportReport {
        format: resolved.as_str().to_string(),
        model_name: proj.name.clone(),
        bodies,
        joints,
        motors,
        tendons: tendons_created,
        contact_sensors,
        controller_kind: opts.controller.as_str().to_string(),
        controlled_joints,
        validation_errors,
        validation_warnings,
        notes,
    };

    Ok((proj, report))
}

// =========================================================================
// External OpenUSD Asset Pack Importer (.zip / .usdz)
// =========================================================================

fn format_usd_metadata_value(v: &UsdValue) -> Option<String> {
    match v {
        UsdValue::Str(s) | UsdValue::Asset(s) | UsdValue::Path(s) if !s.trim().is_empty() => {
            Some(s.trim().to_string())
        }
        UsdValue::Num(n) if n.is_finite() => Some(format!("{n}")),
        UsdValue::Bool(b) => Some(b.to_string()),
        UsdValue::Dict(map) => {
            let parts: Vec<String> = map
                .iter()
                .filter_map(|(k, val)| format_usd_metadata_value(val).map(|s| format!("{k}: {s}")))
                .collect();
            (!parts.is_empty()).then(|| parts.join("; "))
        }
        UsdValue::Array(items) => {
            let parts: Vec<String> = items.iter().filter_map(format_usd_metadata_value).collect();
            (!parts.is_empty()).then(|| parts.join(", "))
        }
        _ => None,
    }
}

fn collect_pack_metadata_notes(
    stage: &UsdStage,
    entries: &[zipio::ZipEntry],
    root_entry: &str,
    archive_label: Option<&str>,
) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    if let Some(lbl) = archive_label {
        lines.push(format!("Source USD pack: {lbl} (root: {root_entry})"));
    } else {
        lines.push(format!("Source USD root: {root_entry}"));
    }
    if let Some(doc) = stage.doc.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        lines.push(format!("Stage doc: {doc}"));
    }
    for key in ["customLayerData", "assetInfo"] {
        if let Some(v) = stage.metadata.get(key)
            && let Some(txt) = format_usd_metadata_value(v)
        {
            lines.push(format!("{key}: {txt}"));
        }
    }
    // Root prim metadata (`doc`, `assetInfo`, `customData`)
    let root_prim = stage
        .default_prim
        .as_deref()
        .and_then(|dp| stage.prims.iter().find(|p| p.name == dp))
        .or_else(|| stage.prims.first());
    if let Some(rp) = root_prim {
        for key in ["doc", "assetInfo", "customData"] {
            if let Some(v) = rp.metadata.get(key)
                && let Some(txt) = format_usd_metadata_value(v)
            {
                lines.push(format!("Root prim '{}' {key}: {txt}", rp.name));
            }
        }
    }
    // Companion license / attribution / README / metadata files inside the zip archive
    for e in entries {
        let norm = e.name.replace('\\', "/");
        if norm.ends_with('/') || norm.starts_with("__MACOSX/") {
            continue;
        }
        let fname = norm.rsplit('/').next().unwrap_or(&norm);
        if fname.starts_with("._") {
            continue;
        }
        let lc = fname.to_ascii_lowercase();
        let is_meta_file = lc.starts_with("license")
            || lc.starts_with("attribution")
            || lc.starts_with("notice")
            || lc.starts_with("readme")
            || lc == "metadata.json"
            || lc == "manifest.json";
        if is_meta_file
            && let Ok(text) = std::str::from_utf8(&e.data)
        {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                let snippet: String = trimmed.chars().take(600).collect();
                lines.push(format!("[{norm}] {snippet}"));
            }
        }
    }
    lines
}

fn select_pack_root_usd(entries: &[zipio::ZipEntry], archive_stem: Option<&str>) -> Option<String> {
    let stem_lc = archive_stem.map(|s| s.to_ascii_lowercase());
    let mut candidates: Vec<(usize, usize, usize, String)> = Vec::new();
    for e in entries {
        let norm = e.name.replace('\\', "/");
        let norm = norm.trim_start_matches("./").to_string();
        if norm.is_empty() || norm.ends_with('/') || norm.starts_with("__MACOSX/") {
            continue;
        }
        let fname = norm.rsplit('/').next().unwrap_or(&norm);
        if fname.starts_with("._") {
            continue;
        }
        let lc = fname.to_ascii_lowercase();
        let ext_rank = if lc.ends_with(".usda") {
            0usize
        } else if lc.ends_with(".usdc") {
            1usize
        } else if lc.ends_with(".usd") {
            2usize
        } else if lc.ends_with(".usdz") {
            3usize
        } else {
            continue;
        };
        let depth = norm.matches('/').count();
        let fstem = Path::new(&lc).file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let name_rank = if stem_lc.as_deref() == Some(fstem) {
            0usize
        } else if matches!(fstem, "scene" | "main" | "root" | "physics" | "robot" | "asset" | "model")
            || fstem.contains("physics")
            || fstem.contains("scene")
        {
            1usize
        } else {
            2usize
        };
        candidates.push((depth, name_rank, ext_rank, norm));
    }
    candidates.sort();
    candidates.into_iter().next().map(|(_, _, _, name)| name)
}

/// Inspects an in-memory OpenUSD asset pack ZIP (or `.usdz`), locates the root `.usda`/`.usdc`/`.usdz`,
/// imports meshes, PBR materials, joints, and mass properties, and preserves root-prim metadata
/// and attribution/license citations in `project.description` and `project.notes`.
pub fn import_usd_pack_bytes(bytes: &[u8], archive_name: Option<&str>) -> Result<Project, String> {
    let entries = zipio::read_zip(bytes)?;
    let stem = archive_name.and_then(|n| Path::new(n).file_stem().and_then(|s| s.to_str()));
    let root_entry = select_pack_root_usd(&entries, stem)
        .ok_or_else(|| "USD pack archive contains no .usda, .usdc, .usd, or .usdz scene file".to_string())?;
    let (mut proj, stage) = import_usd_from_zip_entries(&entries, &root_entry)?;
    if proj.name == "untitled" || proj.name == "World" {
        if let Some(s) = stem.filter(|s| !s.trim().is_empty()) {
            proj.name = s.to_string();
        }
    }
    let meta_lines = collect_pack_metadata_notes(&stage, &entries, &root_entry, archive_name);
    if !meta_lines.is_empty() {
        let block = meta_lines.join("\n");
        if proj.description.trim().is_empty() {
            proj.description = block.clone();
        } else if !proj.description.contains(&root_entry) {
            proj.description = format!("{}\n\n{block}", proj.description.trim());
        }
        let note_y = max_canvas_y(&proj) + 120.0;
        proj.notes.push(Note { pos: [80.0, note_y], text: block });
    }
    Ok(proj)
}

/// Inspects an external OpenUSD asset pack `.zip` (or `.usdz`) archive on disk (e.g. CC-BY-4.0
/// OpenUSD or physics asset packages), finds the root `.usda`/`.usdc`/`.usdz`, imports meshes,
/// PBR materials, joints, and masses, and preserves root-prim metadata and citations in the
/// resulting [`Project`].
pub fn import_usd_pack_archive(zip_path: &Path) -> Result<Project, String> {
    let bytes = std::fs::read(zip_path)
        .map_err(|e| format!("cannot read USD pack archive {}: {e}", zip_path.display()))?;
    let label = zip_path.file_name().and_then(|s| s.to_str());
    import_usd_pack_bytes(&bytes, label)
}

// =========================================================================
// MJCF post-processing (options, collisions, world planes, tendons)
// =========================================================================

fn apply_mjcf_extras(
    mjcf: &MjcfModel,
    proj: &mut Project,
    tendons_created: &mut usize,
    notes: &mut Vec<String>,
) {
    // 1. Transfer <option> gravity and timestep.
    if mjcf.option.gravity.iter().all(|v| v.is_finite()) {
        proj.study.gravity = mjcf.option.gravity;
    }
    if mjcf.option.timestep.is_finite() && mjcf.option.timestep > 0.0 {
        proj.study.dt = mjcf.option.timestep.clamp(1e-5, 1e-2);
    }

    // 2. Apply body mass/CoM/inertia, collision, and friction attributes from MJCF.
    let mut body_contact: HashMap<String, (bool, Option<f64>)> = HashMap::new();
    let mut body_inertial: HashMap<String, (f64, [f64; 3], [f64; 3], [f64; 3])> = HashMap::new();
    let mut site_map: HashMap<String, (String, [f64; 3])> = HashMap::new();
    let mut geom_map: HashMap<String, (String, [f64; 3], [f64; 3], f64)> = HashMap::new();

    for s in &mjcf.world_sites {
        site_map.insert(s.name.clone(), ("ground".into(), s.pos));
    }
    for g in &mjcf.world_geoms {
        if let Some(gname) = &g.name {
            let r = g.size.first().copied().unwrap_or(0.02).max(1e-4);
            let axis = qrot_local(g.quat, [0.0, 0.0, 1.0]);
            geom_map.insert(gname.clone(), ("ground".into(), g.pos, axis, r));
        }
    }

    fn walk_mjcf_bodies(
        bodies: &[MjcfBody],
        body_contact: &mut HashMap<String, (bool, Option<f64>)>,
        body_inertial: &mut HashMap<String, (f64, [f64; 3], [f64; 3], [f64; 3])>,
        site_map: &mut HashMap<String, (String, [f64; 3])>,
        geom_map: &mut HashMap<String, (String, [f64; 3], [f64; 3], f64)>,
    ) {
        for b in bodies {
            let mut has_collider = false;
            let mut mu_opt: Option<f64> = None;
            for g in &b.geoms {
                if g.geom_type != MjcfGeomType::Plane && (g.contype != 0 || g.conaffinity != 0) {
                    has_collider = true;
                    if mu_opt.is_none() && g.friction[0].is_finite() && g.friction[0] > 0.0 {
                        mu_opt = Some(g.friction[0]);
                    }
                }
                if let Some(gname) = &g.name {
                    let r = g.size.first().copied().unwrap_or(0.02).max(1e-4);
                    let axis = qrot_local(g.quat, [0.0, 0.0, 1.0]);
                    geom_map.insert(gname.clone(), (b.name.clone(), g.pos, axis, r));
                }
            }
            body_contact.insert(b.name.clone(), (has_collider, mu_opt));
            let inert = &b.computed_inertial;
            if inert.mass.is_finite() && inert.mass > 0.0 {
                let t = &inert.inertia_tensor;
                let diag = [
                    if t[0][0].is_finite() { t[0][0].max(1e-12) } else { 1e-12 },
                    if t[1][1].is_finite() { t[1][1].max(1e-12) } else { 1e-12 },
                    if t[2][2].is_finite() { t[2][2].max(1e-12) } else { 1e-12 },
                ];
                let xy = [
                    if t[0][1].is_finite() { t[0][1] } else { 0.0 },
                    if t[0][2].is_finite() { t[0][2] } else { 0.0 },
                    if t[1][2].is_finite() { t[1][2] } else { 0.0 },
                ];
                let com = if inert.pos.iter().all(|v| v.is_finite()) { inert.pos } else { [0.0; 3] };
                body_inertial.insert(b.name.clone(), (inert.mass, com, diag, xy));
            }
            for s in &b.sites {
                site_map.insert(s.name.clone(), (b.name.clone(), s.pos));
            }
            walk_mjcf_bodies(&b.children, body_contact, body_inertial, site_map, geom_map);
        }
    }
    walk_mjcf_bodies(&mjcf.bodies, &mut body_contact, &mut body_inertial, &mut site_map, &mut geom_map);

    // Map MJCF body name -> actual OMP component name and pre-index component names/kinds for O(1) lookups.
    let mut body_name_map: HashMap<String, String> = HashMap::new();
    let mut comp_kinds_by_name: HashMap<String, String> = HashMap::with_capacity(proj.components.len());
    let mut used_names: HashSet<String> = HashSet::with_capacity(proj.components.len() + 8);
    let mut has_floor = false;
    for c in &mut proj.components {
        used_names.insert(c.name.clone());
        comp_kinds_by_name.insert(c.name.clone(), c.kind.clone());
        if c.kind == "floor" {
            has_floor = true;
            continue;
        }
        if c.kind != "body" {
            continue;
        }
        if let Some(&(collide, mu_opt)) = body_contact.get(&c.name) {
            body_name_map.insert(c.name.clone(), c.name.clone());
            if collide {
                c.params.insert("collide".into(), Value::Bool(true));
                if let Some(mu) = mu_opt {
                    c.params.insert("friction".into(), Value::Num(mu));
                }
            }
        }
        if let Some(&(mass, com, inertia, inertia_xy)) = body_inertial.get(&c.name) {
            c.params.insert(
                "mass_mode".into(),
                Value::Choice("Given mass, COM and inertia".into()),
            );
            c.params.insert("mass".into(), Value::Num(mass));
            c.params.insert("com".into(), Value::Vec3(com));
            c.params.insert("inertia".into(), Value::Vec3(inertia));
            c.params.insert("inertia_xy".into(), Value::Vec3(inertia_xy));
        }
    }

    // 3. Convert <worldbody><geom type="plane"/> to an OMP `floor` when none exists yet.
    if !has_floor {
        if let Some(plane) = mjcf
            .world_geoms
            .iter()
            .find(|g| g.geom_type == MjcfGeomType::Plane)
        {
            let fid = proj.add("floor", [-180.0, 0.0]);
            let fname = alloc_unique_name(&mut used_names, plane.name.as_deref().unwrap_or("Floor"));
            proj.rename(fid, &fname);
            let mu = if plane.friction[0].is_finite() && plane.friction[0] > 0.0 {
                plane.friction[0]
            } else {
                0.5
            };
            proj.set(fid, "friction", Value::Num(mu));
            let hx = plane
                .size
                .first()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(5.0);
            let hy = plane
                .size
                .get(1)
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(hx);
            let normal = unit3(qrot_local(plane.quat, [0.0, 0.0, 1.0]), [0.0, 0.0, 1.0]);
            let center = [
                plane.pos[0] - 0.025 * normal[0],
                plane.pos[1] - 0.025 * normal[1],
                plane.pos[2] - 0.025 * normal[2],
            ];
            let rot_deg = crate::assemble::quat_euler(plane.quat);
            let asset = box3d(
                fname,
                center,
                [2.0 * hx, 2.0 * hy, 0.05],
                rot_deg,
            );
            let old_gid = proj.comp(fid).and_then(|c| c.geom.as_ref().map(|g| g.asset_id));
            let aid = proj.add_geometry(asset);
            proj.bind_geometry(fid, aid, None, None);
            if let Some(old) = old_gid {
                proj.geometries.retain(|g| g.id != old);
            }
        }
    }

    // 4. Convert <tendon> (<spatial> -> `spatial_tendon`, <fixed> -> `mimic_joint`).
    let base_y = max_canvas_y(proj) + 140.0;
    let mut tendon_col = 0usize;
    for tendon in &mjcf.tendons {
        match tendon {
            MjcfTendon::Spatial {
                name,
                waypoints,
                stiffness,
                damping,
                springlength,
                ..
            } => {
                let mut specs: Vec<WaypointSpec> = Vec::new();
                for wp in waypoints {
                    match wp {
                        MjcfTendonWaypoint::Site(sname) => {
                            if let Some((host, pos)) = site_map.get(sname) {
                                let omp_body = if host == "ground" {
                                    "ground".to_string()
                                } else {
                                    body_name_map.get(host).cloned().unwrap_or_else(|| host.clone())
                                };
                                if omp_body != "ground"
                                    && !comp_kinds_by_name.contains_key(&omp_body)
                                {
                                    continue;
                                }
                                specs.push(WaypointSpec {
                                    kind: WaypointKind::Pinhole,
                                    body: omp_body,
                                    pos: *pos,
                                    axis: [0.0, 0.0, 1.0],
                                    radius: 0.0,
                                    mu: 0.0,
                                    side: 0,
                                    turns: 0.0,
                                    capstan: false,
                                });
                            }
                        }
                        MjcfTendonWaypoint::Geom { geom, .. } => {
                            if let Some((host, pos, axis, radius)) = geom_map.get(geom) {
                                let omp_body = if host == "ground" {
                                    "ground".to_string()
                                } else {
                                    body_name_map.get(host).cloned().unwrap_or_else(|| host.clone())
                                };
                                if omp_body != "ground"
                                    && !comp_kinds_by_name.contains_key(&omp_body)
                                {
                                    continue;
                                }
                                specs.push(WaypointSpec {
                                    kind: WaypointKind::Roller,
                                    body: omp_body,
                                    pos: *pos,
                                    axis: *axis,
                                    radius: *radius,
                                    mu: 0.0,
                                    side: 0,
                                    turns: 0.0,
                                    capstan: false,
                                });
                            }
                        }
                        MjcfTendonWaypoint::Pulley { .. } => {}
                    }
                }
                if specs.len() >= 2 {
                    specs.first_mut().unwrap().kind = WaypointKind::Anchor;
                    specs.last_mut().unwrap().kind = WaypointKind::Anchor;
                    if let Ok(path_json) = serde_json::to_string(&specs) {
                        let tx = (tendon_col as f32) * 180.0;
                        tendon_col += 1;
                        let tid = proj.add("spatial_tendon", [tx, base_y]);
                        let tname = alloc_unique_name(&mut used_names, name);
                        proj.rename(tid, &tname);
                        proj.set(tid, "path_json", Value::Text(path_json));
                        let k = if stiffness.is_finite() && *stiffness > 0.0 {
                            *stiffness
                        } else {
                            1.0e4
                        };
                        let c = if damping.is_finite() && *damping >= 0.0 {
                            *damping
                        } else {
                            50.0
                        };
                        let l_rest = springlength
                            .map(|s| s[0])
                            .filter(|v| v.is_finite() && *v > 0.0)
                            .unwrap_or(0.0);
                        proj.set(tid, "stiffness", Value::Num(k));
                        proj.set(tid, "damping", Value::Num(c));
                        proj.set(tid, "rest_length", Value::Num(l_rest));
                        *tendons_created += 1;
                    }
                } else {
                    notes.push(format!(
                        "Skipped MJCF spatial tendon '{name}': fewer than 2 resolvable waypoints."
                    ));
                }
            }
            MjcfTendon::Fixed { name, joints, .. } => {
                if joints.len() == 2 && joints[1].coef.abs() > 1e-12 {
                    let j0 = &joints[0].joint;
                    let j1 = &joints[1].joint;
                    let valid_kind = |k: &str| {
                        matches!(k, "revolute" | "prismatic" | "motor_rot" | "motor_lin")
                    };
                    let has0 = comp_kinds_by_name.get(j0).is_some_and(|k| valid_kind(k));
                    let has1 = comp_kinds_by_name.get(j1).is_some_and(|k| valid_kind(k));
                    if has0 && has1 {
                        let tx = (tendon_col as f32) * 180.0;
                        tendon_col += 1;
                        let mid = proj.add("mimic_joint", [tx, base_y]);
                        let mname = alloc_unique_name(&mut used_names, name);
                        proj.rename(mid, &mname);
                        proj.set(mid, "master", Value::Text(j0.clone()));
                        proj.set(mid, "slave", Value::Text(j1.clone()));
                        proj.set(mid, "ratio", Value::Num(-joints[0].coef / joints[1].coef));
                        *tendons_created += 1;
                    } else {
                        notes.push(format!(
                            "Skipped MJCF fixed tendon '{name}': joints '{j0}'/'{j1}' not found as 1-DOF joints."
                        ));
                    }
                }
            }
        }
    }
}

fn enable_dynamic_body_collisions(proj: &mut Project) {
    for c in &mut proj.components {
        if c.kind == "body" && !param_bool(c, "fixed") && c.geom.is_some() {
            c.params.insert("collide".into(), Value::Bool(true));
        }
    }
}

// =========================================================================
// Contact sensors on leaf colliding bodies
// =========================================================================

fn is_kinematic_joint(kind: &str) -> bool {
    matches!(
        kind,
        "revolute"
            | "prismatic"
            | "spherical"
            | "fixed_joint"
            | "cylindrical"
            | "universal"
            | "planar"
            | "distance"
            | "rev_prismatic"
            | "point_on_line"
            | "point_on_plane"
            | "parallel"
            | "orthogonal"
            | "screw"
            | "gear"
            | "rack_pinion"
            | "generic_6dof"
    )
}

fn is_mech_connector(kind: &str) -> bool {
    is_kinematic_joint(kind) || matches!(kind, "motor_rot" | "motor_lin")
}

/// Pre-indexed component and connection lookup tables eliminating O(N^2 * E) scans.
struct MechIndex<'a> {
    comp_by_id: HashMap<u32, &'a crate::model::Component>,
    conns_by_comp: HashMap<u32, Vec<(&'a str, u32)>>,
}

impl<'a> MechIndex<'a> {
    fn build(proj: &'a Project) -> Self {
        let mut comp_by_id = HashMap::with_capacity(proj.components.len());
        for c in &proj.components {
            comp_by_id.insert(c.id, c);
        }
        let mut conns_by_comp: HashMap<u32, Vec<(&'a str, u32)>> =
            HashMap::with_capacity(proj.components.len());
        for k in &proj.connections {
            conns_by_comp
                .entry(k.a.comp)
                .or_default()
                .push((k.a.interface.as_str(), k.b.comp));
            conns_by_comp
                .entry(k.b.comp)
                .or_default()
                .push((k.b.interface.as_str(), k.a.comp));
        }
        Self { comp_by_id, conns_by_comp }
    }

    /// Returns `(body_moving, body_fixed)` (`None` for world/ground/floor/unconnected) for a
    /// mechanical connector, respecting its canonical interface pair (`rotor`/`stator`,
    /// `slider`/`guide`, or `A`/`B`).
    fn directed_endpoints(&self, comp: &crate::model::Component) -> (Option<u32>, Option<u32>) {
        let (moving_if, fixed_if) = match comp.kind.as_str() {
            "motor_rot" => ("rotor", "stator"),
            "motor_lin" => ("slider", "guide"),
            _ => ("A", "B"),
        };
        let to_body = |cid: u32| -> Option<u32> {
            let c = self.comp_by_id.get(&cid)?;
            if c.kind == "body" { Some(cid) } else { None }
        };
        let Some(edges) = self.conns_by_comp.get(&comp.id) else {
            return (None, None);
        };
        let mut mov: Option<u32> = None;
        let mut fix: Option<u32> = None;
        let mut fallback: Vec<u32> = Vec::new();
        for &(iface, other) in edges {
            let Some(oc) = self.comp_by_id.get(&other) else { continue };
            if !matches!(oc.kind.as_str(), "body" | "ground" | "floor") {
                continue;
            }
            if iface == moving_if && mov.is_none() {
                mov = to_body(other);
            } else if iface == fixed_if && fix.is_none() {
                fix = to_body(other);
            } else if !fallback.contains(&other) {
                fallback.push(other);
            }
        }
        if mov.is_none() && fix.is_none() && !fallback.is_empty() {
            return match fallback.len() {
                1 => (to_body(fallback[0]), None),
                _ => (to_body(fallback[0]), to_body(fallback[1])),
            };
        }
        (mov, fix)
    }

    /// Resolves world-space `(pos, unit_axis)` for a 1-DOF joint or motor, respecting
    /// `loc_mode` (`Absolute`, `Relative to A`, `Relative to B`, `Auto`) and `axis_mode`
    /// (`Absolute`, `In A frame`, `In B frame`).
    fn resolve_pos_axis(
        &self,
        comp: &crate::model::Component,
        moving_body: Option<u32>,
        fixed_body: Option<u32>,
    ) -> ([f64; 3], [f64; 3]) {
        let body_pose = |bid: Option<u32>| -> ([f64; 3], [f64; 4]) {
            bid.and_then(|id| self.comp_by_id.get(&id))
                .map(|c| {
                    let p = param_vec3(c, "pos", [0.0; 3]);
                    let q = crate::assemble::euler_quat(param_vec3(c, "rot", [0.0; 3]));
                    (p, q)
                })
                .unwrap_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]))
        };
        let (pa, qa) = body_pose(moving_body);
        let (pb, qb) = body_pose(fixed_body);
        let default_mode = if comp.params.contains_key("pos") {
            "Absolute"
        } else {
            "Auto (between parts)"
        };
        let loc_mode = param_choice(comp, "loc_mode", default_mode);
        let pos = match loc_mode {
            "Absolute" => param_vec3(comp, "pos", pa),
            "Relative to A" => add3(pa, crate::assemble::qrot(qa, param_vec3(comp, "offset", [0.0; 3]))),
            "Relative to B" => add3(pb, crate::assemble::qrot(qb, param_vec3(comp, "offset", [0.0; 3]))),
            _ => match (moving_body, fixed_body) {
                (Some(_), Some(_)) => [
                    0.5 * (pa[0] + pb[0]),
                    0.5 * (pa[1] + pb[1]),
                    0.5 * (pa[2] + pb[2]),
                ],
                (Some(_), None) => pa,
                (None, Some(_)) => pb,
                (None, None) => param_vec3(comp, "pos", [0.0; 3]),
            },
        };
        let def_ax = if comp.kind == "motor_lin" {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let raw_axis = param_vec3(comp, "axis", def_ax);
        let world_axis = match param_choice(comp, "axis_mode", "Absolute") {
            "In A frame" => crate::assemble::qrot(qa, raw_axis),
            "In B frame" => crate::assemble::qrot(qb, raw_axis),
            _ => raw_axis,
        };
        (pos, unit3(world_axis, def_ax))
    }
}

/// Attaches `sensor_contact` components to leaf colliding dynamic rigid bodies (end-effectors / feet).
fn attach_leaf_contact_sensors(proj: &mut Project, notes: &mut Vec<String>) -> Vec<String> {
    let targets: Vec<(u32, String, f32)>;
    let enable_collide_ids: Vec<u32>;
    {
        let idx = MechIndex::build(proj);
        // Build undirected neighbor set between rigid bodies (including virtual ground node 0).
        let mut neighbors: HashMap<u32, HashSet<u32>> = HashMap::new();
        let dynamic_bodies: Vec<u32> = proj
            .components
            .iter()
            .filter(|c| c.kind == "body" && !param_bool(c, "fixed"))
            .map(|c| c.id)
            .collect();
        for &bid in &dynamic_bodies {
            neighbors.insert(bid, HashSet::new());
        }
        for c in &proj.components {
            if !is_mech_connector(&c.kind) {
                continue;
            }
            let (a, b) = idx.directed_endpoints(c);
            let na = a.unwrap_or(0);
            let nb = b.unwrap_or(0);
            if na == nb {
                continue;
            }
            if let Some(set) = neighbors.get_mut(&na) {
                set.insert(nb);
            }
            if let Some(set) = neighbors.get_mut(&nb) {
                set.insert(na);
            }
        }

        // Leaf dynamic bodies have degree <= 1 in the body-to-body mechanical graph.
        let mut leaves: Vec<u32> = dynamic_bodies
            .iter()
            .copied()
            .filter(|bid| neighbors.get(bid).map_or(0, HashSet::len) <= 1)
            .collect();
        if leaves.is_empty() {
            // Closed-loop mechanism without open leaves: pick dynamic colliding bodies.
            leaves = dynamic_bodies
                .iter()
                .copied()
                .filter(|bid| idx.comp_by_id.get(bid).is_some_and(|c| param_bool(c, "collide")))
                .collect();
        }
        if leaves.is_empty() {
            notes.push("No leaf dynamic rigid bodies found for contact sensors.".into());
            return Vec::new();
        }

        // Prefer leaf bodies that already have collision enabled; if none do, enable collision on all leaves.
        let colliding_leaves: Vec<u32> = leaves
            .iter()
            .copied()
            .filter(|bid| idx.comp_by_id.get(bid).is_some_and(|c| param_bool(c, "collide")))
            .collect();
        let chosen = if !colliding_leaves.is_empty() {
            enable_collide_ids = Vec::new();
            colliding_leaves
        } else {
            enable_collide_ids = leaves.clone();
            leaves
        };
        targets = chosen
            .into_iter()
            .filter_map(|bid| {
                idx.comp_by_id
                    .get(&bid)
                    .map(|c| (bid, c.name.clone(), c.pos[0]))
            })
            .collect();
    }

    for bid in enable_collide_ids {
        proj.set(bid, "collide", Value::Bool(true));
    }

    let mut used_names: HashSet<String> = proj.components.iter().map(|c| c.name.clone()).collect();
    let row_y = min_canvas_y(proj) - 130.0;
    let mut created = Vec::with_capacity(targets.len());
    for (idx, (bid, bname, bx)) in targets.into_iter().enumerate() {
        let sx = bx + (idx as f32) * 10.0;
        let sid = proj.add("sensor_contact", [sx, row_y]);
        let sname = alloc_unique_name(&mut used_names, &format!("{bname}_Contact"));
        proj.rename(sid, &sname);
        proj.set(sid, "counterpart", Value::Text(String::new()));
        proj.set(sid, "rate", Value::Num(0.0));
        proj.connect_auto((sid, "body"), (bid, "frame"));
        created.push(sname);
    }
    created
}

// =========================================================================
// Serial-chain discovery & turnkey controllers (`ctl_ik` / `ctl_onnx`)
// =========================================================================

#[derive(Clone, Debug)]
struct DiscoveredJoint {
    /// Existing `motor_rot` / `motor_lin` component id, if already present on this edge.
    motor_id: Option<u32>,
    /// True for revolute (`"R"`), false for prismatic (`"P"`).
    is_revolute: bool,
    /// Parent rigid body id (`None` = world/ground).
    parent: Option<u32>,
    /// Child rigid body id.
    child: u32,
    /// Joint world origin [m].
    pos: [f64; 3],
    /// Joint world unit axis [-] oriented so positive joint coordinate moves `child` relative to `parent`.
    axis: [f64; 3],
    /// Joint motion limits `[min, max]` (`rad` or `m`) expressed in the motor's positive coordinate sense.
    limits: [f64; 2],
    /// Display name stem for the joint.
    name: String,
}

/// Discovers the longest 1-DOF revolute/prismatic serial chain (up to [`MAX_DOF`] = 8) rooted at
/// world ground or a fixed base body.
fn discover_serial_chain(proj: &Project) -> Vec<DiscoveredJoint> {
    let idx = MechIndex::build(proj);
    // Group all 1-DOF joints & motors by unordered body pair so paired joint+motor share one edge.
    #[derive(Default)]
    struct EdgeSlot {
        joint_id: Option<u32>,
        motor_id: Option<u32>,
        is_revolute: Option<bool>,
    }
    let mut edges: BTreeMap<(Option<u32>, Option<u32>), EdgeSlot> = BTreeMap::new();

    for c in &proj.components {
        let (is_rev, is_motor) = match c.kind.as_str() {
            "revolute" => (true, false),
            "prismatic" => (false, false),
            "motor_rot" => (true, true),
            "motor_lin" => (false, true),
            _ => continue,
        };
        let (a, b) = idx.directed_endpoints(c);
        if a.is_none() && b.is_none() {
            continue;
        }
        let key = if a <= b { (a, b) } else { (b, a) };
        let slot = edges.entry(key).or_default();
        if let Some(prev_rev) = slot.is_revolute {
            // Preserve the edge's joint type once set so mismatched components never corrupt it.
            if prev_rev != is_rev {
                continue;
            }
        } else {
            slot.is_revolute = Some(is_rev);
        }
        if is_motor {
            if slot.motor_id.is_none() {
                slot.motor_id = Some(c.id);
            }
        } else if slot.joint_id.is_none() {
            slot.joint_id = Some(c.id);
        }
    }

    // Build adjacency list over Option<u32> nodes (`None` = world ground, `Some(id)` = rigid body).
    let mut adj: HashMap<Option<u32>, Vec<(Option<u32>, (Option<u32>, Option<u32>))>> =
        HashMap::new();
    for &(u, v) in edges.keys() {
        adj.entry(u).or_default().push((v, (u, v)));
        adj.entry(v).or_default().push((u, (u, v)));
    }

    // Candidate roots: world ground (`None`) plus every fixed rigid body.
    let mut roots: Vec<Option<u32>> = vec![None];
    for c in &proj.components {
        if c.kind == "body" && param_bool(c, "fixed") {
            roots.push(Some(c.id));
        }
    }
    // If the robot is floating-base (no fixed body or ground-connected joint), allow any body root.
    if roots.iter().all(|r| adj.get(r).is_none_or(Vec::is_empty)) {
        for c in &proj.components {
            if c.kind == "body" {
                roots.push(Some(c.id));
            }
        }
    }

    // DFS to find the longest simple serial chain (capped at MAX_DOF).
    fn dfs(
        cur: Option<u32>,
        adj: &HashMap<Option<u32>, Vec<(Option<u32>, (Option<u32>, Option<u32>))>>,
        visited: &mut HashSet<Option<u32>>,
        path: &mut Vec<(Option<u32>, u32, (Option<u32>, Option<u32>))>,
        best: &mut Vec<(Option<u32>, u32, (Option<u32>, Option<u32>))>,
    ) {
        if path.len() > best.len() {
            *best = path.clone();
        }
        if path.len() >= MAX_DOF {
            return;
        }
        let Some(nexts) = adj.get(&cur) else { return };
        for &(nbr, edge_key) in nexts {
            let Some(child_id) = nbr else { continue };
            if !visited.insert(Some(child_id)) {
                continue;
            }
            path.push((cur, child_id, edge_key));
            dfs(Some(child_id), adj, visited, path, best);
            path.pop();
            visited.remove(&Some(child_id));
        }
    }

    let mut best_path: Vec<(Option<u32>, u32, (Option<u32>, Option<u32>))> = Vec::new();
    for root in roots {
        let mut visited = HashSet::new();
        visited.insert(root);
        let mut path = Vec::new();
        dfs(root, &adj, &mut visited, &mut path, &mut best_path);
        if best_path.len() >= MAX_DOF {
            break;
        }
    }

    let mut out = Vec::with_capacity(best_path.len());
    for (parent, child, edge_key) in best_path {
        let Some(slot) = edges.get(&edge_key) else { continue };
        let is_rev = slot.is_revolute.unwrap_or(true);
        let joint_comp = slot.joint_id.and_then(|id| idx.comp_by_id.get(&id).copied());
        let motor_comp = slot.motor_id.and_then(|id| idx.comp_by_id.get(&id).copied());
        let Some(ref_comp) = joint_comp.or(motor_comp) else {
            continue;
        };

        // Resolve pose & child-relative positive axis for both kinematic joint and motor.
        let eval_oriented = |c: &crate::model::Component| -> ([f64; 3], [f64; 3]) {
            let (mov, fix) = idx.directed_endpoints(c);
            let (pos, ax) = idx.resolve_pos_axis(c, mov, fix);
            // Positive Chrono coordinate moves `mov` relative to `fix` along `+ax`.
            // If `mov == parent` and `fix == Some(child)`, `child` moves along `-ax` as `q` increases.
            let reversed = mov == parent && fix == Some(child);
            let ax_child = if reversed { [-ax[0], -ax[1], -ax[2]] } else { ax };
            (pos, ax_child)
        };

        let joint_eval = joint_comp.map(eval_oriented);
        let motor_eval = motor_comp.map(eval_oriented);

        // Controlled coordinate `q` follows `motor_comp` when present (otherwise the new motor
        // created by `ensure_chain_motors` adopts `joint_eval`'s axis directly).
        let pos = joint_eval.or(motor_eval).map(|x| x.0).unwrap_or([0.0; 3]);
        let axis = motor_eval.or(joint_eval).map(|x| x.1).unwrap_or([0.0, 0.0, 1.0]);

        let default_lim = if is_rev { [-PI, PI] } else { [-2.0, 2.0] };
        let limits = if let Some(jc) = joint_comp
            && param_bool(jc, "limits")
        {
            let lo = param_num(jc, "lim_min", default_lim[0]);
            let hi = param_num(jc, "lim_max", default_lim[1]);
            if lo.is_finite() && hi.is_finite() && lo < hi {
                let j_ax = joint_eval.map(|x| x.1).unwrap_or(axis);
                // Flip limits when the kinematic joint's positive sense is opposite to the motor's.
                if dot3(j_ax, axis) < 0.0 {
                    [-hi, -lo]
                } else {
                    [lo, hi]
                }
            } else {
                default_lim
            }
        } else {
            default_lim
        };
        out.push(DiscoveredJoint {
            motor_id: slot.motor_id,
            is_revolute: is_rev,
            parent,
            child,
            pos,
            axis,
            limits,
            name: ref_comp.name.clone(),
        });
    }
    out
}

/// Ensures every joint in `chain` has a controllable `motor_rot` or `motor_lin` in the requested
/// control mode (`"Speed"` for IK, `"Torque"` / `"Force"` for ONNX), returning the ordered motor
/// component IDs and names.
fn ensure_chain_motors(
    proj: &mut Project,
    chain: &[DiscoveredJoint],
    use_speed_mode: bool,
) -> Vec<(u32, String, bool)> {
    let mut used_names: HashSet<String> = proj.components.iter().map(|c| c.name.clone()).collect();
    let ground_id = proj
        .components
        .iter()
        .find(|c| matches!(c.kind.as_str(), "ground" | "floor"))
        .map(|c| c.id);
    let motor_row_y = max_canvas_y(proj) + 120.0;
    let mut motors = Vec::with_capacity(chain.len());

    for (idx, j) in chain.iter().enumerate() {
        let mode_str = if use_speed_mode {
            "Speed"
        } else if j.is_revolute {
            "Torque"
        } else {
            "Force"
        };

        let mid = if let Some(existing_mid) = j.motor_id {
            proj.set(existing_mid, "mode", Value::Choice(mode_str.into()));
            proj.set(existing_mid, "fn", Value::Func(FnSpec::Const { v: 0.0 }));
            existing_mid
        } else {
            let mkind = if j.is_revolute { "motor_rot" } else { "motor_lin" };
            let mx = proj
                .comp(j.child)
                .map(|c| c.pos[0])
                .unwrap_or((idx as f32) * 160.0);
            let cid = proj.add(mkind, [mx, motor_row_y]);
            let mname = alloc_unique_name(&mut used_names, &format!("{}_Drive", j.name));
            proj.rename(cid, &mname);
            proj.set(cid, "mode", Value::Choice(mode_str.into()));
            proj.set(cid, "fn", Value::Func(FnSpec::Const { v: 0.0 }));
            proj.set(cid, "guide", Value::Choice("Free".into()));
            proj.set(cid, "loc_mode", Value::Choice("Absolute".into()));
            proj.set(cid, "pos", Value::Vec3(j.pos));
            proj.set(cid, "axis_mode", Value::Choice("Absolute".into()));
            proj.set(cid, "axis", Value::Vec3(j.axis));

            let (moving_iface, fixed_iface) = if j.is_revolute {
                ("rotor", "stator")
            } else {
                ("slider", "guide")
            };
            proj.connect_auto((cid, moving_iface), (j.child, "frame"));
            if let Some(pid) = j.parent {
                proj.connect_auto((cid, fixed_iface), (pid, "frame"));
            } else if let Some(gid) = ground_id {
                proj.connect_auto((cid, fixed_iface), (gid, "frame"));
            }
            cid
        };

        let mname = proj
            .comp(mid)
            .map(|c| c.name.clone())
            .unwrap_or_else(|| format!("Motor_{}", idx + 1));
        motors.push((mid, mname, j.is_revolute));
    }

    motors
}

/// Attaches a `ctl_ik` nonlinear inverse-kinematics lane wired to the discovered serial chain.
fn attach_ik_controller(proj: &mut Project, notes: &mut Vec<String>) -> Vec<String> {
    let chain = discover_serial_chain(proj);
    if chain.is_empty() {
        notes.push(
            "Skipped IK controller: no 1-DOF revolute or prismatic kinematic chain discovered."
                .into(),
        );
        return Vec::new();
    }

    let motors = ensure_chain_motors(proj, &chain, true);
    let n_dof = motors.len();

    // Build SerialChain JSON in world-aligned zero-pose frames (rpy = [0, 0, 0]).
    // Telescoping FK at q = 0 equals the terminal child body position `tcp_world`.
    let mut json_joints = Vec::with_capacity(n_dof);
    for (k, j) in chain.iter().enumerate() {
        let rel_pos = if k == 0 {
            j.pos
        } else {
            sub3(j.pos, chain[k - 1].pos)
        };
        let (mass, world_com, inertia) = proj
            .comp(j.child)
            .map(|c| {
                let m = param_num(c, "mass", 1.0).max(1e-4);
                let bp = param_vec3(c, "pos", j.pos);
                let body_q = crate::assemble::euler_quat(param_vec3(c, "rot", [0.0; 3]));
                let body_com = param_vec3(c, "com", [0.0; 3]);
                let wc = add3(bp, crate::assemble::qrot(body_q, body_com));
                let inn = param_vec3(c, "inertia", [0.01, 0.01, 0.01]);
                (
                    m,
                    wc,
                    [inn[0].max(1e-6), inn[1].max(1e-6), inn[2].max(1e-6)],
                )
            })
            .unwrap_or((1.0, j.pos, [0.01, 0.01, 0.01]));
        let com = sub3(world_com, j.pos);
        json_joints.push(serde_json::json!({
            "name": j.name,
            "type": if j.is_revolute { "R" } else { "P" },
            "axis": j.axis,
            "pos": rel_pos,
            "rpy": [0.0, 0.0, 0.0],
            "mass": mass,
            "com": com,
            "inertia": inertia,
            "limits": j.limits,
        }));
    }

    let last = &chain[n_dof - 1];
    let last_body_pos = proj
        .comp(last.child)
        .map(|c| param_vec3(c, "pos", last.pos))
        .unwrap_or(last.pos);
    let tcp_pos = sub3(last_body_pos, last.pos);
    let tcp_world = last_body_pos;

    let chain_json = serde_json::json!({
        "joints": json_joints,
        "tcp_pos": tcp_pos,
        "gravity": proj.study.gravity,
    })
    .to_string();

    // Place control lane cleanly above the mechanical rows.
    let lane_y = min_canvas_y(proj) - 240.0;
    let x_ref = 0.0f32;
    let x_ik = 220.0f32;
    let x_sens = 220.0f32;
    let x_srv = 460.0f32;
    let x_act = 680.0f32;

    // Constant target generators initialized to t = 0 TCP world coordinates.
    let ref_axes = [("RefX", "tx", tcp_world[0]), ("RefY", "ty", tcp_world[1]), ("RefZ", "tz", tcp_world[2])];
    let mut ref_ids = Vec::with_capacity(3);
    for (i, &(rbase, iface, val)) in ref_axes.iter().enumerate() {
        let rid = proj.add("ctl_math", [x_ref, lane_y + (i as f32) * 75.0]);
        let rname = unique_name(proj, rbase);
        proj.rename(rid, &rname);
        proj.set(rid, "op", Value::Choice("CustomExpr".into()));
        proj.set(rid, "expr", Value::Text(format!("{val:.6}")));
        ref_ids.push((rid, iface));
    }

    let q0_str = vec!["0"; n_dof].join(", ");
    let q_meas_str = motors
        .iter()
        .map(|(_, mname, is_rev)| {
            let ch = if *is_rev { "angle" } else { "position" };
            format!("{mname} | {ch}")
        })
        .collect::<Vec<_>>()
        .join("; ");

    let ik_id = proj.add("ctl_ik", [x_ik, lane_y + 75.0]);
    let ik_name = unique_name(proj, "IK");
    proj.rename(ik_id, &ik_name);
    proj.set(ik_id, "preset", Value::Choice("Custom JSON".into()));
    proj.set(ik_id, "chain_json", Value::Text(chain_json));
    proj.set(ik_id, "n_dof", Value::Int(n_dof as i64));
    proj.set(ik_id, "use_orientation", Value::Bool(false));
    proj.set(ik_id, "damping", Value::Num(1e-3));
    proj.set(ik_id, "max_iters", Value::Int(30));
    proj.set(ik_id, "tol", Value::Num(1e-6));
    proj.set(ik_id, "posture_weight", Value::Num(0.01));
    proj.set(ik_id, "q0", Value::Text(q0_str));
    proj.set(ik_id, "q_meas", Value::Text(q_meas_str));

    for (rid, iface) in ref_ids {
        proj.connect_auto((rid, "out"), (ik_id, iface));
    }

    let mut controlled = Vec::with_capacity(n_dof);
    for (k, (_, mname, is_rev)) in motors.iter().enumerate() {
        let row_y = lane_y - 110.0 - (k as f32) * 90.0;
        let ch = if *is_rev { "angle" } else { "position" };

        let sid = proj.add("ctl_sensor", [x_sens, row_y]);
        let sname = unique_name(proj, &format!("Q{}_Meas", k + 1));
        proj.rename(sid, &sname);
        proj.set(sid, "meas", Value::Text(format!("{mname} | {ch}")));
        proj.set(sid, "scale", Value::Num(1.0));
        proj.set(sid, "offset", Value::Num(0.0));
        proj.set(sid, "default_val", Value::Num(0.0));

        let pid_id = proj.add("ctl_pid_gs", [x_srv, row_y]);
        let pid_name = unique_name(proj, &format!("Servo_{}", k + 1));
        proj.rename(pid_id, &pid_name);
        proj.set(pid_id, "sched_pts", Value::Text("0, 1".into()));
        proj.set(pid_id, "kp_pts", Value::Text("20, 20".into()));
        proj.set(pid_id, "ki_pts", Value::Text("0, 0".into()));
        proj.set(pid_id, "kd_pts", Value::Text("0, 0".into()));
        proj.set(pid_id, "u_min", Value::Num(-10.0));
        proj.set(pid_id, "u_max", Value::Num(10.0));
        proj.set(pid_id, "antiwindup", Value::Bool(true));

        let aid = proj.add("ctl_actuator", [x_act, row_y]);
        let aname = unique_name(proj, &format!("Act_{}", k + 1));
        proj.rename(aid, &aname);
        proj.set(aid, "target", Value::Text(format!("{mname} | fn")));
        proj.set(aid, "scale", Value::Num(1.0));
        proj.set(aid, "offset", Value::Num(0.0));
        proj.set(aid, "u_min", Value::Num(-10.0));
        proj.set(aid, "u_max", Value::Num(10.0));

        let out_port = format!("out{}", k + 1);
        proj.connect_auto((ik_id, out_port.as_str()), (pid_id, "sp"));
        proj.connect_auto((sid, "out"), (pid_id, "meas"));
        proj.connect_auto((pid_id, "out"), (aid, "in"));
        controlled.push(mname.clone());
    }

    controlled
}

/// Attaches a `ctl_onnx` placeholder MLP policy lane (zero-action inline JSON MLP) wired to the
/// discovered actuated joints.
fn attach_onnx_controller(proj: &mut Project, notes: &mut Vec<String>) -> Vec<String> {
    let chain = discover_serial_chain(proj);
    if chain.is_empty() {
        notes.push(
            "Skipped ONNX policy controller: no 1-DOF revolute or prismatic joints discovered."
                .into(),
        );
        return Vec::new();
    }

    let motors = ensure_chain_motors(proj, &chain, false);
    let n = motors.len().min(MAX_DOF);

    // Zero-action single-layer linear placeholder MLP: input dim = n, output dim = n.
    // Valid under pure-Rust `OnnxModelSession::load_json_str` without requiring libonnxruntime.
    let zero_weights = vec![vec![0.0_f64; n]; n];
    let zero_bias = vec![0.0_f64; n];
    let weights_json = serde_json::json!({
        "layers": [{
            "weights": zero_weights,
            "bias": zero_bias,
            "activation": "linear"
        }]
    })
    .to_string();

    let lane_y = min_canvas_y(proj) - 220.0;
    let x_sens = 0.0f32;
    let x_pol = 280.0f32;
    let x_act = 560.0f32;

    let pol_id = proj.add("ctl_onnx", [x_pol, lane_y]);
    let pol_name = unique_name(proj, "Policy");
    proj.rename(pol_id, &pol_name);
    proj.set(pol_id, "model_path", Value::Text(String::new()));
    proj.set(pol_id, "weights_json", Value::Text(weights_json));
    proj.set(pol_id, "n_in", Value::Int(n as i64));
    proj.set(pol_id, "n_out", Value::Int(n as i64));
    proj.set(pol_id, "rate", Value::Num(100.0));
    proj.set(pol_id, "delay_steps", Value::Int(0));
    proj.set(pol_id, "action_scale", Value::Num(1.0));
    proj.set(pol_id, "action_min", Value::Num(-50.0));
    proj.set(pol_id, "action_max", Value::Num(50.0));

    let mut controlled = Vec::with_capacity(n);
    for (k, (_, mname, is_rev)) in motors.iter().take(n).enumerate() {
        let row_y = lane_y - ((k as f32) - 0.5 * ((n - 1) as f32)) * 85.0;
        let ch = if *is_rev { "angle" } else { "position" };

        let sid = proj.add("ctl_sensor", [x_sens, row_y]);
        let sname = unique_name(proj, &format!("Obs_{}", k + 1));
        proj.rename(sid, &sname);
        proj.set(sid, "meas", Value::Text(format!("{mname} | {ch}")));
        proj.set(sid, "scale", Value::Num(1.0));
        proj.set(sid, "offset", Value::Num(0.0));
        proj.set(sid, "default_val", Value::Num(0.0));

        let aid = proj.add("ctl_actuator", [x_act, row_y]);
        let aname = unique_name(proj, &format!("Act_{}", k + 1));
        proj.rename(aid, &aname);
        proj.set(aid, "target", Value::Text(format!("{mname} | fn")));
        proj.set(aid, "scale", Value::Num(1.0));
        proj.set(aid, "offset", Value::Num(0.0));
        proj.set(aid, "u_min", Value::Num(-50.0));
        proj.set(aid, "u_max", Value::Num(50.0));

        let in_port = format!("in{}", k + 1);
        let out_port = format!("out{}", k + 1);
        proj.connect_auto((sid, "out"), (pol_id, in_port.as_str()));
        proj.connect_auto((pol_id, out_port.as_str()), (aid, "in"));
        controlled.push(mname.clone());
    }

    controlled
}

// =========================================================================
// Helpers
// =========================================================================

fn param_choice<'a>(c: &'a crate::model::Component, key: &str, default: &'a str) -> &'a str {
    match c.params.get(key) {
        Some(Value::Choice(s)) | Some(Value::Text(s)) => s.as_str(),
        _ => default,
    }
}

fn param_bool(c: &crate::model::Component, key: &str) -> bool {
    matches!(c.params.get(key), Some(Value::Bool(true)))
}

fn param_num(c: &crate::model::Component, key: &str, default: f64) -> f64 {
    match c.params.get(key) {
        Some(Value::Num(v)) if v.is_finite() => *v,
        Some(Value::Int(i)) => *i as f64,
        _ => default,
    }
}

fn param_vec3(c: &crate::model::Component, key: &str, default: [f64; 3]) -> [f64; 3] {
    match c.params.get(key) {
        Some(Value::Vec3(v)) if v.iter().all(|x| x.is_finite()) => *v,
        _ => default,
    }
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit3(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n > 1e-12 && n.is_finite() {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        fallback
    }
}

fn qrot_local(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, x, y, z] = q;
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

fn min_canvas_y(proj: &Project) -> f32 {
    proj.components
        .iter()
        .map(|c| c.pos[1])
        .fold(0.0_f32, f32::min)
}

fn max_canvas_y(proj: &Project) -> f32 {
    proj.components
        .iter()
        .map(|c| c.pos[1])
        .fold(0.0_f32, f32::max)
}

fn alloc_unique_name(used: &mut HashSet<String>, base: &str) -> String {
    let stem = if base.trim().is_empty() {
        "Comp"
    } else {
        base.trim()
    };
    if used.insert(stem.to_string()) {
        return stem.to_string();
    }
    let mut k = 2usize;
    loop {
        let cand = format!("{stem}_{k}");
        if used.insert(cand.clone()) {
            return cand;
        }
        k += 1;
    }
}

fn unique_name(proj: &Project, base: &str) -> String {
    let stem = if base.trim().is_empty() {
        "Comp"
    } else {
        base.trim()
    };
    if !proj.components.iter().any(|c| c.name == stem) {
        return stem.to_string();
    }
    let mut k = 2usize;
    loop {
        let cand = format!("{stem}_{k}");
        if !proj.components.iter().any(|c| c.name == cand) {
            return cand;
        }
        k += 1;
    }
}

// =========================================================================
// Unit Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_MJCF_ARM: &str = r#"
<mujoco model="two_link_arm">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" friction="0.8 0.01 0.001"/>
    <site name="world_anchor" pos="0 0 0.5"/>
    <body name="upper_arm" pos="0 0 0.5">
      <joint name="shoulder" type="hinge" pos="0 0 0" axis="0 1 0" range="-1.57 1.57"/>
      <geom name="upper_geom" type="capsule" fromto="0 0 0 0.4 0 0" size="0.03" density="1000"/>
      <site name="upper_site" pos="0.2 0 0.03"/>
      <body name="forearm" pos="0.4 0 0">
        <joint name="elbow" type="hinge" pos="0 0 0" axis="0 1 0" range="-2.0 2.0"/>
        <geom name="forearm_geom" type="capsule" fromto="0 0 0 0.35 0 0" size="0.025" density="1000"/>
        <site name="tip_site" pos="0.35 0 0"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="flexor" stiffness="5000" damping="20">
      <site site="world_anchor"/>
      <site site="upper_site"/>
      <site site="tip_site"/>
    </spatial>
  </tendon>
  <actuator>
    <motor name="shoulder_act" joint="shoulder" gear="1"/>
    <motor name="elbow_act" joint="elbow" gear="1"/>
  </actuator>
</mujoco>
"#;

    const SAMPLE_USDA_ARM: &str = r#"#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    kilogramsPerUnit = 1
    upAxis = "Z"
)

def Xform "World"
{
    def PhysicsScene "PhysicsScene"
    {
        vector3f physics:gravityDirection = (0, 0, -1)
        float physics:gravityMagnitude = 9.81
    }

    def Xform "Base" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        bool physics:kinematicEnabled = true
        float physics:mass = 5.0
        double3 xformOp:translate = (0, 0, 0.1)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "BaseGeom" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.2
        }
    }

    def Xform "Link1" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 1.5
        float3 physics:diagonalInertia = (0.02, 0.04, 0.04)
        double3 xformOp:translate = (0.25, 0, 0.1)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Cube "Link1Geom" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.1
        }
    }

    def Xform "Link2" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        float physics:mass = 1.0
        float3 physics:diagonalInertia = (0.01, 0.02, 0.02)
        double3 xformOp:translate = (0.75, 0, 0.1)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Sphere "TipGeom" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.05
        }
    }

    def PhysicsRevoluteJoint "Shoulder" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </World/Base>
        rel physics:body1 = </World/Link1>
        uniform token physics:axis = "Z"
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (-0.25, 0, 0)
        float drive:angular:physics:damping = 1.0
        float drive:angular:physics:targetVelocity = 0.0
    }

    def PhysicsRevoluteJoint "Elbow" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </World/Link1>
        rel physics:body1 = </World/Link2>
        uniform token physics:axis = "Z"
        point3f physics:localPos0 = (0.25, 0, 0)
        point3f physics:localPos1 = (-0.25, 0, 0)
        float drive:angular:physics:damping = 1.0
        float drive:angular:physics:targetVelocity = 0.0
    }
}
"#;

    const SAMPLE_URDF_ARM: &str = r#"<?xml version="1.0"?>
<robot name="simple_2r">
  <link name="base_link">
    <inertial>
      <mass value="5.0"/>
      <inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/>
    </inertial>
    <visual><geometry><box size="0.2 0.2 0.1"/></geometry></visual>
  </link>
  <link name="link1">
    <inertial>
      <origin xyz="0.2 0 0"/>
      <mass value="1.2"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/>
    </inertial>
    <visual><geometry><box size="0.4 0.05 0.05"/></geometry></visual>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0.05"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.57" upper="1.57" effort="20" velocity="5"/>
  </joint>
</robot>
"#;

    #[test]
    fn mjcf_turnkey_import_with_sensors_and_ik_validates_zero_errors() {
        let dir = std::env::temp_dir().join(format!("omp_import_robot_mjcf_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("two_link_arm.xml");
        std::fs::write(&path, SAMPLE_MJCF_ARM).expect("write temp mjcf");

        let opts = RobotImportOptions {
            controller: RobotControllerKind::Ik,
            add_contact_sensors: true,
            model_name: None,
        };
        let (proj, rep) = import_robot_from_path(&path, &opts).expect("import mjcf robot");
        let _ = std::fs::remove_dir_all(&dir);

        let issues = crate::validate::validate(&proj);
        let errors: Vec<String> = issues
            .iter()
            .filter(|i| i.error)
            .map(|i| i.text(&proj))
            .collect();
        assert!(errors.is_empty(), "MJCF turnkey import had validation errors: {errors:?}");
        assert_eq!(rep.format, "mjcf");
        assert_eq!(rep.validation_errors, 0);
        assert!(rep.bodies >= 2, "expected >= 2 bodies, got {}", rep.bodies);
        assert_eq!(rep.tendons, 1, "expected 1 spatial_tendon from MJCF <tendon>");
        assert!(!rep.contact_sensors.is_empty(), "expected leaf contact sensor");
        assert_eq!(rep.controller_kind, "ik");
        assert_eq!(rep.controlled_joints.len(), 2, "expected 2 controlled IK joints");
        assert!(proj.components.iter().any(|c| c.kind == "ctl_ik"));
        assert!(proj.components.iter().any(|c| c.kind == "sensor_contact"));
        assert!(proj.components.iter().any(|c| c.kind == "spatial_tendon"));
        assert!(proj.components.iter().any(|c| c.kind == "floor"));
    }

    #[test]
    fn usda_turnkey_import_with_sensors_and_ik_validates_zero_errors() {
        let dir = std::env::temp_dir().join(format!("omp_import_robot_usda_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("two_link_arm.usda");
        std::fs::write(&path, SAMPLE_USDA_ARM).expect("write temp usda");

        let opts = RobotImportOptions {
            controller: RobotControllerKind::Ik,
            add_contact_sensors: true,
            model_name: Some("USDA Arm".into()),
        };
        let (proj, rep) = import_robot_from_path(&path, &opts).expect("import usda robot");
        let _ = std::fs::remove_dir_all(&dir);

        let issues = crate::validate::validate(&proj);
        let errors: Vec<String> = issues
            .iter()
            .filter(|i| i.error)
            .map(|i| i.text(&proj))
            .collect();
        assert!(errors.is_empty(), "UsdPhysics turnkey import had validation errors: {errors:?}");
        assert_eq!(rep.format, "usd_physics");
        assert_eq!(rep.model_name, "USDA Arm");
        assert_eq!(rep.validation_errors, 0);
        assert_eq!(rep.bodies, 3);
        assert_eq!(rep.controlled_joints.len(), 2);
        assert!(!rep.contact_sensors.is_empty(), "expected leaf contact sensor on Link2");
        assert!(proj.components.iter().any(|c| c.kind == "ctl_ik"));
        assert!(proj.components.iter().any(|c| c.kind == "sensor_contact"));
    }

    #[test]
    fn urdf_turnkey_import_with_onnx_policy_validates_zero_errors() {
        let opts = RobotImportOptions {
            controller: RobotControllerKind::Onnx,
            add_contact_sensors: true,
            model_name: None,
        };
        let (proj, rep) = import_robot_from_str(SAMPLE_URDF_ARM, RobotFormat::Urdf, &opts)
            .expect("import urdf robot");

        let issues = crate::validate::validate(&proj);
        let errors: Vec<String> = issues
            .iter()
            .filter(|i| i.error)
            .map(|i| i.text(&proj))
            .collect();
        assert!(errors.is_empty(), "URDF ONNX turnkey import had validation errors: {errors:?}");
        assert_eq!(rep.format, "urdf");
        assert_eq!(rep.validation_errors, 0);
        assert_eq!(rep.controller_kind, "onnx");
        assert_eq!(rep.controlled_joints.len(), 1);
        assert!(proj.components.iter().any(|c| c.kind == "ctl_onnx"));
        assert!(proj.components.iter().any(|c| c.kind == "sensor_contact"));
    }

    #[test]
    fn mjcf_preserves_explicit_inertial_and_tilted_ground_plane() {
        let xml = r#"
        <mujoco model="inertial_and_ramp">
          <compiler angle="degree"/>
          <worldbody>
            <geom name="ramp" type="plane" pos="0 0 0.2" euler="0 15 0" size="3 3 0.1" friction="0.7 0.01 0.001"/>
            <body name="link" pos="0 0 1">
              <inertial pos="0.15 -0.05 0.02" mass="4.25" fullinertia="0.08 0.09 0.05 0.004 -0.002 0.003"/>
              <joint name="j1" type="hinge" axis="0 1 0" range="-90 90"/>
              <geom type="box" size="0.1 0.1 0.1"/>
            </body>
          </worldbody>
        </mujoco>
        "#;
        let (proj, _) = import_robot_from_str(xml, RobotFormat::Mjcf, &RobotImportOptions::default())
            .expect("import mjcf inertial+ramp");
        let link = proj.components.iter().find(|c| c.name == "link").expect("link body");
        assert_eq!(param_choice(link, "mass_mode", ""), "Given mass, COM and inertia");
        assert!((param_num(link, "mass", 0.0) - 4.25).abs() < 1e-9);
        assert_eq!(param_vec3(link, "com", [0.0; 3]), [0.15, -0.05, 0.02]);
        assert_eq!(param_vec3(link, "inertia", [0.0; 3]), [0.08, 0.09, 0.05]);
        assert_eq!(param_vec3(link, "inertia_xy", [0.0; 3]), [0.004, -0.002, 0.003]);

        // Tilted ramp floor box honors plane.quat (15 deg pitch about Y).
        let floor = proj.components.iter().find(|c| c.kind == "floor").expect("floor");
        let asset = proj.geometry(floor.geom.as_ref().unwrap().asset_id).unwrap();
        let env = crate::geom::eval::case_env(&proj.cases, 0);
        match asset.single_primitive(&env).unwrap() {
            Some(crate::geom::eval::EvaluatedPrimitive::Box { center, rot_deg, .. }) => {
                assert!((rot_deg[1] - 15.0).abs() < 1e-4, "expected 15 deg pitch, got {rot_deg:?}");
                let s15 = 15.0_f64.to_radians().sin();
                let c15 = 15.0_f64.to_radians().cos();
                assert!((center[0] - (-0.025 * s15)).abs() < 1e-6);
                assert!((center[2] - (0.2 - 0.025 * c15)).abs() < 1e-6);
            }
            other => panic!("expected tilted Box floor, got {other:?}"),
        }
    }

    #[test]
    fn usd_pack_archive_and_usdz_robot_file_import_preserve_metadata_and_physics() {
        let mut zw = zipio::ZipWriter::new();
        zw.add("pack/physics.usda", SAMPLE_USDA_ARM.as_bytes(), 0o644).unwrap();
        zw.add(
            "pack/ATTRIBUTION.txt",
            b"CC-BY-4.0 Robot Pack Author: Open Hardware Lab",
            0o644,
        )
        .unwrap();
        let zip_bytes = zw.finish().unwrap();

        let dir = std::env::temp_dir().join(format!("omp_usd_pack_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let zip_path = dir.join("fab_arm_pack.zip");
        std::fs::write(&zip_path, &zip_bytes).expect("write zip pack");

        let proj = import_usd_pack_archive(&zip_path).expect("import usd pack archive");
        assert!(proj.components.iter().filter(|c| c.kind == "body").count() == 3);
        assert!(proj.description.contains("CC-BY-4.0 Robot Pack Author"));
        assert!(
            proj.notes.iter().any(|n| n.text.contains("CC-BY-4.0 Robot Pack Author")),
            "expected attribution preserved in project.notes"
        );

        // Also verify .usdz transparent loading via `import_robot_file`
        let usdz_path = dir.join("fab_arm.usdz");
        let (usdz_bytes, _) = crate::export::export_usdz_bytes(&proj, None).expect("build usdz");
        std::fs::write(&usdz_path, &usdz_bytes).expect("write usdz");
        let (rproj, rep) = import_robot_file(&usdz_path, &RobotImportOptions::default()).expect("import usdz robot");
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(rep.format, "usd_physics");
        assert_eq!(rep.bodies, 3);
        assert!(rproj.components.iter().any(|c| c.name == "Link1"));
    }
}
