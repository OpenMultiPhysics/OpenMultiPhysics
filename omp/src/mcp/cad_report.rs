//! `cad_report`: imports one CAD / robotics file and prints the assembly summary, as `omp-cli cad` does. Optional joint
//! migration (Grübler DOF), triangle interference check and conversion to a model file, in the text of the command or as
//! JSON. The import, migration, interference and conversion are those of the `cad_*` tools; this operation works on
//! the file itself and touches no open model. It is callable by name and through `omp_call` but is not on the tool list.

use super::cad_tools::{evaluated_part_solids, instances_bbox, read_assembly};
use super::tools::{Ctx, Effect, ToolEntry};
use crate::model::Project;
use omp_core::ops::args::{b_arg, f_arg, s_arg};
use omp_core::ops::registry::{CliAlias, CliMeta, Needs};
use serde_json::{Value as Json, json};
use std::path::Path;

fn cad_report(_c: &Ctx<'_>, a: &Json) -> Result<String, String> {
    let path_s = s_arg(a, "path").ok_or("give the CAD file: path=<file.urdf|3mf|stl|obj|step>")?;
    let path = Path::new(path_s);
    if !path.is_file() {
        return Err(format!("file {} does not exist", path.display()));
    }
    let density = f_arg(a, "density")?.unwrap_or(7850.0);
    if !(density.is_finite() && density > 0.0) {
        return Err(format!("density must be a positive finite number [kg/m3] (got {density})"));
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let asm = read_assembly(path, &ext, false)?;

    let solids = evaluated_part_solids(&asm);
    let (bmin, bmax) = instances_bbox(&asm, &solids);
    let migration = b_arg(a, "migrate")?.unwrap_or(false).then(|| omp_cad::migrate_joints(&asm));
    let interference = b_arg(a, "interference")?.unwrap_or(false).then(|| omp_cad::measure_interference(&asm, &solids));
    let converted = match s_arg(a, "convert_out") {
        Some(out) => {
            let mut proj = Project { name: asm.name.clone(), ..Project::default() };
            proj.assemblies.push(asm.clone());
            let summary = super::tools::convert_assembly_to_project(&asm, &mut proj, density, false, true)
                .map_err(|e| format!("conversion failed: {e}"))?;
            let text = serde_json::to_string_pretty(&proj).map_err(|e| format!("cannot serialize project: {e}"))?;
            std::fs::write(out, text).map_err(|e| format!("cannot write '{out}': {e}"))?;
            Some((out.to_string(), summary))
        }
        None => None,
    };

    if b_arg(a, "json")?.unwrap_or(false) {
        let mut map = serde_json::Map::new();
        map.insert("assembly".into(), json!(asm.name));
        map.insert("parts".into(), json!(asm.parts.len()));
        map.insert("instances".into(), json!(asm.instances.len()));
        map.insert("joints".into(), json!(asm.joints.len()));
        map.insert("bbox".into(), json!({"min": bmin, "max": bmax}));
        if let Some(m) = &migration {
            map.insert("migration".into(), serde_json::to_value(m).map_err(|e| format!("cannot serialize migration summary: {e}"))?);
        }
        if let Some(pairs) = &interference {
            map.insert("interference".into(), serde_json::to_value(pairs).map_err(|e| format!("cannot serialize interference pairs: {e}"))?);
        }
        if let Some((file, sum)) = &converted {
            map.insert("converted_file".into(), json!(file));
            map.insert("conversion".into(), sum.clone());
        }
        return serde_json::to_string_pretty(&Json::Object(map)).map_err(|e| format!("cannot serialize CAD report: {e}"));
    }

    let mut s = format!(
        "CAD Assembly '{}' ({}): {} part(s), {} instance(s), {} joint(s)\n",
        asm.name,
        ext,
        asm.parts.len(),
        asm.instances.len(),
        asm.joints.len()
    );
    s += &format!(
        "  BBox [m]: min=[{:.4}, {:.4}, {:.4}], max=[{:.4}, {:.4}, {:.4}]",
        bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]
    );
    if let Some(m) = &migration {
        s += &format!(
            "\n  Mate migration: Grübler DOF M = {}, over_constrained = {}, mappings = {}, warnings = {}",
            m.grubler_dof,
            m.over_constrained,
            m.mappings.len(),
            m.warnings.len()
        );
        for w in &m.warnings {
            s += &format!("\n    warning: {w}");
        }
        for sg in &m.suggestions {
            s += &format!("\n    suggestion: {} -> {}", sg.issue, sg.suggestion);
        }
    }
    if let Some(pairs) = &interference {
        let hits: Vec<_> = pairs.iter().filter(|pr| pr.intersects).collect();
        s += &format!("\n  Interference: {} pair(s) checked, {} intersecting", pairs.len(), hits.len());
        for pr in hits {
            s += &format!(
                "\n    CLASH {} <-> {}: penetration = {:.4e} m, intersecting_tri_pairs = {}",
                pr.instance_a, pr.instance_b, pr.penetration_depth, pr.intersecting_tri_pairs
            );
        }
    }
    if let Some((file, sum)) = &converted {
        s += &format!(
            "\n  Converted model written to {}: {} bodies, {} joints, {} motors, {} connections (validation_errors={})",
            file, sum["bodies_created"], sum["joints_created"], sum["motors_created"], sum["connections_created"], sum["validation_errors"]
        );
    }
    Ok(s)
}

static CAD_CLI: CliMeta = CliMeta {
    aliases: &[CliAlias {
        command: "cad",
        positionals: &["path"],
        flag_map: &[("-o", "convert_out")],
        fixed: &[],
        purpose: "summary of a CAD / robotics assembly file",
    }],
    synopsis: "<file.urdf|3mf|stl|obj> [--migrate] [--interference] [--convert-out <out.omp.json>] [--density <kg/m3>] [--json]",
    examples: &["omp-cli cad arm.urdf --migrate --interference", "omp-cli cad arm.urdf --convert-out arm.omp.json --density 2700"],
    status: None,
};

pub(super) fn entries() -> Vec<ToolEntry> {
    vec![
        ToolEntry::read_ctx(
            "cad_report",
            Effect::ReadOnly,
            "Imports a CAD / robotics file (URDF, MJCF, 3MF, STL, OBJ, STEP) and summarizes it as a short text (or flat JSON): part, instance and joint counts and the bounding box, optionally the mate migration (OMP kinds, Grübler DOF M, warnings), the exact triangle-triangle interference and clearance check, and the conversion to a model file with live bodies, joints and motors. Works on the file; no open model is needed or changed (convert_out writes a new model file). The same importers as cad_import_assembly, cad_migrate_assembly_joints, cad_measure_interference and cad_convert_to_model. Not on the tool list: call it by name or through omp_call.",
            crate::mcp_tool_args! {
                req path: string => "CAD file to import; the format follows the extension (urdf, mjcf, xml, 3mf, stl, obj, step, stp)",
                migrate: boolean => "also run the Mate-to-Chrono migration (OMP joint kinds, Grübler DOF M, warnings; default false)",
                interference: boolean => "also run the AABB + triangle-triangle interference and clearance check (default false)",
                convert_out: string => "write the converted model (live bodies, joints, motors) to this .omp.json file",
                density: number => "fallback density [kg/m3] for parts without a material when converting (default 7850)",
                json: boolean => "flat JSON instead of the text (default false)",
            },
            cad_report,
        )
        .with_cli(Needs::None, None, &CAD_CLI)
        .unlisted(),
    ]
}
