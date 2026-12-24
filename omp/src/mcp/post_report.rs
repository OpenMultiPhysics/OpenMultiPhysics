//! `post_report`: the structural post-processing of `omp-cli post` (`--mode mac`, `clt` and `expr`) as one operation: the
//! modal assurance matrix of stored modal cases, the classical laminate theory summary of a layup, and the statistics of
//! a derived expression over the mesh fields of a stored case. The numerical work is the code of `post_structural`
//! (`mac` / `clt_laminate` / `mesh_expr`: the material and criterion parsers and the mesh field extraction are shared);
//! this operation renders the short text or the flat JSON of the command. It is callable by name and through `omp_call`
//! but is not on the tool list.

use super::post_tools::{criterion_of, extract_mesh_fields_from_case, ply_material_of};
use super::tools::{Ctx, Effect, ToolEntry};
use crate::comp::{compute_abd, first_ply_failure, parse_stackup_notation, solve_clt};
use crate::post::{eval_mesh_field_expr, extract_mode_vectors, mac_matrix};
use omp_core::ops::args::{arg, b_arg, f_arg, s_arg, u_arg};
use omp_core::ops::registry::{CliAlias, CliMeta, Needs};
use serde_json::{Value as Json, json};

fn post_report(c: &Ctx<'_>, a: &Json) -> Result<String, String> {
    let mode = s_arg(a, "mode").ok_or("give the 'mode': mac, clt or expr")?;
    let as_json = b_arg(a, "json")?.unwrap_or(false);
    match mode.to_ascii_lowercase().as_str() {
        "mac" => mac(c, a, as_json),
        "clt" => clt(a, as_json),
        "expr" => expr(c, a, as_json),
        other => Err(format!("unknown --mode '{other}' (use mac, clt, or expr)")),
    }
}

fn pretty(v: &Json) -> Result<String, String> {
    serde_json::to_string_pretty(v).map_err(|e| e.to_string())
}

fn mac(c: &Ctx<'_>, a: &Json, as_json: bool) -> Result<String, String> {
    let case_a = u_arg(a, "case_a")?.unwrap_or(0);
    let ra = crate::export::select_case(c.results, Some(case_a))?;
    let case_b = u_arg(a, "case_b")?;
    let other = s_arg(a, "other").map(omp_core::ops::target::load).transpose()?;
    let rb = match &other {
        Some(t) => crate::export::select_case(&t.results, Some(case_b.unwrap_or(0)))?,
        None => crate::export::select_case(c.results, Some(case_b.unwrap_or(case_a)))?,
    };
    let (ma, mb) = (extract_mode_vectors(&ra.modes), extract_mode_vectors(&rb.modes));
    if ma.is_empty() || mb.is_empty() {
        return Err("no modal mode shapes found in selected case(s)".into());
    }
    let mac = mac_matrix(&ma, &mb);
    if as_json {
        return pretty(&json!({
            "mode": "mac",
            "frequencies_a_hz": ra.modes.iter().map(|m| m.freq).collect::<Vec<_>>(),
            "frequencies_b_hz": rb.modes.iter().map(|m| m.freq).collect::<Vec<_>>(),
            "mac": mac,
        }));
    }
    let mut s = format!("MAC matrix ({} x {}):", ma.len(), mb.len());
    for (r_i, row) in mac.iter().enumerate() {
        let f_a = ra.modes.get(r_i).map(|m| m.freq).unwrap_or(0.0);
        let vals: Vec<String> = row.iter().map(|v| format!("{v:6.3}")).collect();
        s += &format!("\n  M{:>2} ({:8.2} Hz): {}", r_i + 1, f_a, vals.join(" "));
    }
    Ok(s)
}

/// A finite number argument, 0 when it is absent.
fn load(a: &Json, key: &str) -> Result<f64, String> {
    match f_arg(a, key)? {
        Some(v) if v.is_finite() => Ok(v),
        Some(v) => Err(format!("--{key} expects a finite number (got '{v}')")),
        None => Ok(0.0),
    }
}

fn clt(a: &Json, as_json: bool) -> Result<String, String> {
    let stackup = s_arg(a, "stackup").unwrap_or("[0/45/-45/90]s");
    let ply_t = f_arg(a, "ply_t")?.unwrap_or(0.125e-3);
    let mat = ply_material_of(arg(a, "material"))?;
    let crit = criterion_of(s_arg(a, "criterion"))?;
    let layup = parse_stackup_notation(stackup, ply_t, &mat)?;
    let abd = compute_abd(&layup)?;
    let n_force = [load(a, "nx")?, load(a, "ny")?, load(a, "nxy")?];
    let m_moment = [load(a, "mx")?, load(a, "my")?, load(a, "mxy")?];
    let resp = solve_clt(&abd, n_force, m_moment)?;
    let fpf = first_ply_failure(&resp, &abd, crit)?;
    if as_json {
        return pretty(&json!({
            "mode": "clt",
            "stackup": stackup,
            "material": mat.name,
            "ply_count": abd.plies.len(),
            "total_thickness_m": abd.total_thickness,
            "areal_mass_kg_m2": abd.areal_mass,
            "Ex_pa": abd.ex,
            "Ey_pa": abd.ey,
            "Gxy_pa": abd.gxy,
            "nuxy": abd.nuxy,
            "Ex_flex_pa": abd.ex_flex,
            "Ey_flex_pa": abd.ey_flex,
            "A": abd.a,
            "B": abd.b,
            "D": abd.d,
            "midplane_strain": resp.midplane_strain,
            "curvature": resp.curvature,
            "fpf_criterion": fpf.criterion,
            "fpf_load_factor": fpf.load_factor,
            "fpf_critical_ply": fpf.critical_ply,
            "fpf_mode": fpf.mode,
        }));
    }
    Ok(format!(
        "CLT Laminate {} ({}, {} plies, t = {:.3} mm, areal mass = {:.3} kg/m²):\n  Effective moduli: Ex = {:.3} GPa, Ey = {:.3} GPa, Gxy = {:.3} GPa, nuxy = {:.4}\n  Flexural moduli:  Ex_flex = {:.3} GPa, Ey_flex = {:.3} GPa, Gxy_flex = {:.3} GPa\n  First-ply failure ({:?}): load factor = {:.4}, critical ply = {}, mode = {}",
        stackup,
        mat.name,
        abd.plies.len(),
        abd.total_thickness * 1e3,
        abd.areal_mass,
        abd.ex * 1e-9,
        abd.ey * 1e-9,
        abd.gxy * 1e-9,
        abd.nuxy,
        abd.ex_flex * 1e-9,
        abd.ey_flex * 1e-9,
        abd.gxy_flex * 1e-9,
        fpf.criterion,
        fpf.load_factor,
        fpf.critical_ply,
        fpf.mode
    ))
}

/// The frame a `frame` argument selects: the given one, the last by default, never past the last.
fn frame_shown(r: &crate::run::CaseResult, frame: Option<usize>) -> usize {
    let n = if r.frame_count() > 0 { r.frame_count() } else { r.modes.first().map_or(0, |m| m.frames.len()) };
    frame.unwrap_or(n.saturating_sub(1)).min(n.saturating_sub(1))
}

fn expr(c: &Ctx<'_>, a: &Json, as_json: bool) -> Result<String, String> {
    let ex = s_arg(a, "expr").ok_or("`post --mode expr` requires --expr <expression>")?;
    let r = crate::export::select_case(c.results, Some(u_arg(a, "case_a")?.unwrap_or(0)))?;
    let frame = u_arg(a, "frame")?;
    let fields = extract_mesh_fields_from_case(r, frame).map_err(|e| e.replace("; pass explicit 'fields'", ""))?;
    let res = eval_mesh_field_expr(ex, &fields)?;
    let shown = frame_shown(r, frame);
    if as_json {
        return pretty(&json!({
            "mode": "expr",
            "expression": res.expression,
            "frame": shown,
            "count": res.count,
            "min": res.min,
            "max": res.max,
            "mean": res.mean,
            "rms": res.rms,
        }));
    }
    Ok(format!(
        "Mesh expression '{}' (frame {}, {} entities): min = {:.6e}, max = {:.6e}, mean = {:.6e}, rms = {:.6e}",
        res.expression, shown, res.count, res.min, res.max, res.mean, res.rms
    ))
}

/// Only the modes that read stored results need a model (an unknown mode fails in the handler with its own message).
fn post_needs(a: &Json) -> Needs {
    match s_arg(a, "mode").map(str::to_ascii_lowercase).as_deref() {
        Some("mac" | "expr") => Needs::Model,
        _ => Needs::None,
    }
}

static POST_CLI: CliMeta = CliMeta {
    aliases: &[CliAlias {
        command: "post",
        positionals: &["model"],
        flag_map: &[("--case", "case_a")],
        fixed: &[],
        purpose: "MAC matrix, classical laminate theory or a mesh expression of stored results",
    }],
    synopsis: "[file.ompr] --mode <mac|clt|expr> [options] [--json]",
    examples: &["omp-cli post modes.ompr --mode mac", "omp-cli post --mode clt --stackup '[0/90]s' --nx 1000"],
    status: None,
};

pub(super) fn entries() -> Vec<ToolEntry> {
    vec![
        ToolEntry::read_ctx(
            "post_report",
            Effect::ReadOnly,
            "Structural post-processing of stored results as a short text (or flat JSON): mode 'mac' is the modal assurance matrix between the modal cases of the results (or of a second file); 'clt' is the classical laminate theory summary of a layup (ABD stiffness, effective and flexural moduli, first-ply failure under the given resultants; needs no model); 'expr' is the statistics of a derived expression over the mesh fields (x, y, z, ux, uy, uz, umag, field, vm_stress) of a stored case. The same numerics as post_structural (mac, clt_laminate, mesh_expr), which returns nested JSON. Not on the tool list: call it by name or through omp_call.",
            crate::mcp_tool_args! {
                req mode: string => "mac | clt | expr",
                case_a: integer => "mac / expr: case index (default 0); the first case of the matrix",
                case_b: integer => "mac: second case index (default: case_a; case 0 of the other file)",
                other: string => "mac: a second results file for the cross-model matrix",
                frame: integer => "expr: snapshot frame index (default: the last frame)",
                expr: string => "expr: the expression over the mesh fields, e.g. 'umag * 1000'",
                stackup: string => "clt: layup notation (default '[0/45/-45/90]s')",
                ply_t: number => "clt: single ply thickness [m] (default 0.000125)",
                material: string => "clt: preset carbon_epoxy | e_glass | nafems_r0031 (default carbon_epoxy)",
                criterion: string => "clt: tsai_wu | tsai_hill | hashin | puck | max_stress | max_strain (default tsai_wu)",
                nx: number => "clt: in-plane force resultant Nx [N/m] (default 0)",
                ny: number => "clt: in-plane force resultant Ny [N/m] (default 0)",
                nxy: number => "clt: in-plane shear resultant Nxy [N/m] (default 0)",
                mx: number => "clt: bending moment Mx [N*m/m] (default 0)",
                my: number => "clt: bending moment My [N*m/m] (default 0)",
                mxy: number => "clt: twisting moment Mxy [N*m/m] (default 0)",
                json: boolean => "flat JSON instead of the text (default false)",
            },
            post_report,
        )
        .with_cli(Needs::Model, Some(post_needs), &POST_CLI)
        .unlisted(),
    ]
}
