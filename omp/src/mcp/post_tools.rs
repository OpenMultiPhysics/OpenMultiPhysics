//! Structural post-processing and psychoacoustics MCP tools.

use super::params::{self, num_of};
use super::tools::{Ctx, Effect, ToolEntry, any, arg, b_arg, bo, f_arg, int, norm, nu, obj, s_arg, st, u_arg};
use crate::comp::{FailureCriterion, PlyMaterial, compute_abd, first_ply_failure, parse_stackup_notation, solve_clt};
use crate::post::{
    CombinationRule, comac, combine_load_cases, eval_mesh_field_expr, extract_mode_vectors, frac,
    linearize_stress_path, mac_matrix,
};
use crate::psychoacoustics::{
    AirProperties, FieldType, HrtfModel, ListenerPose, Weighting, WindowKind, analyze_tonality, compute_epnl,
    compute_frf, equivalent_level, fluctuation_strength, loudness_time_varying, order_tracking,
    render_binaural_moving_source, roughness, sharpness_from_specific, write_stereo_wav, zwicker_loudness,
};
use crate::run::CaseResult;
use num_complex::Complex64;
use serde_json::{Map, Value as Json, json};
use std::collections::BTreeMap;

/// Tool registrations contributed to [`super::tools::tool_defs`].
pub(super) fn entries() -> Vec<ToolEntry> {
    use Effect::*;
    vec![
        ToolEntry::read_ctx(
            "post_structural",
            ReadOnly,
            "Structural & multiphysics post-processing: linearize_stress (ASME BPVC Sec. VIII Div. 2 membrane/bending/peak), combine_cases (Linear/SRSS/Abs/Min/Max load-case combinations), mac (Modal Assurance Criterion, COMAC, FRAC), clt_laminate (Classical Laminate Theory ABD + Tsai-Wu/Hashin/Puck/MaxStress/MaxStrain first-ply failure), or mesh_expr (derived expression over FE mesh fields).",
            obj(
                json!({
                    "action": st("linearize_stress | combine_cases | mac | clt_laminate | mesh_expr"),
                    "p_start": json!({"type": "array", "items": {"type": "number"}, "description": "linearize_stress: SCL start point [x, y, z] [m]"}),
                    "p_end": json!({"type": "array", "items": {"type": "number"}, "description": "linearize_stress: SCL end point [x, y, z] [m]"}),
                    "n_samples": int("linearize_stress: number of integration samples along SCL (default 51)"),
                    "stress_samples": json!({"type": "array", "description": "linearize_stress: array of 6-component Voigt stress tensors [[sxx, syy, szz, txy, tyz, txz], ...] [Pa] evenly spaced along SCL"}),
                    "stress_exprs": json!({"type": "object", "description": "linearize_stress: analytic Voigt component expressions {sxx?, syy?, szz?, txy?, tyz?, txz?} [Pa] of x, y, z, s, xi, t"}),
                    "cases": json!({"type": "array", "items": {"type": "object"}, "description": "combine_cases: [{case: int, factor: number}, ...] referencing stored CaseResults"}),
                    "rule": st("combine_cases: linear | srss | abs | min | max (default linear)"),
                    "case_a": int("mac: first CaseResult index containing modal shapes"),
                    "case_b": int("mac: second CaseResult index (default: case_a for auto-MAC)"),
                    "modes_a": json!({"type": "array", "description": "mac: explicit mode shape vectors [[v0, v1, ...], ...]"}),
                    "modes_b": json!({"type": "array", "description": "mac: second explicit mode shape set (default: modes_a)"}),
                    "comac_pairs": json!({"type": "array", "description": "mac: optional matched mode index pairs [[ia, ib], ...] for COMAC"}),
                    "frf_a": json!({"type": "array", "description": "mac: optional complex FRF vector [[re, im], ...] for FRAC"}),
                    "frf_b": json!({"type": "array", "description": "mac: second complex FRF vector [[re, im], ...] for FRAC"}),
                    "stackup": st("clt_laminate: composite layup notation, e.g. '[0/45/-45/90]s' or '[0/90]2s'"),
                    "ply_thickness": nu("clt_laminate: single ply thickness [m] (default 0.000125)"),
                    "material": any("clt_laminate: preset name ('carbon_epoxy', 'e_glass', 'nafems_r0031') or custom PlyMaterial object {name, e1, e2, g12, g13, g23, nu12, rho, xt, xc, yt, yc, s12}"),
                    "n_force": json!({"type": "array", "items": {"type": "number"}, "description": "clt_laminate: in-plane force resultants [Nx, Ny, Nxy] [N/m] (default [0, 0, 0])"}),
                    "m_moment": json!({"type": "array", "items": {"type": "number"}, "description": "clt_laminate: bending/twisting moments [Mx, My, Mxy] [N·m/m] (default [0, 0, 0])"}),
                    "criterion": st("clt_laminate: FPF criterion: tsai_wu | hashin | puck | max_stress | max_strain (default tsai_wu)"),
                    "expression": st("mesh_expr: derived field expression (e.g. 'sqrt(sxx^2 + syy^2 - sxx*syy + 3*txy^2) / 250e6' or 'umag * 1000')"),
                    "fields": json!({"type": "object", "description": "mesh_expr: optional explicit map {field_name: [f64, ...]} (omit to extract x, y, z, ux, uy, uz, umag, field, vm_stress from stored CaseResult)"}),
                    "case": int("mesh_expr: CaseResult index when extracting mesh fields from results (default 0)"),
                    "frame": int("mesh_expr: snapshot frame index (default: last frame)")
                }),
                &["action"],
            ),
            post_structural,
        ),
        ToolEntry::read_ctx(
            "analyze_psychoacoustics",
            ReadOnly,
            "Compute Zwicker loudness (method of ISO 532-1; sone/phon), DIN 45692 sharpness (acum), Daniel & Weber roughness (asper), Fastl & Zwicker fluctuation strength (vacil), ECMA-74 / tonal audibility / Aures tonality, A/C/Z-weighted SPL, optional EPNL, tachometric order tracking, H1/H2 FRF, or binaural HRTF stereo WAV export on an acoustic result channel.",
            obj(
                json!({
                    "case": int("case result index (default 0)"),
                    "channel": st("optional audio track or channel selector ('comp | name' or substring; defaults to first acoustic track or Pa channel)"),
                    "field": st("ISO 532-1 acoustic field incidence: free | diffuse (default free)"),
                    "time_varying": bo("also compute ISO 532-1 time-varying loudness N5, N50, N_max (default false)"),
                    "epnl": bo("also compute EPNL [EPNdB] following 14 CFR Part 36 Appendix A (default false)"),
                    "rpm_channel": st("optional shaft speed channel selector for tachometric order tracking"),
                    "orders": json!({"type": "array", "items": {"type": "number"}, "description": "orders to extract when rpm_channel is provided (default [1, 2, 4, 6])"}),
                    "frf_input_channel": st("optional input channel selector for Welch H1/H2 FRF and coherence"),
                    "wav_out": st("optional destination .wav path to render binaural KEMAR HRTF stereo audio"),
                    "source_pos": json!({"type": "array", "items": {"type": "number"}, "description": "binaural WAV: initial 3D source position [x, y, z] [m] (default [2, 0, 0])"}),
                    "source_vel": json!({"type": "array", "items": {"type": "number"}, "description": "binaural WAV: 3D source velocity [vx, vy, vz] [m/s] (default [0, 0, 0])"}),
                    "listener_pos": json!({"type": "array", "items": {"type": "number"}, "description": "binaural WAV: 3D listener position [x, y, z] [m] (default [0, 0, 0])"})
                }),
                &[],
            ),
            analyze_psychoacoustics,
        ),
    ]
}

fn extract_mesh_fields_from_case(
    r: &CaseResult,
    frame_opt: Option<usize>,
) -> Result<BTreeMap<String, Vec<f64>>, String> {
    let (snap_ref, ref_snap_ref) = if r.frame_count() > 0 {
        let nf = r.frame_count();
        let fi = frame_opt.unwrap_or(nf - 1).min(nf - 1);
        let s = r.frame_at(fi).ok_or_else(|| format!("frame {fi} unavailable"))?;
        let s0 = r.frame_at(0).ok_or_else(|| "reference frame 0 unavailable".to_string())?;
        (s, s0)
    } else if let Some(m) = r.modes.first()
        && !m.frames.is_empty()
    {
        let fi = frame_opt.unwrap_or(m.frames.len() - 1).min(m.frames.len() - 1);
        (crate::run::FrameRef::Borrowed(&m.frames[fi]), crate::run::FrameRef::Borrowed(&m.frames[0]))
    } else {
        return Err("case result contains no mesh frames; pass explicit 'fields'".into());
    };
    let snap = &*snap_ref;
    let ref_snap = &*ref_snap_ref;
    let n = snap.nodes.len();
    let mut fields = BTreeMap::new();
    if n > 0 {
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        let mut zs = Vec::with_capacity(n);
        let mut ux = Vec::with_capacity(n);
        let mut uy = Vec::with_capacity(n);
        let mut uz = Vec::with_capacity(n);
        let mut umag = Vec::with_capacity(n);
        for i in 0..n {
            let p = snap.nodes[i];
            let p0 = ref_snap.nodes.get(i).copied().unwrap_or(p);
            let dx = p[0] as f64 - p0[0] as f64;
            let dy = p[1] as f64 - p0[1] as f64;
            let dz = p[2] as f64 - p0[2] as f64;
            xs.push(p[0] as f64);
            ys.push(p[1] as f64);
            zs.push(p[2] as f64);
            ux.push(dx);
            uy.push(dy);
            uz.push(dz);
            umag.push((dx * dx + dy * dy + dz * dz).sqrt());
        }
        fields.insert("x".into(), xs);
        fields.insert("y".into(), ys);
        fields.insert("z".into(), zs);
        fields.insert("ux".into(), ux);
        fields.insert("uy".into(), uy);
        fields.insert("uz".into(), uz);
        fields.insert("umag".into(), umag);
        if snap.field.len() == n {
            fields.insert("field".into(), snap.field.iter().map(|&v| v as f64).collect());
        }
    } else if let Some(st0) = snap.stress.first()
        && !st0.is_empty()
    {
        fields.insert("vm_stress".into(), st0.iter().map(|&v| v as f64).collect());
    } else {
        return Err("snapshot contains neither FE nodes nor elemental stresses".into());
    }
    Ok(fields)
}

pub(super) fn post_structural(c: &Ctx, a: &Json) -> Result<String, String> {
    let action = s_arg(a, "action").ok_or("missing 'action'")?;
    match norm(action).as_str() {
        "linearizestress" | "linearize" | "scl" => {
            let p_start =
                arg(a, "p_start").and_then(params::vec3_of).ok_or("linearize_stress requires 'p_start' [x, y, z]")?;
            let p_end =
                arg(a, "p_end").and_then(params::vec3_of).ok_or("linearize_stress requires 'p_end' [x, y, z]")?;
            let n_samples = u_arg(a, "n_samples")?.unwrap_or(51);
            let dx = p_end[0] - p_start[0];
            let dy = p_end[1] - p_start[1];
            let dz = p_end[2] - p_start[2];
            let thick = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-18);

            let res = if let Some(s_arr) = arg(a, "stress_samples").and_then(|v| v.as_array()) {
                let mut table: Vec<[f64; 6]> = Vec::with_capacity(s_arr.len());
                for row in s_arr {
                    let ra = row
                        .as_array()
                        .ok_or("each stress_samples row must be 6 numbers [sxx, syy, szz, txy, tyz, txz]")?;
                    if ra.len() != 6 {
                        return Err("each stress_samples row must have 6 Voigt components".into());
                    }
                    let mut v = [0.0; 6];
                    for k in 0..6 {
                        v[k] = num_of(&ra[k]).ok_or("stress component must be a finite number")?;
                    }
                    table.push(v);
                }
                if table.len() < 2 {
                    return Err("stress_samples needs at least 2 sample points along the SCL".into());
                }
                let n_use = if u_arg(a, "n_samples")?.is_some() { n_samples } else { table.len() };
                linearize_stress_path(p_start, p_end, n_use, |pt| {
                    let proj = ((pt[0] - p_start[0]) * dx + (pt[1] - p_start[1]) * dy + (pt[2] - p_start[2]) * dz)
                        / (thick * thick);
                    let u = proj.clamp(0.0, 1.0) * (table.len() - 1) as f64;
                    let i0 = (u.floor() as usize).min(table.len() - 1);
                    let i1 = (i0 + 1).min(table.len() - 1);
                    let f = u - i0 as f64;
                    let mut out = [0.0; 6];
                    for k in 0..6 {
                        out[k] = table[i0][k] * (1.0 - f) + table[i1][k] * f;
                    }
                    out
                })?
            } else if let Some(eo) = arg(a, "stress_exprs").and_then(|v| v.as_object()) {
                let keys = ["sxx", "syy", "szz", "txy", "tyz", "txz"];
                let exprs: Vec<Option<String>> =
                    keys.iter().map(|k| eo.get(*k).and_then(|v| v.as_str()).map(str::to_string)).collect();
                let mut eval_err: Option<String> = None;
                let r = linearize_stress_path(p_start, p_end, n_samples, |pt| {
                    let s = ((pt[0] - p_start[0]) * dx + (pt[1] - p_start[1]) * dy + (pt[2] - p_start[2]) * dz) / thick;
                    let xi = (2.0 * s / thick - 1.0).clamp(-1.0, 1.0);
                    let lk = |name: &str| -> Option<(f64, String)> {
                        match name {
                            "x" => Some((pt[0], "m".into())),
                            "y" => Some((pt[1], "m".into())),
                            "z" => Some((pt[2], "m".into())),
                            "s" => Some((s, "m".into())),
                            "xi" => Some((xi, "-".into())),
                            "t" => Some((thick, "m".into())),
                            _ => None,
                        }
                    };
                    let mut out = [0.0; 6];
                    for (k, ex) in exprs.iter().enumerate() {
                        if let Some(txt) = ex {
                            match crate::expr::eval(txt, &lk, "") {
                                Ok(v) => out[k] = v,
                                Err(e) => {
                                    if eval_err.is_none() {
                                        eval_err = Some(format!("{} expression error: {e}", keys[k]));
                                    }
                                }
                            }
                        }
                    }
                    out
                })?;
                if let Some(err) = eval_err {
                    return Err(err);
                }
                r
            } else {
                return Err("linearize_stress requires 'stress_samples' or 'stress_exprs'".into());
            };

            let out = json!({
                "thickness_m": res.thickness,
                "p_start": res.p_start,
                "p_end": res.p_end,
                "n_samples": res.samples.len(),
                "membrane": res.membrane,
                "bending": res.bending,
                "membrane_plus_bending_start": res.membrane_plus_bending_start,
                "membrane_plus_bending_end": res.membrane_plus_bending_end,
                "peak_start": res.peak_start,
                "peak_end": res.peak_end,
                "total_start": res.total_start,
                "total_end": res.total_end,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "combinecases" | "combine" => {
            if c.results.is_empty() {
                return Err("no simulation results available; run_study first".into());
            }
            let arr = arg(a, "cases")
                .and_then(|v| v.as_array())
                .ok_or("combine_cases requires 'cases': [{case, factor}, ...]")?;
            let mut weighted: Vec<(f64, &CaseResult)> = Vec::with_capacity(arr.len());
            for item in arr {
                let o = item.as_object().ok_or("each cases item must be {case, factor}")?;
                let ci = o.get("case").and_then(num_of).ok_or("cases item missing 'case'")? as usize;
                let fac = o.get("factor").and_then(num_of).unwrap_or(1.0);
                let r = c.results.iter().find(|r| r.case == ci).ok_or_else(|| format!("no result for case {ci}"))?;
                weighted.push((fac, r));
            }
            let rule = match norm(s_arg(a, "rule").unwrap_or("linear")).as_str() {
                "linear" => CombinationRule::Linear,
                "srss" => CombinationRule::Srss,
                "abs" => CombinationRule::Abs,
                "min" => CombinationRule::Min,
                "max" => CombinationRule::Max,
                other => return Err(format!("unknown rule '{other}'; use linear, srss, abs, min, or max")),
            };
            let comb = combine_load_cases(&weighted, rule)?;
            let ch_summary: Vec<Json> = comb
                .channels
                .iter()
                .enumerate()
                .take(24)
                .map(|(i, ch)| {
                    let d = &comb.data[i];
                    let mn = d.iter().copied().fold(f64::INFINITY, f64::min);
                    let mx = d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let last = d.last().copied().unwrap_or(f64::NAN);
                    json!({"comp": ch.comp, "name": ch.name, "unit": ch.unit, "final": last, "min": mn, "max": mx})
                })
                .collect();
            let max_disp = comb
                .nodal_displacements
                .iter()
                .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
                .fold(0.0f64, f64::max);
            let max_stress = comb.stress_envelope.iter().flat_map(|v| v.iter().copied()).fold(0.0f64, f64::max);
            let out = json!({
                "rule": comb.rule,
                "factors": comb.factors,
                "channel_count": comb.channels.len(),
                "channels": ch_summary,
                "metrics": comb.metrics,
                "max_nodal_displacement_m": max_disp,
                "max_stress_envelope_pa": max_stress,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "mac" | "modalcorrelation" | "frac" => {
            let mut out_map = Map::new();
            if let (Some(fa), Some(fb)) =
                (arg(a, "frf_a").and_then(|v| v.as_array()), arg(a, "frf_b").and_then(|v| v.as_array()))
            {
                let parse_c = |arr: &[Json]| -> Result<Vec<Complex64>, String> {
                    arr.iter()
                        .map(|z| {
                            let pair = z.as_array().ok_or("FRF entry must be [re, im]")?;
                            if pair.len() < 2 {
                                return Err("FRF entry must be [re, im]".into());
                            }
                            Ok(Complex64::new(
                                num_of(&pair[0]).ok_or("FRF re must be number")?,
                                num_of(&pair[1]).ok_or("FRF im must be number")?,
                            ))
                        })
                        .collect()
                };
                let ha = parse_c(fa)?;
                let hb = parse_c(fb)?;
                out_map.insert("frac".into(), json!(frac(&ha, &hb)));
            }

            let parse_modes = |v: &Json| -> Result<Vec<Vec<f64>>, String> {
                let arr = v.as_array().ok_or("modes must be an array of numeric vectors")?;
                arr.iter()
                    .map(|m| {
                        let mv = m.as_array().ok_or("each mode must be an array of numbers")?;
                        mv.iter()
                            .map(|x| num_of(x).ok_or_else(|| "mode entries must be finite numbers".into()))
                            .collect::<Result<Vec<f64>, String>>()
                    })
                    .collect()
            };

            let (modes_a, modes_b, freqs_a, freqs_b) = if let Some(ma_v) = arg(a, "modes_a") {
                let ma = parse_modes(ma_v)?;
                let mb = match arg(a, "modes_b") {
                    Some(mb_v) => parse_modes(mb_v)?,
                    None => ma.clone(),
                };
                (ma, mb, Vec::new(), Vec::new())
            } else if !c.results.is_empty() {
                let ca = u_arg(a, "case_a")?.unwrap_or(0);
                let cb = u_arg(a, "case_b")?.unwrap_or(ca);
                let ra =
                    c.results.iter().find(|r| r.case == ca).ok_or_else(|| format!("no results for case_a={ca}"))?;
                let rb =
                    c.results.iter().find(|r| r.case == cb).ok_or_else(|| format!("no results for case_b={cb}"))?;
                (
                    extract_mode_vectors(&ra.modes),
                    extract_mode_vectors(&rb.modes),
                    ra.modes.iter().map(|m| m.freq).collect::<Vec<_>>(),
                    rb.modes.iter().map(|m| m.freq).collect::<Vec<_>>(),
                )
            } else if !out_map.is_empty() {
                return serde_json::to_string_pretty(&Json::Object(out_map)).map_err(|e| e.to_string());
            } else {
                return Err("mac requires 'modes_a' or stored modal CaseResults".into());
            };

            let mac = mac_matrix(&modes_a, &modes_b);
            out_map.insert("n_modes_a".into(), json!(modes_a.len()));
            out_map.insert("n_modes_b".into(), json!(modes_b.len()));
            if !freqs_a.is_empty() {
                out_map.insert("frequencies_a_hz".into(), json!(freqs_a));
                out_map.insert("frequencies_b_hz".into(), json!(freqs_b));
            }
            out_map.insert("mac".into(), json!(mac));
            if let Some(pairs_v) = arg(a, "comac_pairs").and_then(|v| v.as_array()) {
                let mut pairs = Vec::new();
                for pr in pairs_v {
                    if let Some(pa) = pr.as_array()
                        && pa.len() >= 2
                        && let (Some(ia), Some(ib)) = (num_of(&pa[0]), num_of(&pa[1]))
                    {
                        pairs.push((ia as usize, ib as usize));
                    }
                }
                out_map.insert("comac".into(), json!(comac(&modes_a, &modes_b, &pairs)));
            }
            serde_json::to_string_pretty(&Json::Object(out_map)).map_err(|e| e.to_string())
        }
        "cltlaminate" | "clt" | "laminate" => {
            let stackup = s_arg(a, "stackup").ok_or("clt_laminate requires 'stackup' (e.g. '[0/45/-45/90]s')")?;
            let ply_t = f_arg(a, "ply_thickness")?.unwrap_or(0.125e-3);
            let mat = match arg(a, "material") {
                None => PlyMaterial::carbon_epoxy_as4_3501_6(),
                Some(Json::String(s)) => match norm(s).as_str() {
                    "carbonepoxy" | "carbon" | "as435016" | "cfrp" => PlyMaterial::carbon_epoxy_as4_3501_6(),
                    "eglass" | "eglassepoxy" | "glass" | "gfrp" => PlyMaterial::e_glass_epoxy(),
                    "nafemsr0031" | "nafems" => PlyMaterial::nafems_r0031(),
                    other => {
                        return Err(format!(
                            "unknown ply material preset '{other}'; use carbon_epoxy, e_glass, nafems_r0031, or a PlyMaterial object"
                        ));
                    }
                },
                Some(v) => serde_json::from_value::<PlyMaterial>(v.clone())
                    .map_err(|e| format!("invalid PlyMaterial object: {e}"))?,
            };
            let layup = parse_stackup_notation(stackup, ply_t, &mat)?;
            let abd = compute_abd(&layup)?;
            let n_force = arg(a, "n_force").and_then(params::vec3_of).unwrap_or([0.0; 3]);
            let m_moment = arg(a, "m_moment").and_then(params::vec3_of).unwrap_or([0.0; 3]);
            let resp = solve_clt(&abd, n_force, m_moment)?;
            let crit = match norm(s_arg(a, "criterion").unwrap_or("tsai_wu")).as_str() {
                "tsaiwu" => FailureCriterion::TsaiWu,
                "hashin" => FailureCriterion::Hashin,
                "puck" => FailureCriterion::Puck,
                "maxstress" => FailureCriterion::MaxStress,
                "maxstrain" => FailureCriterion::MaxStrain,
                other => {
                    return Err(format!(
                        "unknown failure criterion '{other}'; use tsai_wu, hashin, puck, max_stress, or max_strain"
                    ));
                }
            };
            let fpf = first_ply_failure(&resp, &abd, crit)?;

            let out = json!({
                "stackup": stackup,
                "material": mat.name,
                "ply_count": abd.plies.len(),
                "total_thickness_m": abd.total_thickness,
                "areal_mass_kg_m2": abd.areal_mass,
                "effective_moduli": {
                    "Ex_pa": abd.ex,
                    "Ey_pa": abd.ey,
                    "Gxy_pa": abd.gxy,
                    "nuxy": abd.nuxy,
                    "Ex_flex_pa": abd.ex_flex,
                    "Ey_flex_pa": abd.ey_flex,
                    "Gxy_flex_pa": abd.gxy_flex,
                },
                "A": abd.a,
                "B": abd.b,
                "D": abd.d,
                "midplane_strain": resp.midplane_strain,
                "curvature": resp.curvature,
                "first_ply_failure": {
                    "criterion": fpf.criterion,
                    "load_factor": fpf.load_factor,
                    "critical_ply": fpf.critical_ply,
                    "critical_z_m": fpf.critical_z,
                    "mode": fpf.mode,
                },
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "meshexpr" | "expr" => {
            let expr_txt = s_arg(a, "expression").ok_or("mesh_expr requires 'expression'")?;
            let fields: BTreeMap<String, Vec<f64>> = if let Some(fo) = arg(a, "fields").and_then(|v| v.as_object()) {
                let mut map = BTreeMap::new();
                for (k, v) in fo {
                    let arr = v.as_array().ok_or_else(|| format!("fields.{k} must be an array of numbers"))?;
                    let vec: Vec<f64> = arr
                        .iter()
                        .map(|x| num_of(x).ok_or_else(|| format!("fields.{k} contains non-number")))
                        .collect::<Result<_, _>>()?;
                    map.insert(k.clone(), vec);
                }
                map
            } else {
                let ci = u_arg(a, "case")?.unwrap_or(0);
                let r = crate::export::select_case(c.results, Some(ci))?;
                extract_mesh_fields_from_case(r, u_arg(a, "frame")?)?
            };
            let res = eval_mesh_field_expr(expr_txt, &fields)?;
            let preview: Vec<f64> = res.values.iter().take(20).copied().collect();
            let out = json!({
                "expression": res.expression,
                "count": res.count,
                "min": res.min,
                "max": res.max,
                "mean": res.mean,
                "rms": res.rms,
                "sample_values": preview,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        other => Err(format!(
            "unknown post_structural action '{other}'; valid: linearize_stress, combine_cases, mac, clt_laminate, mesh_expr"
        )),
    }
}

fn extract_acoustic_signal(r: &CaseResult, filter: Option<&str>) -> Result<(Vec<f64>, f64, String), String> {
    let q = filter.map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty());

    // 1. Prefer high-rate step-recorded acoustic tracks (`r.audio`).
    if let Some(tr) = r.audio.iter().find(|tr| {
        !tr.data.is_empty()
            && tr.dt > 0.0
            && match &q {
                None => true,
                Some(f) => {
                    let full = format!("{} | {}", tr.comp, tr.name).to_lowercase();
                    full.contains(f) || tr.comp.to_lowercase().contains(f) || tr.name.to_lowercase().contains(f)
                }
            }
    }) {
        let samples: Vec<f64> = tr.data.iter().map(|&v| v as f64).collect();
        return Ok((samples, 1.0 / tr.dt, format!("{} | {} (audio track)", tr.comp, tr.name)));
    }

    // 2. Fallback to regular time-series channels (`r.channels` + `r.time`).
    let n_t = r.sample_count();
    if n_t < 4 {
        return Err("case result has no audio tracks and fewer than 4 time samples".into());
    }
    let dt_avg = (r.time_at(n_t - 1).unwrap_or(0.0) - r.time_at(0).unwrap_or(0.0)) / (n_t - 1) as f64;
    if !(dt_avg > 0.0 && dt_avg.is_finite()) {
        return Err("non-positive time step in case result".into());
    }
    let fs = 1.0 / dt_avg;

    let pick_idx = if let Some(ref f) = q {
        r.channels.iter().enumerate().find_map(|(i, ch)| {
            let full = format!("{} | {}", ch.comp, ch.name).to_lowercase();
            (r.channel_len(i) >= 4
                && (full.contains(f) || ch.comp.to_lowercase().contains(f) || ch.name.to_lowercase().contains(f)))
            .then_some(i)
        })
    } else {
        r.channels
            .iter()
            .enumerate()
            .find_map(|(i, ch)| {
                let nl = ch.name.to_lowercase();
                (r.channel_len(i) >= 4
                    && (ch.unit == "Pa" || nl.contains("pressure") || nl.contains("sound") || nl.contains("mic")))
                .then_some(i)
            })
            .or_else(|| r.channels.iter().enumerate().find_map(|(i, _)| (r.channel_len(i) >= 4).then_some(i)))
    };

    let ci = pick_idx.ok_or_else(|| {
        let avail: Vec<String> =
            r.channels.iter().take(12).map(|ch| format!("{} | {} [{}]", ch.comp, ch.name, ch.unit)).collect();
        format!("no matching acoustic channel (available: {})", avail.join(", "))
    })?;
    let raw = r.channel_cow(ci);
    let mean = raw.iter().sum::<f64>() / raw.len() as f64;
    let samples: Vec<f64> = raw.iter().map(|&v| v - mean).collect();
    let ch = &r.channels[ci];
    Ok((samples, fs, format!("{} | {} [{}]", ch.comp, ch.name, ch.unit)))
}

fn resample_channel_to_len(r: &CaseResult, filter: &str, target_len: usize, to_rpm: bool) -> Result<Vec<f64>, String> {
    let q = filter.trim().to_lowercase();
    let ci = r
        .channels
        .iter()
        .enumerate()
        .find_map(|(i, ch)| {
            let full = format!("{} | {}", ch.comp, ch.name).to_lowercase();
            (r.channel_len(i) >= 2
                && (full.contains(&q) || ch.comp.to_lowercase().contains(&q) || ch.name.to_lowercase().contains(&q)))
            .then_some(i)
        })
        .ok_or_else(|| format!("channel '{filter}' not found in case result"))?;
    let src = r.channel_cow(ci);
    let scale = if to_rpm && r.channels[ci].unit.contains("rad/s") { 60.0 / std::f64::consts::TAU } else { 1.0 };
    let mut out = Vec::with_capacity(target_len);
    for k in 0..target_len {
        let u = (k as f64) * ((src.len() - 1) as f64) / ((target_len - 1).max(1) as f64);
        let i0 = (u.floor() as usize).min(src.len() - 1);
        let i1 = (i0 + 1).min(src.len() - 1);
        let frac = u - i0 as f64;
        out.push((src[i0] * (1.0 - frac) + src[i1] * frac) * scale);
    }
    Ok(out)
}

pub(super) fn analyze_psychoacoustics(c: &Ctx, a: &Json) -> Result<String, String> {
    let ci = u_arg(a, "case")?;
    let r = crate::export::select_case(c.results, ci)?;
    let (samples, fs, label) = extract_acoustic_signal(r, s_arg(a, "channel"))?;
    if samples.len() < 16 {
        return Err(format!("signal '{label}' is too short ({} samples)", samples.len()));
    }
    let field = match norm(s_arg(a, "field").unwrap_or("free")).as_str() {
        "free" => FieldType::Free,
        "diffuse" => FieldType::Diffuse,
        other => return Err(format!("unknown field '{other}'; use free or diffuse")),
    };

    let laeq = equivalent_level(&samples, fs, Weighting::A);
    let lceq = equivalent_level(&samples, fs, Weighting::C);
    let lzeq = equivalent_level(&samples, fs, Weighting::Z);
    let loud = zwicker_loudness(&samples, fs, field);
    let sharp = sharpness_from_specific(&loud.specific_loudness);
    let rough = roughness(&samples, fs);
    let fluc = fluctuation_strength(&samples, fs);
    let ton = analyze_tonality(&samples, fs);

    let mut out = Map::new();
    out.insert("case".into(), json!(r.case));
    out.insert("channel".into(), json!(label));
    out.insert("sample_rate_hz".into(), json!(fs));
    out.insert("samples".into(), json!(samples.len()));
    out.insert("duration_s".into(), json!(samples.len() as f64 / fs));
    out.insert("field".into(), json!(field));
    out.insert("laeq_dba".into(), json!(laeq));
    out.insert("lceq_dbc".into(), json!(lceq));
    out.insert("lzeq_db_spl".into(), json!(lzeq));
    out.insert("loudness_sone".into(), json!(loud.loudness_sone));
    out.insert("loudness_phon".into(), json!(loud.loudness_phon));
    out.insert("sharpness_acum".into(), json!(sharp));
    out.insert("roughness_asper".into(), json!(rough));
    out.insert("fluctuation_vacil".into(), json!(fluc));
    out.insert(
        "tonality".into(),
        json!({
            "tnr_db": ton.tnr_db,
            "pr_db": ton.pr_db,
            "prominent": ton.prominent,
            "tone_freq_hz": ton.tone_freq_hz,
            "din_kt_db": ton.din_kt_db,
            "aures_tu": ton.aures_tu,
            "detected_tones": ton.tones.iter().take(6).collect::<Vec<_>>(),
        }),
    );

    if b_arg(a, "time_varying")?.unwrap_or(false) {
        let tv = loudness_time_varying(&samples, fs, field);
        out.insert(
            "time_varying_loudness".into(),
            json!({
                "frames": tv.time_s.len(),
                "n5_sone": tv.n5,
                "n50_sone": tv.n50,
                "n_max_sone": tv.n_max,
            }),
        );
    }

    if b_arg(a, "epnl")?.unwrap_or(false) {
        let ep = compute_epnl(&samples, fs, 0.5);
        out.insert(
            "epnl".into(),
            json!({
                "epnl_epndb": ep.epnl_epndb,
                "pnltm_pndb": ep.pnltm,
                "duration_corr_d_db": ep.duration_corr_d,
            }),
        );
    }

    if let Some(rpm_q) = s_arg(a, "rpm_channel") {
        let rpm_vec = resample_channel_to_len(r, rpm_q, samples.len(), true)?;
        let orders: Vec<f64> = arg(a, "orders")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(num_of).collect())
            .filter(|v: &Vec<f64>| !v.is_empty())
            .unwrap_or_else(|| vec![1.0, 2.0, 4.0, 6.0]);
        let ot = order_tracking(&samples, fs, &rpm_vec, &orders, 64, 4)?;
        let cuts: Vec<Json> = ot
            .order_cuts
            .iter()
            .map(|(ord, vals)| {
                let peak = vals.iter().copied().fold(0.0f64, f64::max);
                json!({"order": ord, "peak_pa": peak, "frames": vals.len()})
            })
            .collect();
        out.insert(
            "order_tracking".into(),
            json!({
                "rpm_min": ot.rpm_axis.iter().copied().fold(f64::INFINITY, f64::min),
                "rpm_max": ot.rpm_axis.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                "order_cuts": cuts,
            }),
        );
    }

    if let Some(in_q) = s_arg(a, "frf_input_channel") {
        let x_in = resample_channel_to_len(r, in_q, samples.len(), false)?;
        let nfft = (samples.len() / 2).clamp(16, 2048).next_power_of_two().min(samples.len());
        let overlap = nfft / 2;
        let frf = compute_frf(&x_in, &samples, fs, nfft, overlap, WindowKind::Hann)?;
        let (peak_k, peak_mag) = frf
            .h1
            .iter()
            .enumerate()
            .skip(1)
            .map(|(k, h)| (k, h.norm()))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, 0.0));
        out.insert(
            "frf".into(),
            json!({
                "bins": frf.freq_hz.len(),
                "peak_freq_hz": frf.freq_hz.get(peak_k).copied().unwrap_or(0.0),
                "peak_h1_mag": peak_mag,
                "peak_coherence": frf.coherence.get(peak_k).copied().unwrap_or(0.0),
            }),
        );
    }

    if let Some(wav_path) = s_arg(a, "wav_out") {
        let src_p0 = arg(a, "source_pos").and_then(params::vec3_of).unwrap_or([2.0, 0.0, 0.0]);
        let src_vel = arg(a, "source_vel").and_then(params::vec3_of).unwrap_or([0.0; 3]);
        let lis_pos = arg(a, "listener_pos").and_then(params::vec3_of).unwrap_or([0.0; 3]);
        let src_traj: Vec<[f64; 3]> = (0..samples.len())
            .map(|i| {
                let t = i as f64 / fs;
                [src_p0[0] + src_vel[0] * t, src_p0[1] + src_vel[1] * t, src_p0[2] + src_vel[2] * t]
            })
            .collect();
        let lis_poses = vec![ListenerPose { pos: lis_pos, ..ListenerPose::default() }; samples.len()];
        let (mut left, mut right) = render_binaural_moving_source(
            &samples,
            fs,
            &src_traj,
            &lis_poses,
            &HrtfModel::default(),
            Some(AirProperties::default()),
        )?;
        let peak = left.iter().chain(&right).map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-12);
        let gain = 0.9 / peak;
        for v in &mut left {
            *v *= gain;
        }
        for v in &mut right {
            *v *= gain;
        }
        let wav_bytes = write_stereo_wav(&left, &right, fs.round().clamp(1000.0, 192_000.0) as u32);
        std::fs::write(wav_path, &wav_bytes).map_err(|e| format!("cannot write binaural WAV '{wav_path}': {e}"))?;
        out.insert("binaural_wav".into(), json!({"path": wav_path, "bytes": wav_bytes.len()}));
    }

    serde_json::to_string_pretty(&Json::Object(out)).map_err(|e| e.to_string())
}
