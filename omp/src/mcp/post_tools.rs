//! Structural post-processing and psychoacoustics MCP tools.

use super::params::{self, num_of};
use super::tools::{Ctx, Effect, ToolEntry, any, arg, b_arg, bo, f_arg, int, norm, nu, obj, s_arg, st, u_arg};
use crate::biomed::{
    BioheatBc, BioheatMaterial, BioheatProblem, BioreactorSpec, DepMedium, DepParticle, ImpellerType, MediaCoalescence,
    TissueGeometry, clausius_mossotti, compute_cem43_minutes, crossover_frequencies_hz, dep_force,
    evaluate_bioreactor_steady, simulate_bioreactor_cht, simulate_dep_trajectory, solve_bioheat_transient,
    steady_cylindrical_analytical, steady_planar_analytical, steady_spherical_analytical,
};
use crate::comp::{
    FailureCriterion, PlyMaterial, compute_abd, evaluate_case_shell_laminate, first_ply_failure,
    parse_stackup_notation, solve_clt,
};
use crate::gears::involute::{InvoluteGearPair, MicroGeometry, solve_mesh_cycle};
use crate::gears::nvh::{
    EdriveHousingAcousticModel, GearNvhOverrides, PwmSidebandExcitation, compute_edrive_nvh_campbell,
    evaluate_gear_nvh_from_case, evaluate_gear_nvh_pair, gear_mesh_order_excitations,
};
use crate::impact::{
    CrashSledConfig, CrashTubeGeometry, JcState3d, JohnsonCookParams, TaylorImpactConfig,
    abramowicz_jones_square_mean_force, circular_tube_mean_force, simulate_adiabatic_uniaxial_jc,
    simulate_crash_tube_impact, simulate_taylor_anvil_impact, step_jc_3d,
};
use crate::life::{FatigueMaterial, FeStressMetric, MeanStressCorrection, evaluate_case_fe_fatigue_map};
use crate::optics::mtf::compute_mtf_from_zernike;
use crate::optics::{
    MtfOptions, StopFeOptions, StopStageEvaluation, ZernikeConvention, athermalize_defocus,
    default_cassegrain_telescope_prescription, default_lidar_objective_prescription, detect_stop_optics_target,
    evaluate_stop_from_fe_result_with_options, fit_zernike, marechal_strehl, parse_optical_system_json,
    sample_mtf_at_cpmm,
};
use crate::post::{
    CombinationRule, comac, combine_load_cases, element_stress_summary, eval_mesh_field_expr, extract_mode_vectors,
    frac, linearize_case_stress_path, linearize_stress_path, mac_matrix, sample_case_stress_path,
    select_stress_tensor_frame, summarize_stress, summarize_stress_tensor_frame,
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

/// Schema properties for `post_structural`, merged in small chunks to stay well below macro recursion limits.
fn post_structural_props() -> Json {
    let mut map = Map::new();
    let chunks = [
        json!({
            "action": st("linearize_stress | stress_path | stress_invariants | combine_cases | mac | clt_laminate | fatigue_map | mesh_expr | stop_optics | gear_nvh | biomed_analysis | impact_analysis"),
            "p_start": json!({"type": "array", "items": {"type": "number"}, "description": "linearize_stress / stress_path: start point [x, y, z] [m]"}),
            "p_end": json!({"type": "array", "items": {"type": "number"}, "description": "linearize_stress / stress_path: end point [x, y, z] [m]"}),
            "n_samples": int("linearize_stress / stress_path: number of samples along the path (default 51)"),
            "stress_samples": json!({"type": "array", "description": "linearize_stress: array of 6-component Voigt stress tensors [[sxx, syy, szz, txy, tyz, txz], ...] [Pa] evenly spaced along SCL"}),
            "stress_exprs": json!({"type": "object", "description": "linearize_stress: analytic Voigt component expressions {sxx?, syy?, szz?, txy?, tyz?, txz?} [Pa] of x, y, z, s, xi, t"}),
            "part": st("linearize_stress / stress_path / stress_invariants / clt_laminate / fatigue_map / stop_optics / gear_nvh: FE part or component name"),
            "elem": int("stress_invariants: optional 0-based element index for single-element stress summary"),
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
            "material": any("clt_laminate / impact_analysis: preset name ('carbon_epoxy', 'e_glass', 'nafems_r0031', 'ofhc_copper', 'al_6061_t6', 'steel_4340') or custom material object")
        }),
        json!({
            "n_force": json!({"type": "array", "items": {"type": "number"}, "description": "clt_laminate: in-plane force resultants [Nx, Ny, Nxy] [N/m]"}),
            "m_moment": json!({"type": "array", "items": {"type": "number"}, "description": "clt_laminate: bending/twisting moments [Mx, My, Mxy] [N·m/m]"}),
            "criterion": st("clt_laminate: FPF criterion: tsai_wu | tsai_hill | hashin | puck | max_stress | max_strain (default tsai_wu)"),
            "sf": nu("fatigue_map: Basquin fatigue strength coefficient sigma_f' [Pa] (default 900e6)"),
            "b": nu("fatigue_map: Basquin fatigue strength exponent b < 0 (default -0.09)"),
            "su": nu("fatigue_map: ultimate tensile strength Su [Pa] for Goodman/Gerber (default 510e6)"),
            "sy": nu("fatigue_map: yield strength Sy [Pa] for Soderberg (default 355e6)"),
            "se": nu("fatigue_map: specimen endurance limit Se [Pa] (default 0 = no knee)"),
            "k_marin": nu("fatigue_map: combined Marin derating factor (default 1.0)"),
            "gate": nu("fatigue_map: rainflow hysteresis gate [Pa] (default 0.0)"),
            "mean_correction": st("fatigue_map: mean-stress correction: none | goodman | gerber | soderberg | morrow | walker (default none)"),
            "stress_metric": st("fatigue_map: multiaxial stress scalarization: signed_von_mises | max_principal | abs_max_principal (default signed_von_mises)"),
            "expression": st("mesh_expr: derived field expression (e.g. 'sqrt(sxx^2 + syy^2 - sxx*syy + 3*txy^2) / 250e6' or 'umag * 1000')"),
            "fields": json!({"type": "object", "description": "mesh_expr: optional explicit map {field_name: [f64, ...]}"}),
            "case": int("CaseResult index when reading stored simulation results (default 0)"),
            "frame": int("snapshot or stress_tensor frame index (default: last frame)"),
            "mode": st("biomed_analysis (bioheat_cem43 | bioreactor | dep) or impact_analysis (johnson_cook | tube_crush | taylor_anvil)")
        }),
        json!({
            "prescription": any("stop_optics: 'lidar_singlet', 'cassegrain', or custom optical prescription object {initial_material?, surfaces: [...], surface_idx?}"),
            "surface_idx": int("stop_optics: optical surface index driven by FE sag"),
            "wavelength_m": nu("stop_optics: evaluation wavelength [m] (default 632.8e-9)"),
            "temp_delta_k": nu("stop_optics: temperature delta [K] (omit to infer from FE nodal temperatures)"),
            "t_ref_k": nu("stop_optics / impact_analysis: reference temperature [K] (default 293.15)"),
            "housing_cte": nu("stop_optics: analytical housing CTE [1/K] (default 0.0 for FE-driven runs)"),
            "field_angle_deg": json!({"type": "array", "items": {"type": "number"}, "description": "stop_optics: field angle [theta_x, theta_y] [deg] (default [0, 0])"}),
            "target_freq_cpmm": any("stop_optics: spatial frequency [cycles/mm] or array of frequencies for MTF evaluation"),
            "zernike_convention": st("stop_optics: osa | noll (default osa)"),
            "aperture_radius_m": nu("stop_optics (cassegrain): aperture semi-diameter [m] (default 0.075)"),
            "f_primary_m": nu("stop_optics (cassegrain): primary focal length [m] (default 0.30)"),
            "m_secondary": nu("stop_optics (cassegrain): secondary magnification [-] (default 3.0)")
        }),
        json!({
            "z1": int("gear_nvh: pinion tooth count (overrides model)"),
            "z2": int("gear_nvh: wheel tooth count (overrides model)"),
            "module_m": nu("gear_nvh: normal module [m] (default 0.003)"),
            "pressure_angle_deg": nu("gear_nvh: normal pressure angle [deg] (default 20)"),
            "helix_angle_deg": nu("gear_nvh: helix angle [deg] (default 0)"),
            "face_width_m": nu("gear_nvh: working face width [m] (default 0.025)"),
            "rpm": nu("gear_nvh / bioreactor: shaft or impeller speed [rpm]"),
            "torque_nm": nu("gear_nvh: pinion torque [N·m]"),
            "rpm_start": nu("gear_nvh: Campbell sweep start speed [rpm]"),
            "rpm_end": nu("gear_nvh: Campbell sweep end speed [rpm]"),
            "full_campbell": bo("gear_nvh: run full time-domain run-up synthesis with order tracking & Zwicker/sharpness/roughness/tonality (default false)"),
            "channel": st("biomed_analysis (bioheat_cem43): temperature channel selector in stored CaseResult"),
            "params": json!({"type": "object", "description": "biomed_analysis / impact_analysis / gear_nvh: optional nested parameter object with domain-specific fields"})
        }),
        json!({
            "tip_relief_pinion_m": nu("gear_nvh: pinion tip relief amplitude Ca1 [m] (default 0)"),
            "tip_relief_wheel_m": nu("gear_nvh: wheel tip relief amplitude Ca2 [m] (default 0)"),
            "tip_relief_length_frac": nu("gear_nvh: tip relief active-profile roll fraction (default 0.25)"),
            "tip_relief_exponent": nu("gear_nvh: tip relief profile exponent (1.0=linear, 2.0=parabolic; default 1.5)"),
            "root_relief_pinion_m": nu("gear_nvh: pinion root relief amplitude Cf1 [m] (default 0)"),
            "root_relief_wheel_m": nu("gear_nvh: wheel root relief amplitude Cf2 [m] (default 0)"),
            "profile_crowning_m": nu("gear_nvh: symmetric parabolic profile crowning C_alpha [m] (default 0)"),
            "lead_crowning_m": nu("gear_nvh: symmetric parabolic lead crowning C_beta [m] (default 0)"),
            "end_relief_m": nu("gear_nvh: symmetric parabolic face-end relief [m] over outer 15% of face width (default 0)"),
            "helix_slope_mod_m": nu("gear_nvh: helix slope modification C_Hbeta [m] across full face width (default 0)"),
            "misalignment_rad": nu("gear_nvh: effective mesh misalignment angle [rad] in the plane of action (default 0)"),
            "backlash_m": nu("gear_nvh: circumferential pitch-circle backlash clearance jt [m] (default 0)"),
            "tip_chamfer_m": nu("gear_nvh: tooth tip chamfer size [m] (default 0)"),
            "edge_chamfer_m": nu("gear_nvh: 45° front/back face tooth edge chamfer size [m] (default 0)")
        }),
    ];
    for ch in chunks {
        if let Json::Object(o) = ch {
            for (k, v) in o {
                map.insert(k, v);
            }
        }
    }
    Json::Object(map)
}

/// Tool registrations contributed to [`super::tools::tool_defs`].
pub(super) fn entries() -> Vec<ToolEntry> {
    use Effect::*;
    vec![
        ToolEntry::read_ctx(
            "post_structural",
            ReadOnly,
            "Structural & multiphysics post-processing: linearize_stress (ASME BPVC Sec. VIII Div. 2 SCL), stress_path, stress_invariants, combine_cases, mac (MAC/COMAC/FRAC), clt_laminate (CLT ABD + FPF), fatigue_map (rainflow + Basquin/Miner), mesh_expr (derived FE field expression), stop_optics (coupled FE -> STOP ray tracing, Zernike WFE, Strehl, 2D FFT MTF, athermalization defocus), gear_nvh (involute mesh-cycle STE, stiffness ripple, GMF harmonics, Campbell whine SPL & psychoacoustics), biomed_analysis (Pennes bioheat + Sapareto-Dewey CEM43 thermal dose, stirred bioreactor CHT/kLa/Kolmogorov, DEP Clausius-Mossotti spectrum & cell sorting), or impact_analysis (Johnson-Cook adiabatic viscoplasticity, Abramowicz-Jones axial tube crush, Taylor anvil calibration).",
            obj(post_structural_props(), &["action"]),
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

pub(super) fn extract_mesh_fields_from_case(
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

/// The ply material of a `material` argument: a preset name or a `PlyMaterial` object (default carbon / epoxy).
pub(super) fn ply_material_of(v: Option<&Json>) -> Result<PlyMaterial, String> {
    Ok(match v {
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
        Some(v) => serde_json::from_value::<PlyMaterial>(v.clone()).map_err(|e| format!("invalid PlyMaterial object: {e}"))?,
    })
}

/// The first-ply failure criterion of a `criterion` argument (default Tsai-Wu).
pub(super) fn criterion_of(name: Option<&str>) -> Result<FailureCriterion, String> {
    Ok(match norm(name.unwrap_or("tsai_wu")).as_str() {
        "tsaiwu" => FailureCriterion::TsaiWu,
        "tsaihill" => FailureCriterion::TsaiHill,
        "hashin" => FailureCriterion::Hashin,
        "puck" => FailureCriterion::Puck,
        "maxstress" => FailureCriterion::MaxStress,
        "maxstrain" => FailureCriterion::MaxStrain,
        other => {
            return Err(format!(
                "unknown failure criterion '{other}'; use tsai_wu, tsai_hill, hashin, puck, max_stress, or max_strain"
            ));
        }
    })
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
            } else if !c.results.is_empty() {
                let r = crate::export::select_case(c.results, u_arg(a, "case")?)?;
                linearize_case_stress_path(r, s_arg(a, "part"), u_arg(a, "frame")?, p_start, p_end, n_samples)?
            } else {
                return Err(
                    "linearize_stress requires 'stress_samples', 'stress_exprs', or stored simulation results with stress_tensors"
                        .into(),
                );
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
        "stresspath" | "pathplot" | "path" => {
            let p_start =
                arg(a, "p_start").and_then(params::vec3_of).ok_or("stress_path requires 'p_start' [x, y, z]")?;
            let p_end = arg(a, "p_end").and_then(params::vec3_of).ok_or("stress_path requires 'p_end' [x, y, z]")?;
            let n_samples = u_arg(a, "n_samples")?.unwrap_or(51);
            let r = crate::export::select_case(c.results, u_arg(a, "case")?)?;
            let stf = select_stress_tensor_frame(r, s_arg(a, "part"), u_arg(a, "frame")?)?;
            let pts = sample_case_stress_path(r, s_arg(a, "part"), u_arg(a, "frame")?, p_start, p_end, n_samples)?;
            let dx = p_end[0] - p_start[0];
            let dy = p_end[1] - p_start[1];
            let dz = p_end[2] - p_start[2];
            let length_m = (dx * dx + dy * dy + dz * dz).sqrt();
            let mut max_vm = 0.0f64;
            let mut max_tresca = 0.0f64;
            let denom = (pts.len().saturating_sub(1)).max(1) as f64;
            let samples: Vec<Json> = pts
                .iter()
                .enumerate()
                .map(|(i, &(point, tensor))| {
                    let s_m = length_m * i as f64 / denom;
                    let sum = summarize_stress(tensor);
                    max_vm = max_vm.max(sum.von_mises);
                    max_tresca = max_tresca.max(sum.stress_intensity);
                    json!({
                        "s_m": s_m,
                        "point": point,
                        "tensor": sum.tensor,
                        "principals": sum.principals,
                        "von_mises": sum.von_mises,
                        "stress_intensity": sum.stress_intensity,
                        "hydrostatic": sum.hydrostatic,
                    })
                })
                .collect();
            let out = json!({
                "case": r.case,
                "part": stf.part,
                "t": stf.t,
                "p_start": p_start,
                "p_end": p_end,
                "length_m": length_m,
                "n_samples": samples.len(),
                "max_von_mises": max_vm,
                "max_tresca": max_tresca,
                "samples": samples,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "stressinvariants" | "principals" | "tresca" | "invariants" => {
            let r = crate::export::select_case(c.results, u_arg(a, "case")?)?;
            let stf = select_stress_tensor_frame(r, s_arg(a, "part"), u_arg(a, "frame")?)?;
            let stats = summarize_stress_tensor_frame(stf);
            let mut out = Map::new();
            out.insert("case".into(), json!(r.case));
            out.insert("part".into(), json!(stats.part));
            out.insert("t".into(), json!(stats.t));
            out.insert("elem_count".into(), json!(stats.elem_count));
            out.insert("max_von_mises".into(), json!(stats.max_von_mises));
            out.insert("max_von_mises_elem".into(), json!(stats.max_von_mises_elem));
            out.insert("max_tresca".into(), json!(stats.max_tresca));
            out.insert("max_tresca_elem".into(), json!(stats.max_tresca_elem));
            out.insert("max_principal_1".into(), json!(stats.max_principal_1));
            out.insert("max_principal_1_elem".into(), json!(stats.max_principal_1_elem));
            out.insert("min_principal_3".into(), json!(stats.min_principal_3));
            out.insert("min_principal_3_elem".into(), json!(stats.min_principal_3_elem));
            out.insert("max_hydrostatic".into(), json!(stats.max_hydrostatic));
            out.insert("min_hydrostatic".into(), json!(stats.min_hydrostatic));
            out.insert("max_pos".into(), json!(stats.max_pos));
            out.insert("critical_summary".into(), json!(stats.critical_summary));
            if let Some(elem) = u_arg(a, "elem")? {
                let elem_sum = element_stress_summary(stf, elem)?;
                out.insert("elem".into(), json!(elem));
                out.insert("element_summary".into(), json!(elem_sum));
            }
            serde_json::to_string_pretty(&Json::Object(out)).map_err(|e| e.to_string())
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
            let combined_stress_tensors: Vec<Json> = comb
                .combined_stress_tensors
                .iter()
                .map(|stf| {
                    let st = summarize_stress_tensor_frame(stf);
                    json!({
                        "part": st.part,
                        "t": st.t,
                        "elem_count": st.elem_count,
                        "max_von_mises": st.max_von_mises,
                        "max_von_mises_elem": st.max_von_mises_elem,
                        "max_tresca": st.max_tresca,
                        "max_tresca_elem": st.max_tresca_elem,
                        "max_principal_1": st.max_principal_1,
                        "min_principal_3": st.min_principal_3,
                        "max_hydrostatic": st.max_hydrostatic,
                        "min_hydrostatic": st.min_hydrostatic,
                        "max_pos": st.max_pos,
                    })
                })
                .collect();
            let out = json!({
                "rule": comb.rule,
                "factors": comb.factors,
                "channel_count": comb.channels.len(),
                "channels": ch_summary,
                "metrics": comb.metrics,
                "max_nodal_displacement_m": max_disp,
                "max_stress_envelope_pa": max_stress,
                "combined_stress_tensors": combined_stress_tensors,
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
            let mat = ply_material_of(arg(a, "material"))?;
            let layup = parse_stackup_notation(stackup, ply_t, &mat)?;
            let abd = compute_abd(&layup)?;
            let crit = criterion_of(s_arg(a, "criterion"))?;
            let has_explicit_load = arg(a, "n_force").is_some() || arg(a, "m_moment").is_some();
            let has_case_ref = arg(a, "case").is_some() || arg(a, "part").is_some();
            let out = if !has_explicit_load && has_case_ref {
                let r = crate::export::select_case(c.results, u_arg(a, "case")?)?;
                let sh = evaluate_case_shell_laminate(r, s_arg(a, "part"), u_arg(a, "frame")?, &layup, crit, false)?;
                json!({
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
                    "shell_evaluation": {
                        "case": r.case,
                        "part": sh.part,
                        "t": sh.t,
                        "criterion": sh.criterion,
                        "elem_count": sh.elem_count,
                        "max_fi": sh.max_fi,
                        "min_reserve_factor": sh.min_reserve_factor,
                        "critical_elem": sh.critical_elem,
                        "critical_ply": sh.critical_ply,
                        "critical_z_m": sh.critical_z,
                        "critical_mode": &sh.critical_mode,
                        "critical_stress_12": sh.critical_stress_12,
                        "failed_elem_count": sh.failed_elem_count,
                        "critical_element_eval": sh.critical_element_eval,
                    },
                    "first_ply_failure": {
                        "criterion": sh.criterion,
                        "load_factor": sh.min_reserve_factor,
                        "critical_ply": sh.critical_ply,
                        "critical_z_m": sh.critical_z,
                        "mode": &sh.critical_mode,
                    },
                })
            } else {
                let n_force = arg(a, "n_force").and_then(params::vec3_of).unwrap_or([0.0; 3]);
                let m_moment = arg(a, "m_moment").and_then(params::vec3_of).unwrap_or([0.0; 3]);
                let resp = solve_clt(&abd, n_force, m_moment)?;
                let fpf = first_ply_failure(&resp, &abd, crit)?;
                json!({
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
                })
            };
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "fatiguemap" | "fefatigue" => {
            let r = crate::export::select_case(c.results, u_arg(a, "case")?)?;
            let mut mat = FatigueMaterial::default();
            if let Some(v) = f_arg(a, "sf")? {
                mat.sf = v;
            }
            if let Some(v) = f_arg(a, "b")? {
                mat.b = v;
            }
            if let Some(v) = f_arg(a, "su")? {
                mat.su = v;
            }
            if let Some(v) = f_arg(a, "sy")? {
                mat.sy = v;
            }
            if let Some(v) = f_arg(a, "se")? {
                mat.se = v;
            }
            if let Some(v) = f_arg(a, "k_marin")? {
                mat.k_marin = v;
            }
            if let Some(v) = f_arg(a, "gate")? {
                mat.gate = v;
            }
            if let Some(m) = s_arg(a, "stress_metric") {
                mat.metric = FeStressMetric::parse(m)?;
            }
            let corr = MeanStressCorrection::parse(
                s_arg(a, "mean_correction").or_else(|| s_arg(a, "mean_stress_correction")).unwrap_or("none"),
            )?;
            let fmap = evaluate_case_fe_fatigue_map(r, s_arg(a, "part"), &mat, corr)?;
            let mut ranked: Vec<(usize, f64, f64)> = fmap
                .elem_damage
                .iter()
                .zip(&fmap.elem_life_cycles)
                .enumerate()
                .map(|(i, (&d, &l))| (i, d, l))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let hotspots: Vec<Json> = ranked
                .into_iter()
                .take(10)
                .map(|(i, d, l)| json!({"elem": i, "damage": d, "life_cycles": l}))
                .collect();
            let out = json!({
                "case": r.case,
                "part": fmap.part,
                "method": fmap.method,
                "elem_count": fmap.elem_damage.len(),
                "min_life_cycles": fmap.min_life_cycles,
                "infinite_life": !fmap.min_life_cycles.is_finite(),
                "max_damage": fmap.max_damage,
                "critical_elem": fmap.critical_elem,
                "critical_pos": fmap.critical_pos,
                "hotspots": hotspots,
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
        "stopoptics" | "stop" | "optics" => handle_stop_optics(c, a),
        "gearnvh" | "gearwhine" => handle_gear_nvh(c, a),
        "biomedanalysis" | "biomed" => handle_biomed_analysis(c, a),
        "impactanalysis" | "impact" => handle_impact_analysis(a),
        other => Err(format!(
            "unknown post_structural action '{other}'; valid: linearize_stress, stress_path, stress_invariants, combine_cases, mac, clt_laminate, fatigue_map, mesh_expr, stop_optics, gear_nvh, biomed_analysis, impact_analysis"
        )),
    }
}

pub(super) fn extract_acoustic_signal(r: &CaseResult, filter: Option<&str>) -> Result<(Vec<f64>, f64, String), String> {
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

/// The acoustic field incidence of the `field` argument (`free`, the default, or `diffuse`).
pub(super) fn field_of(a: &Json) -> Result<FieldType, String> {
    match norm(s_arg(a, "field").unwrap_or("free")).as_str() {
        "free" => Ok(FieldType::Free),
        "diffuse" => Ok(FieldType::Diffuse),
        other => Err(format!("unknown field '{other}'; use free or diffuse")),
    }
}

/// The scalar metrics of one acoustic signal: equivalent levels, ISO 532-1 loudness, sharpness, roughness, fluctuation
/// strength, tonality and, on request, time-varying loudness and EPNL. Shared by `analyze_psychoacoustics` (JSON) and
/// `psycho_report` (the text of `omp-cli psycho`).
pub(super) struct PsychoMetrics {
    pub laeq: f64,
    pub lceq: f64,
    pub lzeq: f64,
    pub loud: crate::psychoacoustics::LoudnessResult,
    pub sharp: f64,
    pub rough: f64,
    pub fluc: f64,
    pub ton: crate::psychoacoustics::TonalityResult,
    pub tv: Option<crate::psychoacoustics::TimeVaryingLoudnessResult>,
    pub ep: Option<crate::psychoacoustics::EpnlResult>,
}

pub(super) fn psycho_metrics(samples: &[f64], fs: f64, field: FieldType, tv: bool, epnl: bool) -> PsychoMetrics {
    let loud = zwicker_loudness(samples, fs, field);
    PsychoMetrics {
        laeq: equivalent_level(samples, fs, Weighting::A),
        lceq: equivalent_level(samples, fs, Weighting::C),
        lzeq: equivalent_level(samples, fs, Weighting::Z),
        sharp: sharpness_from_specific(&loud.specific_loudness),
        rough: roughness(samples, fs),
        fluc: fluctuation_strength(samples, fs),
        ton: analyze_tonality(samples, fs),
        tv: tv.then(|| loudness_time_varying(samples, fs, field)),
        ep: epnl.then(|| compute_epnl(samples, fs, 0.5)),
        loud,
    }
}

pub(super) fn analyze_psychoacoustics(c: &Ctx, a: &Json) -> Result<String, String> {
    let ci = u_arg(a, "case")?;
    let r = crate::export::select_case(c.results, ci)?;
    let (samples, fs, label) = extract_acoustic_signal(r, s_arg(a, "channel"))?;
    if samples.len() < 16 {
        return Err(format!("signal '{label}' is too short ({} samples)", samples.len()));
    }
    let field = field_of(a)?;
    let want_tv = b_arg(a, "time_varying")?.unwrap_or(false);
    let want_epnl = b_arg(a, "epnl")?.unwrap_or(false);
    let PsychoMetrics { laeq, lceq, lzeq, loud, sharp, rough, fluc, ton, tv, ep } =
        psycho_metrics(&samples, fs, field, want_tv, want_epnl);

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

    if let Some(tv) = tv {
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

    if let Some(ep) = ep {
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

const VV_DISCLAIMER: &str = "Engineering analysis estimate for design and verification workflows; independent review and licensed professional engineer (PE) sign-off are required for safety-critical or regulatory decisions.";

/// Reads a numeric argument from either the top-level tool JSON or its optional nested `params` object.
fn f_opt(a: &Json, key: &str) -> Option<f64> {
    arg(a, key).and_then(num_of).or_else(|| arg(a, "params").and_then(|p| p.get(key)).and_then(num_of))
}

fn s_opt<'a>(a: &'a Json, key: &str) -> Option<&'a str> {
    s_arg(a, key).or_else(|| arg(a, "params").and_then(|p| p.get(key)).and_then(|v| v.as_str()))
}

fn u_opt(a: &Json, key: &str) -> Option<usize> {
    f_opt(a, key).and_then(|v| (v >= 0.0 && v.is_finite()).then_some(v.round() as usize))
}

fn b_opt(a: &Json, key: &str) -> Option<bool> {
    arg(a, key)
        .and_then(params::bool_of)
        .or_else(|| arg(a, "params").and_then(|p| p.get(key)).and_then(params::bool_of))
}

fn top_zernike_json(fit: &crate::optics::ZernikeFit, max_terms: usize) -> Vec<Json> {
    let mut ranked: Vec<(usize, &crate::optics::ZernikeMode, f64)> =
        fit.modes.iter().zip(fit.coefficients.iter()).enumerate().map(|(i, (m, &c))| (i, m, c)).collect();
    ranked.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()).then_with(|| a.0.cmp(&b.0)));
    ranked
        .into_iter()
        .take(max_terms)
        .map(|(_, m, c)| {
            json!({
                "index": m.index,
                "n": m.radial_n,
                "m": m.azimuthal_m,
                "name": m.name,
                "coeff_waves": c,
            })
        })
        .collect()
}

fn stop_stage_json(stage: &StopStageEvaluation, target_freqs_cpmm: &[f64]) -> Json {
    let mtf_at_targets: Vec<Json> = target_freqs_cpmm
        .iter()
        .map(|&f| {
            let (mt, ms, mdl) = sample_mtf_at_cpmm(&stage.mtf.curve, f);
            json!({
                "freq_cycles_per_mm": f,
                "mtf_tangential": mt,
                "mtf_sagittal": ms,
                "mtf_avg": 0.5 * (mt + ms),
                "mtf_diffraction_limit": mdl,
            })
        })
        .collect();
    json!({
        "rms_wfe_waves": stage.rms_wfe_waves,
        "rms_wfe_m": stage.rms_wfe_m,
        "pv_waves": stage.pv_waves,
        "rms_spot_radius_m": stage.rms_spot_radius_m,
        "defocus_z4_waves": stage.defocus_z4_waves,
        "strehl_psf": stage.strehl_psf,
        "strehl_marechal": stage.strehl_marechal,
        "zernike_rms_no_piston_tilt_waves": stage.zernike.rms_wfe_no_piston_tilt,
        "top_zernike": top_zernike_json(&stage.zernike, 8),
        "cutoff_cycles_per_mm": stage.mtf.cutoff_cycles_per_mm,
        "mtf_at_half_cutoff_avg": stage.mtf_at_half_cutoff_avg,
        "mtf_at_targets": mtf_at_targets,
    })
}

fn parse_target_freqs(a: &Json, cutoff_cpmm: f64) -> Vec<f64> {
    if let Some(v) = arg(a, "target_freq_cpmm") {
        if let Some(f) = num_of(v) {
            return vec![f];
        }
        if let Some(arr) = v.as_array() {
            let fs: Vec<f64> = arr.iter().filter_map(num_of).filter(|&f| f >= 0.0).collect();
            if !fs.is_empty() {
                return fs;
            }
        }
    }
    vec![0.25 * cutoff_cpmm, 0.50 * cutoff_cpmm, 0.75 * cutoff_cpmm]
}

fn handle_stop_optics(c: &Ctx, a: &Json) -> Result<String, String> {
    let wavelength_m = f_opt(a, "wavelength_m").unwrap_or(632.8e-9);
    let t_ref_k = f_opt(a, "t_ref_k").unwrap_or(293.15);
    let housing_cte = f_opt(a, "housing_cte").unwrap_or(0.0);
    let field_angle_rad = arg(a, "field_angle_deg")
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            if arr.len() >= 2 {
                Some([num_of(&arr[0])?.to_radians(), num_of(&arr[1])?.to_radians()])
            } else {
                None
            }
        })
        .unwrap_or([0.0, 0.0]);
    let convention = match norm(s_opt(a, "zernike_convention").unwrap_or("osa")).as_str() {
        "noll" => ZernikeConvention::Noll,
        _ => ZernikeConvention::OsaAnsi,
    };

    let build_prescription = |default_kind: &str| -> Result<(crate::optics::OpticalSystem, usize, String), String> {
        match arg(a, "prescription") {
            None => match default_kind {
                "cassegrain" => {
                    let r_ap = f_opt(a, "aperture_radius_m").unwrap_or(0.075);
                    let f1 = f_opt(a, "f_primary_m").unwrap_or(0.30);
                    let m2 = f_opt(a, "m_secondary").unwrap_or(3.0);
                    let (sys, idx) = default_cassegrain_telescope_prescription(r_ap, f1, m2);
                    Ok((sys, idx, "cassegrain".into()))
                }
                _ => {
                    let (sys, idx) = default_lidar_objective_prescription(wavelength_m, t_ref_k);
                    Ok((sys, idx, "lidar_singlet".into()))
                }
            },
            Some(Json::String(s)) => match norm(s).as_str() {
                "cassegrain" | "telescope" => {
                    let r_ap = f_opt(a, "aperture_radius_m").unwrap_or(0.075);
                    let f1 = f_opt(a, "f_primary_m").unwrap_or(0.30);
                    let m2 = f_opt(a, "m_secondary").unwrap_or(3.0);
                    let (sys, idx) = default_cassegrain_telescope_prescription(r_ap, f1, m2);
                    Ok((sys, idx, "cassegrain".into()))
                }
                "lidarsinglet" | "lidar" | "singlet" | "objective" => {
                    let (sys, idx) = default_lidar_objective_prescription(wavelength_m, t_ref_k);
                    Ok((sys, idx, "lidar_singlet".into()))
                }
                other => Err(format!(
                    "unknown optical prescription '{other}'; use 'lidar_singlet', 'cassegrain', or a custom prescription object"
                )),
            },
            Some(obj_val) => {
                let (sys, idx) = parse_optical_system_json(obj_val)?;
                Ok((sys, idx, "custom".into()))
            }
        }
    };

    let wants_fe = !c.results.is_empty() && (arg(a, "case").is_some() || s_opt(a, "part").is_some() || arg(a, "prescription").is_none());
    if wants_fe {
        let r = crate::export::select_case(c.results, u_arg(a, "case")?)?;
        let detected = detect_stop_optics_target(c.project, r);
        let part_name = if let Some(p) = s_opt(a, "part") {
            p.to_string()
        } else if let Some((ref det_part, _, _, _)) = detected {
            det_part.clone()
        } else {
            r.visuals
                .iter()
                .find_map(|v| match v {
                    crate::assemble::Visual::Mesh { name, .. } => Some(name.clone()),
                    _ => None,
                })
                .ok_or("no FE mesh part found in CaseResult; pass 'part' or run purely analytical STOP with 'prescription' + 'temp_delta_k'")?
        };

        let (sys, default_sidx, presc_label) = if arg(a, "prescription").is_none()
            && let Some((_, det_sys, det_sidx, _)) = detected
        {
            (det_sys, det_sidx, "auto_detected".into())
        } else {
            let def_kind = if part_name.to_ascii_lowercase().contains("mirror") { "cassegrain" } else { "lidar_singlet" };
            build_prescription(def_kind)?
        };
        let surf_idx = u_opt(a, "surface_idx").unwrap_or(default_sidx);

        let mut opts = StopFeOptions::default();
        opts.wavelength_m = wavelength_m;
        opts.t_ref_k = t_ref_k;
        opts.housing_cte = housing_cte;
        opts.field_angle_rad = field_angle_rad;
        opts.zernike_convention = convention;
        opts.frame_index = u_arg(a, "frame")?;

        let dt_in = f_opt(a, "temp_delta_k").unwrap_or(f64::NAN);
        let report = evaluate_stop_from_fe_result_with_options(r, &part_name, &sys, surf_idx, dt_in, &opts)
            .or_else(|e| {
                if dt_in.is_nan() {
                    evaluate_stop_from_fe_result_with_options(r, &part_name, &sys, surf_idx, 0.0, &opts)
                } else {
                    Err(e)
                }
            })?;

        let targets = parse_target_freqs(a, report.nominal.mtf.cutoff_cycles_per_mm);
        let out = json!({
            "mode": "fe_coupled_stop",
            "case": r.case,
            "part": report.part_name,
            "prescription": presc_label,
            "surface_idx": report.surface_idx,
            "wavelength_m": wavelength_m,
            "t_ref_k": t_ref_k,
            "temp_delta_k": report.temp_delta_k,
            "fe_surface_mean_temp_k": report.fe_surface_mean_temp_k,
            "fe_surface_temp_delta_k": report.fe_surface_temp_delta_k,
            "axial_despace_m": report.axial_despace_m,
            "fe_surface_rms_sag_m": report.fe_surface_rms_sag_m,
            "fe_surface_pv_sag_m": report.fe_surface_pv_sag_m,
            "focal_shift_m": report.focal_shift_m,
            "active_refocus_shift_m": report.active_refocus_shift_m,
            "optimal_housing_cte_estimate_1_k": report.optimal_housing_cte_estimate,
            "nominal": stop_stage_json(&report.nominal, &targets),
            "deformed": stop_stage_json(&report.deformed, &targets),
            "athermalized": stop_stage_json(&report.athermalized, &targets),
            "mtf_curve_deformed": {
                "freq_cycles_per_mm": report.deformed.mtf.curve.freq_cycles_per_mm,
                "mtf_tangential": report.deformed.mtf.curve.mtf_tangential,
                "mtf_sagittal": report.deformed.mtf.curve.mtf_sagittal,
                "mtf_diffraction_limit": report.deformed.mtf.curve.mtf_diffraction_limit,
            },
            "note": VV_DISCLAIMER,
        });
        return serde_json::to_string_pretty(&out).map_err(|e| e.to_string());
    }

    // Pure analytical STOP thermal soak (no stored FE result required)
    let (sys, surf_idx, presc_label) = build_prescription("lidar_singlet")?;
    let dt = f_opt(a, "temp_delta_k").unwrap_or(30.0);
    let eval_t = t_ref_k + dt;
    let zeros = vec![0.0; sys.surfaces.len()];
    let no_fe = vec![None; sys.surfaces.len()];
    let def_sys = sys.with_thermal_structural(dt, &zeros, &no_fe, housing_cte);

    let tr_nom = sys.trace_pupil_grid(field_angle_rad, wavelength_m, t_ref_k, 31, None)?;
    let tr_def = def_sys.trace_pupil_grid(field_angle_rad, wavelength_m, eval_t, 31, None)?;
    let z_def = fit_zernike(&tr_def.samples, 16, convention, true)?;
    let mut mtf_opts = MtfOptions::default();
    mtf_opts.wavelength_m = wavelength_m;
    if let Some(fnm) = tr_nom.f_number.filter(|v| v.is_finite() && *v > 0.0) {
        mtf_opts.f_number = fnm.max(0.25);
    }
    let mtf_def = compute_mtf_from_zernike(&z_def, mtf_opts, true)?;
    let ath = athermalize_defocus(&sys, wavelength_m, t_ref_k, &[t_ref_k, eval_t], housing_cte, 0.025, 25)?;
    let targets = parse_target_freqs(a, mtf_def.cutoff_cycles_per_mm);
    let mtf_targets: Vec<Json> = targets
        .iter()
        .map(|&f| {
            let (mt, ms, mdl) = sample_mtf_at_cpmm(&mtf_def.curve, f);
            json!({"freq_cycles_per_mm": f, "mtf_tangential": mt, "mtf_sagittal": ms, "mtf_diffraction_limit": mdl})
        })
        .collect();

    let out = json!({
        "mode": "analytical_thermal_stop",
        "prescription": presc_label,
        "surface_idx": surf_idx,
        "wavelength_m": wavelength_m,
        "t_ref_k": t_ref_k,
        "temp_delta_k": dt,
        "housing_cte_1_k": housing_cte,
        "nominal_rms_wfe_waves": tr_nom.rms_wfe_waves,
        "deformed_rms_wfe_waves": tr_def.rms_wfe_waves,
        "deformed_pv_waves": tr_def.pv_waves,
        "deformed_strehl_psf": mtf_def.strehl_psf,
        "deformed_strehl_marechal": marechal_strehl(tr_def.rms_wfe_waves),
        "athermalized_rms_wfe_waves": ath.compensated_wfe_waves.last().copied().unwrap_or(0.0),
        "athermalization_defocus_shift_m": ath.optimal_defocus_shifts_m.last().copied().unwrap_or(0.0),
        "optimal_housing_cte_1_k": ath.optimal_housing_cte,
        "top_zernike": top_zernike_json(&z_def, 8),
        "cutoff_cycles_per_mm": mtf_def.cutoff_cycles_per_mm,
        "mtf_at_targets": mtf_targets,
        "note": VV_DISCLAIMER,
    });
    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
}

fn handle_gear_nvh(c: &Ctx, a: &Json) -> Result<String, String> {
    let micro = MicroGeometry {
        tip_relief_pinion_m: f_opt(a, "tip_relief_pinion_m").unwrap_or(0.0),
        tip_relief_wheel_m: f_opt(a, "tip_relief_wheel_m").unwrap_or(0.0),
        tip_relief_length_frac: f_opt(a, "tip_relief_length_frac").unwrap_or(0.25),
        tip_relief_exponent: f_opt(a, "tip_relief_exponent").unwrap_or(1.5),
        root_relief_pinion_m: f_opt(a, "root_relief_pinion_m").unwrap_or(0.0),
        root_relief_wheel_m: f_opt(a, "root_relief_wheel_m").unwrap_or(0.0),
        profile_crowning_m: f_opt(a, "profile_crowning_m").unwrap_or(0.0),
        lead_crowning_m: f_opt(a, "lead_crowning_m").unwrap_or(0.0),
        end_relief_m: f_opt(a, "end_relief_m").unwrap_or(0.0),
        helix_slope_mod_m: f_opt(a, "helix_slope_mod_m").unwrap_or(0.0),
        misalignment_rad: f_opt(a, "misalignment_rad").unwrap_or(0.0),
        backlash_m: f_opt(a, "backlash_m").unwrap_or(0.0),
        tip_chamfer_m: f_opt(a, "tip_chamfer_m").unwrap_or(0.0),
        edge_chamfer_m: f_opt(a, "edge_chamfer_m").unwrap_or(0.0),
    };
    let has_micro = [
        "tip_relief_pinion_m",
        "tip_relief_wheel_m",
        "tip_relief_length_frac",
        "tip_relief_exponent",
        "root_relief_pinion_m",
        "root_relief_wheel_m",
        "profile_crowning_m",
        "lead_crowning_m",
        "end_relief_m",
        "helix_slope_mod_m",
        "misalignment_rad",
        "backlash_m",
        "tip_chamfer_m",
        "edge_chamfer_m",
    ]
    .iter()
    .any(|k| f_opt(a, k).is_some());

    let overrides = GearNvhOverrides {
        z1: u_opt(a, "z1").map(|u| u as u32),
        z2: u_opt(a, "z2").map(|u| u as u32),
        module_n_m: f_opt(a, "module_m").or_else(|| f_opt(a, "module_n_m")),
        pressure_angle_deg: f_opt(a, "pressure_angle_deg"),
        helix_angle_deg: f_opt(a, "helix_angle_deg"),
        face_width_m: f_opt(a, "face_width_m"),
        pinion_rpm: f_opt(a, "rpm").or_else(|| f_opt(a, "pinion_rpm")),
        torque_nm: f_opt(a, "torque_nm"),
        rpm_start: f_opt(a, "rpm_start"),
        rpm_end: f_opt(a, "rpm_end"),
        micro: has_micro.then_some(micro),
        housing: None,
    };

    let has_explicit_pair = overrides.z1.is_some() && overrides.z2.is_some();
    let housing = EdriveHousingAcousticModel::default();
    let rpm_range = match (overrides.rpm_start, overrides.rpm_end) {
        (Some(lo), Some(hi)) if lo >= 0.0 && hi > lo => Some((lo, hi)),
        _ => None,
    };

    let (pairs, source_mode) = if !c.results.is_empty() && !has_explicit_pair {
        let r = crate::export::select_case(c.results, u_arg(a, "case")?)?;
        let rep = evaluate_gear_nvh_from_case(c.project, r, s_opt(a, "part"), &overrides)?;
        (rep.pairs, format!("case_{}", r.case))
    } else {
        let z1 = overrides.z1.unwrap_or(20);
        let z2 = overrides.z2.unwrap_or(60);
        let mn = overrides.module_n_m.unwrap_or(0.003);
        let helix = overrides.helix_angle_deg.unwrap_or(0.0);
        let width = overrides.face_width_m.unwrap_or(0.025);
        let mut pair = InvoluteGearPair::helical(z1, z2, mn, helix, width);
        if let Some(al) = overrides.pressure_angle_deg {
            pair.pressure_angle_n_rad = al.to_radians();
        }
        if has_micro {
            pair.micro = micro;
        }
        let rpm = overrides.pinion_rpm.unwrap_or(2000.0);
        let torque = overrides.torque_nm.unwrap_or(150.0);
        let summary = evaluate_gear_nvh_pair(&pair, s_opt(a, "part").unwrap_or("GearPair"), "involute_pair", rpm, torque, &housing, rpm_range)?;
        (vec![summary], "explicit_params".into())
    };

    let mut out = Map::new();
    out.insert("source".into(), json!(source_mode));
    out.insert("pair_count".into(), json!(pairs.len()));
    out.insert("pairs".into(), json!(pairs));

    if b_opt(a, "full_campbell").unwrap_or(false)
        && let Some(p0) = pairs.first()
    {
        let mut pair = InvoluteGearPair::helical(p0.z1, p0.z2, p0.module_n_m, p0.helix_angle_deg, p0.face_width_m);
        pair.pressure_angle_n_rad = p0.pressure_angle_deg.to_radians();
        if has_micro {
            pair.micro = micro;
        }
        let mesh = solve_mesh_cycle(&pair, p0.torque_nm, 64, 21)?;
        let exc = gear_mesh_order_excitations(&mesh, pair.z1, 3);
        let pwm = f_opt(a, "pwm_f_sw_hz").map(|f_sw_hz| PwmSidebandExcitation {
            f_sw_hz,
            pole_pairs: u_opt(a, "pole_pairs").unwrap_or(4) as u32,
            sideband_force_n: f_opt(a, "sideband_force_n").unwrap_or(15.0),
        });
        let (r_lo, r_hi) = rpm_range.unwrap_or(((0.25 * p0.pinion_rpm).max(200.0), (2.0 * p0.pinion_rpm).max(p0.pinion_rpm + 500.0)));
        let dur = f_opt(a, "duration_s").unwrap_or(1.5).clamp(0.2, 5.0);
        let fs = f_opt(a, "fs_hz").unwrap_or(24_000.0).clamp(8_000.0, 48_000.0);
        let camp = compute_edrive_nvh_campbell(&housing, &exc, pwm, r_lo, r_hi, 31, dur, fs)?;
        out.insert(
            "full_campbell_psychoacoustics".into(),
            json!({
                "peak_spl_dba": camp.peak_spl_dba,
                "peak_spl_rpm": camp.peak_spl_rpm,
                "loudness_sone": camp.loudness.loudness_sone,
                "loudness_phon": camp.loudness.loudness_phon,
                "sharpness_acum": camp.sharpness_acum,
                "roughness_asper": camp.roughness_asper,
                "tonality_tnr_db": camp.tonality.tnr_db,
                "tonality_pr_db": camp.tonality.pr_db,
                "tonality_prominent": camp.tonality.prominent,
                "tonality_aures_tu": camp.tonality.aures_tu,
                "order_cuts": camp.order_tracking.order_cuts.iter().map(|(ord, v)| {
                    json!({"order": ord, "peak_pa": v.iter().copied().fold(0.0_f64, f64::max)})
                }).collect::<Vec<_>>(),
            }),
        );
    }
    out.insert("note".into(), json!(VV_DISCLAIMER));
    serde_json::to_string_pretty(&Json::Object(out)).map_err(|e| e.to_string())
}

fn parse_bioheat_bc(v: Option<&Json>, default_bc: BioheatBc) -> Result<BioheatBc, String> {
    let Some(val) = v else { return Ok(default_bc) };
    if let Some(t) = num_of(val) {
        return Ok(BioheatBc::Dirichlet(t));
    }
    let o = val.as_object().ok_or("bioheat BC must be a temperature [K] or object {type, ...}")?;
    let ty = o.get("type").and_then(|x| x.as_str()).unwrap_or("dirichlet");
    match norm(ty).as_str() {
        "dirichlet" | "temp" | "temperature" => {
            let t = o.get("t_k").or_else(|| o.get("value")).and_then(num_of).ok_or("dirichlet BC missing 't_k'")?;
            Ok(BioheatBc::Dirichlet(t))
        }
        "neumann" | "flux" | "adiabatic" | "symmetry" => {
            let q = o.get("q_w_m2").or_else(|| o.get("value")).and_then(num_of).unwrap_or(0.0);
            Ok(BioheatBc::Neumann(q))
        }
        "convection" | "robin" => {
            let h = o.get("h_w_m2k").or_else(|| o.get("h")).and_then(num_of).unwrap_or(10.0);
            let tinf = o.get("t_inf_k").or_else(|| o.get("t_inf")).and_then(num_of).unwrap_or(298.15);
            Ok(BioheatBc::Convection { h_w_m2k: h, t_inf_k: tinf })
        }
        other => Err(format!("unknown bioheat BC type '{other}'; use dirichlet, neumann, or convection")),
    }
}

fn handle_biomed_analysis(c: &Ctx, a: &Json) -> Result<String, String> {
    let mode = norm(s_opt(a, "mode").or_else(|| s_opt(a, "sub_mode")).unwrap_or("bioheat_cem43"));
    match mode.as_str() {
        "bioheatcem43" | "bioheat" | "cem43" | "pennes" => {
            // Path A: Evaluate CEM43 thermal dose directly from a CaseResult temperature channel.
            let from_case = !c.results.is_empty()
                && (s_opt(a, "channel").is_some()
                    || (arg(a, "case").is_some() && f_opt(a, "radius_m").is_none() && f_opt(a, "q_ext_w_m3").is_none()));
            if from_case {
                let r = crate::export::select_case(c.results, u_arg(a, "case")?)?;
                let q = s_opt(a, "channel").map(|s| s.trim().to_ascii_lowercase());
                let ci = if let Some(ref fq) = q {
                    r.channels
                        .iter()
                        .enumerate()
                        .find_map(|(i, ch)| {
                            let full = format!("{} | {}", ch.comp, ch.name).to_ascii_lowercase();
                            (full.contains(fq) || ch.comp.to_ascii_lowercase().contains(fq) || ch.name.to_ascii_lowercase().contains(fq))
                                .then_some(i)
                        })
                        .ok_or_else(|| format!("temperature channel '{fq}' not found in case {}", r.case))?
                } else {
                    r.channels
                        .iter()
                        .enumerate()
                        .find_map(|(i, ch)| {
                            let nl = ch.name.to_ascii_lowercase();
                            (ch.unit == "K" || ch.unit == "°C" || ch.unit == "C" || nl.contains("temp")).then_some(i)
                        })
                        .ok_or("no temperature channel found in CaseResult; pass 'channel' or bioheat PDE parameters")?
                };
                let times = r.time_cow();
                let raw_t = r.channel_cow(ci);
                let is_celsius = r.channels[ci].unit == "°C" || r.channels[ci].unit == "C";
                let temps_k: Vec<f64> = raw_t.iter().map(|&v| if is_celsius { v + 273.15 } else { v }).collect();
                let cem43_min = compute_cem43_minutes(&times, &temps_k);
                let t_max_k = temps_k.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let t_final_k = temps_k.last().copied().unwrap_or(f64::NAN);
                let out = json!({
                    "mode": "bioheat_cem43_from_case",
                    "case": r.case,
                    "channel": format!("{} | {} [{}]", r.channels[ci].comp, r.channels[ci].name, r.channels[ci].unit),
                    "samples": times.len().min(temps_k.len()),
                    "duration_s": times.last().copied().unwrap_or(0.0) - times.first().copied().unwrap_or(0.0),
                    "peak_temp_k": t_max_k,
                    "peak_temp_c": t_max_k - 273.15,
                    "final_temp_k": t_final_k,
                    "cem43_min": cem43_min,
                    "ablation_threshold_240_min_reached": cem43_min >= 240.0,
                    "note": VV_DISCLAIMER,
                });
                return serde_json::to_string_pretty(&out).map_err(|e| e.to_string());
            }

            // Path B: 1D transient Pennes bioheat solver + Sapareto-Dewey CEM43 thermal dose.
            let geom = match norm(s_opt(a, "geometry").unwrap_or("cylindrical")).as_str() {
                "planar" | "slab" => TissueGeometry::Planar,
                "spherical" | "sphere" => TissueGeometry::Spherical,
                _ => TissueGeometry::Cylindrical,
            };
            let mut mat = BioheatMaterial::default();
            if let Some(v) = f_opt(a, "rho_kg_m3").or_else(|| f_opt(a, "rho")) {
                mat.rho_kg_m3 = v;
            }
            if let Some(v) = f_opt(a, "cp_j_kgk").or_else(|| f_opt(a, "cp")) {
                mat.cp_j_kgk = v;
            }
            if let Some(v) = f_opt(a, "k_w_mk").or_else(|| f_opt(a, "k")) {
                mat.k_w_mk = v;
            }
            if let Some(v) = f_opt(a, "omega_b_1_s").or_else(|| f_opt(a, "omega_b")) {
                mat.omega_b_1_s = v;
            }
            if let Some(v) = f_opt(a, "t_arterial_k") {
                mat.t_arterial_k = v;
            }
            if let Some(v) = f_opt(a, "q_metabolic_w_m3") {
                mat.q_metabolic_w_m3 = v;
            }
            let radius_m = f_opt(a, "radius_m").unwrap_or(0.025).max(1e-4);
            let n_cells = u_opt(a, "n_cells").unwrap_or(50).clamp(6, 400);
            let inner_raw = arg(a, "inner_bc").or_else(|| arg(a, "params").and_then(|p| p.get("inner_bc")));
            let outer_raw = arg(a, "outer_bc").or_else(|| arg(a, "params").and_then(|p| p.get("outer_bc")));
            let inner_bc = parse_bioheat_bc(inner_raw, BioheatBc::Neumann(0.0))?;
            let outer_bc = parse_bioheat_bc(outer_raw, BioheatBc::Dirichlet(mat.t_arterial_k))?;
            let prob = BioheatProblem {
                geometry: geom,
                material: mat,
                radius_m,
                n_cells,
                inner_bc,
                outer_bc,
                t_init_k: f_opt(a, "t_init_k").unwrap_or(mat.t_arterial_k),
                theta_time: f_opt(a, "theta_time").unwrap_or(0.5),
            };
            let duration_s = f_opt(a, "duration_s").unwrap_or(300.0).max(1.0);
            let dt_s = f_opt(a, "dt_s").unwrap_or(2.0).max(1e-3);
            let q_ext_val = f_opt(a, "q_ext_w_m3").unwrap_or(1.2e5);
            let q_sigma = f_opt(a, "q_ext_sigma_m");

            let sol = solve_bioheat_transient(&prob, duration_s, dt_s, 10, |r, _t| match q_sigma {
                Some(sig) if sig > 0.0 => q_ext_val * (-(r * r) / (2.0 * sig * sig)).exp(),
                _ => q_ext_val,
            });
            let peak_t_k = sol.final_temp_k.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let peak_cem43 = sol.cem43_min.iter().copied().fold(0.0_f64, f64::max);
            let analytical_center_k = match (geom, inner_bc, outer_bc, q_sigma) {
                (TissueGeometry::Cylindrical, _, BioheatBc::Dirichlet(tw), None) => {
                    Some(steady_cylindrical_analytical(0.0, radius_m, &mat, q_ext_val, tw))
                }
                (TissueGeometry::Spherical, _, BioheatBc::Dirichlet(tw), None) => {
                    Some(steady_spherical_analytical(0.0, radius_m, &mat, q_ext_val, tw))
                }
                (TissueGeometry::Planar, BioheatBc::Dirichlet(t0), BioheatBc::Dirichlet(tl), None) => {
                    Some(steady_planar_analytical(0.5 * radius_m, radius_m, &mat, q_ext_val, t0, tl))
                }
                _ => None,
            };
            let out = json!({
                "mode": "bioheat_cem43",
                "geometry": geom,
                "radius_m": radius_m,
                "n_cells": n_cells,
                "duration_s": duration_s,
                "pennes_lambda_1_m": mat.lambda(),
                "peak_final_temp_k": peak_t_k,
                "peak_final_temp_c": peak_t_k - 273.15,
                "center_final_temp_k": sol.final_temp_k.first().copied().unwrap_or(f64::NAN),
                "outer_final_temp_k": sol.final_temp_k.last().copied().unwrap_or(f64::NAN),
                "analytical_steady_ref_k": analytical_center_k,
                "peak_cem43_min": peak_cem43,
                "ablation_threshold_240_min_reached": peak_cem43 >= 240.0,
                "coords_m": sol.coords_m,
                "final_temp_k": sol.final_temp_k,
                "cem43_min": sol.cem43_min,
                "note": VV_DISCLAIMER,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "bioreactor" | "fermenter" => {
            let mut spec = BioreactorSpec::default();
            if let Some(imp) = s_opt(a, "impeller") {
                spec.impeller = match norm(imp).as_str() {
                    "pitchedblade" | "pitchedblade45" | "pbt" => ImpellerType::PitchedBlade45,
                    "hydrofoil" | "marine" | "marinehydrofoil" => ImpellerType::MarineHydrofoil,
                    _ => ImpellerType::Rushton6Blade,
                };
            }
            if let Some(co) = s_opt(a, "coalescence") {
                spec.coalescence = match norm(co).as_str() {
                    "coalescing" | "water" => MediaCoalescence::Coalescing,
                    _ => MediaCoalescence::NonCoalescing,
                };
            }
            if let Some(v) = f_opt(a, "tank_diameter_m") {
                spec.tank_diameter_m = v;
            }
            if let Some(v) = f_opt(a, "impeller_diameter_m") {
                spec.impeller_diameter_m = v;
            }
            if let Some(v) = f_opt(a, "liquid_height_m") {
                spec.liquid_height_m = v;
            }
            if let Some(v) = f_opt(a, "speed_rpm").or_else(|| f_opt(a, "rpm")) {
                spec.speed_rpm = v;
            }
            if let Some(v) = f_opt(a, "density_kg_m3").or_else(|| f_opt(a, "density")) {
                spec.density_kg_m3 = v;
            }
            if let Some(v) = f_opt(a, "viscosity_pa_s").or_else(|| f_opt(a, "viscosity")) {
                spec.viscosity_pa_s = v;
            }
            if let Some(v) = f_opt(a, "gas_flow_m3_s") {
                spec.gas_flow_m3_s = v;
            }
            if let Some(v) = f_opt(a, "metabolic_heat_w") {
                spec.metabolic_heat_w = v;
            }
            if let Some(v) = f_opt(a, "our_kg_m3_s") {
                spec.our_kg_m3_s = v;
            }
            if let Some(v) = f_opt(a, "jacket_ua_w_k") {
                spec.jacket_ua_w_k = v;
            }
            if let Some(v) = f_opt(a, "jacket_t_in_k") {
                spec.jacket_t_in_k = v;
            }
            if let Some(v) = f_opt(a, "jacket_mdot_kg_s") {
                spec.jacket_mdot_kg_s = v;
            }

            let hydro = evaluate_bioreactor_steady(&spec);
            let t_broth0 = f_opt(a, "t_broth0_k").unwrap_or(310.15);
            let t_jacket0 = f_opt(a, "t_jacket0_k").unwrap_or(spec.jacket_t_in_k);
            let co2_0 = f_opt(a, "c_o2_0_kg_m3").unwrap_or(0.8 * spec.c_o2_sat_kg_m3);
            let duration_s = f_opt(a, "duration_s").unwrap_or(1800.0).max(1.0);
            let dt_s = f_opt(a, "dt_s").unwrap_or(10.0).max(0.1);
            let trace = simulate_bioreactor_cht(&spec, t_broth0, t_jacket0, co2_0, duration_s, dt_s);
            let stride = (trace.len() / 25).max(1);
            let sampled: Vec<_> = trace.iter().step_by(stride).copied().collect();
            let out = json!({
                "mode": "bioreactor",
                "spec": spec,
                "hydrodynamics": hydro,
                "cht_final": trace.last(),
                "cht_trace": sampled,
                "note": VV_DISCLAIMER,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "dep" | "dielectrophoresis" => {
            let mut med = DepMedium::default();
            if let Some(v) = f_opt(a, "medium_rel_perm") {
                med.rel_perm = v;
            }
            if let Some(v) = f_opt(a, "medium_sigma_s_m") {
                med.sigma_s_m = v;
            }
            if let Some(v) = f_opt(a, "medium_viscosity_pa_s") {
                med.viscosity_pa_s = v;
            }
            if let Some(v) = f_opt(a, "medium_density_kg_m3") {
                med.density_kg_m3 = v;
            }

            let particle = match norm(s_opt(a, "particle_type").unwrap_or("single_shell")).as_str() {
                "homogeneous" | "bead" | "polystyrene" => DepParticle::Homogeneous {
                    radius_m: f_opt(a, "radius_m").unwrap_or(5.0e-6),
                    rel_perm: f_opt(a, "particle_rel_perm").unwrap_or(2.55),
                    sigma_s_m: f_opt(a, "particle_sigma_s_m").unwrap_or(1.0e-4),
                    density_kg_m3: f_opt(a, "particle_density_kg_m3").unwrap_or(1050.0),
                },
                _ => DepParticle::SingleShell {
                    radius_m: f_opt(a, "radius_m").unwrap_or(7.5e-6),
                    membrane_thickness_m: f_opt(a, "membrane_thickness_m").unwrap_or(7.0e-9),
                    cyt_rel_perm: f_opt(a, "cyt_rel_perm").unwrap_or(60.0),
                    cyt_sigma_s_m: f_opt(a, "cyt_sigma_s_m").unwrap_or(0.50),
                    mem_rel_perm: f_opt(a, "mem_rel_perm").unwrap_or(8.0),
                    mem_sigma_s_m: f_opt(a, "mem_sigma_s_m").unwrap_or(1.0e-6),
                    density_kg_m3: f_opt(a, "particle_density_kg_m3").unwrap_or(1080.0),
                },
            };

            let f_min = f_opt(a, "f_min_hz").unwrap_or(1.0e3).max(1.0);
            let f_max = f_opt(a, "f_max_hz").unwrap_or(1.0e8).max(f_min * 10.0);
            let n_freq = 41usize;
            let log_span = (f_max / f_min).ln();
            let mut spectrum = Vec::with_capacity(n_freq);
            for k in 0..n_freq {
                let f = f_min * (log_span * k as f64 / (n_freq - 1) as f64).exp();
                let cm = clausius_mossotti(&particle, &med, f);
                spectrum.push(json!({"freq_hz": f, "re_f_cm": cm.re, "im_f_cm": cm.im}));
            }
            let crossovers = crossover_frequencies_hz(&particle, &med, f_min, f_max);
            let f_op = f_opt(a, "freq_hz").unwrap_or_else(|| crossovers.first().map(|&fc| 5.0 * fc).unwrap_or(1.0e6));
            let grad_e2 = arg(a, "grad_e2")
                .and_then(params::vec3_of)
                .or_else(|| arg(a, "params").and_then(|p| p.get("grad_e2")).and_then(params::vec3_of))
                .unwrap_or([0.0, 1.0e14, 0.0]);
            let flow_vel = arg(a, "flow_vel_mps")
                .and_then(params::vec3_of)
                .or_else(|| arg(a, "params").and_then(|p| p.get("flow_vel_mps")).and_then(params::vec3_of))
                .unwrap_or([1.0e-3, 0.0, 0.0]);
            let pos0 = arg(a, "pos0_m")
                .and_then(params::vec3_of)
                .or_else(|| arg(a, "params").and_then(|p| p.get("pos0_m")).and_then(params::vec3_of))
                .unwrap_or([0.0, 0.0, 0.0]);
            let f_dep_op = dep_force(&particle, &med, f_op, grad_e2);
            let cm_op = clausius_mossotti(&particle, &med, f_op);
            let dur = f_opt(a, "duration_s").unwrap_or(0.5).max(1e-4);
            let dt = f_opt(a, "dt_s").unwrap_or(dur / 200.0).max(1e-6);
            let traj = simulate_dep_trajectory(&particle, &med, f_op, pos0, flow_vel, [0.0; 3], dur, dt, |_| flow_vel, |_| grad_e2);
            let stride = (traj.len() / 25).max(1);
            let sampled: Vec<_> = traj.iter().step_by(stride).copied().collect();

            let out = json!({
                "mode": "dep",
                "medium": med,
                "particle": particle,
                "crossover_frequencies_hz": crossovers,
                "operating_freq_hz": f_op,
                "re_f_cm_at_freq": cm_op.re,
                "im_f_cm_at_freq": cm_op.im,
                "dep_regime": if cm_op.re >= 0.0 { "pDEP (positive)" } else { "nDEP (negative)" },
                "dep_force_n": f_dep_op,
                "final_state": traj.last(),
                "trajectory": sampled,
                "clausius_mossotti_spectrum": spectrum,
                "note": VV_DISCLAIMER,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        other => Err(format!("unknown biomed_analysis mode '{other}'; valid: bioheat_cem43, bioreactor, dep")),
    }
}

fn parse_jc_material(a: &Json) -> Result<JohnsonCookParams, String> {
    let mut mat = match arg(a, "material").and_then(|v| v.as_str()).or_else(|| s_opt(a, "material")) {
        None => JohnsonCookParams::al_6061_t6(),
        Some(s) => match norm(s).as_str() {
            "ofhccopper" | "copper" | "cu" => JohnsonCookParams::ofhc_copper(),
            "al6061t6" | "al6061" | "aluminum" | "aluminium" => JohnsonCookParams::al_6061_t6(),
            "steel4340" | "aisi4340" | "4340" | "steel" => JohnsonCookParams::steel_4340(),
            other => {
                return Err(format!(
                    "unknown Johnson-Cook material preset '{other}'; use ofhc_copper, al_6061_t6, or steel_4340"
                ));
            }
        },
    };
    if let Some(v) = f_opt(a, "e_pa") {
        mat.e_pa = v;
    }
    if let Some(v) = f_opt(a, "nu") {
        mat.nu = v;
    }
    if let Some(v) = f_opt(a, "rho_kg_m3").or_else(|| f_opt(a, "rho")) {
        mat.rho_kg_m3 = v;
    }
    if let Some(v) = f_opt(a, "cp_j_kg_k").or_else(|| f_opt(a, "cp")) {
        mat.cp_j_kg_k = v;
    }
    if let Some(v) = f_opt(a, "beta_tq") {
        mat.beta_tq = v;
    }
    if let Some(v) = f_opt(a, "a_pa") {
        mat.a_pa = v;
    }
    if let Some(v) = f_opt(a, "b_pa") {
        mat.b_pa = v;
    }
    if let Some(v) = f_opt(a, "n") {
        mat.n = v;
    }
    if let Some(v) = f_opt(a, "c") {
        mat.c = v;
    }
    if let Some(v) = f_opt(a, "m") {
        mat.m = v;
    }
    if let Some(v) = f_opt(a, "t_ref_k") {
        mat.t_ref_k = v;
    }
    if let Some(v) = f_opt(a, "t_melt_k") {
        mat.t_melt_k = v;
    }
    Ok(mat)
}

fn handle_impact_analysis(a: &Json) -> Result<String, String> {
    let mode = norm(s_opt(a, "mode").or_else(|| s_opt(a, "sub_mode")).unwrap_or("johnson_cook"));
    match mode.as_str() {
        "johnsoncook" | "jc" | "viscoplastic" => {
            let mat = parse_jc_material(a)?;
            let max_strain = f_opt(a, "max_strain").unwrap_or(0.5);
            let strain_rate = f_opt(a, "strain_rate").unwrap_or(1000.0);
            let n_steps = u_opt(a, "n_steps").unwrap_or(200).clamp(10, 5000);
            let adiabatic = b_opt(a, "adiabatic").unwrap_or(true);

            let trace = simulate_adiabatic_uniaxial_jc(&mat, max_strain, strain_rate, n_steps, adiabatic);
            let iso = simulate_adiabatic_uniaxial_jc(&mat, max_strain, strain_rate, n_steps, false);

            let peak_stress_pa = trace.stress_pa.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let final_stress_pa = trace.stress_pa.last().copied().unwrap_or(0.0);
            let final_iso_pa = iso.stress_pa.last().copied().unwrap_or(0.0);
            let final_temp_k = trace.temp_k.last().copied().unwrap_or(mat.t_ref_k);
            let final_damage = trace.damage.last().copied().unwrap_or(0.0);
            let stride = (trace.strain.len() / 25).max(1);
            let curve: Vec<Json> = (0..trace.strain.len())
                .step_by(stride)
                .map(|i| {
                    json!({
                        "strain": trace.strain[i],
                        "plastic_strain": trace.plastic_strain[i],
                        "stress_pa": trace.stress_pa[i],
                        "temp_k": trace.temp_k[i],
                        "damage": trace.damage[i],
                    })
                })
                .collect();

            let mut out = Map::new();
            out.insert("mode".into(), json!("johnson_cook"));
            out.insert("material".into(), json!(mat.name));
            out.insert("adiabatic".into(), json!(adiabatic));
            out.insert("max_strain".into(), json!(max_strain));
            out.insert("strain_rate_1_s".into(), json!(strain_rate));
            out.insert("peak_stress_pa".into(), json!(peak_stress_pa));
            out.insert("final_stress_pa".into(), json!(final_stress_pa));
            out.insert("isothermal_final_stress_pa".into(), json!(final_iso_pa));
            out.insert("thermal_softening_pa".into(), json!(final_iso_pa.abs() - final_stress_pa.abs()));
            out.insert("final_plastic_strain".into(), json!(trace.plastic_strain.last().copied().unwrap_or(0.0)));
            out.insert("final_temp_k".into(), json!(final_temp_k));
            out.insert("adiabatic_temp_rise_k".into(), json!(final_temp_k - mat.t_ref_k));
            out.insert("final_damage".into(), json!(final_damage));
            out.insert("fractured".into(), json!(final_damage >= 1.0));
            out.insert("curve".into(), json!(curve));

            if let Some(sv) = arg(a, "strain_voigt")
                .or_else(|| arg(a, "params").and_then(|p| p.get("strain_voigt")))
                .and_then(|v| v.as_array())
                && sv.len() == 6
            {
                let mut total_e = [0.0; 6];
                for k in 0..6 {
                    total_e[k] = num_of(&sv[k]).ok_or("strain_voigt entries must be finite numbers")?;
                }
                let mut st3 = JcState3d::new(mat.t_ref_k);
                let dt_s = (max_strain.abs() / strain_rate.abs().max(1e-9)) / n_steps as f64;
                let de = total_e.map(|v| v / n_steps as f64);
                for _ in 0..n_steps {
                    step_jc_3d(&mat, &mut st3, de, dt_s, adiabatic);
                }
                out.insert(
                    "state_3d".into(),
                    json!({
                        "stress_voigt_pa": st3.stress_pa,
                        "eq_plastic_strain": st3.eq_plastic_strain,
                        "temp_k": st3.temp_k,
                        "damage": st3.damage,
                        "fractured": st3.fractured,
                    }),
                );
            }
            out.insert("note".into(), json!(VV_DISCLAIMER));
            serde_json::to_string_pretty(&Json::Object(out)).map_err(|e| e.to_string())
        }
        "tubecrush" | "crush" | "abramowiczjones" => {
            let mut cfg = CrashSledConfig::default();
            cfg.material = parse_jc_material(a)?;
            let length_m = f_opt(a, "length_m").unwrap_or(0.400).max(0.02);
            let thickness_m = f_opt(a, "thickness_m").unwrap_or(0.0025).max(1e-4);
            let section = norm(s_opt(a, "section").unwrap_or("square"));
            cfg.geometry = match section.as_str() {
                "circular" | "circle" | "round" | "cylinder" => CrashTubeGeometry::Circular {
                    diameter_m: f_opt(a, "diameter_m").unwrap_or(0.080).max(0.005),
                    thickness_m,
                    length_m,
                },
                _ => CrashTubeGeometry::SquareBox {
                    side_c_m: f_opt(a, "side_c_m").unwrap_or(0.080).max(0.005),
                    thickness_m,
                    length_m,
                },
            };
            if let Some(v) = f_opt(a, "sled_mass_kg") {
                cfg.sled_mass_kg = v;
            }
            if let Some(v) = f_opt(a, "impact_velocity_m_s") {
                cfg.impact_velocity_m_s = v;
            }
            if let Some(v) = f_opt(a, "trigger_peak_ratio") {
                cfg.trigger_peak_ratio = v;
            }
            if let Some(v) = f_opt(a, "fold_wavelength_m") {
                cfg.fold_wavelength_m = v;
            }
            let dt_s = f_opt(a, "dt_s").unwrap_or(5.0e-5).max(1e-6);
            let res = simulate_crash_tube_impact(&cfg, dt_s)?;
            let sigma_0 =
                0.5 * (cfg.material.a_pa + cfg.material.flow_stress(0.25, cfg.material.eps_dot_0, cfg.material.t_ref_k));
            let analytical_pm_n = match cfg.geometry {
                CrashTubeGeometry::SquareBox { side_c_m, thickness_m, .. } => {
                    abramowicz_jones_square_mean_force(sigma_0, side_c_m, thickness_m)
                }
                CrashTubeGeometry::Circular { diameter_m, thickness_m, .. } => {
                    circular_tube_mean_force(sigma_0, diameter_m, thickness_m)
                }
            };
            let peak_g = res.deceleration_g.iter().copied().fold(0.0_f64, f64::max);
            let stride = (res.time_s.len() / 25).max(1);
            let trace: Vec<Json> = (0..res.time_s.len())
                .step_by(stride)
                .map(|i| {
                    json!({
                        "time_s": res.time_s[i],
                        "crush_stroke_m": res.crush_stroke_m[i],
                        "velocity_m_s": res.velocity_m_s[i],
                        "crush_force_n": res.crush_force_n[i],
                        "deceleration_g": res.deceleration_g[i],
                    })
                })
                .collect();

            let out = json!({
                "mode": "tube_crush",
                "material": cfg.material.name,
                "section": if matches!(cfg.geometry, CrashTubeGeometry::Circular { .. }) { "circular" } else { "square" },
                "static_mean_force_n": res.static_mean_force_n,
                "abramowicz_jones_mean_force_n": analytical_pm_n,
                "dynamic_mean_force_n": res.dynamic_mean_force_n,
                "peak_force_n": res.peak_force_n,
                "peak_to_mean_ratio": res.peak_to_mean_ratio,
                "peak_deceleration_g": peak_g,
                "max_crush_stroke_m": res.max_crush_stroke_m,
                "stroke_efficiency": res.stroke_efficiency,
                "sea_j_per_kg": res.sea_j_per_kg,
                "initial_ke_j": res.initial_ke_j,
                "final_ke_j": res.final_ke_j,
                "absorbed_energy_j": res.absorbed_energy_j,
                "energy_balance_rel_err": res.energy_balance_rel_err,
                "trace": trace,
                "note": VV_DISCLAIMER,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "tayloranvil" | "taylor" => {
            let mut cfg = TaylorImpactConfig::default();
            if arg(a, "material").is_some() || s_opt(a, "material").is_some() {
                cfg.material = parse_jc_material(a)?;
            }
            if let Some(v) = f_opt(a, "length_0_m") {
                cfg.length_0_m = v;
            }
            if let Some(v) = f_opt(a, "diameter_0_m") {
                cfg.diameter_0_m = v;
            }
            if let Some(v) = f_opt(a, "impact_velocity_m_s") {
                cfg.impact_velocity_m_s = v;
            }
            if let Some(v) = f_opt(a, "wilkins_h_frac") {
                cfg.wilkins_h_frac = v;
            }
            if let Some(v) = f_opt(a, "cal_plastic_strain") {
                cfg.cal_plastic_strain = v;
            }
            let n_steps = u_opt(a, "n_steps").unwrap_or(2000).clamp(200, 50_000);
            let res = simulate_taylor_anvil_impact(&cfg, n_steps);
            let out = json!({
                "mode": "taylor_anvil",
                "material": cfg.material.name,
                "length_0_m": cfg.length_0_m,
                "diameter_0_m": cfg.diameter_0_m,
                "impact_velocity_m_s": cfg.impact_velocity_m_s,
                "dynamic_flow_stress_pa": res.dynamic_flow_stress_pa,
                "final_length_m": res.final_length_m,
                "length_ratio_lf_l0": res.length_ratio_lf_l0,
                "wilkins_length_ratio_lf_l0": res.wilkins_length_ratio_lf_l0,
                "undeformed_rear_ratio": res.undeformed_rear_ratio,
                "mushroom_diameter_ratio": res.mushroom_diameter_ratio,
                "stop_time_s": res.stop_time_s,
                "kinetic_energy_j": res.kinetic_energy_j,
                "plastic_work_j": res.plastic_work_j,
                "energy_balance_rel_err": res.energy_balance_rel_err,
                "note": VV_DISCLAIMER,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        other => Err(format!("unknown impact_analysis mode '{other}'; valid: johnson_cook, tube_crush, taylor_anvil")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Project;
    use crate::run::{ChannelMeta, empty_result};

    fn run_post(project: &mut Project, results: &mut Vec<CaseResult>, args: Json) -> Json {
        let mut path = None;
        let mut results_name = String::new();
        let mut opt_result = None;
        let mut mc_result = None;
        let mut surrogates = BTreeMap::new();
        let mut design_log = Vec::new();
        let ctx = Ctx::new(
            project,
            &mut path,
            results,
            &mut results_name,
            &mut opt_result,
            &mut mc_result,
            &mut surrogates,
            &mut design_log,
        );
        let raw = post_structural(&ctx, &args).expect("post_structural call succeeded");
        serde_json::from_str(&raw).expect("valid JSON response")
    }

    #[test]
    fn mcp_stop_optics_analytical_thermal_soak() {
        let mut proj = Project::default();
        let mut results = Vec::new();
        let out = run_post(
            &mut proj,
            &mut results,
            json!({
                "action": "stop_optics",
                "prescription": "lidar_singlet",
                "temp_delta_k": 40.0,
                "housing_cte": 23.1e-6,
                "target_freq_cpmm": [50.0, 100.0]
            }),
        );
        assert_eq!(out["mode"], "analytical_thermal_stop");
        let wfe_nom = out["nominal_rms_wfe_waves"].as_f64().unwrap();
        let wfe_def = out["deformed_rms_wfe_waves"].as_f64().unwrap();
        let wfe_ath = out["athermalized_rms_wfe_waves"].as_f64().unwrap();
        assert!(wfe_nom < 1e-3);
        assert!(wfe_def > 0.05);
        assert!(wfe_ath < wfe_def);
        assert!(out["athermalization_defocus_shift_m"].as_f64().unwrap().abs() > 1e-6);
    }

    #[test]
    fn mcp_gear_nvh_explicit_pair() {
        let mut proj = Project::default();
        let mut results = Vec::new();
        let out = run_post(
            &mut proj,
            &mut results,
            json!({
                "action": "gear_nvh",
                "z1": 20,
                "z2": 60,
                "module_m": 0.003,
                "helix_angle_deg": 15.0,
                "face_width_m": 0.028,
                "rpm": 3000.0,
                "torque_nm": 150.0
            }),
        );
        assert_eq!(out["pair_count"], 1);
        let p = &out["pairs"][0];
        assert!((p["gmf_1x_hz"].as_f64().unwrap() - 1000.0).abs() < 1e-6);
        assert!(p["ppte_m"].as_f64().unwrap() > 0.0);
        assert!(p["overall_whine_spl_dba"].as_f64().unwrap().is_finite());
    }

    #[test]
    fn mcp_biomed_all_three_modes() {
        let mut proj = Project::default();
        let mut results = Vec::new();

        // 1) CaseResult temperature channel -> Sapareto-Dewey CEM43: 10 min at 43 °C => exactly 10.0 min
        let mut r = empty_result(&proj, 0);
        r.time = vec![0.0, 300.0, 600.0];
        r.channels = vec![ChannelMeta { comp: "TumorProbe".into(), name: "Temperature".into(), unit: "K".into() }];
        r.data = vec![vec![316.15, 316.15, 316.15]];
        results.push(r);
        let cem = run_post(
            &mut proj,
            &mut results,
            json!({"action": "biomed_analysis", "mode": "bioheat_cem43", "case": 0, "channel": "TumorProbe"}),
        );
        assert!((cem["cem43_min"].as_f64().unwrap() - 10.0).abs() < 1e-6);

        // 2) Bioreactor steady + CHT
        let bio = run_post(
            &mut proj,
            &mut results,
            json!({"action": "biomed_analysis", "mode": "bioreactor", "speed_rpm": 200.0}),
        );
        assert!(bio["hydrodynamics"]["k_l_a_1_s"].as_f64().unwrap() > 0.0);
        assert!(bio["hydrodynamics"]["mixing_time_95_s"].as_f64().unwrap() > 0.0);

        // 3) DEP Clausius-Mossotti + cell trajectory
        let dep = run_post(&mut proj, &mut results, json!({"action": "biomed_analysis", "mode": "dep"}));
        assert!(!dep["crossover_frequencies_hz"].as_array().unwrap().is_empty());
        assert!(dep["clausius_mossotti_spectrum"].as_array().unwrap().len() >= 20);
    }

    #[test]
    fn mcp_impact_all_three_modes() {
        let mut proj = Project::default();
        let mut results = Vec::new();

        let jc = run_post(
            &mut proj,
            &mut results,
            json!({"action": "impact_analysis", "mode": "johnson_cook", "material": "ofhc_copper", "max_strain": 0.4, "strain_rate": 1000.0}),
        );
        assert!(jc["adiabatic_temp_rise_k"].as_f64().unwrap() > 10.0);
        assert!(jc["thermal_softening_pa"].as_f64().unwrap() > 0.0);

        let cr = run_post(
            &mut proj,
            &mut results,
            json!({"action": "impact_analysis", "mode": "tube_crush", "material": "al_6061_t6", "section": "square"}),
        );
        assert!(cr["abramowicz_jones_mean_force_n"].as_f64().unwrap() > 1.0e4);
        assert!(cr["energy_balance_rel_err"].as_f64().unwrap() < 0.02);

        let ta = run_post(
            &mut proj,
            &mut results,
            json!({"action": "impact_analysis", "mode": "taylor_anvil", "material": "ofhc_copper", "impact_velocity_m_s": 150.0}),
        );
        let lf = ta["length_ratio_lf_l0"].as_f64().unwrap();
        assert!(lf > 0.5 && lf < 0.99);
        assert!(ta["mushroom_diameter_ratio"].as_f64().unwrap() > 1.05);
    }
}
