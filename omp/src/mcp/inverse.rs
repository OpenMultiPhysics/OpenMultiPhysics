//! Inverse problem analysis MCP tools: `define_inverse`, `run_inverse`, and `apply_inverse`.
//!
//! Configures `Project::inverse` ([`InverseSetup`]), runs [`solve_inverse`] outside `acc.edit`
//! (following the `run_optimization` concurrency pattern in `opt.rs` with wall-time and evaluation
//! caps), caches the latest [`InverseResult`] per session in `omp_core::ops::Extensions`, and
//! applies recovered boundary conditions, initial conditions, source terms, material properties,
//! or parameters back into the open model via [`InverseResult::apply_to_project`].

use super::params::{bool_of, num_of};
use super::tools::{Access, Ctx, Effect, ToolEntry, arg, b_arg, f_arg, s_arg, u_arg};
use crate::model::{Project, WorkflowKind};
use crate::opt::calibrate::{MEASURED_TABLE_PREFIX, daq_from_tables};
use crate::opt::inverse::{
    BcKind, BoundarySide, EstimatedUnknown, IdentifiabilityReport, InverseKnownBc, InverseMethod, InverseMsg,
    InversePdeSpec, InverseResult, InverseSensor, InverseSettings, InverseSetup, InverseUnknown, RegularizationConfig,
    SensorFit, SensorTarget, UnknownRole, UnknownTarget, sensors_from_daq, solve_inverse, validate_inverse_setup,
};
use crate::opt::schema::DesignLogEntry;
use crate::run::wall_clock;
use serde_json::{Value as Json, json};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

const HARD_CAP_INVERSE_EVALS: usize = 2000;
const HARD_CAP_WALL_S: f64 = 300.0;
const MAX_JSON_OUT: usize = 13_000;
const MAX_PROFILE_JSON_PTS: usize = 24;

type InverseResultSlot = Mutex<Option<InverseResult>>;

/// Per-session cached latest [`InverseResult`] behind `acc`.
fn inverse_slot_access(acc: &dyn Access) -> Arc<InverseResultSlot> {
    omp_core::ops::extensions_of(acc).get::<InverseResultSlot>()
}

/// Per-session cached latest [`InverseResult`] inside `acc.edit`.
fn inverse_slot_ctx(c: &Ctx<'_>) -> Arc<InverseResultSlot> {
    c.extensions().get::<InverseResultSlot>()
}

/// Tool registrations contributed to [`super::tools::tool_defs`].
pub(super) fn entries() -> Vec<ToolEntry> {
    use Effect::*;
    vec![
        ToolEntry::edit_ctx(
            "define_inverse",
            Edits,
            "Configure or update the Inverse Problem Analysis setup (project.inverse) to estimate unknown boundary conditions, initial conditions, source terms, material properties, or model parameters from noisy sparse sensor measurements. Supports project channels, 2D PDE field probes, standalone spatial/space-time PDE coordinates, and DAQ/table import (from_meas_tables=true or daq_path). Validates the setup with validate_inverse_setup and sets project.workflow = Inverse.",
            crate::mcp_tool_args! {
                sensors: array(object) => "sensor observations: [{name?, target? | channel? | coords? | x?, y?, comp?, times?, values (or value), noise_std?, weight?, unit?}]",
                from_meas_tables: boolean => "load sensors from 1D project tables named '<table_prefix><channel>' (default prefix 'meas_') via daq_from_tables + sensors_from_daq (default false)",
                table_prefix: string => "project table prefix when from_meas_tables=true (default 'meas_')",
                daq_path: string => "optional measurement file path (.tdms/.mf4/.h5/.csv) to import sensors via sensors_from_daq",
                channel_map: array => "optional [(measured, model)] or [{measured, model}] mapping when using from_meas_tables or daq_path (default: map each channel name to itself)",
                default_noise: number => "default sensor noise standard deviation when importing from tables/DAQ (default 1e-2)",
                max_points: integer => "max decimated samples per imported sensor channel (default 200)",
                unknowns: array(object) => "unknowns to infer: [{name?, role?: 'boundary_condition'|'initial_condition'|'source_term'|'material_property'|'parameter', target? | param? | comp?, attr? | side?, bc_kind?, n_knots?, domain? | coeff?, lo, hi, initial?, prior_mean?, prior_std?, unit?}]",
                known_bcs: array(object) => "optional known BCs/ICs for standalone PINN/PINO PDE inverse problems: [{side?, bc_kind?, value?, robin_h?, is_initial?, profile?: [[s, v], ...]}]",
                pde: any => "optional governing PDE spec for standalone PINN/PINO/oscillator problems: {type: 'steady_heat_1d'|'transient_heat_1d'|'burgers_1d'|'wave_1d'|'poisson_2d'|'darcy_2d'|'damped_oscillator', ...} (or null/'none' to clear)",
                regularization: object => "optional regularization: {lambda_l2?, lambda_h1?, use_prior?, discrepancy_check?}",
                settings: object => "optional solver settings: {method?: 'auto'|'pinn'|'pino'|'adjoint'|'map_gauss_newton'|'es_mda', max_evals?, pinn_hidden?, pinn_epochs?, pinn_lbfgs_iters?, pinn_collocation?, pino_rom_path?, pino_grid_n?, pino_modes?, pino_width?, pino_epochs?, pino_tto?, esmda_ensemble?, esmda_steps?, seed?, max_wall_s?}",
                create_missing_params: boolean => "create missing CaseParams referenced by CaseParam unknowns (default true)",
                replace: boolean => "replace the entire project.inverse setup instead of merging provided fields (default false)",
            },
            define_inverse,
        ),
        ToolEntry::direct(
            "run_inverse",
            Runs,
            "Run the configured Inverse Problem Analysis (project.inverse; call define_inverse first) using Auto, PINN, PINO, discrete Adjoint MAP, regularized MAP Gauss-Newton (Levenberg-Marquardt), or ES-MDA (wall-time cap <= 300 s). Caches the result in the session for apply_inverse and returns bounded compact JSON with recovered estimates (value, std_err, 95% CI, profile summary), sensor fits (RMSE, NRMSE, R2), Morozov chi2_reduced, PDE residual RMSE, SVD identifiability diagnostics, and the V&V disclaimer.",
            crate::mcp_tool_args! {
                method: enum ["auto", "pinn", "pino", "adjoint", "map_gauss_newton", "es_mda"] => "optional solver method override",
                max_evals: integer => "maximum forward model evaluations (1..=2000)",
                max_wall_s: number => "wall-time cap [s] (<= 300)",
                pino_rom_path: string => "optional path to a pre-trained PINO .omprom file (from save_rom)",
                pino_tto: boolean => "enable single-instance test-time optimization during PINO inversion",
                pinn_epochs: integer => "optional PINN AdamW epochs override",
                pinn_lbfgs_iters: integer => "optional PINN L-BFGS-B iterations override",
                esmda_ensemble: integer => "optional ES-MDA ensemble size override (>= 4)",
                esmda_steps: integer => "optional ES-MDA assimilation steps override (>= 1)",
                seed: integer => "deterministic RNG seed override",
            },
            run_inverse,
        )
        .with_trace_run(),
        ToolEntry::edit_ctx(
            "apply_inverse",
            Edits,
            "Apply the latest cached run_inverse estimates (or explicit 'estimates') back into the open model (case parameters, component attributes, or pde_field_2d boundary/initial expressions) via InverseResult::apply_to_project. Refuses when no cached inverse result exists and no explicit estimates are given. Confirm applied BCs/ICs/parameters with validate_model and run_study.",
            crate::mcp_tool_args! {
                estimates: array(object) => "optional explicit estimates [{name, value, unit?, target?, profile_coords?, profile_values?}] instead of the cached run_inverse result",
            },
            apply_inverse,
        ),
    ]
}

// ---------------------------------------------------------------------------------------------
// JSON budget & parsing helpers
// ---------------------------------------------------------------------------------------------

fn norm_key(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

fn json_bounded(mut val: Json, shrink_keys: &[&str]) -> Result<String, String> {
    let mut s = serde_json::to_string(&val).map_err(|e| e.to_string())?;
    for key in shrink_keys {
        while s.len() > MAX_JSON_OUT {
            let len = val.get(*key).and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
            if len <= 1 {
                if len == 1
                    && let Some(arr) = val.get_mut(*key).and_then(|v| v.as_array_mut())
                {
                    arr.clear();
                    val[format!("{key}_truncated")] = Json::Bool(true);
                    s = serde_json::to_string(&val).map_err(|e| e.to_string())?;
                }
                break;
            }
            if let Some(arr) = val.get_mut(*key).and_then(|v| v.as_array_mut()) {
                arr.truncate(len / 2);
                val[format!("{key}_truncated")] = Json::Bool(true);
            }
            s = serde_json::to_string(&val).map_err(|e| e.to_string())?;
        }
    }
    if s.len() > MAX_JSON_OUT {
        return Err(format!("inverse result JSON exceeds {MAX_JSON_OUT} bytes even after compacting"));
    }
    Ok(s)
}

fn req_str(o: &serde_json::Map<String, Json>, k: &str, ctx: &str) -> Result<String, String> {
    o.get(k)
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("{ctx}: missing non-empty '{k}'"))
}

fn req_num(o: &serde_json::Map<String, Json>, k: &str, ctx: &str) -> Result<f64, String> {
    o.get(k).and_then(num_of).filter(|x| x.is_finite()).ok_or_else(|| format!("{ctx}: '{k}' must be a finite number"))
}

fn opt_num(o: &serde_json::Map<String, Json>, k: &str, ctx: &str) -> Result<Option<f64>, String> {
    match o.get(k).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => {
            num_of(v).filter(|x| x.is_finite()).map(Some).ok_or_else(|| format!("{ctx}: '{k}' must be a finite number"))
        }
    }
}

fn opt_usize(o: &serde_json::Map<String, Json>, k: &str, ctx: &str) -> Result<Option<usize>, String> {
    match opt_num(o, k, ctx)? {
        None => Ok(None),
        Some(x) if x >= 0.0 && x.fract() == 0.0 => Ok(Some(x as usize)),
        Some(_) => Err(format!("{ctx}: '{k}' must be a non-negative integer")),
    }
}

fn num_vec_json(v: &Json, ctx: &str) -> Result<Vec<f64>, String> {
    let arr = v.as_array().ok_or_else(|| format!("{ctx} must be an array of finite numbers"))?;
    arr.iter()
        .enumerate()
        .map(|(i, x)| {
            num_of(x).filter(|f| f.is_finite()).ok_or_else(|| format!("{ctx}[{i}] must be a finite number"))
        })
        .collect()
}

fn parse_domain_tuple(o: &serde_json::Map<String, Json>, key: &str, ctx: &str, default: (f64, f64)) -> Result<(f64, f64), String> {
    let Some(v) = o.get(key).filter(|x| !x.is_null()) else {
        return Ok(default);
    };
    let pair = num_vec_json(v, &format!("{ctx}.{key}"))?;
    if pair.len() != 2 || pair[0] >= pair[1] {
        return Err(format!("{ctx}.{key}: must be [lo, hi] with finite lo < hi"));
    }
    Ok((pair[0], pair[1]))
}

fn parse_unknown_role(s: &str, ctx: &str) -> Result<UnknownRole, String> {
    match norm_key(s).as_str() {
        "boundarycondition" | "bc" | "boundary" => Ok(UnknownRole::BoundaryCondition),
        "initialcondition" | "ic" | "initial" => Ok(UnknownRole::InitialCondition),
        "sourceterm" | "source" => Ok(UnknownRole::SourceTerm),
        "materialproperty" | "material" | "property" => Ok(UnknownRole::MaterialProperty),
        "parameter" | "param" => Ok(UnknownRole::Parameter),
        _ => Err(format!(
            "{ctx}: unknown role '{s}'; expected boundary_condition, initial_condition, source_term, material_property, or parameter"
        )),
    }
}

fn parse_boundary_side(s: &str, ctx: &str) -> Result<BoundarySide, String> {
    match norm_key(s).as_str() {
        "left" | "x0" | "west" => Ok(BoundarySide::Left),
        "right" | "x1" | "east" => Ok(BoundarySide::Right),
        "bottom" | "y0" | "south" => Ok(BoundarySide::Bottom),
        "top" | "y1" | "north" => Ok(BoundarySide::Top),
        "custom" => Ok(BoundarySide::Custom),
        _ => Err(format!("{ctx}: unknown boundary side '{s}'; expected left, right, bottom, top, or custom")),
    }
}

fn parse_bc_kind(s: &str, ctx: &str) -> Result<BcKind, String> {
    match norm_key(s).as_str() {
        "dirichlet" | "value" | "fixed" => Ok(BcKind::Dirichlet),
        "neumann" | "flux" => Ok(BcKind::Neumann),
        "robin" | "convection" | "convective" => Ok(BcKind::Robin),
        _ => Err(format!("{ctx}: unknown bc_kind '{s}'; expected dirichlet, neumann, or robin")),
    }
}

fn parse_sensor_target(o: &serde_json::Map<String, Json>, ctx: &str) -> Result<SensorTarget, String> {
    if let Some(tv) = o.get("target").filter(|v| !v.is_null()) {
        if let Some(ch) = tv.as_str() {
            let trimmed = ch.trim();
            if trimmed.is_empty() {
                return Err(format!("{ctx}.target: channel name must not be empty"));
            }
            return Ok(SensorTarget::Channel { channel: trimmed.to_string() });
        }
        if let Ok(native) = serde_json::from_value::<SensorTarget>(tv.clone()) {
            return Ok(native);
        }
        let to = tv.as_object().ok_or_else(|| format!("{ctx}.target must be a string or object"))?;
        let kind = to.get("type").or_else(|| to.get("kind")).and_then(|v| v.as_str()).map(norm_key);
        return match kind.as_deref() {
            Some("channel") => Ok(SensorTarget::Channel { channel: req_str(to, "channel", &format!("{ctx}.target"))? }),
            Some("pdefieldpoint") | Some("pdefield") | Some("fieldpoint") => Ok(SensorTarget::PdeFieldPoint {
                comp: to.get("comp").and_then(|v| v.as_str()).unwrap_or("").trim().to_string(),
                x: req_num(to, "x", &format!("{ctx}.target"))?,
                y: req_num(to, "y", &format!("{ctx}.target"))?,
            }),
            Some("spatialpoint") | Some("spatial") | Some("point") => {
                let coords = num_vec_json(
                    to.get("coords").ok_or_else(|| format!("{ctx}.target: missing 'coords'"))?,
                    &format!("{ctx}.target.coords"),
                )?;
                let ch = opt_usize(to, "channel", &format!("{ctx}.target"))?.unwrap_or(0);
                Ok(SensorTarget::SpatialPoint { coords, channel: ch })
            }
            Some(other) => Err(format!(
                "{ctx}.target: unknown type '{other}'; expected channel, pde_field_point, or spatial_point"
            )),
            None => {
                if let Some(ch) = to.get("channel").and_then(|v| v.as_str()) {
                    Ok(SensorTarget::Channel { channel: ch.trim().to_string() })
                } else if let Some(cv) = to.get("coords") {
                    let coords = num_vec_json(cv, &format!("{ctx}.target.coords"))?;
                    let ch = opt_usize(to, "channel", &format!("{ctx}.target"))?.unwrap_or(0);
                    Ok(SensorTarget::SpatialPoint { coords, channel: ch })
                } else if to.contains_key("x") && to.contains_key("y") {
                    Ok(SensorTarget::PdeFieldPoint {
                        comp: to.get("comp").and_then(|v| v.as_str()).unwrap_or("").trim().to_string(),
                        x: req_num(to, "x", &format!("{ctx}.target"))?,
                        y: req_num(to, "y", &format!("{ctx}.target"))?,
                    })
                } else {
                    Err(format!(
                        "{ctx}.target: specify type ('channel'|'pde_field_point'|'spatial_point') or channel / coords / (x, y)"
                    ))
                }
            }
        };
    }

    if let Some(ch) = o.get("channel").and_then(|v| v.as_str()) {
        let trimmed = ch.trim();
        if trimmed.is_empty() {
            return Err(format!("{ctx}: 'channel' must not be empty"));
        }
        return Ok(SensorTarget::Channel { channel: trimmed.to_string() });
    }
    if let Some(cv) = o.get("coords").filter(|v| !v.is_null()) {
        let coords = num_vec_json(cv, &format!("{ctx}.coords"))?;
        let ch = opt_usize(o, "out_channel", ctx)?
            .or(opt_usize(o, "field_channel", ctx)?)
            .or(opt_usize(o, "channel", ctx)?)
            .unwrap_or(0);
        return Ok(SensorTarget::SpatialPoint { coords, channel: ch });
    }
    if o.contains_key("x") && o.contains_key("y") {
        return Ok(SensorTarget::PdeFieldPoint {
            comp: o.get("comp").and_then(|v| v.as_str()).unwrap_or("").trim().to_string(),
            x: req_num(o, "x", ctx)?,
            y: req_num(o, "y", ctx)?,
        });
    }
    Err(format!(
        "{ctx}: specify sensor target via 'target', 'channel' (model channel), 'coords' (standalone PDE), or 'x'+'y' (pde_field_2d probe)"
    ))
}

fn parse_sensors(v: &Json) -> Result<Vec<InverseSensor>, String> {
    let arr = v.as_array().ok_or("'sensors' must be an array")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let ctx = format!("sensors[{i}]");
        let o = item.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
        let target = parse_sensor_target(o, &ctx)?;
        let default_name = match &target {
            SensorTarget::Channel { channel } => channel.clone(),
            _ => format!("sensor_{i}"),
        };
        let name = o
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or(default_name);
        let values = if let Some(vv) = o.get("values").filter(|x| !x.is_null()) {
            num_vec_json(vv, &format!("{ctx}.values"))?
        } else if let Some(sv) = opt_num(o, "value", &ctx)? {
            vec![sv]
        } else {
            return Err(format!("{ctx}: missing 'values' array (or scalar 'value')"));
        };
        let times = if let Some(tv) = o.get("times").filter(|x| !x.is_null()) {
            num_vec_json(tv, &format!("{ctx}.times"))?
        } else if let Some(st) = opt_num(o, "time", &ctx)? {
            vec![st]
        } else {
            Vec::new()
        };
        let noise_std = opt_num(o, "noise_std", &ctx)?.unwrap_or(1e-2);
        let weight = opt_num(o, "weight", &ctx)?.unwrap_or(1.0);
        let unit = o.get("unit").and_then(|u| u.as_str()).unwrap_or("").trim().to_string();
        out.push(InverseSensor { name, target, times, values, noise_std, weight, unit });
    }
    Ok(out)
}

fn parse_unknown_target_from_obj(o: &serde_json::Map<String, Json>, fallback_name: Option<&str>, ctx: &str) -> Result<UnknownTarget, String> {
    let kind = o.get("type").or_else(|| o.get("kind")).and_then(|v| v.as_str()).map(norm_key);
    match kind.as_deref() {
        Some("caseparam") | Some("param") => {
            let p = o
                .get("param")
                .or_else(|| o.get("name"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or(fallback_name)
                .ok_or_else(|| format!("{ctx}: case_param target requires 'param'"))?;
            Ok(UnknownTarget::CaseParam(p.to_string()))
        }
        Some("componentattr") | Some("attr") | Some("component") => Ok(UnknownTarget::ComponentAttr {
            comp: req_str(o, "comp", ctx)?,
            attr: req_str(o, "attr", ctx)?,
        }),
        Some("boundaryprofile") | Some("boundary") | Some("bc") => {
            let side = match o.get("side").and_then(|v| v.as_str()) {
                Some(s) => parse_boundary_side(s, ctx)?,
                None => return Err(format!("{ctx}: boundary_profile target requires 'side' (left|right|bottom|top|custom)")),
            };
            let bc_kind = match o.get("bc_kind").and_then(|v| v.as_str()) {
                Some(s) => parse_bc_kind(s, ctx)?,
                None => BcKind::Dirichlet,
            };
            let n_knots = opt_usize(o, "n_knots", ctx)?.unwrap_or(2);
            let domain = parse_domain_tuple(o, "domain", ctx, (0.0, 1.0))?;
            Ok(UnknownTarget::BoundaryProfile { side, bc_kind, n_knots, domain })
        }
        Some("initialprofile") | Some("initial") | Some("ic") => {
            let n_knots = opt_usize(o, "n_knots", ctx)?.unwrap_or(4);
            let domain = parse_domain_tuple(o, "domain", ctx, (0.0, 1.0))?;
            Ok(UnknownTarget::InitialProfile { n_knots, domain })
        }
        Some("pdecoeff") | Some("coeff") => {
            let c = o
                .get("coeff")
                .or_else(|| o.get("pde_coeff"))
                .or_else(|| o.get("name"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or(fallback_name)
                .ok_or_else(|| format!("{ctx}: pde_coeff target requires 'coeff'"))?;
            Ok(UnknownTarget::PdeCoeff(c.to_string()))
        }
        Some(other) => Err(format!(
            "{ctx}: unknown target kind '{other}'; expected case_param, component_attr, boundary_profile, initial_profile, or pde_coeff"
        )),
        None => {
            if o.contains_key("comp") && o.contains_key("attr") {
                Ok(UnknownTarget::ComponentAttr { comp: req_str(o, "comp", ctx)?, attr: req_str(o, "attr", ctx)? })
            } else if let Some(s) = o.get("side").and_then(|v| v.as_str()) {
                let side = parse_boundary_side(s, ctx)?;
                let bc_kind = match o.get("bc_kind").and_then(|v| v.as_str()) {
                    Some(k) => parse_bc_kind(k, ctx)?,
                    None => BcKind::Dirichlet,
                };
                let n_knots = opt_usize(o, "n_knots", ctx)?.unwrap_or(2);
                let domain = parse_domain_tuple(o, "domain", ctx, (0.0, 1.0))?;
                Ok(UnknownTarget::BoundaryProfile { side, bc_kind, n_knots, domain })
            } else if let Some(c) = o.get("coeff").or_else(|| o.get("pde_coeff")).and_then(|v| v.as_str()) {
                Ok(UnknownTarget::PdeCoeff(c.trim().to_string()))
            } else if let Some(p) = o.get("param").and_then(|v| v.as_str()) {
                Ok(UnknownTarget::CaseParam(p.trim().to_string()))
            } else {
                Err(format!(
                    "{ctx}: specify target via 'target', 'param' (case param), 'comp'+'attr', 'side' (boundary profile), 'kind':'initial_profile', or 'coeff' (PDE coefficient)"
                ))
            }
        }
    }
}

fn parse_unknown_target(o: &serde_json::Map<String, Json>, fallback_name: Option<&str>, ctx: &str) -> Result<UnknownTarget, String> {
    if let Some(tv) = o.get("target").filter(|v| !v.is_null()) {
        if let Ok(native) = serde_json::from_value::<UnknownTarget>(tv.clone()) {
            return Ok(native);
        }
        let to = tv.as_object().ok_or_else(|| format!("{ctx}.target must be an object"))?;
        return parse_unknown_target_from_obj(to, fallback_name, &format!("{ctx}.target"));
    }
    parse_unknown_target_from_obj(o, fallback_name, ctx)
}

fn default_role_for_target(target: &UnknownTarget) -> UnknownRole {
    match target {
        UnknownTarget::BoundaryProfile { .. } => UnknownRole::BoundaryCondition,
        UnknownTarget::InitialProfile { .. } => UnknownRole::InitialCondition,
        UnknownTarget::PdeCoeff(c) => {
            let k = norm_key(c);
            if matches!(k.as_str(), "q" | "source" | "forcing") {
                UnknownRole::SourceTerm
            } else if matches!(k.as_str(), "k" | "alpha" | "diffusivity" | "nu" | "c") {
                UnknownRole::MaterialProperty
            } else {
                UnknownRole::Parameter
            }
        }
        UnknownTarget::CaseParam(_) | UnknownTarget::ComponentAttr { .. } => UnknownRole::Parameter,
    }
}

fn parse_unknowns(v: &Json) -> Result<Vec<InverseUnknown>, String> {
    let arr = v.as_array().ok_or("'unknowns' must be an array")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let ctx = format!("unknowns[{i}]");
        let o = item.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
        let explicit_name = o.get("name").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty());
        let target = parse_unknown_target(o, explicit_name, &ctx)?;
        let name = explicit_name.map(str::to_string).unwrap_or_else(|| match &target {
            UnknownTarget::CaseParam(p) => p.clone(),
            UnknownTarget::ComponentAttr { comp, attr } => format!("{comp}.{attr}"),
            UnknownTarget::BoundaryProfile { side, .. } => format!("bc_{side:?}").to_ascii_lowercase(),
            UnknownTarget::InitialProfile { .. } => "ic_profile".to_string(),
            UnknownTarget::PdeCoeff(c) => c.clone(),
        });
        let role = match o.get("role").and_then(|v| v.as_str()) {
            Some(r) => parse_unknown_role(r, &ctx)?,
            None => default_role_for_target(&target),
        };
        let lo = req_num(o, "lo", &ctx)?;
        let hi = req_num(o, "hi", &ctx)?;
        let initial = opt_num(o, "initial", &ctx)?;
        let prior_mean = opt_num(o, "prior_mean", &ctx)?;
        let prior_std = opt_num(o, "prior_std", &ctx)?;
        let unit = o.get("unit").and_then(|u| u.as_str()).unwrap_or("").trim().to_string();
        out.push(InverseUnknown { name, role, target, lo, hi, initial, prior_mean, prior_std, unit });
    }
    Ok(out)
}

fn parse_known_bcs(v: &Json) -> Result<Vec<InverseKnownBc>, String> {
    let arr = v.as_array().ok_or("'known_bcs' must be an array")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let ctx = format!("known_bcs[{i}]");
        let o = item.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
        let side = match o.get("side").and_then(|v| v.as_str()) {
            Some(s) => parse_boundary_side(s, &ctx)?,
            None => BoundarySide::Left,
        };
        let bc_kind = match o.get("bc_kind").and_then(|v| v.as_str()) {
            Some(s) => parse_bc_kind(s, &ctx)?,
            None => BcKind::Dirichlet,
        };
        let value = opt_num(o, "value", &ctx)?.unwrap_or(0.0);
        let robin_h = opt_num(o, "robin_h", &ctx)?.unwrap_or(0.0);
        let is_initial = o.get("is_initial").and_then(bool_of).unwrap_or(false);
        let profile = match o.get("profile").filter(|x| !x.is_null()) {
            None => Vec::new(),
            Some(pv) => {
                let pairs = pv.as_array().ok_or_else(|| format!("{ctx}.profile must be an array of [coord, value]"))?;
                let mut pts = Vec::with_capacity(pairs.len());
                for (k, pair) in pairs.iter().enumerate() {
                    let xy = num_vec_json(pair, &format!("{ctx}.profile[{k}]"))?;
                    if xy.len() != 2 {
                        return Err(format!("{ctx}.profile[{k}] must have 2 finite numbers [coord, value]"));
                    }
                    pts.push((xy[0], xy[1]));
                }
                pts
            }
        };
        out.push(InverseKnownBc { side, bc_kind, value, robin_h, is_initial, profile });
    }
    Ok(out)
}

fn parse_inverse_pde(v: &Json) -> Result<Option<InversePdeSpec>, String> {
    if v.is_null() {
        return Ok(None);
    }
    if let Some(s) = v.as_str() {
        let k = norm_key(s);
        if k.is_empty() || k == "none" {
            return Ok(None);
        }
        return Err(format!(
            "'pde' string '{s}' not recognized; pass an object {{type: 'steady_heat_1d'|'transient_heat_1d'|'burgers_1d'|'wave_1d'|'poisson_2d'|'darcy_2d'|'damped_oscillator', ...}} or null/'none'"
        ));
    }
    if let Ok(native) = serde_json::from_value::<InversePdeSpec>(v.clone()) {
        return Ok(Some(native));
    }
    let o = v.as_object().ok_or("'pde' must be an object or null")?;
    let (kind, body) = if let Some(t) = o.get("type").or_else(|| o.get("kind")).and_then(|x| x.as_str()) {
        (norm_key(t), o)
    } else if o.len() == 1
        && let Some((k, inner)) = o.iter().next()
    {
        let inner_o = inner.as_object().ok_or_else(|| format!("pde.{k} must be an object"))?;
        (norm_key(k), inner_o)
    } else {
        return Err(
            "'pde' object requires 'type' (steady_heat_1d, transient_heat_1d, burgers_1d, wave_1d, poisson_2d, darcy_2d, or damped_oscillator)"
                .into(),
        );
    };
    let ctx = "pde";
    match kind.as_str() {
        "none" => Ok(None),
        "steadyheat1d" | "steadyheat" | "heat1d" => Ok(Some(InversePdeSpec::SteadyHeat1d {
            length: opt_num(body, "length", ctx)?.unwrap_or(1.0),
            k: opt_num(body, "k", ctx)?.or(opt_num(body, "diffusivity", ctx)?).unwrap_or(1.0),
            q: opt_num(body, "q", ctx)?.or(opt_num(body, "source", ctx)?).unwrap_or(0.0),
        })),
        "transientheat1d" | "transientheat" => Ok(Some(InversePdeSpec::TransientHeat1d {
            length: opt_num(body, "length", ctx)?.unwrap_or(1.0),
            t_end: req_num(body, "t_end", ctx)?,
            alpha: req_num(body, "alpha", ctx)?,
            k: opt_num(body, "k", ctx)?.unwrap_or(1.0),
            source: opt_num(body, "source", ctx)?.or(opt_num(body, "q", ctx)?).unwrap_or(0.0),
        })),
        "burgers1d" | "burgers" => Ok(Some(InversePdeSpec::Burgers1d {
            length: opt_num(body, "length", ctx)?.unwrap_or(1.0),
            t_end: req_num(body, "t_end", ctx)?,
            nu: req_num(body, "nu", ctx)?,
        })),
        "wave1d" | "wave" => Ok(Some(InversePdeSpec::Wave1d {
            length: opt_num(body, "length", ctx)?.unwrap_or(1.0),
            t_end: req_num(body, "t_end", ctx)?,
            c: req_num(body, "c", ctx)?,
            damping: opt_num(body, "damping", ctx)?.unwrap_or(0.0),
        })),
        "poisson2d" | "poisson" => Ok(Some(InversePdeSpec::Poisson2d {
            lx: opt_num(body, "lx", ctx)?.unwrap_or(1.0),
            ly: opt_num(body, "ly", ctx)?.unwrap_or(1.0),
            k: opt_num(body, "k", ctx)?.or(opt_num(body, "diffusivity", ctx)?).unwrap_or(1.0),
            source: opt_num(body, "source", ctx)?.or(opt_num(body, "q", ctx)?).unwrap_or(0.0),
        })),
        "darcy2d" | "darcy" => Ok(Some(InversePdeSpec::Darcy2d {
            lx: opt_num(body, "lx", ctx)?.unwrap_or(1.0),
            ly: opt_num(body, "ly", ctx)?.unwrap_or(1.0),
            forcing: opt_num(body, "forcing", ctx)?.or(opt_num(body, "source", ctx)?).unwrap_or(1.0),
        })),
        "dampedoscillator" | "oscillator" => Ok(Some(InversePdeSpec::DampedOscillator {
            t_end: req_num(body, "t_end", ctx)?,
            omega_n: req_num(body, "omega_n", ctx)?,
            zeta: opt_num(body, "zeta", ctx)?.unwrap_or(0.1),
        })),
        other => Err(format!(
            "unknown pde type '{other}'; expected steady_heat_1d, transient_heat_1d, burgers_1d, wave_1d, poisson_2d, darcy_2d, or damped_oscillator"
        )),
    }
}

fn parse_regularization(v: &Json, mut cur: RegularizationConfig) -> Result<RegularizationConfig, String> {
    let o = v.as_object().ok_or("'regularization' must be an object")?;
    if let Some(x) = opt_num(o, "lambda_l2", "regularization")? {
        if x < 0.0 {
            return Err("regularization.lambda_l2 must be >= 0".into());
        }
        cur.lambda_l2 = x;
    }
    if let Some(x) = opt_num(o, "lambda_h1", "regularization")? {
        if x < 0.0 {
            return Err("regularization.lambda_h1 must be >= 0".into());
        }
        cur.lambda_h1 = x;
    }
    if let Some(b) = o.get("use_prior").and_then(bool_of) {
        cur.use_prior = b;
    }
    if let Some(b) = o.get("discrepancy_check").and_then(bool_of) {
        cur.discrepancy_check = b;
    }
    Ok(cur)
}

fn parse_inverse_settings(v: &Json, mut cur: InverseSettings) -> Result<InverseSettings, String> {
    let o = v.as_object().ok_or("'settings' must be an object")?;
    let ctx = "settings";
    if let Some(s) = o.get("method").and_then(|x| x.as_str()) {
        cur.method = InverseMethod::parse(s).ok_or_else(|| {
            format!("settings.method '{s}' unknown; expected auto, pinn, pino, adjoint, map_gauss_newton, or es_mda")
        })?;
    }
    if let Some(n) = opt_usize(o, "max_evals", ctx)? {
        if n == 0 || n > HARD_CAP_INVERSE_EVALS {
            return Err(format!("settings.max_evals must be in 1..={HARD_CAP_INVERSE_EVALS}"));
        }
        cur.max_evals = n;
    }
    if let Some(hv) = o.get("pinn_hidden").filter(|x| !x.is_null()) {
        let arr = hv.as_array().ok_or("settings.pinn_hidden must be an array of positive integers")?;
        let mut layers = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let n = num_of(item)
                .filter(|x| *x >= 1.0 && x.fract() == 0.0)
                .ok_or_else(|| format!("settings.pinn_hidden[{i}] must be a positive integer"))?;
            layers.push((n as usize).min(256));
        }
        if layers.is_empty() {
            return Err("settings.pinn_hidden must not be empty".into());
        }
        cur.pinn_hidden = layers;
    }
    if let Some(n) = opt_usize(o, "pinn_epochs", ctx)? {
        cur.pinn_epochs = n.min(10_000);
    }
    if let Some(n) = opt_usize(o, "pinn_lbfgs_iters", ctx)? {
        cur.pinn_lbfgs_iters = n.min(2000);
    }
    if let Some(n) = opt_usize(o, "pinn_collocation", ctx)? {
        if n < 4 {
            return Err("settings.pinn_collocation must be >= 4".into());
        }
        cur.pinn_collocation = n.min(2048);
    }
    if let Some(p) = o.get("pino_rom_path") {
        if p.is_null() {
            cur.pino_rom_path = None;
        } else if let Some(s) = p.as_str() {
            let trimmed = s.trim();
            cur.pino_rom_path = if trimmed.is_empty() { None } else { Some(trimmed.to_string()) };
        } else {
            return Err("settings.pino_rom_path must be a file path string or null".into());
        }
    }
    if let Some(n) = opt_usize(o, "pino_grid_n", ctx)? {
        if n < 4 {
            return Err("settings.pino_grid_n must be >= 4".into());
        }
        cur.pino_grid_n = n.min(256);
    }
    if let Some(n) = opt_usize(o, "pino_modes", ctx)? {
        if n == 0 {
            return Err("settings.pino_modes must be >= 1".into());
        }
        cur.pino_modes = n.min(64);
    }
    if let Some(n) = opt_usize(o, "pino_width", ctx)? {
        if n == 0 {
            return Err("settings.pino_width must be >= 1".into());
        }
        cur.pino_width = n.min(128);
    }
    if let Some(n) = opt_usize(o, "pino_epochs", ctx)? {
        cur.pino_epochs = n.min(5000);
    }
    if let Some(b) = o.get("pino_tto").and_then(bool_of) {
        cur.pino_tto = b;
    }
    if let Some(n) = opt_usize(o, "esmda_ensemble", ctx)? {
        if n < 4 {
            return Err("settings.esmda_ensemble must be >= 4".into());
        }
        cur.esmda_ensemble = n.min(512);
    }
    if let Some(n) = opt_usize(o, "esmda_steps", ctx)? {
        if n == 0 {
            return Err("settings.esmda_steps must be >= 1".into());
        }
        cur.esmda_steps = n.min(32);
    }
    if let Some(n) = opt_usize(o, "seed", ctx)? {
        cur.seed = n as u64;
    }
    if let Some(w) = opt_num(o, "max_wall_s", ctx)? {
        if w <= 0.0 {
            return Err("settings.max_wall_s must be positive".into());
        }
        cur.max_wall_s = w.min(HARD_CAP_WALL_S);
    }
    Ok(cur)
}

fn parse_channel_map(v: &Json) -> Result<Vec<(String, String)>, String> {
    let arr = v.as_array().ok_or("'channel_map' must be an array")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let ctx = format!("channel_map[{i}]");
        if let Some(pair) = item.as_array() {
            if pair.len() != 2 {
                return Err(format!("{ctx} must be [measured, model]"));
            }
            let m = pair[0].as_str().ok_or_else(|| format!("{ctx}[0] must be a string"))?.trim().to_string();
            let md = pair[1].as_str().ok_or_else(|| format!("{ctx}[1] must be a string"))?.trim().to_string();
            out.push((m, md));
        } else if let Some(o) = item.as_object() {
            let m = req_str(o, "measured", &ctx)?;
            let md = req_str(o, "model", &ctx)?;
            out.push((m, md));
        } else {
            return Err(format!("{ctx} must be [measured, model] or {{measured, model}}"));
        }
    }
    Ok(out)
}

fn ensure_case_param(project: &mut Project, name: &str, initial: f64, unit: &str) -> bool {
    if project.cases.has_param(name) {
        return false;
    }
    if project.cases.cases.is_empty() {
        project.cases.add_case();
    }
    project.cases.add_param(name, initial);
    if !unit.trim().is_empty()
        && crate::units::parse_unit(unit.trim()).is_ok()
        && let Some(cp) = project.cases.params.iter_mut().find(|cp| cp.name == name)
    {
        cp.unit = unit.trim().to_string();
    }
    true
}

// ---------------------------------------------------------------------------------------------
// Tool handlers
// ---------------------------------------------------------------------------------------------

fn define_inverse(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let replace = b_arg(a, "replace")?.unwrap_or(false);
    let create_missing = b_arg(a, "create_missing_params")?.unwrap_or(true);
    let mut setup = if replace { InverseSetup::default() } else { c.project.inverse.clone().unwrap_or_default() };

    let from_tables = b_arg(a, "from_meas_tables")?.unwrap_or(false);
    let daq_path = s_arg(a, "daq_path");
    let mut imported_sensors: Vec<InverseSensor> = Vec::new();
    if from_tables || daq_path.is_some() {
        let daq = if let Some(path) = daq_path {
            crate::daq::read_daq_file(Path::new(path))?
        } else {
            let prefix = s_arg(a, "table_prefix").unwrap_or(MEASURED_TABLE_PREFIX);
            daq_from_tables(c.project, prefix)?
        };
        let cmap = match arg(a, "channel_map") {
            Some(v) => parse_channel_map(v)?,
            None => {
                let all = daq.channels();
                let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
                for (_, ch) in &all {
                    *counts.entry(ch.name.to_lowercase()).or_insert(0) += 1;
                }
                all.iter()
                    .map(|(g, ch)| {
                        let unique = counts.get(&ch.name.to_lowercase()).copied().unwrap_or(0) == 1;
                        let meas_key = if unique { ch.name.clone() } else { format!("{}/{}", g.name, ch.name) };
                        (meas_key, ch.name.clone())
                    })
                    .collect()
            }
        };
        let default_noise = f_arg(a, "default_noise")?.unwrap_or(1e-2);
        let max_points = u_arg(a, "max_points")?.unwrap_or(200).clamp(2, 2000);
        imported_sensors = sensors_from_daq(&daq, &cmap, default_noise, max_points)?;
    }

    if let Some(sv) = arg(a, "sensors") {
        let mut parsed = parse_sensors(sv)?;
        if !imported_sensors.is_empty() {
            imported_sensors.append(&mut parsed);
            setup.sensors = imported_sensors;
        } else {
            setup.sensors = parsed;
        }
    } else if !imported_sensors.is_empty() {
        setup.sensors = imported_sensors;
    }

    if let Some(uv) = arg(a, "unknowns") {
        setup.unknowns = parse_unknowns(uv)?;
    }
    if let Some(kv) = arg(a, "known_bcs") {
        setup.known_bcs = parse_known_bcs(kv)?;
    }
    if let Some(pv) = a.get("pde") {
        setup.pde = parse_inverse_pde(pv)?;
    }
    if let Some(rv) = arg(a, "regularization") {
        setup.regularization = parse_regularization(rv, setup.regularization)?;
    }
    if let Some(stv) = arg(a, "settings") {
        setup.settings = parse_inverse_settings(stv, setup.settings)?;
    }
    setup.settings.max_wall_s = setup.settings.max_wall_s.min(HARD_CAP_WALL_S);

    let mut created_params: Vec<String> = Vec::new();
    if create_missing {
        for u in &setup.unknowns {
            if let UnknownTarget::CaseParam(pname) = &u.target {
                let init = u.initial.or(u.prior_mean).unwrap_or(0.5 * (u.lo + u.hi)).clamp(u.lo, u.hi);
                if ensure_case_param(c.project, pname, init, &u.unit) {
                    created_params.push(pname.clone());
                }
            }
        }
    }

    validate_inverse_setup(Some(c.project), &setup)?;

    let total_obs: usize = setup.sensors.iter().map(|s| s.values.len()).sum();
    let total_dof: usize = setup.unknowns.iter().map(InverseUnknown::dof_count).sum();

    c.project.inverse = Some(setup.clone());
    c.project.workflow = Some(WorkflowKind::Inverse);
    c.opt_mc_changed = true;
    *inverse_slot_ctx(c).lock().unwrap_or_else(|e| e.into_inner()) = None;

    c.design_log.push(DesignLogEntry {
        timestamp: wall_clock(),
        stage: "Define Inverse".into(),
        summary: format!(
            "Configured {} sensor(s) ({total_obs} obs), {} unknown(s) ({total_dof} DOF); method={}",
            setup.sensors.len(),
            setup.unknowns.len(),
            setup.settings.method.label()
        ),
        verified: false,
    });

    json_bounded(
        json!({
            "ok": true,
            "workflow": "inverse",
            "n_sensors": setup.sensors.len(),
            "n_observations": total_obs,
            "sensor_names": setup.sensors.iter().map(|s| &s.name).collect::<Vec<_>>(),
            "n_unknowns": setup.unknowns.len(),
            "n_dof": total_dof,
            "unknowns": setup.unknowns.iter().map(|u| json!({
                "name": u.name,
                "role": format!("{:?}", u.role),
                "dof": u.dof_count(),
                "bounds": [u.lo, u.hi],
                "unit": u.unit,
            })).collect::<Vec<_>>(),
            "n_known_bcs": setup.known_bcs.len(),
            "has_pde": setup.pde.is_some(),
            "method": setup.settings.method.label(),
            "max_wall_s": setup.settings.max_wall_s,
            "created_case_params": created_params,
            "next": "Call run_inverse to estimate the unknowns, inspect identifiability and chi2_reduced, then call apply_inverse and confirm with run_study.",
        }),
        &["unknowns", "sensor_names"],
    )
}

fn downsample_profile(coords: &[f64], vals: &[f64], stds: &[f64], cap: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, bool) {
    let n = coords.len().min(vals.len());
    if n <= cap {
        let s = if stds.len() >= n { stds[..n].to_vec() } else { Vec::new() };
        return (coords[..n].to_vec(), vals[..n].to_vec(), s, false);
    }
    let mut oc = Vec::with_capacity(cap);
    let mut ov = Vec::with_capacity(cap);
    let mut os = if stds.len() >= n { Vec::with_capacity(cap) } else { Vec::new() };
    for k in 0..cap {
        let idx = (k * (n - 1)) / (cap - 1);
        oc.push(coords[idx]);
        ov.push(vals[idx]);
        if stds.len() >= n {
            os.push(stds[idx]);
        }
    }
    (oc, ov, os, true)
}

fn estimate_json(e: &EstimatedUnknown) -> Json {
    let mut o = json!({
        "name": e.name,
        "role": format!("{:?}", e.role),
        "unit": e.unit,
        "value": e.value,
        "std_err": e.std_err,
        "ci95_lo": e.ci95_lo,
        "ci95_hi": e.ci95_hi,
        "at_bound": e.at_bound,
    });
    if let Some(pm) = e.prior_mean {
        o["prior_mean"] = json!(pm);
    }
    if !e.profile_values.is_empty() {
        let (mut lo, mut hi, mut sum) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
        for &v in &e.profile_values {
            lo = lo.min(v);
            hi = hi.max(v);
            sum += v;
        }
        let mean = sum / e.profile_values.len() as f64;
        let domain = match (e.profile_coords.first(), e.profile_coords.last()) {
            (Some(&a), Some(&b)) => json!([a, b]),
            _ => Json::Null,
        };
        let (coords, vals, stds, downsampled) =
            downsample_profile(&e.profile_coords, &e.profile_values, &e.profile_std, MAX_PROFILE_JSON_PTS);
        o["profile_summary"] = json!({
            "n_points": e.profile_values.len(),
            "domain": domain,
            "min": lo,
            "max": hi,
            "mean": mean,
            "downsampled": downsampled,
            "coords": coords,
            "values": vals,
            "std": stds,
        });
    }
    o
}

fn sensor_fit_json(sf: &SensorFit) -> Json {
    json!({
        "name": sf.name,
        "unit": sf.unit,
        "n_samples": sf.n_samples,
        "rmse": sf.rmse,
        "nrmse": sf.nrmse,
        "max_abs_err": sf.max_abs_err,
        "r2": sf.r2,
    })
}

fn identifiability_json(id: &IdentifiabilityReport) -> Json {
    let sv_cap = id.singular_values.len().min(16);
    json!({
        "condition_number": id.condition_number,
        "effective_rank": id.effective_rank,
        "total_dof": id.singular_values.len(),
        "singular_values": &id.singular_values[..sv_cap],
        "weakly_identifiable": id.weakly_identifiable,
        "notes": id.notes,
    })
}

fn morozov_note(chi2_reduced: f64) -> &'static str {
    if !chi2_reduced.is_finite() {
        "chi2_reduced not finite"
    } else if chi2_reduced > 4.0 {
        "chi2_reduced >> 1 (underfit or underestimated noise_std / model discrepancy)"
    } else if chi2_reduced < 0.25 {
        "chi2_reduced << 1 (possible overfitting or overestimated noise_std; consider raising lambda_l2/lambda_h1)"
    } else {
        "meets Morozov noise-level criterion (chi2_reduced near 1)"
    }
}

pub(super) fn run_inverse(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let (tx_snap, rx_snap) = std::sync::mpsc::channel::<(Project, InverseSetup)>();
    acc.edit(
        "run_inverse snapshot",
        Box::new(move |c| {
            let root = crate::subassembly::rooted(c.project).into_owned();
            let setup = root.inverse.clone().ok_or("no inverse setup (project.inverse); call define_inverse first")?;
            let _ = tx_snap.send((root, setup));
            Ok(Json::Null)
        }),
    )?;
    let (project, mut setup) = rx_snap.recv().map_err(|_| "run_inverse failed to snapshot project".to_string())?;

    if let Some(m) = s_arg(a, "method") {
        setup.settings.method = InverseMethod::parse(m)
            .ok_or_else(|| format!("unknown method '{m}'; expected auto, pinn, pino, adjoint, map_gauss_newton, or es_mda"))?;
    }
    if let Some(n) = u_arg(a, "max_evals")? {
        if n == 0 || n > HARD_CAP_INVERSE_EVALS {
            return Err(format!("'max_evals' must be in 1..={HARD_CAP_INVERSE_EVALS}"));
        }
        setup.settings.max_evals = n;
    } else {
        setup.settings.max_evals = setup.settings.max_evals.clamp(1, HARD_CAP_INVERSE_EVALS);
    }
    if let Some(w) = f_arg(a, "max_wall_s")? {
        if !(w > 0.0 && w.is_finite()) {
            return Err("'max_wall_s' must be finite and > 0".into());
        }
        setup.settings.max_wall_s = w.min(HARD_CAP_WALL_S);
    } else {
        setup.settings.max_wall_s = setup.settings.max_wall_s.min(HARD_CAP_WALL_S);
    }
    if let Some(p) = s_arg(a, "pino_rom_path") {
        let trimmed = p.trim();
        setup.settings.pino_rom_path = if trimmed.is_empty() { None } else { Some(trimmed.to_string()) };
    }
    if let Some(b) = b_arg(a, "pino_tto")? {
        setup.settings.pino_tto = b;
    }
    if let Some(n) = u_arg(a, "pinn_epochs")? {
        setup.settings.pinn_epochs = n.min(10_000);
    }
    if let Some(n) = u_arg(a, "pinn_lbfgs_iters")? {
        setup.settings.pinn_lbfgs_iters = n.min(2000);
    }
    if let Some(n) = u_arg(a, "esmda_ensemble")? {
        if n < 4 {
            return Err("'esmda_ensemble' must be >= 4".into());
        }
        setup.settings.esmda_ensemble = n.min(512);
    }
    if let Some(n) = u_arg(a, "esmda_steps")? {
        if n == 0 {
            return Err("'esmda_steps' must be >= 1".into());
        }
        setup.settings.esmda_steps = n.min(32);
    }
    if let Some(seed) = u_arg(a, "seed")? {
        setup.settings.seed = seed as u64;
    }

    let proj_opt = if project.components.is_empty() { None } else { Some(&project) };
    validate_inverse_setup(proj_opt, &setup)?;

    let job_id = omp_core::ops::job::current_job_id();
    let (tx_prog, prog_handle) = if let Some(id) = job_id {
        let (tx, rx) = std::sync::mpsc::channel::<InverseMsg>();
        let handle = std::thread::spawn(move || {
            while let Ok(InverseMsg::Progress { done, total, stage, .. }) = rx.recv() {
                omp_core::ops::job::global().report_progress(&id, done as f32 / total.max(1) as f32, &stage);
            }
        });
        (Some(tx), Some(handle))
    } else {
        (None, None)
    };

    let solve_out = solve_inverse(proj_opt, &setup, cancel, tx_prog.as_ref());
    drop(tx_prog);
    if let Some(h) = prog_handle {
        let _ = h.join();
    }
    let res = solve_out?;

    *inverse_slot_access(acc).lock().unwrap_or_else(|e| e.into_inner()) = Some(res.clone());

    let log_method = res.method_used.clone();
    let log_evals = res.evals;
    let log_chi2 = res.chi2_reduced;
    let log_conv = res.converged;
    let log_n_est = res.estimates.len();
    let _ = acc.edit(
        "run_inverse log",
        Box::new(move |c| {
            c.design_log.push(DesignLogEntry {
                timestamp: wall_clock(),
                stage: "Inverse".into(),
                summary: format!(
                    "{log_method}: estimated {log_n_est} unknown(s) in {log_evals} eval(s), chi2_reduced={log_chi2:.3}, converged={log_conv}"
                ),
                verified: false,
            });
            c.opt_mc_changed = true;
            Ok(Json::Null)
        }),
    );

    let log_tail: Vec<&String> = res.log.iter().rev().take(10).collect::<Vec<_>>().into_iter().rev().collect();
    let disclaimer = if res.disclaimer.trim().is_empty() {
        crate::attest::DISCLAIMER.to_string()
    } else {
        res.disclaimer.clone()
    };

    let mut payload = json!({
        "method_used": res.method_used,
        "converged": res.converged,
        "wall_time": res.wall_time,
        "evals": res.evals,
        "stopped_reason": res.stopped_reason,
        "total_misfit": res.total_misfit,
        "chi2_reduced": res.chi2_reduced,
        "morozov_note": morozov_note(res.chi2_reduced),
        "pde_rmse": res.pde_rmse,
        "estimates": res.estimates.iter().map(estimate_json).collect::<Vec<_>>(),
        "sensor_fits": res.sensor_fits.iter().map(sensor_fit_json).collect::<Vec<_>>(),
        "identifiability": identifiability_json(&res.identifiability),
        "log": log_tail,
        "next": "Inspect identifiability (condition_number, weakly_identifiable) and chi2_reduced, then call apply_inverse to write estimates into the model and confirm with run_study.",
        "disclaimer": disclaimer,
    });

    // If still over budget, strip profile sample arrays from estimates before dropping entries.
    if serde_json::to_string(&payload).map(|s| s.len()).unwrap_or(0) > MAX_JSON_OUT
        && let Some(ests) = payload.get_mut("estimates").and_then(|v| v.as_array_mut())
    {
        for e in ests {
            if let Some(ps) = e.get_mut("profile_summary").and_then(|v| v.as_object_mut()) {
                ps.remove("coords");
                ps.remove("values");
                ps.remove("std");
                ps.insert("samples_omitted_for_size".into(), Json::Bool(true));
            }
        }
    }
    json_bounded(payload, &["log", "sensor_fits", "estimates"])
}

fn parse_explicit_estimates(v: &Json, setup: Option<&InverseSetup>) -> Result<Vec<EstimatedUnknown>, String> {
    let arr = v.as_array().ok_or("'estimates' must be an array of objects")?;
    if arr.is_empty() {
        return Err("'estimates' must not be empty".into());
    }
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let ctx = format!("estimates[{i}]");
        let o = item.as_object().ok_or_else(|| format!("{ctx} must be an object"))?;
        let name = req_str(o, "name", &ctx)?;
        let value = req_num(o, "value", &ctx)?;
        let matched = setup.and_then(|s| s.unknowns.iter().find(|u| u.name == name));
        let target = if o.contains_key("target")
            || o.contains_key("param")
            || o.contains_key("comp")
            || o.contains_key("side")
            || o.contains_key("coeff")
            || o.contains_key("pde_coeff")
            || o.contains_key("kind")
            || o.contains_key("type")
        {
            Some(parse_unknown_target(o, Some(&name), &ctx)?)
        } else {
            matched.map(|u| u.target.clone())
        };
        let role = match o.get("role").and_then(|v| v.as_str()) {
            Some(r) => parse_unknown_role(r, &ctx)?,
            None => matched
                .map(|u| u.role)
                .or_else(|| target.as_ref().map(default_role_for_target))
                .unwrap_or(UnknownRole::Parameter),
        };
        let unit = o
            .get("unit")
            .and_then(|u| u.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| matched.map(|u| u.unit.clone()))
            .unwrap_or_default();
        let profile_coords = match o.get("profile_coords").filter(|x| !x.is_null()) {
            Some(cv) => num_vec_json(cv, &format!("{ctx}.profile_coords"))?,
            None => Vec::new(),
        };
        let profile_values = match o.get("profile_values").filter(|x| !x.is_null()) {
            Some(vv) => num_vec_json(vv, &format!("{ctx}.profile_values"))?,
            None => Vec::new(),
        };
        if !profile_coords.is_empty() && profile_coords.len() != profile_values.len() {
            return Err(format!("{ctx}: profile_coords length must match profile_values length"));
        }
        out.push(EstimatedUnknown {
            name,
            role,
            unit,
            value,
            std_err: opt_num(o, "std_err", &ctx)?.unwrap_or(0.0),
            ci95_lo: opt_num(o, "ci95_lo", &ctx)?.unwrap_or(value),
            ci95_hi: opt_num(o, "ci95_hi", &ctx)?.unwrap_or(value),
            prior_mean: None,
            at_bound: false,
            profile_coords,
            profile_values,
            profile_std: Vec::new(),
            target,
        });
    }
    Ok(out)
}

fn apply_inverse(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let (res, source) = if let Some(ev) = arg(a, "estimates") {
        let estimates = parse_explicit_estimates(ev, c.project.inverse.as_ref())?;
        let synthetic = InverseResult {
            method_used: "Explicit".into(),
            wall_time: 0.0,
            evals: 0,
            converged: true,
            stopped_reason: None,
            estimates,
            sensor_fits: Vec::new(),
            total_misfit: 0.0,
            chi2_reduced: 0.0,
            pde_rmse: None,
            identifiability: IdentifiabilityReport::default(),
            field_grid_x: Vec::new(),
            field_grid_y: Vec::new(),
            field_values: Vec::new(),
            convergence: Vec::new(),
            log: Vec::new(),
            disclaimer: crate::attest::DISCLAIMER.to_string(),
            trained_pino: None,
        };
        (synthetic, "explicit_estimates")
    } else {
        let cached = inverse_slot_ctx(c).lock().unwrap_or_else(|e| e.into_inner()).clone().ok_or(
            "no cached inverse analysis result; call run_inverse first, or pass explicit 'estimates'",
        )?;
        (cached, "cached_result")
    };

    let applied = res.apply_to_project(c.project)?;
    let mut warnings: Vec<String> = Vec::new();
    if !res.converged {
        warnings.push("inverse solver reported converged=false; verify applied values carefully with run_study".into());
    }
    if !res.identifiability.weakly_identifiable.is_empty() {
        warnings.push(format!(
            "weakly identifiable unknown(s): {}",
            res.identifiability.weakly_identifiable.join(", ")
        ));
    }
    for e in &res.estimates {
        if e.at_bound {
            warnings.push(format!("estimate '{}' lies at a parameter bound", e.name));
        }
    }

    c.opt_mc_changed = true;
    c.design_log.push(DesignLogEntry {
        timestamp: wall_clock(),
        stage: "Inverse Apply".into(),
        summary: format!("Applied {} inverse estimate(s) ({source}) to model", applied.len()),
        verified: false,
    });

    json_bounded(
        json!({
            "ok": true,
            "source": source,
            "method_used": res.method_used,
            "applied": applied,
            "warnings": warnings,
            "next": "Call validate_model and run_study to confirm the applied boundary/initial conditions and parameters against the full physics solver.",
            "disclaimer": crate::attest::DISCLAIMER,
        }),
        &["applied", "warnings"],
    )
}
