//! Unified materials and 1D/2D/3D lookup-table MCP tools.

use super::params::num_of;
use super::tools::{Ctx, Effect, ToolEntry, arg, comp_ref, f_arg, find_arg, int, norm, nu, obj, s_arg, st, u_arg};
use crate::materials::{
    LAMBDA_D_NM, MaterialCategory, MaterialDef, MaterialState, PropLaw, T_REF_K, TableAsset, TableAxis, TableExtrap,
    TableInterp, apply_material_to_component_params, find_builtin_material, find_material, find_table,
};
use crate::model::{Project, fmt_num};
use serde_json::{Map, Value as Json, json};

/// Tool registrations contributed to [`super::tools::tool_defs`].
pub(super) fn entries() -> Vec<ToolEntry> {
    use Effect::*;
    vec![
        ToolEntry::edit_project(
            "manage_materials",
            Edits,
            "Manage unified multiphysics engineering materials: list_builtins (the material library: the built-in presets and the materials of installed material packages), list project materials, add_builtin, add_custom, remove, eval at operating state (T, freq, H, wavelength), or assign_to_component.",
            obj(
                json!({
                    "action": st("list_builtins | list | add_builtin | add_custom | remove | eval | assign_to_component"),
                    "id": st("material id or name (for add_builtin, add_custom, eval, assign_to_component)"),
                    "name": st("human-readable material name (for add_custom)"),
                    "category": st("category filter (list_builtins) or category for add_custom: StructuralAlloy | Polymer | PcbPackaging | OpticalGlass | CoolantFluid | PhaseChange | Magnetic | Semiconductor | Composite | Custom"),
                    "query": st("substring search filter for list_builtins / list"),
                    "description": st("description for add_custom"),
                    "material": json!({"type": "object", "description": "optional full MaterialDef JSON object for add_custom"}),
                    "props": json!({"type": "object", "description": "property values/laws for add_custom (SI): rho [kg/m³], youngs/E [Pa], poisson/nu [-], yield_stress [Pa], hardening_modulus [Pa], k_th/k [W/(m·K)], cp [J/(kg·K)], alpha_cte [1/K], emissivity [-], sigma_el [S/m], eps_r [-], tan_delta [-], mu_r [-], br_remanence [T], n_refractive [-], sellmeier [B1,B2,B3,C1,C2,C3], dn_dt [1/K], steinmetz [ks,alpha,beta], curie_temp [K]"}),
                    "prop": st("single property name to evaluate for action='eval' (omit to resolve all properties)"),
                    "t_k": nu("evaluation temperature [K] (default 293.15)"),
                    "t_c": nu("evaluation temperature [°C] (overrides t_k when given)"),
                    "freq": nu("evaluation frequency [Hz] (default 0)"),
                    "h_field": nu("magnetic field |H| [A/m] (default 0)"),
                    "strain": nu("equivalent strain [-] (default 0)"),
                    "strain_rate": nu("equivalent strain rate [1/s] (default 0)"),
                    "wavelength_nm": nu("optical wavelength [nm] (default 587.5618)"),
                    "component": comp_ref("target component id or name for assign_to_component")
                }),
                &["action"],
            ),
            manage_materials,
        ),
        ToolEntry::edit_ctx(
            "manage_tables",
            Edits,
            "Manage first-class 1D/2D/3D engineering lookup tables (TableAsset with Linear, Akima, or monotonic PCHIP cubic interpolation and analytical gradients): list, add_1d, add_2d, add_3d, remove, link_param, import_csv, eval, or from_doe.",
            obj(
                json!({
                    "action": st("list | add_1d | add_2d | add_3d | remove | link_param | import_csv | eval | from_doe"),
                    "name": st("unique table name (empty string unlinks for link_param)"),
                    "description": st("optional table description"),
                    "axis_name": st("1D axis name (for add_1d)"),
                    "axis_unit": st("1D axis unit (for add_1d)"),
                    "coords": json!({"type": "array", "items": {"type": "number"}, "description": "1D breakpoints (add_1d) or evaluation query coordinates [x, ...] (eval)"}),
                    "axis0": json!({"type": "object", "description": "2D/3D axis 0 {name, unit?, coords: [...]}"}),
                    "axis1": json!({"type": "object", "description": "2D/3D axis 1 {name, unit?, coords: [...]}"}),
                    "axis2": json!({"type": "object", "description": "3D axis 2 {name, unit?, coords: [...]}"}),
                    "component": comp_ref("target component id or name for link_param"),
                    "param": st("component attribute key to bind to a project table (for link_param)"),
                    "values": json!({"type": "array", "description": "table values (flat row-major numbers, or 2D array of rows for add_2d)"}),
                    "value_unit": st("unit of table output values"),
                    "interp": st("interpolation scheme: linear | akima | monotonic_cubic (pchip) (default linear)"),
                    "extrap": st("extrapolation mode: clamp | linear | error (default clamp)"),
                    "csv": st("inline CSV/TSV text (for import_csv)"),
                    "path": st("path to CSV/TSV file on disk (for import_csv)"),
                    "csv_mode": st("import_csv mode: 1d | 2d_grid | scattered (default 1d)"),
                    "x_col": int("import_csv (1d): x column index (default 0)"),
                    "y_col": int("import_csv (1d): y column index (default 1)"),
                    "axis_cols": json!({"type": "array", "items": {"type": "integer"}, "description": "import_csv (scattered): 1..=3 axis column indices"}),
                    "val_col": int("import_csv (scattered): output value column index"),
                    "axis0_name": st("import_csv (2d_grid): row axis name"),
                    "axis0_unit": st("import_csv (2d_grid): row axis unit"),
                    "axis1_name": st("import_csv (2d_grid): column axis name"),
                    "axis1_unit": st("import_csv (2d_grid): column axis unit"),
                    "axis_params": json!({"type": "array", "items": {"type": "string"}, "description": "from_doe: 1..=3 CaseSetup parameter names (or custom axis names when samples given)"}),
                    "axis_units": json!({"type": "array", "items": {"type": "string"}, "description": "from_doe: optional axis units when explicit samples are provided"}),
                    "channel": st("from_doe: result channel or metric selector ('comp | name' or substring) to extract from c.results"),
                    "samples": json!({"type": "array", "items": {"type": "object"}, "description": "from_doe: optional explicit [{coords: [...], value: number}] samples"})
                }),
                &["action"],
            ),
            manage_tables,
        ),
    ]
}

fn parse_category(s: &str) -> Result<MaterialCategory, String> {
    match norm(s).as_str() {
        "structuralalloy" | "alloy" | "metal" | "steel" => Ok(MaterialCategory::StructuralAlloy),
        "polymer" | "elastomer" | "plastic" => Ok(MaterialCategory::Polymer),
        "pcbpackaging" | "pcb" | "packaging" => Ok(MaterialCategory::PcbPackaging),
        "opticalglass" | "optical" | "glass" => Ok(MaterialCategory::OpticalGlass),
        "coolantfluid" | "coolant" | "fluid" => Ok(MaterialCategory::CoolantFluid),
        "phasechange" | "pcm" => Ok(MaterialCategory::PhaseChange),
        "magnetic" | "magnet" => Ok(MaterialCategory::Magnetic),
        "semiconductor" | "semi" => Ok(MaterialCategory::Semiconductor),
        "composite" => Ok(MaterialCategory::Composite),
        "custom" => Ok(MaterialCategory::Custom),
        _ => Err(format!(
            "unknown category '{s}'; valid: StructuralAlloy, Polymer, PcbPackaging, OpticalGlass, CoolantFluid, PhaseChange, Magnetic, Semiconductor, Composite, Custom"
        )),
    }
}

fn parse_prop_law(v: &Json) -> Result<PropLaw, String> {
    if let Some(n) = num_of(v) {
        return Ok(PropLaw::Const(n));
    }
    serde_json::from_value::<PropLaw>(v.clone())
        .map_err(|e| format!("invalid PropLaw (pass a number or PropLaw JSON): {e}"))
}

fn parse_state(a: &Json) -> Result<MaterialState, String> {
    let t = match (f_arg(a, "t_c")?, f_arg(a, "t_k")?) {
        (Some(tc), _) => tc + 273.15,
        (None, Some(tk)) => tk,
        (None, None) => T_REF_K,
    };
    Ok(MaterialState {
        t,
        freq: f_arg(a, "freq")?.unwrap_or(0.0),
        h_field: f_arg(a, "h_field")?.unwrap_or(0.0),
        strain: f_arg(a, "strain")?.unwrap_or(0.0),
        strain_rate: f_arg(a, "strain_rate")?.unwrap_or(0.0),
        wavelength_nm: f_arg(a, "wavelength_nm")?.unwrap_or(LAMBDA_D_NM),
        extra: std::collections::BTreeMap::new(),
    })
}

pub(super) fn manage_materials(p: &mut Project, a: &Json) -> Result<String, String> {
    let action = s_arg(a, "action").ok_or("missing 'action'")?;
    match norm(action).as_str() {
        "listbuiltins" | "builtins" => {
            let cat_filter = match s_arg(a, "category") {
                Some(c) => Some(parse_category(c)?),
                None => None,
            };
            let q = s_arg(a, "query").unwrap_or("").to_lowercase();
            let st_ref = MaterialState::default();
            // the global library: the built-in presets, then the materials of installed material packages
            let library = crate::materials::library_materials();
            let items: Vec<Json> = library
                .entries
                .iter()
                .filter(|e| cat_filter.is_none_or(|c| e.material.category == c))
                .filter(|e| {
                    let m = &e.material;
                    q.is_empty()
                        || m.id.to_lowercase().contains(&q)
                        || m.name.to_lowercase().contains(&q)
                        || m.description.to_lowercase().contains(&q)
                })
                .map(|e| {
                    let m = &e.material;
                    let r = m.resolve(&st_ref, &e.tables);
                    let mut item = json!({
                        "id": m.id,
                        "name": m.name,
                        "category": m.category.label(),
                        "rho": r.rho,
                        "E": r.youngs,
                        "nu": r.poisson,
                        "k_th": r.k_th,
                        "cp": r.cp,
                    });
                    if let Some(pkg) = &e.package {
                        item["package"] = json!(pkg);
                    }
                    item
                })
                .collect();
            let out = json!({"count": items.len(), "builtins": items});
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "list" => {
            let q = s_arg(a, "query").unwrap_or("").to_lowercase();
            let st_ref = MaterialState::default();
            let items: Vec<Json> = p
                .materials
                .iter()
                .filter(|m| q.is_empty() || m.id.to_lowercase().contains(&q) || m.name.to_lowercase().contains(&q))
                .map(|m| {
                    let r = m.resolve(&st_ref, &p.tables);
                    json!({
                        "id": m.id,
                        "name": m.name,
                        "category": m.category.label(),
                        "rho": r.rho,
                        "E": r.youngs,
                        "nu": r.poisson,
                        "k_th": r.k_th,
                        "cp": r.cp,
                    })
                })
                .collect();
            let out = json!({"count": items.len(), "materials": items});
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "addbuiltin" => {
            let id_q = s_arg(a, "id").or_else(|| s_arg(a, "name")).ok_or("add_builtin requires 'id'")?;
            let mat = find_builtin_material(id_q).ok_or_else(|| {
                format!("unknown built-in material '{id_q}'; call manage_materials action='list_builtins'")
            })?;
            let (mid, mname) = (mat.id.clone(), mat.name.clone());
            // a material of an installed package brings the tables it refers to
            crate::materials::import_library_tables(&mat, &mut p.tables);
            if let Some(ex) = p.materials.iter_mut().find(|m| m.id.eq_ignore_ascii_case(&mid)) {
                *ex = mat;
            } else {
                p.materials.push(mat);
            }
            Ok(format!("added built-in material '{mid}' ({mname}); project has {} material(s)", p.materials.len()))
        }
        "addcustom" => {
            let mat = if let Some(raw) = arg(a, "material") {
                serde_json::from_value::<MaterialDef>(raw.clone())
                    .map_err(|e| format!("invalid MaterialDef JSON: {e}"))?
            } else {
                let id = s_arg(a, "id").ok_or("add_custom requires 'id' (or 'material' object)")?.trim().to_string();
                if id.is_empty() {
                    return Err("'id' must not be empty".into());
                }
                let name = s_arg(a, "name").unwrap_or(&id).trim().to_string();
                let category = match s_arg(a, "category") {
                    Some(c) => parse_category(c)?,
                    None => MaterialCategory::Custom,
                };
                let description = s_arg(a, "description").unwrap_or("").to_string();
                let empty = Map::new();
                let pr = arg(a, "props").and_then(|v| v.as_object()).unwrap_or(&empty);
                let law_or = |keys: &[&str], def: f64| -> Result<PropLaw, String> {
                    for k in keys {
                        if let Some(v) = pr.get(*k).filter(|x| !x.is_null()) {
                            return parse_prop_law(v);
                        }
                    }
                    Ok(PropLaw::Const(def))
                };
                let opt_law = |keys: &[&str]| -> Result<Option<PropLaw>, String> {
                    for k in keys {
                        if let Some(v) = pr.get(*k).filter(|x| !x.is_null()) {
                            return Ok(Some(parse_prop_law(v)?));
                        }
                    }
                    Ok(None)
                };
                let sellmeier = match pr.get("sellmeier").and_then(|v| v.as_array()) {
                    Some(arr) if arr.len() == 6 => {
                        let mut s = [0.0; 6];
                        for i in 0..6 {
                            s[i] = num_of(&arr[i]).ok_or("sellmeier must be 6 numbers")?;
                        }
                        Some(s)
                    }
                    None => None,
                    _ => return Err("sellmeier must be [B1, B2, B3, C1, C2, C3]".into()),
                };
                let steinmetz = match pr.get("steinmetz").and_then(|v| v.as_array()) {
                    Some(arr) if arr.len() == 3 => Some([
                        num_of(&arr[0]).ok_or("steinmetz[0] must be number")?,
                        num_of(&arr[1]).ok_or("steinmetz[1] must be number")?,
                        num_of(&arr[2]).ok_or("steinmetz[2] must be number")?,
                    ]),
                    None => None,
                    _ => return Err("steinmetz must be [ks, alpha, beta]".into()),
                };
                MaterialDef {
                    id,
                    name,
                    category,
                    description,
                    color: [160, 168, 178, 255],
                    appearance: None,
                    rho: law_or(&["rho", "density"], 7850.0)?,
                    youngs: law_or(&["youngs", "E", "e"], 200e9)?,
                    poisson: law_or(&["poisson", "nu"], 0.30)?,
                    yield_stress: opt_law(&["yield_stress", "yield", "sigma_y"])?,
                    hardening_modulus: opt_law(&["hardening_modulus", "hardening"])?,
                    orthotropic: None,
                    constitutive: None,
                    k_th: law_or(&["k_th", "k", "thermal_conductivity"], 45.0)?,
                    k_th_ortho: None,
                    cp: law_or(&["cp", "specific_heat"], 460.0)?,
                    alpha_cte: law_or(&["alpha_cte", "alpha", "cte"], 1.2e-5)?,
                    emissivity: law_or(&["emissivity"], 0.7)?,
                    pcm: None,
                    sigma_el: law_or(&["sigma_el", "sigma"], 0.0)?,
                    eps_r: law_or(&["eps_r", "dk"], 1.0)?,
                    tan_delta: law_or(&["tan_delta", "df"], 0.0)?,
                    mu_r: law_or(&["mu_r"], 1.0)?,
                    bh_table: pr.get("bh_table").and_then(|v| v.as_str()).map(str::to_string),
                    bh_inline: None,
                    curie_temp: pr.get("curie_temp").and_then(num_of),
                    br_remanence: opt_law(&["br_remanence", "br"])?,
                    steinmetz,
                    n_refractive: opt_law(&["n_refractive", "n"])?,
                    sellmeier,
                    dn_dt: pr.get("dn_dt").and_then(num_of),
                }
            };
            let (mid, mname) = (mat.id.clone(), mat.name.clone());
            if let Some(ex) = p.materials.iter_mut().find(|m| m.id.eq_ignore_ascii_case(&mid)) {
                *ex = mat;
            } else {
                p.materials.push(mat);
            }
            Ok(format!("stored custom material '{mid}' ({mname}); project has {} material(s)", p.materials.len()))
        }
        "eval" => {
            let id_q = s_arg(a, "id").or_else(|| s_arg(a, "name")).ok_or("eval requires 'id'")?;
            let mat = find_material(&p.materials, id_q).ok_or_else(|| format!("unknown material '{id_q}'"))?;
            let state = parse_state(a)?;
            if let Some(prop) = s_arg(a, "prop") {
                let val = mat.eval_prop(prop, &state, &p.tables)?;
                let out = json!({
                    "material": mat.id,
                    "prop": prop,
                    "value": val,
                    "unit": MaterialDef::prop_unit(prop),
                    "temperature_k": state.t,
                });
                return serde_json::to_string_pretty(&out).map_err(|e| e.to_string());
            }
            let r = mat.resolve(&state, &p.tables);
            let out = json!({
                "id": mat.id,
                "name": mat.name,
                "temperature_k": state.t,
                "freq_hz": state.freq,
                "rho": r.rho,
                "youngs": r.youngs,
                "poisson": r.poisson,
                "shear_modulus": r.shear_modulus,
                "bulk_modulus": r.bulk_modulus,
                "yield_stress": r.yield_stress,
                "k_th": r.k_th,
                "cp": r.cp,
                "alpha_cte": r.alpha_cte,
                "emissivity": r.emissivity,
                "sigma_el": r.sigma_el,
                "eps_r": r.eps_r,
                "tan_delta": r.tan_delta,
                "mu_r": r.mu_r,
                "br_remanence": r.br_remanence,
                "n_refractive": r.n_refractive,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "assigntocomponent" | "assign" => {
            let id_q = s_arg(a, "id").or_else(|| s_arg(a, "name")).ok_or("assign_to_component requires 'id'")?;
            let mat = find_material(&p.materials, id_q).ok_or_else(|| format!("unknown material '{id_q}'"))?;
            if !p.materials.iter().any(|m| m.id.eq_ignore_ascii_case(&mat.id)) {
                p.materials.push(mat.clone());
            }
            let cid = find_arg(p, a, "component")?;
            let state = parse_state(a)?;
            let tables_snap = p.tables.clone();
            let comp = p.comp_mut(cid).ok_or("no such component")?;
            let kind = comp.kind.clone();
            let cname = comp.name.clone();
            comp.material = Some(mat.id.clone());
            apply_material_to_component_params(&mat, &state, &tables_snap, &kind, &mut comp.params);
            Ok(format!(
                "applied material '{}' ({}) at T = {} K to component #{} '{}' [{}]",
                mat.id,
                mat.name,
                fmt_num(state.t),
                cid,
                cname,
                kind
            ))
        }
        "remove" | "delete" => {
            let id_q = s_arg(a, "id").or_else(|| s_arg(a, "name")).ok_or("remove requires 'id'")?;
            let pos = p
                .materials
                .iter()
                .position(|m| m.id.eq_ignore_ascii_case(id_q) || m.name.eq_ignore_ascii_case(id_q))
                .ok_or_else(|| format!("material '{id_q}' not found in project"))?;
            let removed = p.materials.remove(pos);
            let mut cleared = 0usize;
            for comp in &mut p.components {
                if comp.material.as_deref().is_some_and(|m| m.eq_ignore_ascii_case(&removed.id)) {
                    comp.material = None;
                    cleared += 1;
                }
            }
            Ok(format!(
                "removed material '{}' ({}); cleared link from {cleared} component(s); project has {} material(s)",
                removed.id,
                removed.name,
                p.materials.len()
            ))
        }
        other => Err(format!(
            "unknown manage_materials action '{other}'; valid: list_builtins, list, add_builtin, add_custom, remove, eval, assign_to_component"
        )),
    }
}

fn parse_interp(s: Option<&str>) -> Result<TableInterp, String> {
    match s.map(norm).as_deref() {
        None | Some("linear") => Ok(TableInterp::Linear),
        Some("akima") => Ok(TableInterp::Akima),
        Some("monotoniccubic" | "pchip" | "cubic" | "monotonic") => Ok(TableInterp::MonotonicCubic),
        Some(other) => Err(format!("unknown interp '{other}'; use linear, akima, or monotonic_cubic")),
    }
}

fn parse_extrap(s: Option<&str>) -> Result<TableExtrap, String> {
    match s.map(norm).as_deref() {
        None | Some("clamp") => Ok(TableExtrap::Clamp),
        Some("linear") => Ok(TableExtrap::Linear),
        Some("error") => Ok(TableExtrap::Error),
        Some(other) => Err(format!("unknown extrap '{other}'; use clamp, linear, or error")),
    }
}

fn parse_f64_vec(v: &Json, label: &str) -> Result<Vec<f64>, String> {
    let arr = v.as_array().ok_or_else(|| format!("'{label}' must be an array of numbers"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(sub) = item.as_array() {
            for x in sub {
                out.push(num_of(x).ok_or_else(|| format!("'{label}' entries must be finite numbers"))?);
            }
        } else {
            out.push(num_of(item).ok_or_else(|| format!("'{label}' entries must be finite numbers"))?);
        }
    }
    Ok(out)
}

fn parse_axis(v: &Json, label: &str) -> Result<TableAxis, String> {
    let o = v.as_object().ok_or_else(|| format!("'{label}' must be {{name, unit?, coords}}"))?;
    let name = o.get("name").and_then(|x| x.as_str()).unwrap_or(label).to_string();
    let unit = o.get("unit").and_then(|x| x.as_str()).unwrap_or("").to_string();
    let coords = parse_f64_vec(
        o.get("coords").ok_or_else(|| format!("'{label}' missing 'coords'"))?,
        &format!("{label}.coords"),
    )?;
    Ok(TableAxis { name, unit, coords })
}

fn upsert_table(p: &mut Project, tbl: TableAsset) {
    if let Some(ex) = p.tables.iter_mut().find(|t| t.name.eq_ignore_ascii_case(&tbl.name)) {
        *ex = tbl;
    } else {
        p.tables.push(tbl);
    }
}

pub(super) fn manage_tables(c: &mut Ctx, a: &Json) -> Result<String, String> {
    let action = s_arg(a, "action").ok_or("missing 'action'")?;
    match norm(action).as_str() {
        "list" => {
            let items: Vec<Json> = c
                .project
                .tables
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "ndim": t.ndim(),
                        "axes": t.axes.iter().map(|ax| json!({"name": ax.name, "unit": ax.unit, "len": ax.coords.len()})).collect::<Vec<_>>(),
                        "value_unit": t.value_unit,
                        "interp": t.interp.label(),
                        "extrap": t.extrap.label(),
                    })
                })
                .collect();
            let out = json!({"count": items.len(), "tables": items});
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "add1d" => {
            let name = s_arg(a, "name").ok_or("add_1d requires 'name'")?.trim().to_string();
            let axis_name = s_arg(a, "axis_name").unwrap_or("x").to_string();
            let axis_unit = s_arg(a, "axis_unit").unwrap_or("").to_string();
            let xs = parse_f64_vec(arg(a, "coords").ok_or("add_1d requires 'coords'")?, "coords")?;
            let vals = parse_f64_vec(arg(a, "values").ok_or("add_1d requires 'values'")?, "values")?;
            let mut tbl = TableAsset::new_1d(
                name.clone(),
                axis_name,
                axis_unit,
                xs,
                vals,
                s_arg(a, "value_unit").unwrap_or(""),
                parse_interp(s_arg(a, "interp"))?,
                parse_extrap(s_arg(a, "extrap"))?,
            )?;
            if let Some(desc) = s_arg(a, "description") {
                tbl.description = desc.to_string();
            }
            let n = tbl.values.len();
            upsert_table(c.project, tbl);
            Ok(format!("stored 1D table '{name}' ({n} points)"))
        }
        "add2d" => {
            let name = s_arg(a, "name").ok_or("add_2d requires 'name'")?.trim().to_string();
            let ax0 = parse_axis(arg(a, "axis0").ok_or("add_2d requires 'axis0'")?, "axis0")?;
            let ax1 = parse_axis(arg(a, "axis1").ok_or("add_2d requires 'axis1'")?, "axis1")?;
            let vals = parse_f64_vec(arg(a, "values").ok_or("add_2d requires 'values'")?, "values")?;
            let (nx, ny) = (ax0.coords.len(), ax1.coords.len());
            let mut tbl = TableAsset::new_2d(
                name.clone(),
                ax0,
                ax1,
                vals,
                s_arg(a, "value_unit").unwrap_or(""),
                parse_interp(s_arg(a, "interp"))?,
                parse_extrap(s_arg(a, "extrap"))?,
            )?;
            if let Some(desc) = s_arg(a, "description") {
                tbl.description = desc.to_string();
            }
            upsert_table(c.project, tbl);
            Ok(format!("stored 2D table '{name}' ({nx} x {ny} grid)"))
        }
        "add3d" => {
            let name = s_arg(a, "name").ok_or("add_3d requires 'name'")?.trim().to_string();
            let ax0 = parse_axis(arg(a, "axis0").ok_or("add_3d requires 'axis0'")?, "axis0")?;
            let ax1 = parse_axis(arg(a, "axis1").ok_or("add_3d requires 'axis1'")?, "axis1")?;
            let ax2 = parse_axis(arg(a, "axis2").ok_or("add_3d requires 'axis2'")?, "axis2")?;
            let vals = parse_f64_vec(arg(a, "values").ok_or("add_3d requires 'values'")?, "values")?;
            let (nx, ny, nz) = (ax0.coords.len(), ax1.coords.len(), ax2.coords.len());
            let mut tbl = TableAsset::new_3d(
                name.clone(),
                ax0,
                ax1,
                ax2,
                vals,
                s_arg(a, "value_unit").unwrap_or(""),
                parse_interp(s_arg(a, "interp"))?,
                parse_extrap(s_arg(a, "extrap"))?,
            )?;
            if let Some(desc) = s_arg(a, "description") {
                tbl.description = desc.to_string();
            }
            upsert_table(c.project, tbl);
            Ok(format!("stored 3D table '{name}' ({nx} x {ny} x {nz} grid)"))
        }
        "remove" | "delete" => {
            let name = s_arg(a, "name").ok_or("remove requires 'name'")?;
            let pos = c
                .project
                .tables
                .iter()
                .position(|t| t.name.eq_ignore_ascii_case(name))
                .ok_or_else(|| format!("table '{name}' not found"))?;
            let removed = c.project.tables.remove(pos);
            let mut unlinked = 0usize;
            for comp in &mut c.project.components {
                let before = comp.table_links.len();
                comp.table_links.retain(|_, tn| !tn.eq_ignore_ascii_case(&removed.name));
                unlinked += before - comp.table_links.len();
            }
            Ok(format!(
                "removed table '{}' ({}D); cleared {unlinked} component table_link(s); project has {} table(s)",
                removed.name,
                removed.ndim(),
                c.project.tables.len()
            ))
        }
        "linkparam" | "link" => {
            let cid = find_arg(c.project, a, "component")?;
            let param = s_arg(a, "param").ok_or("link_param requires 'param'")?.trim().to_string();
            if param.is_empty() {
                return Err("'param' must not be empty".into());
            }
            let tbl_name = s_arg(a, "name").unwrap_or("").trim().to_string();
            if tbl_name.is_empty() {
                let comp = c.project.comp_mut(cid).ok_or("no such component")?;
                let removed = comp.table_links.remove(&param);
                let cname = comp.name.clone();
                return Ok(match removed {
                    Some(prev) => format!("unlinked table '{prev}' from {cname}.{param}"),
                    None => format!("no table link was set on {cname}.{param}"),
                });
            }
            let canonical = find_table(&c.project.tables, &tbl_name)
                .ok_or_else(|| format!("table '{tbl_name}' not found; create it first with add_1d/add_2d/add_3d/import_csv"))?
                .name
                .clone();
            let comp = c.project.comp_mut(cid).ok_or("no such component")?;
            comp.table_links.insert(param.clone(), canonical.clone());
            Ok(format!("linked table '{canonical}' to {}.{}", comp.name, param))
        }
        "importcsv" => {
            let name = s_arg(a, "name").ok_or("import_csv requires 'name'")?.trim().to_string();
            let text = if let Some(inline) = s_arg(a, "csv") {
                inline.to_string()
            } else if let Some(path) = s_arg(a, "path") {
                std::fs::read_to_string(path).map_err(|e| format!("cannot read CSV '{path}': {e}"))?
            } else {
                return Err("import_csv requires 'csv' text or 'path'".into());
            };
            let interp = parse_interp(s_arg(a, "interp"))?;
            let mode = norm(s_arg(a, "csv_mode").unwrap_or("1d"));
            let mut tbl = match mode.as_str() {
                "1d" => TableAsset::from_csv_1d(
                    name.clone(),
                    &text,
                    u_arg(a, "x_col")?.unwrap_or(0),
                    u_arg(a, "y_col")?.unwrap_or(1),
                    interp,
                )?,
                "2dgrid" | "2d" => TableAsset::from_csv_2d_grid(
                    name.clone(),
                    &text,
                    s_arg(a, "axis0_name").unwrap_or("x"),
                    s_arg(a, "axis0_unit").unwrap_or(""),
                    s_arg(a, "axis1_name").unwrap_or("y"),
                    s_arg(a, "axis1_unit").unwrap_or(""),
                    s_arg(a, "value_unit").unwrap_or(""),
                    interp,
                )?,
                "scattered" | "3d" => {
                    let acols: Vec<usize> = arg(a, "axis_cols")
                        .and_then(|v| v.as_array())
                        .ok_or("csv_mode='scattered' requires 'axis_cols'")?
                        .iter()
                        .filter_map(num_of)
                        .map(|x| x as usize)
                        .collect();
                    let vcol = u_arg(a, "val_col")?.ok_or("csv_mode='scattered' requires 'val_col'")?;
                    TableAsset::from_csv_scattered(
                        name.clone(),
                        &text,
                        &acols,
                        vcol,
                        s_arg(a, "value_unit").unwrap_or(""),
                        interp,
                    )?
                }
                other => return Err(format!("unknown csv_mode '{other}'; use 1d, 2d_grid, or scattered")),
            };
            tbl.extrap = parse_extrap(s_arg(a, "extrap"))?;
            let ndim = tbl.ndim();
            let nvals = tbl.values.len();
            upsert_table(c.project, tbl);
            Ok(format!("imported {ndim}D table '{name}' ({nvals} values)"))
        }
        "eval" => {
            let name = s_arg(a, "name").ok_or("eval requires 'name'")?;
            let tbl = find_table(&c.project.tables, name).ok_or_else(|| format!("table '{name}' not found"))?;
            let coords = parse_f64_vec(arg(a, "coords").ok_or("eval requires 'coords'")?, "coords")?;
            let val = tbl.eval(&coords)?;
            let grad = tbl.grad(&coords)?;
            let out = json!({
                "name": tbl.name,
                "coords": coords,
                "value": val,
                "grad": grad,
                "value_unit": tbl.value_unit,
            });
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())
        }
        "fromdoe" => {
            let name = s_arg(a, "name").ok_or("from_doe requires 'name'")?.trim().to_string();
            let interp = parse_interp(s_arg(a, "interp"))?;
            let axis_names_owned: Vec<String> = arg(a, "axis_params")
                .and_then(|v| v.as_array())
                .ok_or("from_doe requires 'axis_params' (1..=3 parameter names)")?
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            let axis_refs: Vec<&str> = axis_names_owned.iter().map(String::as_str).collect();
            let value_unit = s_arg(a, "value_unit").unwrap_or("");

            let mut tbl = if let Some(s_arr) = arg(a, "samples").and_then(|v| v.as_array()) {
                let units_owned: Vec<String> = arg(a, "axis_units")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                    .unwrap_or_else(|| vec![String::new(); axis_refs.len()]);
                let unit_refs: Vec<&str> = units_owned.iter().map(String::as_str).collect();
                let mut samples = Vec::with_capacity(s_arr.len());
                for item in s_arr {
                    let o = item.as_object().ok_or("each sample must be {coords, value}")?;
                    let cs = parse_f64_vec(o.get("coords").ok_or("sample missing 'coords'")?, "coords")?;
                    let val = o.get("value").and_then(num_of).ok_or("sample missing number 'value'")?;
                    samples.push((cs, val));
                }
                TableAsset::from_doe_cases(name.clone(), &axis_refs, &unit_refs, value_unit, &samples, interp)?
            } else {
                if c.results.is_empty() {
                    return Err(
                        "no simulation results available for from_doe; run_study first or pass explicit 'samples'"
                            .into(),
                    );
                }
                let q = s_arg(a, "channel")
                    .ok_or("from_doe requires 'channel' selector (or explicit 'samples')")?
                    .trim()
                    .to_lowercase();
                TableAsset::from_case_results(
                    name.clone(),
                    &c.project.cases,
                    c.results,
                    &axis_refs,
                    value_unit,
                    |res| {
                        if let Some((_, _, v, _)) = res.metrics.iter().find(|(comp, nm, _, _)| {
                            format!("{comp} | {nm}").to_lowercase().contains(&q) || nm.to_lowercase().contains(&q)
                        }) {
                            return Some(*v);
                        }
                        for (ci, ch) in res.channels.iter().enumerate() {
                            let full = format!("{} | {}", ch.comp, ch.name).to_lowercase();
                            if full.contains(&q) || ch.name.to_lowercase().contains(&q) {
                                if let Some(v) = res.channel_len(ci).checked_sub(1).and_then(|i| res.channel_at(ci, i))
                                {
                                    return Some(v);
                                }
                            }
                        }
                        None
                    },
                    interp,
                )?
            };
            tbl.extrap = parse_extrap(s_arg(a, "extrap"))?;
            let dims: Vec<usize> = tbl.axes.iter().map(|ax| ax.coords.len()).collect();
            upsert_table(c.project, tbl);
            Ok(format!("created {}D DOE table '{name}' with grid {:?}", dims.len(), dims))
        }
        other => Err(format!(
            "unknown manage_tables action '{other}'; valid: list, add_1d, add_2d, add_3d, remove, link_param, import_csv, eval, from_doe"
        )),
    }
}
