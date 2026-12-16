//! JSON front ends of the 3D post-processing, used by the MCP tools `map_field`,
//! `field_calculator`, `vortex_cores`, `probe_line` and `diff_cases` and by the CLI. Every function
//! takes the tool arguments as JSON and returns the result as pretty JSON text; meshes and fields
//! are read from ASCII `.vtu` files (as exported by `export_results`) and results can be written
//! back to `.vtu` for ParaView or the 3D viewer.

use super::case_diff::{diff_field, same_mesh};
use super::field_calc::{self, Field, FieldSet};
use super::grid::Grid3;
use super::mapper::{MapMethod, map_nodal};
use super::probes::{line_integral_exact, probe_line};
use super::vortex::VortexField;
use super::vtu::{VtuData, read_vtu_file, write_vtu};
use super::{TetLocator, TetMesh, V3};
use serde_json::{Value as Json, json};

fn s_arg<'a>(a: &'a Json, k: &str) -> Option<&'a str> {
    a.get(k).and_then(|v| v.as_str())
}

fn req<'a>(a: &'a Json, k: &str) -> Result<&'a str, String> {
    s_arg(a, k).ok_or_else(|| format!("'{k}' is required"))
}

fn f_arg(a: &Json, k: &str) -> Option<f64> {
    a.get(k).and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())))
}

fn v3_arg(a: &Json, k: &str) -> Result<V3, String> {
    let arr = a.get(k).and_then(|v| v.as_array()).ok_or_else(|| format!("'{k}' must be an array [x, y, z]"))?;
    if arr.len() != 3 {
        return Err(format!("'{k}' must have 3 numbers"));
    }
    let mut o = [0.0; 3];
    for i in 0..3 {
        o[i] = arr[i].as_f64().ok_or_else(|| format!("'{k}' must hold numbers"))?;
    }
    Ok(o)
}

fn pretty(j: Json) -> Result<String, String> {
    serde_json::to_string_pretty(&j).map_err(|e| e.to_string())
}

/// A volume mesh from a `.vtu` (with its data) or any mesh format of `fe::io::read_volume_mesh`.
fn load_case(path: &str) -> Result<VtuData, String> {
    if path.to_lowercase().ends_with(".vtu") {
        read_vtu_file(path)
    } else {
        let m = crate::fe::io::read_volume_mesh(path)?;
        Ok(VtuData { mesh: TetMesh::from_fe(&m)?, ..Default::default() })
    }
}

/// Scalar nodal field by name: a point array, a cell array averaged to the nodes, or a component of
/// a vector (`u.x`, `u.y`, `u.z`, also `u_x`).
fn scalar_field(d: &VtuData, name: &str) -> Result<Vec<f64>, String> {
    if let Some(a) = d.point_data.get(name) {
        return a
            .scalar()
            .ok_or_else(|| format!("'{name}' has {} components; use '{name}.x' for a component", a.ncomp));
    }
    if let Some(v) = d.cell_scalar_per_tet(name) {
        return Ok(d.mesh.element_to_nodal(&v));
    }
    for sep in ['.', '_'] {
        if let Some((base, comp)) = name.rsplit_once(sep) {
            if let (Some(a), Some(k)) = (d.point_data.get(base), ["x", "y", "z"].iter().position(|c| *c == comp)) {
                if let Some(v) = a.vector() {
                    return Ok(v.iter().map(|p| p[k]).collect());
                }
            }
        }
    }
    let names: Vec<&str> = d.point_data.keys().map(|s| s.as_str()).collect();
    Err(format!("no field '{name}' (point data: {})", names.join(", ")))
}

fn field_set(d: &VtuData) -> Result<FieldSet<'_>, String> {
    let mut set = FieldSet::new(&d.mesh);
    for (name, a) in &d.point_data {
        match a.ncomp {
            1 => set.add_scalar(name, a.values.clone())?,
            3 => set.add_vector(name, a.vector().unwrap_or_default())?,
            6 | 9 => set.add_tensor(name, a.tensor().unwrap_or_default())?,
            _ => {}
        }
    }
    let cell_names: Vec<String> = d.cell_data.keys().cloned().collect();
    for name in cell_names {
        if set.fields.contains_key(&name) {
            continue;
        }
        if let Some(v) = d.cell_scalar_per_tet(&name) {
            set.add_scalar(&name, d.mesh.element_to_nodal(&v))?;
        }
    }
    Ok(set)
}

fn write_text(path: &str, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|e| format!("{path}: {e}"))
}

fn stats_json(s: &field_calc::FieldStats) -> Json {
    json!({"min": s.min, "max": s.max, "mean": s.mean, "rms": s.rms, "integral": s.integral, "count": s.count})
}

/// `map_field`: maps a nodal field (or all scalar / vector fields) of the mesh in `source` onto the
/// mesh in `target`. Arguments: `source`, `target` (.vtu, .msh, .inp, ...), `field` (default: all),
/// `method` (nearest | consistent | conservative_l2 | conservative_lumped | rbf, default
/// conservative_l2), `rbf_radius` [m], `output` (.vtu to write: the target mesh with the mapped fields).
pub fn map_field(a: &Json) -> Result<String, String> {
    let src = load_case(req(a, "source")?)?;
    let dst = load_case(req(a, "target")?)?;
    let method = match s_arg(a, "method") {
        Some(m) => MapMethod::parse(m).ok_or_else(|| {
            format!("unknown method '{m}' (nearest, consistent, conservative_l2, conservative_lumped, rbf)")
        })?,
        None => MapMethod::ConservativeL2,
    };
    let radius = f_arg(a, "rbf_radius");
    let names: Vec<String> = match s_arg(a, "field") {
        Some(f) => vec![f.to_string()],
        None => src.point_data.iter().filter(|(_, v)| v.ncomp == 1 || v.ncomp == 3).map(|(k, _)| k.clone()).collect(),
    };
    if names.is_empty() {
        return Err("the source has no point data to map".into());
    }
    let mut report = Vec::new();
    let mut out_scalars: Vec<(String, Vec<f64>)> = Vec::new();
    let mut out_vectors: Vec<(String, Vec<V3>)> = Vec::new();
    for name in &names {
        if let Some(arr) = src.point_data.get(name) {
            if arr.ncomp == 3 {
                let v = arr.vector().unwrap_or_default();
                let mapped = super::mapper::map_nodal_vec(&src.mesh, &v, &dst.mesh, method, radius)?;
                let mut integral = [0.0; 3];
                let mut integral_dst = [0.0; 3];
                for c in 0..3 {
                    let col: Vec<f64> = v.iter().map(|p| p[c]).collect();
                    let colm: Vec<f64> = mapped.iter().map(|p| p[c]).collect();
                    integral[c] = src.mesh.integrate_nodal(&col);
                    integral_dst[c] = dst.mesh.integrate_nodal(&colm);
                }
                report.push(
                    json!({"field": name, "components": 3, "integral_src": integral, "integral_dst": integral_dst}),
                );
                out_vectors.push((name.clone(), mapped));
                continue;
            }
        }
        let f = scalar_field(&src, name)?;
        let r = map_nodal(&src.mesh, &f, &dst.mesh, method, radius)?;
        report.push(json!({
            "field": name, "method": r.method.name(),
            "integral_src": r.integral_src, "integral_dst": r.integral_dst,
            "rel_conservation_error": r.rel_conservation_error,
            "target_nodes_outside_source": r.n_outside,
            "uncovered_source_volume": r.uncovered_src_volume, "uncovered_target_volume": r.uncovered_dst_volume,
            "min": r.values.iter().cloned().fold(f64::INFINITY, f64::min), "max": r.values.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        }));
        out_scalars.push((name.clone(), r.values));
    }
    let mut written = Json::Null;
    if let Some(p) = s_arg(a, "output") {
        write_text(p, &write_vtu(&dst.mesh, &out_scalars, &out_vectors, &[]))?;
        written = json!(p);
    }
    pretty(
        json!({"method": method.name(), "source_nodes": src.mesh.n_nodes(), "target_nodes": dst.mesh.n_nodes(), "fields": report, "written": written}),
    )
}

/// `field_calculator`: evaluates `expression` over the fields of the `.vtu` at `path` (scalar,
/// 3-component vector, 6-component Voigt or 9-component tensor point arrays; cell arrays averaged
/// to the nodes). Optional `name` of the result and `output` (.vtu with all fields plus the result).
pub fn field_calculator(a: &Json) -> Result<String, String> {
    let d = read_vtu_file(req(a, "path")?)?;
    let expr = req(a, "expression")?;
    let name = s_arg(a, "name").unwrap_or("result");
    let set = field_set(&d)?;
    let res = field_calc::evaluate(expr, &set)?;
    let st = field_calc::stats(&res, &d.mesh.lumped_mass());
    let mut written = Json::Null;
    if let Some(p) = s_arg(a, "output") {
        let mut sc: Vec<(String, Vec<f64>)> = Vec::new();
        let mut ve: Vec<(String, Vec<V3>)> = Vec::new();
        for (k, f) in &set.fields {
            match f {
                Field::S(v) => sc.push((k.clone(), v.clone())),
                Field::V(v) => ve.push((k.clone(), v.clone())),
                Field::T(_) => {}
            }
        }
        match &res {
            Field::S(v) => sc.push((name.to_string(), v.clone())),
            Field::V(v) => ve.push((name.to_string(), v.clone())),
            Field::T(t) => {
                for (k, comp) in ["xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz"].iter().enumerate() {
                    sc.push((format!("{name}_{comp}"), t.iter().map(|m| m[k]).collect()));
                }
            }
        }
        write_text(p, &write_vtu(&d.mesh, &sc, &ve, &[]))?;
        written = json!(p);
    }
    pretty(
        json!({"expression": expr, "name": name, "type": res.kind(), "stats": stats_json(&st), "fields_available": set.fields.keys().collect::<Vec<_>>(), "written": written}),
    )
}

fn vortex_summary_json(vf: &VortexField, a: &Json) -> Json {
    let q_max = vf.summary(0.0).q_max;
    let thr = match (f_arg(a, "q_threshold"), f_arg(a, "q_fraction")) {
        (Some(t), _) => t,
        (None, Some(fr)) => fr * q_max.max(0.0),
        _ => 0.0,
    };
    let s = vf.summary(thr);
    json!({
        "q_max": s.q_max, "q_min": s.q_min, "lambda2_min": s.lambda2_min, "lambda2_max": s.lambda2_max,
        "vorticity_max": s.vorticity_max, "q_threshold": s.q_threshold,
        "core_points": s.n_core, "core_volume": s.core_volume, "total_volume": s.total_volume,
        "core_volume_fraction": if s.total_volume > 0.0 { s.core_volume / s.total_volume } else { 0.0 },
    })
}

/// `vortex_cores`: Q-criterion and lambda-2 from the velocity of a `.vtu`. Arguments: `path`,
/// `velocity` (vector array name, default: first of velocity, u, U, vel; or `ux`/`uy`/`uz` scalars),
/// `mode` (`elements` default: exact per-tet gradients; `nodes`), `q_threshold` [1/s^2] or
/// `q_fraction` of the maximum Q, `output` (.vtu with Q, lambda2, vorticity, core).
pub fn vortex_cores(a: &Json) -> Result<String, String> {
    let d = read_vtu_file(req(a, "path")?)?;
    let (ux, uy, uz): (Vec<f64>, Vec<f64>, Vec<f64>) = {
        let vname = s_arg(a, "velocity").map(|s| s.to_string()).or_else(|| {
            ["velocity", "u", "U", "vel"]
                .iter()
                .find(|n| d.point_data.get(**n).is_some_and(|x| x.ncomp == 3))
                .map(|s| s.to_string())
        });
        match vname.and_then(|n| d.point_data.get(&n).and_then(|x| x.vector())) {
            Some(v) => {
                (v.iter().map(|p| p[0]).collect(), v.iter().map(|p| p[1]).collect(), v.iter().map(|p| p[2]).collect())
            }
            None => (scalar_field(&d, "ux")?, scalar_field(&d, "uy")?, scalar_field(&d, "uz")?),
        }
    };
    let elements = s_arg(a, "mode").unwrap_or("elements") != "nodes";
    let vf = if elements {
        VortexField::on_tet_elements(&d.mesh, [&ux, &uy, &uz])
    } else {
        VortexField::on_domain(&d.mesh, [&ux, &uy, &uz], None)
    };
    let mut j = vortex_summary_json(&vf, a);
    j["mode"] = json!(if elements { "elements" } else { "nodes" });
    if let Some(p) = s_arg(a, "output") {
        let thr = j["q_threshold"].as_f64().unwrap_or(0.0);
        let core = vf.core_indicator(thr);
        let named = |v: &Vec<f64>, n: &str| (n.to_string(), v.clone());
        let list = vec![
            named(&vf.q, "Q"),
            named(&vf.lambda2, "lambda2"),
            named(&vf.vorticity, "vorticity_magnitude"),
            named(&core, "vortex_core"),
        ];
        let text = if elements { write_vtu(&d.mesh, &[], &[], &list) } else { write_vtu(&d.mesh, &list, &[], &[]) };
        write_text(p, &text)?;
        j["written"] = json!(p);
    }
    pretty(j)
}

/// Q / lambda-2 of a CFD volume frame of a case result (`omp-lbm` domains with a volume output).
/// `domain` selects a CFD domain by component name, `frame` the output frame (default: last frame
/// with a volume). Solid cells are ignored.
pub fn cfd_vortex_cores(res: &crate::run::CaseResult, a: &Json) -> Result<String, String> {
    let cfd = res.cfd.as_ref().ok_or("the result has no CFD fields")?;
    let want = s_arg(a, "domain");
    let dom = cfd
        .domains
        .iter()
        .find(|d| want.is_none_or(|w| d.comp.contains(w)) && d.frames.iter().any(|f| f.vol.is_some()))
        .ok_or("no CFD domain with a 3D volume output (enable the volume output of the cfd_domain)")?;
    let fi = match f_arg(a, "frame") {
        Some(f) => f as usize,
        None => dom.frames.iter().rposition(|f| f.vol.is_some()).unwrap_or(0),
    };
    let fr = dom.frames.get(fi).ok_or_else(|| format!("no frame {fi} (0..{})", dom.frames.len()))?;
    let vol = fr.vol.as_ref().ok_or_else(|| format!("frame {fi} has no volume"))?;
    let grid = Grid3::from_cfd_volume(vol, fr.lo(dom.axes), dom.size)?;
    let u = |k: &str| grid.fields.get(k).cloned().unwrap_or_default();
    let (ux, uy, uz) = (u("ux"), u("uy"), u("uz"));
    let valid: Option<Vec<bool>> =
        if grid.solid.is_empty() { None } else { Some(grid.solid.iter().map(|s| !s).collect()) };
    let vf = VortexField::on_domain(&grid, [&ux, &uy, &uz], valid.as_deref());
    let mut j = vortex_summary_json(&vf, a);
    j["domain"] = json!(dom.comp);
    j["frame"] = json!(fi);
    j["time"] = json!(fr.t);
    j["cells"] = json!(grid.n);
    pretty(j)
}

/// `probe_line`: samples a scalar field of a `.vtu` along a line. Arguments: `path`, `field`,
/// `start`, `end` ([x, y, z] m), `n` samples (default 50; at most 2000), `exact` (default true:
/// also the exact piecewise-linear line integral).
pub fn probe_line_tool(a: &Json) -> Result<String, String> {
    let d = read_vtu_file(req(a, "path")?)?;
    let f = scalar_field(&d, req(a, "field")?)?;
    let (p0, p1) = (v3_arg(a, "start")?, v3_arg(a, "end")?);
    let n = f_arg(a, "n").map(|v| v as usize).unwrap_or(50).clamp(2, 2000);
    let loc = TetLocator::new(&d.mesh);
    let lp = probe_line(&loc, &f, p0, p1, n);
    let mut j = json!({
        "start": p0, "end": p1, "n": n,
        "samples": lp.s.iter().zip(&lp.values).map(|(s, v)| json!([s, v])).collect::<Vec<_>>(),
        "trapezoid_integral": lp.integral(),
    });
    if let Some((mn, mx, mean)) = lp.stats() {
        j["min"] = json!(mn);
        j["max"] = json!(mx);
        j["mean"] = json!(mean);
    }
    if a.get("exact").and_then(|v| v.as_bool()).unwrap_or(true) {
        let ex = line_integral_exact(&loc, &f, p0, p1);
        j["exact_integral"] = json!(ex.integral);
        j["length_inside"] = json!(ex.length_inside);
        j["breakpoints"] = json!(ex.breakpoints.len());
    }
    pretty(j)
}

/// `diff_cases`: difference of the fields of two `.vtu` cases on the mesh of A (mesh B is mapped
/// when it differs). Arguments: `a`, `b`, `field` (default: every common scalar), `method`
/// (default consistent), `output` (.vtu on the mesh of A with `<field>_diff`).
pub fn diff_cases(a: &Json) -> Result<String, String> {
    let ca = read_vtu_file(req(a, "a")?)?;
    let cb = read_vtu_file(req(a, "b")?)?;
    let method = match s_arg(a, "method") {
        Some(m) => Some(MapMethod::parse(m).ok_or_else(|| format!("unknown method '{m}'"))?),
        None => None,
    };
    let names: Vec<String> = match s_arg(a, "field") {
        Some(f) => vec![f.to_string()],
        None => ca
            .point_data
            .iter()
            .filter(|(k, v)| v.ncomp == 1 && cb.point_data.get(*k).is_some_and(|x| x.ncomp == 1))
            .map(|(k, _)| k.clone())
            .collect(),
    };
    if names.is_empty() {
        return Err("the cases have no common scalar point field".into());
    }
    let mut rows = Vec::new();
    let mut out: Vec<(String, Vec<f64>)> = Vec::new();
    for n in &names {
        let fa = scalar_field(&ca, n)?;
        let fb = scalar_field(&cb, n)?;
        let r = diff_field(n, &ca.mesh, &fa, &cb.mesh, &fb, method)?;
        rows.push(json!({
            "field": n, "same_mesh": r.same_mesh, "method": r.method,
            "l1": r.l1, "l2": r.l2, "linf": r.linf, "rel_l2": r.rel_l2,
            "max_at": r.max_at, "max_value": r.max_value, "target_nodes_outside": r.n_outside,
        }));
        out.push((format!("{n}_diff"), r.diff));
    }
    let mut written = Json::Null;
    if let Some(p) = s_arg(a, "output") {
        write_text(p, &write_vtu(&ca.mesh, &out, &[], &[]))?;
        written = json!(p);
    }
    pretty(json!({"same_mesh": same_mesh(&ca.mesh, &cb.mesh), "fields": rows, "written": written}))
}

/// Command line front end: `omp-cli post3d <map|calc|vortex|probe|diff|demo> key=value ...` with the
/// keys of the matching tool (`map` = `map_field`, `calc` = `field_calculator`, `vortex` =
/// `vortex_cores`, `probe` = `probe_line`, `diff` = `diff_cases`). Values are JSON when they parse
/// as JSON (`n=11`, `start=[0,0,0]`), else text. `demo` runs the thermal-to-structural mapping
/// workflow and prints its report.
pub fn cli(args: &[String]) -> Result<String, String> {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("");
    let mut obj = serde_json::Map::new();
    for kv in args.iter().skip(1) {
        let (k, v) = kv.split_once('=').ok_or_else(|| format!("expected key=value, got '{kv}'"))?;
        let val = serde_json::from_str::<Json>(v)
            .ok()
            .filter(|j| !j.is_string())
            .unwrap_or_else(|| Json::String(v.to_string()));
        obj.insert(k.to_string(), val);
    }
    let a = Json::Object(obj);
    match sub {
        "map" => map_field(&a),
        "calc" => field_calculator(&a),
        "vortex" => vortex_cores(&a),
        "probe" => probe_line_tool(&a),
        "diff" => diff_cases(&a),
        "demo" => Ok(super::workflow::demo_report_text(&super::workflow::thermal_to_structural_demo()?)),
        _ => Err("usage: omp-cli post3d <map|calc|vortex|probe|diff|demo> key=value ... (keys as the MCP tools map_field, field_calculator, vortex_cores, probe_line, diff_cases)".into()),
    }
}
