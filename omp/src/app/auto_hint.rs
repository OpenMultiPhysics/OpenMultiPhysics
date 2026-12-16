//! Computes the actual effective value used by the solver when a component input is set to
//! "auto" / "automatic" (or `0`, `< 0`, `-1`, or empty text meaning automatic), so the
//! properties panel can display it inline right next to the input box.

use super::props::ExprCtx;
use super::viewkit::{fmt_unit, fmt2};
use omp::library::ParamDef;
use omp::model::{Component, Project, Value};

/// Evaluates a numeric attribute on `c` using the active case `ex`, falling back to `default`.
fn eval_num(c: &Component, key: &str, ex: &ExprCtx, default: f64) -> f64 {
    match c.params.get(key) {
        Some(Value::Num(v)) => *v,
        Some(Value::Int(i)) => *i as f64,
        Some(Value::Param(t)) => ex.cases.eval(t, ex.case).ok().unwrap_or(default),
        _ => default,
    }
}

/// Evaluates a 3-vector attribute on `c` using the active case `ex`, falling back to `default`.
fn eval_vec3(c: &Component, key: &str, ex: &ExprCtx, default: [f64; 3]) -> [f64; 3] {
    match c.params.get(key) {
        Some(Value::Vec3(v)) => *v,
        Some(Value::Param(t)) => {
            let parts: Vec<&str> = t.split(';').collect();
            if parts.len() == 3 {
                let x = ex.cases.eval(parts[0].trim(), ex.case).ok().unwrap_or(default[0]);
                let y = ex.cases.eval(parts[1].trim(), ex.case).ok().unwrap_or(default[1]);
                let z = ex.cases.eval(parts[2].trim(), ex.case).ok().unwrap_or(default[2]);
                [x, y, z]
            } else {
                default
            }
        }
        _ => default,
    }
}

fn choice_str<'a>(c: &'a Component, key: &str) -> &'a str {
    match c.params.get(key) {
        Some(Value::Choice(s)) | Some(Value::Text(s)) => s.as_str(),
        _ => "",
    }
}

fn bool_val(c: &Component, key: &str, default: bool) -> bool {
    match c.params.get(key) {
        Some(Value::Bool(b)) => *b,
        _ => default,
    }
}

/// Formats a physical scalar cleanly (converting to `disp_unit` if non-empty and convertible,
/// or using compact engineering prefixes for seconds / small values).
fn fmt_val(v: f64, native_unit: &str, disp_unit: &str) -> String {
    if !disp_unit.is_empty() && !native_unit.is_empty() {
        if let Some(conv) = omp::units::convert(v, native_unit, disp_unit) {
            return fmt_unit(conv, disp_unit);
        }
    }
    if native_unit == "s" && v > 0.0 {
        if v < 1e-6 {
            return format!("{} ns", fmt2(v * 1e9));
        } else if v < 1e-3 {
            return format!("{} µs", fmt2(v * 1e6));
        } else if v < 1.0 {
            return format!("{} ms", fmt2(v * 1e3));
        }
    }
    fmt_unit(v, native_unit)
}

/// Finds all components directly wired to `(comp.id, iface)` (or any interface if `iface` is `None`).
fn connected_comps<'a>(project: &'a Project, comp_id: u32, iface: Option<&str>) -> Vec<&'a Component> {
    let mut out = Vec::new();
    for cn in &project.connections {
        let other = if cn.a.comp == comp_id && iface.is_none_or(|f| cn.a.interface == f) {
            Some(cn.b.comp)
        } else if cn.b.comp == comp_id && iface.is_none_or(|f| cn.b.interface == f) {
            Some(cn.a.comp)
        } else {
            None
        };
        if let Some(oid) = other
            && let Some(oc) = project.comp(oid)
            && !out.iter().any(|x: &&Component| x.id == oc.id)
        {
            out.push(oc);
        }
    }
    out
}

/// Resolves the actual effective value for a component parameter when it is set to an
/// "auto" / "0 = auto" / "< 0 = auto" / empty-for-auto state.
///
/// Returns `Some((short_badge, tooltip_explanation))` to display right of the input box.
pub fn resolve(
    project: &Project,
    comp: &Component,
    p: &ParamDef,
    val: &Value,
    ex: &ExprCtx,
    resolved: &[(u32, String, [f64; 3])],
    disp_unit: &str,
) -> Option<(String, String)> {
    let kind = comp.kind.as_str();
    let key = p.key;

    let num_v: Option<f64> = match val {
        Value::Num(v) => Some(*v),
        Value::Param(t) => ex.cases.eval(t, ex.case).ok(),
        _ => None,
    };
    let int_v: Option<i64> = match val {
        Value::Int(i) => Some(*i),
        Value::Num(v) => Some(*v as i64),
        _ => None,
    };
    let text_v: Option<&str> = match val {
        Value::Text(s) | Value::Choice(s) => Some(s.as_str()),
        _ => None,
    };

    // ------------------------------------------------------------------ 1. Mechanics / Joints / FEA
    if key == "loc_mode" {
        if let Some(m) = text_v
            && (m.starts_with("Auto") || m == "Interface")
        {
            if let Some((_, desc, pos)) = resolved.iter().find(|(cid, _, _)| *cid == comp.id) {
                let s = format!("({}, {}, {}) m", fmt2(pos[0]), fmt2(pos[1]), fmt2(pos[2]));
                let tip = format!("Resolved joint location: {s}\n({desc})");
                return Some((s, tip));
            }
            return Some((
                "between parts".into(),
                "Resolved automatically from connected part bounds at assembly.".into(),
            ));
        }
    }

    if matches!(kind, "tsda" | "lin_actuator") && matches!(key, "l0" | "offset") {
        if let Some(v) = num_v
            && v < 0.0
        {
            let pa = eval_vec3(comp, "pa", ex, [0.0; 3]);
            let pb = eval_vec3(comp, "pb", ex, [0.0; 3]);
            let d = ((pb[0] - pa[0]).powi(2) + (pb[1] - pa[1]).powi(2) + (pb[2] - pa[2]).powi(2)).sqrt();
            let s = fmt_val(d, "m", disp_unit);
            return Some((s.clone(), format!("Automatic initial distance |pb − pa| = {s}")));
        }
    }

    if kind == "universal" && key == "axis_b" {
        if let Value::Vec3(v) = val {
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if len <= 1e-12 {
                return Some((
                    "⊥ axis A".into(),
                    "Automatic: cross arms oriented perpendicular to shaft axis A.".into(),
                ));
            }
        }
    }

    if kind == "granular" && key == "layers" && int_v == Some(0) {
        let r = eval_num(comp, "r", ex, 0.02).max(1e-6);
        let sz = eval_vec3(comp, "size", ex, [0.4, 0.4, 0.4]);
        let nz = ((sz[2] - 2.0 * r) / (2.02 * r)).floor().max(0.0) as i64 + 1;
        return Some((
            format!("{nz} layers"),
            format!("Uncapped: fills box height ({} m) → {nz} layers.", fmt2(sz[2])),
        ));
    }

    if kind == "fe_line" && matches!(key, "stress_c" | "stress_area" | "stress_inertia") {
        if let Some(v) = num_v
            && v <= 0.0
        {
            let wy = eval_num(comp, "wy", ex, 0.04).max(1e-9);
            let wz = eval_num(comp, "wz", ex, 0.04).max(1e-9);
            let circ = choice_str(comp, "section").to_lowercase().contains("circ");
            match key {
                "stress_c" => {
                    let c0 = 0.5 * wy;
                    let s = fmt_val(c0, "m", disp_unit);
                    return Some((s.clone(), format!("Automatic outer fibre distance: 0.5 × wy = {s}")));
                }
                "stress_area" => {
                    let a0 = if circ { std::f64::consts::FRAC_PI_4 * wy * wy } else { wy * wz };
                    let s = fmt_val(a0, "m²", disp_unit);
                    return Some((s.clone(), format!("Automatic cross-section area = {s}")));
                }
                "stress_inertia" => {
                    let i0 = if circ { std::f64::consts::PI * wy.powi(4) / 64.0 } else { wz * wy.powi(3) / 12.0 };
                    let s = fmt_val(i0, "m⁴", disp_unit);
                    return Some((s.clone(), format!("Automatic second moment of area I = {s}")));
                }
                _ => {}
            }
        }
    }

    // ------------------------------------------------------------------ 2. Electrical Circuits & Drives
    if matches!(kind, "el_foc" | "el_dc_ctrl") && key == "j_est" {
        if let Some(v) = num_v
            && v <= 0.0
        {
            let target_kind = if kind == "el_foc" { "el_pmsm" } else { "el_dcm" };
            for oc in connected_comps(project, comp.id, None) {
                if oc.kind == target_kind {
                    let j = eval_num(oc, "j", ex, 0.0);
                    if j > 0.0 {
                        let s = fmt_val(j, "kg·m²", disp_unit);
                        return Some((s.clone(), format!("Automatic: uses wired motor '{}' inertia J = {s}", oc.name)));
                    }
                }
            }
            return Some(("motor J".into(), "Automatic: uses the wired motor's rotor inertia J.".into()));
        }
    }

    if matches!(kind, "el_foc" | "el_vhz" | "el_dc_ctrl" | "el_afe_ctrl" | "el_dab_ctrl") && key == "ts" {
        if let Some(v) = num_v
            && v <= 0.0
        {
            for oc in connected_comps(project, comp.id, Some("cmd")) {
                let fsw = eval_num(oc, "fsw", ex, 0.0);
                if fsw > 0.0 {
                    let ts = 1.0 / fsw;
                    let s = fmt_val(ts, "s", disp_unit);
                    return Some((s.clone(), format!("Automatic: 1 / fsw of '{}' ({} Hz) = {s}", oc.name, fmt2(fsw))));
                }
            }
            let s = fmt_val(1e-4, "s", disp_unit);
            return Some((s.clone(), format!("Automatic: 1 / fsw of connected converter (fallback {s}).")));
        }
    }

    if kind == "el_adc" && key == "ts" && num_v.is_some_and(|v| v <= 0.0) {
        return Some(("clk pin".into(), "Automatic: samples on rising edges of the clk pin.".into()));
    }

    if kind == "el_resistor" && key == "ntc_b" && num_v.is_some_and(|v| v <= 0.0) {
        let a = eval_num(comp, "alpha_r", ex, 0.0);
        return Some((
            format!("linear α={}", fmt2(a)),
            "0 uses the linear temperature coefficient α instead of NTC B-equation.".into(),
        ));
    }

    if matches!(kind, "el_vsource" | "el_isource") && key == "period" && num_v.is_some_and(|v| v <= 0.0) {
        return Some(("single pulse".into(), "0 produces a single non-repeating pulse.".into()));
    }

    if kind == "el_solenoid" && key == "force_lut" && text_v.is_some_and(|s| s.trim().is_empty()) {
        return Some((
            "co-energy ∂ψ/∂x".into(),
            "Automatic: computes force from the co-energy derivative of the flux LUT.".into(),
        ));
    }

    if kind == "el_vhz" && key == "ramp" && num_v.is_some_and(|v| v <= 0.0) {
        return Some(("unlimited".into(), "0 disables the frequency slew-rate limit.".into()));
    }

    if matches!(kind, "el_npn" | "el_pnp") && key == "var" && num_v.is_some_and(|v| v <= 0.0) {
        return Some(("∞ (ideal)".into(), "0 sets 1/V_AR = 0 (ideal infinite reverse Early voltage).".into()));
    }

    // ------------------------------------------------------------------ 3. Control
    if kind == "ctl_pid" && key == "ts" && num_v.is_some_and(|v| v <= 0.0) {
        let dt = project.study.dt;
        let s = fmt_val(dt, "s", disp_unit);
        return Some((s.clone(), format!("Automatic: updates every Run Setup step (dt = {s}).")));
    }

    if kind == "ctl_pid" && key == "kd_tau" && num_v.is_some_and(|v| v <= 0.0) {
        return Some(("unfiltered".into(), "0 disables derivative low-pass filtering.".into()));
    }

    // ------------------------------------------------------------------ 4. Gas Dynamics & Chemistry
    if kind == "gas_pipe" && key == "ncells" && int_v.is_some_and(|i| i <= 0) {
        let l = eval_num(comp, "length", ex, 1.0).max(1e-6);
        let dx = eval_num(comp, "dx", ex, 0.02).max(1e-4);
        let n = (l / dx).ceil().max(2.0) as usize;
        return Some((
            format!("{n} cells"),
            format!("Automatic: ceil(L / dx) = ceil({} / {}) = {n} cells.", fmt2(l), fmt2(dx)),
        ));
    }

    if kind == "gas_source" && key == "area" && num_v.is_some_and(|v| v <= 0.0) {
        for oc in connected_comps(project, comp.id, None) {
            if oc.kind == "gas_pipe" {
                let d = eval_num(oc, "d", ex, 0.0);
                if d > 0.0 {
                    let a = std::f64::consts::FRAC_PI_4 * d * d;
                    let s = fmt_val(a, "m²", disp_unit);
                    return Some((
                        s.clone(),
                        format!("Automatic: cross-section of connected pipe '{}' (d = {} m) = {s}", oc.name, fmt2(d)),
                    ));
                }
            }
        }
        return Some(("pipe area".into(), "Automatic: uses the connected pipe's cross-sectional area.".into()));
    }

    if (kind == "gas_setup" || omp::library::is_kind_family(kind, "chem"))
        && key == "phase"
        && text_v.is_some_and(|s| s.trim().is_empty())
    {
        return Some((
            "first phase".into(),
            "Automatic: selects the first phase defined in the mechanism file.".into(),
        ));
    }

    // ------------------------------------------------------------------ 5. CFD (omp-lbm)
    if kind == "cfd_domain" {
        match key {
            "t_span" if num_v.is_some_and(|v| v <= 0.0) => {
                let t0 = eval_num(comp, "t0", ex, 300.0);
                let dim3 = choice_str(comp, "dim").contains("3D") || eval_num(comp, "nz", ex, 1.0) > 1.0;
                let mut dt_max = 0.0_f64;
                let mut unknown = false;
                for oc in connected_comps(project, comp.id, None) {
                    if oc.kind == "cfd_body" {
                        let tw = eval_num(oc, "t_wall", ex, 0.0);
                        if tw > 0.0 {
                            dt_max = dt_max.max((tw - t0).abs());
                        }
                        if !connected_comps(project, oc.id, Some("heat")).is_empty() {
                            unknown = true;
                        }
                    } else if oc.kind == "cfd_inlet" {
                        let ti = eval_num(oc, "t_in", ex, 0.0);
                        if ti > 0.0 {
                            dt_max = dt_max.max((ti - t0).abs());
                        }
                    }
                }
                let floor = if unknown || dt_max <= 0.0 { 50.0 } else { 0.0 };
                let ts =
                    if dt_max > 0.0 { (if dim3 { dt_max / 3.0 } else { dt_max }).max(floor) } else { 50.0 }.max(1e-3);
                let s = fmt_val(ts, "K", disp_unit);
                return Some((
                    s.clone(),
                    format!("Automatic temperature scale estimated from domain/body temperatures: {s}"),
                ));
            }
            "u_ref" if num_v.is_some_and(|v| v <= 0.0) => {
                let u_inf = eval_vec3(comp, "u_inf", ex, [0.0; 3]);
                let mut u_max = (u_inf[0].powi(2) + u_inf[1].powi(2) + u_inf[2].powi(2)).sqrt();
                for oc in connected_comps(project, comp.id, None) {
                    if oc.kind == "cfd_body" {
                        u_max = u_max.max(eval_num(oc, "u_max", ex, 0.0).abs());
                    } else if oc.kind == "cfd_rotor" {
                        let rpm = eval_num(oc, "rpm", ex, 0.0).abs();
                        let r = eval_num(oc, "radius", ex, 0.0).abs();
                        if rpm > 0.0 && r > 0.0 {
                            let tip = rpm * std::f64::consts::PI / 30.0 * r;
                            u_max = u_max.max(tip.hypot(u_max));
                        }
                    }
                }
                let u = if u_max > 0.0 { u_max } else { 1.0 };
                let s = fmt_val(u, "m/s", disp_unit);
                return Some((
                    s.clone(),
                    format!("Automatic reference speed (from U∞, rotors, bodies; fallback 1 m/s): {s}"),
                ));
            }
            "device" if int_v.is_some_and(|i| i < 0) => {
                return Some(("fastest GPU".into(), "Automatic: omp-lbm selects the fastest available compute device (preferring CUDA when present, else wgpu).".into()));
            }
            "devices" if text_v.is_some_and(|s| s.trim().is_empty()) => {
                let dev = match comp.params.get("device") {
                    Some(Value::Int(i)) => *i,
                    _ => -1,
                };
                if dev < 0 {
                    return Some((
                        "single (fastest GPU)".into(),
                        "Empty: runs on a single device using the 'Compute device' setting (fastest GPU).".into(),
                    ));
                }
                return Some((
                    format!("single (device #{dev})"),
                    format!("Empty: runs on a single device using 'Compute device' = {dev}."),
                ));
            }
            "precision" if text_v.is_some_and(|s| s.starts_with("Automatic")) => {
                let dim3 = choice_str(comp, "dim").contains("3D") || eval_num(comp, "nz", ex, 1.0) > 1.0;
                let prec = if dim3 { "FP16S" } else { "FP32" };
                return Some((prec.into(), format!("Automatic: selects {prec} based on domain dimension.")));
            }
            "vol_cells" if int_v.is_some_and(|i| i <= 0) => {
                return Some((
                    "plane only".into(),
                    "0 disables volume output; only the stored output plane is saved.".into(),
                ));
            }
            "y_amb" if text_v.is_some_and(|s| s.trim().is_empty()) => {
                let ox = project
                    .components
                    .iter()
                    .find(|c| c.kind == "gas_setup")
                    .map(|c| choice_str(c, "oxidizer"))
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("O2:1, N2:3.76");
                return Some((ox.to_string(), format!("Automatic: uses oxidizer composition '{ox}'.")));
            }
            "r_fuels" if text_v.is_some_and(|s| s.trim().is_empty()) => {
                return Some((
                    "all fuel species".into(),
                    "Automatic: reacts every fuel species present in the transported species list.".into(),
                ));
            }
            "r_ea" if num_v.is_some_and(|v| v <= 0.0) => {
                return Some((
                    "Westbrook–Dryer".into(),
                    "Automatic: uses tabulated Westbrook–Dryer (1981) activation energy for each fuel.".into(),
                ));
            }
            _ => {}
        }
    }

    if kind == "cfd_body" && num_v.is_some_and(|v| v <= 0.0) {
        match key {
            "a_ref" => {
                return Some((
                    "frontal area".into(),
                    "Automatic: projected frontal area of the body geometry along the flow direction.".into(),
                ));
            }
            "l_char" => {
                return Some((
                    "flow length".into(),
                    "Automatic: diameter for spheres/cylinders, or streamwise length of the body geometry.".into(),
                ));
            }
            "area" => {
                return Some((
                    "surface area".into(),
                    "Automatic: total wetted surface area of the body geometry.".into(),
                ));
            }
            _ => {}
        }
    }

    if kind == "cfd_inlet" && key == "x_in" && text_v.is_some_and(|s| s.trim().is_empty()) {
        return Some((
            "ambient y_amb".into(),
            "Automatic: uses the ambient composition of the connected CFD domain.".into(),
        ));
    }

    // ------------------------------------------------------------------ 5b. SPH (per-component particle detail)
    let sph_asset_bounds = |asset_id: u32| -> Option<([f64; 3], [f64; 3], bool)> {
        let asset = project.geometry(asset_id)?;
        let env = omp::geom::eval::case_env(ex.cases, ex.case);
        if let Ok(Some(prim)) = asset.single_primitive(&env) {
            match prim {
                omp::geom::eval::EvaluatedPrimitive::Box { center, size, rot_deg } => {
                    let q = omp::assemble::euler_quat(rot_deg);
                    let h = [0.5 * size[0].abs(), 0.5 * size[1].abs(), 0.5 * size[2].abs()];
                    let mut lo = [f64::INFINITY; 3];
                    let mut hi = [f64::NEG_INFINITY; 3];
                    for sx in [-1.0, 1.0] {
                        for sy in [-1.0, 1.0] {
                            for sz in [-1.0, 1.0] {
                                let r = omp::assemble::qrot(q, [sx * h[0], sy * h[1], sz * h[2]]);
                                for k in 0..3 {
                                    let v = center[k] + r[k];
                                    lo[k] = lo[k].min(v);
                                    hi[k] = hi[k].max(v);
                                }
                            }
                        }
                    }
                    return Some((lo, hi, false));
                }
                omp::geom::eval::EvaluatedPrimitive::Sphere { center, radius } => {
                    let r = radius.abs();
                    return Some((
                        [center[0] - r, center[1] - r, center[2] - r],
                        [center[0] + r, center[1] + r, center[2] + r],
                        false,
                    ));
                }
                omp::geom::eval::EvaluatedPrimitive::Cylinder { a, b, radius } => {
                    let r = radius.abs();
                    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-9);
                    let mut lo = [0.0; 3];
                    let mut hi = [0.0; 3];
                    for k in 0..3 {
                        let ak = d[k] / len;
                        let ext = r * (1.0 - ak * ak).max(0.0).sqrt();
                        lo[k] = a[k].min(b[k]) - ext;
                        hi[k] = a[k].max(b[k]) + ext;
                    }
                    return Some((lo, hi, false));
                }
                omp::geom::eval::EvaluatedPrimitive::Ellipsoid { center, semi, .. } => {
                    let s = [semi[0].abs(), semi[1].abs(), semi[2].abs()];
                    return Some((
                        [center[0] - s[0], center[1] - s[1], center[2] - s[2]],
                        [center[0] + s[0], center[1] + s[1], center[2] + s[2]],
                        false,
                    ));
                }
                omp::geom::eval::EvaluatedPrimitive::Rect { center, size, angle_deg } => {
                    let rad = angle_deg.to_radians();
                    let (ca, sa) = (rad.cos(), rad.sin());
                    let (hx, hy) = (0.5 * size[0].abs(), 0.5 * size[1].abs());
                    let mut lo = [f64::INFINITY, f64::INFINITY, 0.0];
                    let mut hi = [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0];
                    for [lx, ly] in [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]] {
                        let x = center[0] + ca * lx - sa * ly;
                        let y = center[1] + sa * lx + ca * ly;
                        lo[0] = lo[0].min(x);
                        lo[1] = lo[1].min(y);
                        hi[0] = hi[0].max(x);
                        hi[1] = hi[1].max(y);
                    }
                    return Some((lo, hi, true));
                }
                omp::geom::eval::EvaluatedPrimitive::Circle { center, radius } => {
                    let r = radius.abs();
                    return Some(([center[0] - r, center[1] - r, 0.0], [center[0] + r, center[1] + r, 0.0], true));
                }
                _ => {}
            }
        }
        let out = omp::geom::eval::eval_asset_cached(asset, &env, Some(&project.geometries)).ok()?;
        if !out.preview.verts.is_empty() {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for v in &out.preview.verts {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
            if lo[0].is_finite() {
                return Some((lo, hi, false));
            }
        }
        if let Some(g2) = out.geom2d.as_ref() {
            let rings = g2.region(g2.auto_tol());
            let mut lo = [f64::INFINITY, f64::INFINITY, 0.0];
            let mut hi = [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0];
            for ring in &rings {
                for v in ring {
                    lo[0] = lo[0].min(v[0]);
                    lo[1] = lo[1].min(v[1]);
                    hi[0] = hi[0].max(v[0]);
                    hi[1] = hi[1].max(v[1]);
                }
            }
            if lo[0].is_finite() {
                return Some((lo, hi, true));
            }
        }
        None
    };

    let sph_dom_axes = |dom: &Component| -> [usize; 3] {
        let plane = choice_str(dom, "plane");
        let normal_axis = if plane.starts_with("x–z") {
            1
        } else if plane.starts_with("y–z") {
            0
        } else {
            2
        };
        let (ax0, ax1) = omp::cfd::viz::plane_axes(normal_axis);
        [ax0, ax1, normal_axis]
    };

    let sph_dom_base = |dom: &Component| -> (bool, [usize; 3], [f64; 3], f64, f64) {
        let dim3 = choice_str(dom, "dim").starts_with("3D");
        let axes = sph_dom_axes(dom);
        let mut size = eval_vec3(dom, "size", ex, [1.0, 0.8, 0.6]).map(|v| v.abs().max(1e-4));
        if choice_str(dom, "wall_mode").starts_with("Geometry")
            && let Some(gref) = dom.geom.as_ref()
            && let Some((lo, hi, is_2d)) = sph_asset_bounds(gref.asset_id)
        {
            if !dim3 && is_2d {
                size[axes[0]] = (hi[0] - lo[0]).abs().max(1e-4);
                size[axes[1]] = (hi[1] - lo[1]).abs().max(1e-4);
            } else {
                for k in 0..3 {
                    size[k] = (hi[k] - lo[k]).abs().max(1e-4);
                }
            }
        }
        let explicit_dx = eval_num(dom, "dx", ex, 0.025).max(1e-5);
        let particles_across = match dom.params.get("particles_across") {
            Some(Value::Int(i)) => *i,
            _ => 40,
        };
        let detail = if !dom.params.contains_key("detail") && dom.params.contains_key("dx") {
            omp::sph::defs::DETAIL_LEVELS[5]
        } else {
            choice_str(dom, "detail")
        };
        let size_plane = if dim3 { size } else { [size[axes[0]], size[axes[1]], size[axes[2]]] };
        let dx_dom = omp::sph::defs::resolve_dx(detail, dim3, size_plane, particles_across, explicit_dx);
        let h_ratio = eval_num(dom, "h_ratio", ex, 1.3).clamp(1.05, 2.0);
        (dim3, axes, size, dx_dom, h_ratio)
    };

    let sph_liquid_raw_dx = |lc: &Component, dim3: bool, axes: [usize; 3], dx_dom: f64| -> f64 {
        let src = choice_str(lc, "source");
        let sz = eval_vec3(lc, "size", ex, [0.35, 0.55, 0.55]).map(|v| v.abs());
        let rad = eval_num(lc, "radius", ex, 0.15).abs();
        let h_cyl = eval_num(lc, "height", ex, 0.30).abs();
        let span = if src.starts_with("Geometry")
            && let Some(gref) = lc.geom.as_ref()
            && let Some((lo, hi, is_2d)) = sph_asset_bounds(gref.asset_id)
        {
            if dim3 {
                (hi[0] - lo[0]).abs().max((hi[1] - lo[1]).abs()).max((hi[2] - lo[2]).abs())
            } else if is_2d {
                (hi[0] - lo[0]).abs().max((hi[1] - lo[1]).abs())
            } else {
                (hi[axes[0]] - lo[axes[0]]).abs().max((hi[axes[1]] - lo[axes[1]]).abs())
            }
        } else if src.starts_with("Sphere") {
            2.0 * rad
        } else if src.starts_with("Cylinder") {
            (2.0 * rad).max(h_cyl)
        } else if dim3 {
            sz[0].max(sz[1]).max(sz[2])
        } else {
            sz[axes[0]].max(sz[axes[1]])
        }
        .max(1e-4);
        let detail = if !lc.params.contains_key("detail") && lc.params.contains_key("dx") {
            omp::sph::defs::REGION_DETAIL_LEVELS[6]
        } else {
            choice_str(lc, "detail")
        };
        let pa = match lc.params.get("particles_across") {
            Some(Value::Int(i)) => *i,
            _ => 24,
        };
        let edx = eval_num(lc, "dx", ex, dx_dom).max(1e-5);
        omp::sph::defs::resolve_region_dx(detail, dx_dom, dim3, span, pa, edx)
    };

    let sph_inlet_raw_dx = |ec: &Component, dim3: bool, dx_dom: f64| -> f64 {
        let opening = choice_str(ec, "opening");
        let (sa, sb, r) = (
            eval_num(ec, "size_a", ex, 0.06).abs(),
            eval_num(ec, "size_b", ex, 0.06).abs(),
            eval_num(ec, "radius", ex, 0.04).abs(),
        );
        let span = if opening.starts_with("Circle") {
            2.0 * r
        } else if dim3 {
            sa.max(sb)
        } else {
            sa
        }
        .max(1e-4);
        let detail = if !ec.params.contains_key("detail") && ec.params.contains_key("dx") {
            omp::sph::defs::REGION_DETAIL_LEVELS[6]
        } else {
            choice_str(ec, "detail")
        };
        let pa = match ec.params.get("particles_across") {
            Some(Value::Int(i)) => *i,
            _ => 8,
        };
        let edx = eval_num(ec, "dx", ex, dx_dom).max(1e-5);
        omp::sph::defs::resolve_region_dx(detail, dx_dom, dim3, span, pa, edx)
    };

    // Match `sph/link.rs`: effective kernel & wall spacing is the coarsest active liquid/inlet spacing.
    let sph_dom_resolved = |dom: &Component| -> (bool, [usize; 3], [f64; 3], f64, f64, f64) {
        let (dim3, axes, size, dx_dom, h_ratio) = sph_dom_base(dom);
        let mut dx_eff_opt: Option<f64> = None;
        for oc in connected_comps(project, dom.id, Some("objects")) {
            let child_dx = if oc.kind == "sph_liquid" {
                Some(sph_liquid_raw_dx(oc, dim3, axes, dx_dom))
            } else if oc.kind == "sph_inlet" {
                Some(sph_inlet_raw_dx(oc, dim3, dx_dom))
            } else {
                None
            };
            if let Some(cdx) = child_dx {
                dx_eff_opt = Some(dx_eff_opt.map_or(cdx, |cur| cur.max(cdx)));
            }
        }
        let dx_eff = dx_eff_opt.unwrap_or(dx_dom);
        (dim3, axes, size, dx_dom, dx_eff, h_ratio)
    };

    let sph_parent_dom = |c: &Component| -> Option<&Component> {
        connected_comps(project, c.id, Some("domain"))
            .into_iter()
            .find(|oc| oc.kind == "sph_domain")
            .or_else(|| connected_comps(project, c.id, None).into_iter().find(|oc| oc.kind == "sph_domain"))
    };

    if kind == "sph_domain" {
        let (dim3, axes, size, dx_dom, dx_eff, h_ratio) = sph_dom_resolved(comp);
        let h = h_ratio * dx_eff;
        match key {
            "detail" | "particles_across" | "dx" => {
                let s_dx = fmt_val(dx_eff, "m", if key == "dx" { disp_unit } else { "" });
                let s_h = fmt_val(h, "m", "");
                let s_r = fmt_val(2.0 * h, "m", "");
                let extra = if (dx_eff - dx_dom).abs() > 1e-9 * dx_eff.max(1.0) {
                    format!(" (coarsest active region/emitter spacing; domain base Δx = {})", fmt_val(dx_dom, "m", ""))
                } else {
                    String::new()
                };
                return Some((
                    format!("Δx = {s_dx}"),
                    format!(
                        "Resolved effective domain spacing Δx = {s_dx}{extra} (smoothing length h = {s_h}, kernel support 2h = {s_r}). Child regions/emitters set to 'Inherit from domain' use base Δx."
                    ),
                ));
            }
            "h_ratio" => {
                let s_h = fmt_val(h, "m", "");
                let s_r = fmt_val(2.0 * h, "m", "");
                return Some((
                    format!("h = {s_h}"),
                    format!(
                        "Smoothing length h = {s_h} and compact kernel support radius 2h = {s_r} for effective spacing Δx = {}.",
                        fmt_val(dx_eff, "m", "")
                    ),
                ));
            }
            "output_detail" if choice_str(comp, "output_detail").starts_with("Auto") => {
                let ext = [size[axes[0]], size[axes[1]]];
                let (fpx, vc) =
                    omp::sph::defs::resolve_output_grid("Auto (match particles)", dim3, ext, size, dx_eff, 120, 48);
                if dim3 {
                    return Some((
                        format!("{fpx} px · {vc}³"),
                        format!(
                            "Automatic field & surface grid matching particle spacing Δx: {fpx} px 2D slice and up to {vc} voxels along the longest 3D axis."
                        ),
                    ));
                }
                return Some((
                    format!("{fpx} px"),
                    format!(
                        "Automatic 2D slice resolution matching particle spacing Δx: {fpx} px along the longest axis."
                    ),
                ));
            }
            "c0" if num_v.is_some_and(|v| v <= 0.0) => {
                let use_grav = bool_val(comp, "gravity", true);
                let g = if use_grav { project.study.gravity } else { [0.0; 3] };
                let g_mag =
                    if dim3 { (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt() } else { g[axes[0]].hypot(g[axes[1]]) };
                let l_max = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[axes[0]].max(size[axes[1]]) };
                let c0 = (15.0 * (g_mag * l_max.max(dx_eff)).sqrt()).clamp(10.0, 1500.0);
                let s = fmt_val(c0, "m/s", disp_unit);
                return Some((
                    s.clone(),
                    format!("Automatic artificial sound speed 15·√(g·L) clamped to [10, 1500] m/s: {s}."),
                ));
            }
            _ => {}
        }
    }

    if kind == "sph_liquid" && matches!(key, "detail" | "particles_across" | "dx") {
        let (dim3, axes, dx_dom, dx_eff) = sph_parent_dom(comp)
            .map(|d| {
                let (d3, ax, _, d_dom, d_eff, _) = sph_dom_resolved(d);
                (d3, ax, d_dom, d_eff)
            })
            .unwrap_or((false, [0, 1, 2], 0.025, 0.025));
        let src = choice_str(comp, "source");
        let sz = eval_vec3(comp, "size", ex, [0.35, 0.55, 0.55]).map(|v| v.abs());
        let rad = eval_num(comp, "radius", ex, 0.15).abs();
        let h_cyl = eval_num(comp, "height", ex, 0.30).abs();
        let raw_dx_l = sph_liquid_raw_dx(comp, dim3, axes, dx_dom);
        let min_mixed_dx = (0.4 * dx_eff).max(1e-5);
        let dx_l = raw_dx_l.clamp(min_mixed_dx, dx_eff);
        let est_n: Option<usize> = if src.starts_with("Box") {
            let nx = (sz[axes[0]] / dx_l).round().max(1.0) as usize;
            let ny = (sz[axes[1]] / dx_l).round().max(1.0) as usize;
            let nz = if dim3 { (sz[axes[2]] / dx_l).round().max(1.0) as usize } else { 1 };
            Some(nx.saturating_mul(ny).saturating_mul(nz))
        } else if src.starts_with("Sphere") {
            let vol = if dim3 {
                (4.0 / 3.0) * std::f64::consts::PI * rad.powi(3)
            } else {
                std::f64::consts::PI * rad.powi(2)
            };
            let cell = if dim3 { dx_l.powi(3) } else { dx_l.powi(2) };
            Some((vol / cell).round().max(1.0) as usize)
        } else if src.starts_with("Cylinder") {
            let vol = if dim3 { std::f64::consts::PI * rad.powi(2) * h_cyl } else { 2.0 * rad * h_cyl };
            let cell = if dim3 { dx_l.powi(3) } else { dx_l.powi(2) };
            Some((vol / cell).round().max(1.0) as usize)
        } else {
            None
        };
        let s_dx = fmt_val(dx_l, "m", if key == "dx" { disp_unit } else { "" });
        let short = match est_n {
            Some(n) => format!("Δx = {s_dx} · ~{n}"),
            None => format!("Δx = {s_dx}"),
        };
        return Some((
            short,
            format!(
                "This liquid region seeds particles at Δx = {s_dx}{} (clamped to [0.4, 1.0]× effective domain Δx = {}).",
                est_n.map_or(String::new(), |n| format!(" (~{n} initial fluid particles)")),
                fmt_val(dx_eff, "m", "")
            ),
        ));
    }

    if kind == "sph_body" && matches!(key, "detail" | "surface_detail" | "dx") {
        let dx_eff = sph_parent_dom(comp).map(|d| sph_dom_resolved(d).4).unwrap_or(0.025);
        let b_detail = if !comp.params.contains_key("detail") && comp.params.contains_key("surface_detail") {
            omp::sph::defs::BODY_DETAIL_LEVELS[4]
        } else if !comp.params.contains_key("detail") && comp.params.contains_key("dx") {
            omp::sph::defs::BODY_DETAIL_LEVELS[5]
        } else {
            choice_str(comp, "detail")
        };
        let factor = eval_num(comp, "surface_detail", ex, 1.5);
        let edx = eval_num(comp, "dx", ex, dx_eff);
        let dx_b = omp::sph::defs::resolve_body_dx(b_detail, dx_eff, factor, edx);
        let s_dx = fmt_val(dx_b, "m", if key == "dx" { disp_unit } else { "" });
        let ratio = dx_eff / dx_b.max(1e-9);
        return Some((
            format!("Δx_b = {s_dx}"),
            format!(
                "Immersed body boundary particle spacing Δx_b = {s_dx} ({ratio:.2}× effective domain resolution; multi-layer shells use exact geometric volume mass, single-layer shells apply Akinci normalization)."
            ),
        ));
    }

    if kind == "sph_inlet" && matches!(key, "detail" | "particles_across" | "dx") {
        let (dim3, dx_dom, dx_eff) = sph_parent_dom(comp)
            .map(|d| {
                let (d3, _, _, d_dom, d_eff, _) = sph_dom_resolved(d);
                (d3, d_dom, d_eff)
            })
            .unwrap_or((false, 0.025, 0.025));
        let opening = choice_str(comp, "opening");
        let (sa, sb, r) = (
            eval_num(comp, "size_a", ex, 0.06).abs(),
            eval_num(comp, "size_b", ex, 0.06).abs(),
            eval_num(comp, "radius", ex, 0.04).abs(),
        );
        let raw_dx_e = sph_inlet_raw_dx(comp, dim3, dx_dom);
        let min_mixed_dx = (0.4 * dx_eff).max(1e-5);
        let dx_e = raw_dx_e.clamp(min_mixed_dx, dx_eff);
        let per_layer = if opening.starts_with("Circle") {
            if dim3 {
                (std::f64::consts::PI * r * r / (dx_e * dx_e)).round().max(1.0) as usize
            } else {
                (2.0 * r / dx_e).round().max(1.0) as usize
            }
        } else {
            let na = (sa / dx_e).floor().max(1.0) as usize;
            let nb = if dim3 { (sb / dx_e).floor().max(1.0) as usize } else { 1 };
            na * nb
        };
        let s_dx = fmt_val(dx_e, "m", if key == "dx" { disp_unit } else { "" });
        return Some((
            format!("Δx = {s_dx} · ~{per_layer}/layer"),
            format!(
                "Nozzle emits particles at spacing Δx = {s_dx} (~{per_layer} particles per emitted layer, clamped to [0.4, 1.0]× effective domain Δx = {}).",
                fmt_val(dx_eff, "m", "")
            ),
        ));
    }

    if kind == "sph_probe" && key == "radius_scale" {
        let (_, _, _, _, dx_eff, h_ratio) =
            sph_parent_dom(comp).map(sph_dom_resolved).unwrap_or((false, [0, 1, 2], [1.0; 3], 0.025, 0.025, 1.3));
        let scale = eval_num(comp, "radius_scale", ex, 1.0).clamp(0.5, 3.0);
        let r_sup = 2.0 * h_ratio * dx_eff * scale;
        let s_r = fmt_val(r_sup, "m", "");
        return Some((
            format!("R = {s_r}"),
            format!(
                "Shepard interpolation support radius R = 2·h·scale = {s_r} (effective domain h = {}).",
                fmt_val(h_ratio * dx_eff, "m", "")
            ),
        ));
    }

    // ------------------------------------------------------------------ 6. Magnetics
    if kind == "mag_winding" && key == "r_dc" && num_v.is_some_and(|v| v <= 0.0) {
        let solid = choice_str(comp, "winding_type").to_lowercase().contains("solid") || bool_val(comp, "solid", false);
        if solid {
            return Some((
                "from σ (FEA)".into(),
                "Solid conductor: resistance is computed from material conductivity σ in FEA.".into(),
            ));
        }
        return Some((
            "0 Ω (none)".into(),
            "0 adds no lumped DC winding resistance (only end-turn resistance if set).".into(),
        ));
    }

    if kind == "mag_motion_link" && key == "air_regions" && text_v.is_some_and(|s| s.trim().is_empty()) {
        return Some(("all air regions".into(), "Automatic: includes all regions with Air material kind.".into()));
    }

    if kind == "mag_field_probe" && key == "radius" && num_v.is_some_and(|v| v <= 0.0) {
        return Some(("point".into(), "0 evaluates the field at a single point without spatial averaging.".into()));
    }

    // ------------------------------------------------------------------ 7. Refrigeration
    if matches!(kind, "ref_condenser" | "ref_evaporator" | "ref_receiver" | "ref_accumulator" | "ref_ihx") {
        if key == "dp_mdot" && num_v.is_some_and(|v| v <= 0.0) {
            return Some(("design ṁ".into(), "Automatic: uses the steady design-cycle mass flow rate.".into()));
        }
        if key == "dp_rho" && num_v.is_some_and(|v| v <= 0.0) {
            return Some((
                "design ρ".into(),
                "Automatic: uses the element's mean density in the steady design cycle.".into(),
            ));
        }
    }

    // ------------------------------------------------------------------ 8. Acoustics / WBM
    if kind == "ac_domain" {
        if key == "radius" && num_v.is_some_and(|v| v <= 0.0) {
            return Some((
                "1.2× reach".into(),
                "Automatic: 1.2× the farthest obstacle extent from domain center (min 0.2 m).".into(),
            ));
        }
        if key == "partition" && text_v.is_some_and(|s| s.starts_with("Automatic")) {
            return Some((
                "convex pieces".into(),
                "Automatic: ear-clipping triangulation merged into convex sub-domains.".into(),
            ));
        }
        if key == "levels" && text_v.is_some_and(|s| s == "Automatic") {
            return Some((
                "by geometry".into(),
                "Automatic: separate levels for 3D spheres or ac_level components, else single truncation.".into(),
            ));
        }
    }

    if kind == "ac_obstacle" && key == "truncation" && num_v.is_some_and(|v| v <= 0.0) {
        return Some(("1.5× extent".into(), "Automatic: 1.5× the obstacle's bounding extent.".into()));
    }

    // ------------------------------------------------------------------ 9. Vehicle
    if kind == "vehicle_json" && text_v.is_some_and(|s| s.trim().is_empty()) {
        let def_name = match key {
            "vehicle_file" => Some("HMMWV_Vehicle.json"),
            "engine_file" => Some("HMMWV_EngineShafts.json"),
            "trans_file" => Some("HMMWV_AutomaticTransmissionShafts.json"),
            "tire_file" => Some("HMMWV_TMeasyTire.json"),
            _ => None,
        };
        if let Some(f) = def_name {
            return Some((f.into(), format!("Empty path defaults to bundled {f}.")));
        }
    }

    if kind == "vehicle_axle" && key == "steering" && int_v.is_some_and(|i| i < 0) {
        return Some(("none (unsteered)".into(), "-1 marks this axle as non-steered.".into()));
    }

    if kind == "vehicle_driver" && key == "path_length" {
        if let Some(given) = num_v {
            let vmax = eval_num(comp, "speed", ex, 15.0).abs().min(70.0);
            let need = vmax * project.study.t_end + 30.0;
            if given < need - 1e-6 {
                let s = fmt_val(need, "m", disp_unit);
                return Some((
                    format!("{s} (extended)"),
                    format!(
                        "Auto-extended for study duration ({} s): vmax·t_end + 30 m = {s}",
                        fmt2(project.study.t_end)
                    ),
                ));
            }
        }
    }

    // ------------------------------------------------------------------ 10. Thermal Network
    if matches!(kind, "th_convection" | "th_radiation") && key == "area" {
        let fe_wired = connected_comps(project, comp.id, Some("surface"))
            .iter()
            .any(|oc| omp::library::is_kind_family(&oc.kind, "fe"));
        if fe_wired {
            return Some((
                "FE surface area".into(),
                "Surface interface is wired to an FE part: actual mesh surface area is used automatically.".into(),
            ));
        }
    }

    // ------------------------------------------------------------------ 11. Generic fallback for any other "(0 = auto)" / "Auto" labeled param
    let lbl_low = p.label.to_lowercase();
    if lbl_low.contains("auto") {
        let is_auto = num_v.is_some_and(|v| v <= 0.0)
            || int_v.is_some_and(|i| i <= 0)
            || text_v.is_some_and(|s| s.trim().is_empty() || s.to_lowercase().starts_with("auto"));
        if is_auto {
            return Some(("auto".into(), format!("Computed automatically by the solver for '{}'.", p.label)));
        }
    }

    None
}
