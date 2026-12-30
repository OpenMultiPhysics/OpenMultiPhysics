//! Upgrades models saved by earlier versions:
//! * rigid bodies: `size` → shape-specific dimensions
//! * joints and motors with an explicit `pos` → location mode "Absolute"
//! * boundary conditions and loads stored on objects (plate / solid edges and faces, beam
//!   tip loads, plate pressure, thermal face conditions) → boundary-condition components
//! * elastic and thermo-elastic bricks → FE Solid Parts with face connection areas
//! * format 0 → 1 (`renames_v1`): attributes, interfaces and choice values renamed for consistency between the
//!   physics domains (tables in `renames_v1`), chemistry pressures from bar to Pa
//! * format 1 → 2: subassemblies were added (`Project::subs`, instance components). Nothing in older files changes; the
//!   interface caches of instance blocks are rebuilt, and later upgrades of components also run on the definitions.
//! * format 2 → 3: shared [`GeometryAsset`]s (`Project::geometries`) replace `Component::legacy_fe`, `ParamKind::Geom2D`,
//!   legacy `beam` / `cable` / `plate` / `ac_cutout` components, and inline component shape attributes.
//! * choice labels renamed within format 4 (`renamed_choice_labels`): they are applied to files of every format,
//!   idempotently, because a label change does not need a format bump.
//! * format 3 → 4: project-level unified materials (`Project::materials`), 1D/2D/3D lookup tables
//!   (`Project::tables`), and versioned `physics_flags.baseline_version` were added (older models
//!   without a baseline stamp receive `"0.4.0-legacy"`).
//! * format 4 → 5: embedded SolidCraft assemblies (`AssemblyAsset::solidcraft_json`) are promoted
//!   into first-class [`crate::geom::CadDocument`]s (`Project::cad_documents`) with migrated
//!   `body_physics`, `joint_motors` and `cad_source` links on matching [`GeometryAsset`]s. Existing `GeomOp`
//!   assets stay intact as code-only `GeomOp` (converted lazily on first edit).
//!
//! # Maintenance rule for `FORMAT` bumps
//!
//! Every increment of [`crate::model::FORMAT`] must add a frozen fixture of the previous format
//! under `omp/tests/core/fixtures/format<prev>_*.json` and register a round-trip, closed-form
//! simulation, and migration-idempotency test in `omp/tests/core/`.

use crate::fe::select::DEFAULT_CREASE_ANGLE;
use crate::fe::{Area, BoolOp, ElemShape, FePart, Feature, MeshParams, PartDim, Plane, Selector, Shape};
use crate::geom::convert::{box_face_interfaces, from_fe_part, from_geom2d, rect_edge_interfaces};
use crate::geom::sync::sync_geometries;
use crate::geom::{
    BodyPhysics, BoolOpOrMod, CadDocument, CadSourceRef, CadSourceTarget, ExtrudeTarget, GeomDim, GeomEntityKind, GeomFeature,
    GeomInterfaceDef, GeomOp, GeomRef, GeomSelector, GeometryAsset, ImportSource, MeshSpec, ParamNum, ParamV3, v2_num, v3_num,
};
use crate::library::Domain;
use crate::model::{Component, FnSpec, Project, Value};
use std::collections::{BTreeMap, BTreeSet, HashSet};

fn take(c: &mut Component, k: &str) -> Option<Value> {
    c.params.remove(k)
}

fn vec3(v: &Option<Value>, d: [f64; 3]) -> [f64; 3] {
    match v {
        Some(Value::Vec3(x)) => *x,
        _ => d,
    }
}

fn s(v: &Option<Value>) -> String {
    match v {
        Some(Value::Choice(x)) | Some(Value::Text(x)) => x.clone(),
        _ => String::new(),
    }
}

fn to_param_num(v: Option<Value>, d: f64) -> ParamNum {
    match v {
        Some(Value::Num(x)) => ParamNum::Num(x),
        Some(Value::Int(i)) => ParamNum::Num(i as f64),
        Some(Value::Param(t)) => ParamNum::from(t),
        _ => ParamNum::Num(d),
    }
}

fn to_param_v3(v: Option<Value>, d: [f64; 3]) -> ParamV3 {
    match v {
        Some(Value::Vec3(x)) => v3_num(x),
        Some(Value::Param(t)) => {
            let parts: Vec<&str> = t.split(';').map(str::trim).collect();
            if parts.len() == 3 {
                [ParamNum::from(parts[0]), ParamNum::from(parts[1]), ParamNum::from(parts[2])]
            } else {
                v3_num(d)
            }
        }
        _ => v3_num(d),
    }
}

fn param_scale(p: ParamNum, k: f64) -> ParamNum {
    match p {
        ParamNum::Num(v) => ParamNum::Num(v * k),
        ParamNum::Expr(t) => {
            if k == 0.0 {
                ParamNum::Num(0.0)
            } else if (k - 1.0).abs() == 0.0 {
                ParamNum::Expr(t)
            } else {
                ParamNum::Expr(format!("{} * ({})", crate::model::fmt_num(k), t.trim()))
            }
        }
    }
}

fn param_add(a: ParamNum, b: ParamNum) -> ParamNum {
    match (a, b) {
        (ParamNum::Num(x), ParamNum::Num(y)) => ParamNum::Num(x + y),
        (ParamNum::Num(0.0), other) | (other, ParamNum::Num(0.0)) => other,
        (ParamNum::Num(x), ParamNum::Expr(t)) => {
            ParamNum::Expr(format!("{} + ({})", crate::model::fmt_num(x), t.trim()))
        }
        (ParamNum::Expr(t), ParamNum::Num(y)) => {
            if y < 0.0 {
                ParamNum::Expr(format!("({}) - {}", t.trim(), crate::model::fmt_num(-y)))
            } else {
                ParamNum::Expr(format!("({}) + {}", t.trim(), crate::model::fmt_num(y)))
            }
        }
        (ParamNum::Expr(ta), ParamNum::Expr(tb)) => ParamNum::Expr(format!("({}) + ({})", ta.trim(), tb.trim())),
    }
}

fn param_midpoint(a: ParamNum, b: ParamNum) -> ParamNum {
    match (a, b) {
        (ParamNum::Num(x), ParamNum::Num(y)) => ParamNum::Num(0.5 * (x + y)),
        (a, b) => param_scale(param_add(a, b), 0.5),
    }
}

fn param_span(lo: ParamNum, hi: ParamNum, min_abs: f64) -> ParamNum {
    match (lo, hi) {
        (ParamNum::Num(a), ParamNum::Num(b)) => ParamNum::Num((b - a).abs().max(min_abs)),
        (lo, hi) => {
            let expr_str = |p: ParamNum| match p {
                ParamNum::Num(v) => crate::model::fmt_num(v),
                ParamNum::Expr(t) => format!("({})", t.trim()),
            };
            let diff = format!("abs({} - {})", expr_str(hi), expr_str(lo));
            if min_abs > 0.0 {
                ParamNum::Expr(format!("max({diff}, {})", crate::model::fmt_num(min_abs)))
            } else {
                ParamNum::Expr(diff)
            }
        }
    }
}

fn param_clamp_min(p: ParamNum, min_val: f64) -> ParamNum {
    match p {
        ParamNum::Num(v) => ParamNum::Num(v.max(min_val)),
        ParamNum::Expr(t) => ParamNum::Expr(format!("max(({}), {})", t.trim(), crate::model::fmt_num(min_val))),
    }
}

fn param_v3_add(a: &ParamV3, b: &ParamV3) -> ParamV3 {
    [
        param_add(a[0].clone(), b[0].clone()),
        param_add(a[1].clone(), b[1].clone()),
        param_add(a[2].clone(), b[2].clone()),
    ]
}

fn param_v3_scale(a: &ParamV3, k: f64) -> ParamV3 {
    [param_scale(a[0].clone(), k), param_scale(a[1].clone(), k), param_scale(a[2].clone(), k)]
}

fn param_v3_midpoint(a: &ParamV3, b: &ParamV3) -> ParamV3 {
    [
        param_midpoint(a[0].clone(), b[0].clone()),
        param_midpoint(a[1].clone(), b[1].clone()),
        param_midpoint(a[2].clone(), b[2].clone()),
    ]
}

fn param_v3_span(lo: &ParamV3, hi: &ParamV3, min_abs: f64) -> ParamV3 {
    [
        param_span(lo[0].clone(), hi[0].clone(), min_abs),
        param_span(lo[1].clone(), hi[1].clone(), min_abs),
        param_span(lo[2].clone(), hi[2].clone(), min_abs),
    ]
}

fn eval_or_default_log(
    p: &Project,
    v: Option<&Value>,
    default: f64,
    comp_name: &str,
    attr: &str,
    reason: &str,
    log: &mut Vec<String>,
) -> f64 {
    match v {
        Some(Value::Num(x)) => *x,
        Some(Value::Int(i)) => *i as f64,
        Some(Value::Param(t)) => match p.cases.eval(t, 0) {
            Ok(val) if val.is_finite() => {
                log.push(format!("{comp_name}: '{attr}' expression [{t}] evaluated at Case 1 ({val}) for {reason}"));
                val
            }
            Ok(_) => {
                log.push(format!(
                    "{comp_name}: '{attr}' expression [{t}] evaluated to non-finite value; using default {default} for {reason}"
                ));
                default
            }
            Err(e) => {
                log.push(format!(
                    "{comp_name}: '{attr}' expression [{t}] could not be evaluated ({e}); using default {default} for {reason}"
                ));
                default
            }
        },
        _ => default,
    }
}

fn eval_param_num_log(
    p: &Project,
    pn: &ParamNum,
    default: f64,
    comp_name: &str,
    attr: &str,
    reason: &str,
    log: &mut Vec<String>,
) -> f64 {
    match pn {
        ParamNum::Num(x) => *x,
        ParamNum::Expr(t) => match p.cases.eval(t, 0) {
            Ok(val) if val.is_finite() => {
                log.push(format!("{comp_name}: '{attr}' expression [{t}] evaluated at Case 1 ({val}) for {reason}"));
                val
            }
            Ok(_) => {
                log.push(format!(
                    "{comp_name}: '{attr}' expression [{t}] evaluated to non-finite value; using default {default} for {reason}"
                ));
                default
            }
            Err(e) => {
                log.push(format!(
                    "{comp_name}: '{attr}' expression [{t}] could not be evaluated ({e}); using default {default} for {reason}"
                ));
                default
            }
        },
    }
}

fn eval_param_v3_log(
    p: &Project,
    pv: &ParamV3,
    default: [f64; 3],
    comp_name: &str,
    attr: &str,
    reason: &str,
    log: &mut Vec<String>,
) -> [f64; 3] {
    let mut out = default;
    let mut exprs = Vec::new();
    let mut had_err = false;
    for k in 0..3 {
        match &pv[k] {
            ParamNum::Num(x) => out[k] = *x,
            ParamNum::Expr(t) => {
                exprs.push(t.trim());
                match p.cases.eval(t, 0) {
                    Ok(val) if val.is_finite() => out[k] = val,
                    _ => {
                        out[k] = default[k];
                        had_err = true;
                    }
                }
            }
        }
    }
    if !exprs.is_empty() {
        let joined = exprs.join("; ");
        if had_err {
            log.push(format!(
                "{comp_name}: '{attr}' expression [{joined}] could not be fully evaluated at Case 1; using [{}, {}, {}] for {reason}",
                crate::model::fmt_num(out[0]),
                crate::model::fmt_num(out[1]),
                crate::model::fmt_num(out[2])
            ));
        } else {
            log.push(format!(
                "{comp_name}: '{attr}' expression [{joined}] evaluated at Case 1 ([{}, {}, {}]) for {reason}",
                crate::model::fmt_num(out[0]),
                crate::model::fmt_num(out[1]),
                crate::model::fmt_num(out[2])
            ));
        }
    }
    out
}

fn eval_param_v2_log(
    p: &Project,
    pv: &[ParamNum; 2],
    default: [f64; 2],
    comp_name: &str,
    attr: &str,
    reason: &str,
    log: &mut Vec<String>,
) -> [f64; 2] {
    let v3 = eval_param_v3_log(
        p,
        &[pv[0].clone(), pv[1].clone(), ParamNum::Num(0.0)],
        [default[0], default[1], 0.0],
        comp_name,
        attr,
        reason,
        log,
    );
    [v3[0], v3[1]]
}

fn parse_rows(text: &str) -> Vec<Vec<f64>> {
    text.split([';', '\n'])
        .filter_map(|row| {
            let nums: Vec<f64> = row
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|t| !t.is_empty())
                .filter_map(|t| t.parse::<f64>().ok())
                .collect();
            if nums.is_empty() { None } else { Some(nums) }
        })
        .collect()
}

fn half_param_pair(v: Option<Value>, default_len: f64) -> (ParamNum, ParamNum) {
    match to_param_num(v, default_len) {
        ParamNum::Num(l) => (ParamNum::Num(-0.5 * l), ParamNum::Num(0.5 * l)),
        ParamNum::Expr(t) => {
            let t = t.trim();
            (ParamNum::Expr(format!("-0.5 * ({t})")), ParamNum::Expr(format!("0.5 * ({t})")))
        }
    }
}

fn attach_asset(p: &mut Project, c: &mut Component, asset: GeometryAsset, profile: Option<String>) {
    let asset_id = p.add_geometry(asset);
    c.geom = Some(GeomRef { asset_id, region: None, profile, interfaces: Vec::new() });
}

fn make_box_asset_param(name: impl Into<String>, center: ParamV3, size: ParamV3, rot_deg: ParamV3) -> GeometryAsset {
    GeometryAsset {
        id: 1,
        name: name.into(),
        dim: GeomDim::D3,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: "Box".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Box { center, size, rot_deg },
        }],
        regions: Vec::new(),
        interfaces: Vec::new(),
        mesh_spec: None,
        node_overrides: Vec::new(),
        next_feature_id: 0,
        cad_link: None,
        cad_source: None,
        persistent_face_names: Vec::new(),
        external_script: None,
    }
}

fn make_box_asset(name: impl Into<String>, center: [f64; 3], size: [f64; 3], rot_deg: [f64; 3]) -> GeometryAsset {
    make_box_asset_param(name, v3_num(center), v3_num(size), v3_num(rot_deg))
}

fn hex_obj_bytes(corners: &[[f64; 3]]) -> Vec<u8> {
    let mut out = String::new();
    for p in corners {
        out.push_str(&format!("v {} {} {}\n", p[0], p[1], p[2]));
    }
    // 6 quad faces matching ac_block / WALL_FACES numbering (1-based)
    const QUADS: [[usize; 4]; 6] = [[1, 2, 3, 4], [5, 6, 7, 8], [1, 2, 6, 5], [2, 3, 7, 6], [3, 4, 8, 7], [4, 1, 5, 8]];
    for (fi, q) in QUADS.iter().enumerate() {
        out.push_str(&format!("g face_{}\n", fi + 1));
        out.push_str(&format!("f {} {} {}\n", q[0], q[1], q[2]));
        out.push_str(&format!("f {} {} {}\n", q[0], q[2], q[3]));
    }
    out.into_bytes()
}

fn hex_face_interfaces(corners: &[[f64; 3]]) -> Vec<GeomInterfaceDef> {
    const SPECS: [(&str, [usize; 4]); 6] = [
        ("hex 1-2-3-4", [0, 1, 2, 3]),
        ("hex 5-6-7-8", [4, 5, 6, 7]),
        ("hex 1-2-6-5", [0, 1, 5, 4]),
        ("hex 2-3-7-6", [1, 2, 6, 5]),
        ("hex 3-4-8-7", [2, 3, 7, 6]),
        ("hex 4-1-5-8", [3, 0, 4, 7]),
    ];
    let mut out = Vec::with_capacity(6);
    for (name, idx) in SPECS {
        let pts = [corners[idx[0]], corners[idx[1]], corners[idx[2]], corners[idx[3]]];
        let u = [pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2]];
        let v = [pts[3][0] - pts[0][0], pts[3][1] - pts[0][1], pts[3][2] - pts[0][2]];
        let nrm = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let span = pts.iter().map(|p| p[0].abs().max(p[1].abs()).max(p[2].abs())).fold(1.0, f64::max);
        out.push(GeomInterfaceDef {
            name: name.to_string(),
            entity_kind: GeomEntityKind::Face,
            selectors: vec![GeomSelector::Plane { point: pts[0], normal: nrm, tol: 1e-5 * span }],
            surface_only: true,
            frame_axis: None,
            default_domain: Some(Domain::Acoustic),
        });
    }
    out
}

/// Applies all upgrades in place; returns a description of what changed.
type PendingBcSpec = (String, Vec<(String, Value)>, String, [f32; 2]);

pub fn migrate(p: &mut Project) -> Vec<String> {
    let mut log = vec![];
    if p.format > crate::model::FORMAT {
        log.push(format!(
            "warning: model format v{} is newer than supported format v{} — some features (e.g. geometry assets) may be missing or lost if re-saved",
            p.format,
            crate::model::FORMAT
        ));
        sync_geometries(p);
        crate::subassembly::sync_instances(p);
        return log;
    }
    format_independent_upgrades(p, &mut log);
    if p.format == crate::model::FORMAT {
        if p.physics_flags.baseline_version.is_empty() {
            p.physics_flags.baseline_version =
                if p.components.is_empty() { crate::VERSION.to_string() } else { "0.4.0-legacy".to_string() };
        }
        if p.cad_documents.is_empty() && p.assemblies.iter().any(|a| a.solidcraft_json.is_some()) {
            migrate_v4_to_v5(p, &mut log);
        }
        sync_geometries(p);
        crate::subassembly::sync_instances(p);
        return log;
    }
    if p.format == 4 {
        if p.physics_flags.baseline_version.is_empty() {
            p.physics_flags.baseline_version =
                if p.components.is_empty() { crate::VERSION.to_string() } else { "0.4.0-legacy".to_string() };
        }
        migrate_v4_to_v5(p, &mut log);
        p.format = crate::model::FORMAT;
        sync_geometries(p);
        crate::subassembly::sync_instances(p);
        return log;
    }
    if p.format == 3 {
        if p.physics_flags.baseline_version.is_empty() {
            p.physics_flags.baseline_version = "0.4.0-legacy".to_string();
        }
        migrate_v4_to_v5(p, &mut log);
        p.format = crate::model::FORMAT;
        sync_geometries(p);
        crate::subassembly::sync_instances(p);
        return log;
    }
    let mut cfd_inlet_faces: Vec<(u32, String)> = vec![];
    let ids: Vec<u32> = p.components.iter().map(|c| c.id).collect();
    for id in ids {
        let Some(c) = p.comp(id).cloned() else { continue };
        let mut c = c;
        let mut new_bcs: Vec<PendingBcSpec> = vec![]; // (kind, params, interface on c, offset)
        match c.kind.as_str() {
            "wbm_acoustics" if matches!(c.params.get("mode"), Some(Value::Choice(m)) if m == "Radiation of the connected rigid body") =>
            {
                c.params
                    .insert("mode".into(), Value::Choice("Radiation of the connected body (rigid or FE solid)".into()));
                log.push(format!(
                    "{}: analysis mode renamed to 'Radiation of the connected body (rigid or FE solid)'",
                    c.name
                ));
            }
            "body" => {
                match c.params.get("size").cloned() {
                    Some(Value::Vec3(sz)) => match s(&c.params.get("shape").cloned()).as_str() {
                        "Sphere" if !c.params.contains_key("radius") => {
                            c.params.insert("radius".into(), Value::Num(sz[0]));
                        }
                        "Cylinder" if !c.params.contains_key("radius") => {
                            c.params.insert("radius".into(), Value::Num(sz[0]));
                            c.params.insert("length".into(), Value::Num(sz[1]));
                            c.params.insert("cyl_axis".into(), Value::Choice("Z".into()));
                        }
                        _ => {}
                    },
                    Some(Value::Param(t)) => {
                        let parts: Vec<&str> = t.split(';').map(str::trim).collect();
                        if parts.len() == 3 {
                            match s(&c.params.get("shape").cloned()).as_str() {
                                "Sphere" if !c.params.contains_key("radius") => {
                                    c.params.insert("radius".into(), Value::Param(parts[0].to_string()));
                                }
                                "Cylinder" if !c.params.contains_key("radius") => {
                                    c.params.insert("radius".into(), Value::Param(parts[0].to_string()));
                                    c.params.insert("length".into(), Value::Param(parts[1].to_string()));
                                    c.params.insert("cyl_axis".into(), Value::Choice("Z".into()));
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
                if let Some(Value::Num(m)) = c.params.get("mass").cloned()
                    && m > 0.0
                    && !c.params.contains_key("mass_mode")
                {
                    c.params.insert("mass_mode".into(), Value::Choice("Given mass (scaled inertia)".into()));
                }
                // "fixed" (an immovable body) used to become a Fixed Support component; it is a body
                // attribute again with the same meaning (ChBody::SetFixed), so it stays as it is
                if c.geom.is_none()
                    && (c.params.contains_key("shape")
                        || c.params.contains_key("size")
                        || c.params.contains_key("radius")
                        || c.params.contains_key("semi")
                        || c.params.contains_key("file")
                        || c.params.contains_key("vis_file"))
                {
                    let shape_name = s(&take(&mut c, "shape"));
                    let shape_kind = if shape_name.is_empty() { "Box" } else { shape_name.as_str() };
                    let sz_v = take(&mut c, "size");
                    let rad_v = take(&mut c, "radius");
                    let len_v = take(&mut c, "length");
                    let cyl_axis = s(&take(&mut c, "cyl_axis"));
                    let semi_v = take(&mut c, "semi");
                    let file_path = s(&take(&mut c, "file"));
                    let file_scale = eval_or_default_log(
                        p,
                        take(&mut c, "file_scale").as_ref(),
                        1.0,
                        &c.name,
                        "file_scale",
                        "ImportSource.scale",
                        &mut log,
                    );
                    if let Some(vf) = take(&mut c, "vis_file") {
                        let vp = s(&Some(vf));
                        if !vp.trim().is_empty() {
                            log.push(format!("{}: dropped legacy 'vis_file' ('{vp}')", c.name));
                        }
                    }

                    if shape_kind == "Point mass" {
                        c.params.insert("mass_mode".into(), Value::Choice("Point mass".into()));
                    } else {
                        let feat_op = match shape_kind {
                            "Sphere" => GeomOp::Sphere { center: v3_num([0.0; 3]), radius: to_param_num(rad_v, 0.1) },
                            "Cylinder" => {
                                let (lo, hi) = half_param_pair(len_v, 0.2);
                                let z = ParamNum::Num(0.0);
                                let (a, b) = match cyl_axis.as_str() {
                                    "X" => ([lo, z.clone(), z.clone()], [hi, z.clone(), z]),
                                    "Y" => ([z.clone(), lo, z.clone()], [z.clone(), hi, z]),
                                    _ => ([z.clone(), z.clone(), lo], [z.clone(), z, hi]),
                                };
                                GeomOp::Cylinder { a, b, radius: to_param_num(rad_v, 0.1) }
                            }
                            "Ellipsoid" => GeomOp::Ellipsoid {
                                center: v3_num([0.0; 3]),
                                semi: to_param_v3(semi_v, [0.2, 0.1, 0.1]),
                            },
                            "Mesh (OBJ)" => GeomOp::SurfaceImport {
                                src: ImportSource { path: file_path, scale: file_scale, ..Default::default() },
                            },
                            "Convex hull (points file)" => GeomOp::PointsCsv {
                                src: ImportSource { path: file_path, scale: file_scale, ..Default::default() },
                            },
                            _ => GeomOp::Box {
                                center: v3_num([0.0; 3]),
                                size: to_param_v3(sz_v, [0.2, 0.2, 0.2]),
                                rot_deg: v3_num([0.0; 3]),
                            },
                        };
                        let asset = GeometryAsset {
                            id: 1,
                            name: format!("{} Geometry", c.name),
                            dim: GeomDim::D3,
                            plane: Plane::default(),
                            features: vec![GeomFeature {
                                id: 1,
                                name: shape_kind.into(),
                                enabled: true,
                                op: BoolOpOrMod::Union,
                                region: None,
                                shape: feat_op,
                            }],
                            regions: Vec::new(),
                            interfaces: vec![GeomInterfaceDef {
                                name: "frame".into(),
                                entity_kind: GeomEntityKind::Point,
                                selectors: vec![GeomSelector::Nearest { point: [0.0; 3] }],
                                surface_only: true,
                                frame_axis: Some([0.0, 0.0, 1.0]),
                                default_domain: Some(Domain::Mech),
                            }],
                            mesh_spec: None,
                            node_overrides: Vec::new(),
                            next_feature_id: 0,
                            cad_link: None,
                            cad_source: None,
                            persistent_face_names: Vec::new(),
                            external_script: None,
                        };
                        attach_asset(p, &mut c, asset, None);
                    }
                } else if let Some(vf) = take(&mut c, "vis_file") {
                    let vp = s(&Some(vf));
                    if !vp.trim().is_empty() {
                        log.push(format!("{}: dropped legacy 'vis_file' ('{vp}')", c.name));
                    }
                }
            }
            "floor" => {
                let h_v = take(&mut c, "height");
                let sz_v = take(&mut c, "size");
                if c.geom.is_none() {
                    let h_p = to_param_num(h_v, 0.0);
                    let half_p = param_clamp_min(to_param_num(sz_v, 5.0), 1e-3);
                    let span_p = param_scale(half_p, 2.0);
                    let cz_p = param_add(h_p.clone(), ParamNum::Num(-0.1));
                    let mut asset = make_box_asset_param(
                        format!("{} Geometry", c.name),
                        [ParamNum::Num(0.0), ParamNum::Num(0.0), cz_p],
                        [span_p.clone(), span_p, ParamNum::Num(0.2)],
                        v3_num([0.0; 3]),
                    );
                    let h_num = eval_param_num_log(p, &h_p, 0.0, &c.name, "height", "GeomSelector::Nearest", &mut log);
                    asset.interfaces.push(GeomInterfaceDef {
                        name: "frame".into(),
                        entity_kind: GeomEntityKind::Point,
                        selectors: vec![GeomSelector::Nearest { point: [0.0, 0.0, h_num] }],
                        surface_only: true,
                        frame_axis: Some([0.0, 0.0, 1.0]),
                        default_domain: Some(Domain::Mech),
                    });
                    attach_asset(p, &mut c, asset, None);
                }
            }
            "conveyor" => {
                let lx_v = take(&mut c, "lx");
                let ly_v = take(&mut c, "ly");
                let lz_v = take(&mut c, "lz");
                if c.geom.is_none() {
                    let lx = to_param_num(lx_v, 2.0);
                    let ly = to_param_num(ly_v, 0.05);
                    let lz = to_param_num(lz_v, 0.5);
                    let mut asset = make_box_asset_param(
                        format!("{} Geometry", c.name),
                        v3_num([0.0; 3]),
                        [lx, ly, lz],
                        v3_num([0.0; 3]),
                    );
                    asset.interfaces.push(GeomInterfaceDef {
                        name: "frame".into(),
                        entity_kind: GeomEntityKind::Point,
                        selectors: vec![GeomSelector::Nearest { point: [0.0; 3] }],
                        surface_only: true,
                        frame_axis: Some([0.0, 0.0, 1.0]),
                        default_domain: Some(Domain::Mech),
                    });
                    attach_asset(p, &mut c, asset, None);
                }
            }
            "peri_solid" => {
                let shape_name = s(&take(&mut c, "shape"));
                let sz_v = take(&mut c, "size");
                let rad_v = take(&mut c, "radius");
                let rlo_v = take(&mut c, "region_lo");
                let rhi_v = take(&mut c, "region_hi");
                if c.geom.is_none() {
                    let rlo_p = to_param_v3(rlo_v, [-10.0, -10.0, -10.0]);
                    let rhi_p = to_param_v3(rhi_v, [-1.3, 10.0, 10.0]);
                    let rlo = eval_param_v3_log(
                        p,
                        &rlo_p,
                        [-10.0, -10.0, -10.0],
                        &c.name,
                        "region_lo",
                        "GeomSelector::Box",
                        &mut log,
                    );
                    let rhi = eval_param_v3_log(
                        p,
                        &rhi_p,
                        [-1.3, 10.0, 10.0],
                        &c.name,
                        "region_hi",
                        "GeomSelector::Box",
                        &mut log,
                    );
                    let feat_op = if shape_name == "Sphere" {
                        GeomOp::Sphere { center: v3_num([0.0; 3]), radius: to_param_num(rad_v, 1.0) }
                    } else {
                        GeomOp::Box {
                            center: v3_num([0.0; 3]),
                            size: to_param_v3(sz_v, [3.0, 1.5, 3.0]),
                            rot_deg: v3_num([0.0; 3]),
                        }
                    };
                    let asset = GeometryAsset {
                        id: 1,
                        name: format!("{} Geometry", c.name),
                        dim: GeomDim::D3,
                        plane: Plane::default(),
                        features: vec![GeomFeature {
                            id: 1,
                            name: if shape_name.is_empty() { "Box".into() } else { shape_name },
                            enabled: true,
                            op: BoolOpOrMod::Union,
                            region: None,
                            shape: feat_op,
                        }],
                        regions: Vec::new(),
                        interfaces: vec![GeomInterfaceDef {
                            name: "region".into(),
                            entity_kind: GeomEntityKind::Volume,
                            selectors: vec![GeomSelector::Box { min: rlo, max: rhi }],
                            surface_only: false,
                            frame_axis: None,
                            default_domain: Some(Domain::Mech),
                        }],
                        mesh_spec: None,
                        node_overrides: Vec::new(),
                        next_feature_id: 0,
                        cad_link: None,
                        cad_source: None,
                        persistent_face_names: Vec::new(),
                        external_script: None,
                    };
                    attach_asset(p, &mut c, asset, None);
                }
            }
            "particle_cloud" | "granular" => {
                let lo_v = take(&mut c, "lo");
                let hi_v = take(&mut c, "hi");
                if c.geom.is_none() {
                    let default_lo = if c.kind == "particle_cloud" { [-0.2, -0.2, 0.3] } else { [-0.2, -0.2, 0.0] };
                    let default_hi = if c.kind == "particle_cloud" { [0.2, 0.2, 0.8] } else { [0.2, 0.2, 0.4] };
                    let lo_p = to_param_v3(lo_v, default_lo);
                    let hi_p = to_param_v3(hi_v, default_hi);
                    let center = param_v3_midpoint(&lo_p, &hi_p);
                    let size = param_v3_span(&lo_p, &hi_p, 1e-6);
                    let asset = make_box_asset_param(format!("{} Volume", c.name), center, size, v3_num([0.0; 3]));
                    attach_asset(p, &mut c, asset, None);
                }
            }
            "cfd_domain" => {
                // the legacy `lattice` attribute was merged into `dim` by `cfd_domain_lattice`, for every format
                // the output plane of the field frames is chosen in the CFD result view now
                let had = take(&mut c, "slice").is_some() | take(&mut c, "slice_pos").is_some();
                if had {
                    log.push(format!("{}: 'Field output plane' and 'Plane position' were removed: the CFD result view chooses the plane (stored plane, or x / y / z across the box cut from the volume output)", c.name));
                }
                let center_v = take(&mut c, "center");
                let size_v = take(&mut c, "size");
                if c.geom.is_none() {
                    let is_2d = s(&c.params.get("dim").cloned()).starts_with("2D");
                    let center_p = to_param_v3(center_v, [0.0; 3]);
                    let size_p = to_param_v3(size_v, [2.0, 1.0, 1.0]);
                    if is_2d && !c.params.contains_key("depth") {
                        match &size_p[2] {
                            ParamNum::Num(z) if (*z - 1.0).abs() > 1e-12 => {
                                c.params.insert("depth".into(), Value::Num(*z));
                            }
                            ParamNum::Expr(t) => {
                                c.params.insert("depth".into(), Value::Param(t.clone()));
                            }
                            _ => {}
                        }
                    }
                    let center_num = eval_param_v3_log(
                        p,
                        &center_p,
                        [0.0; 3],
                        &c.name,
                        "center",
                        "domain boundary interfaces",
                        &mut log,
                    );
                    let size_num = eval_param_v3_log(
                        p,
                        &size_p,
                        [2.0, 1.0, 1.0],
                        &c.name,
                        "size",
                        "domain boundary interfaces",
                        &mut log,
                    );
                    let asset = if is_2d {
                        GeometryAsset {
                            id: 1,
                            name: format!("{} Domain", c.name),
                            dim: GeomDim::D2,
                            plane: Plane::default(),
                            features: vec![GeomFeature {
                                id: 1,
                                name: "Domain".into(),
                                enabled: true,
                                op: BoolOpOrMod::Union,
                                region: None,
                                shape: GeomOp::Rect {
                                    center: [center_p[0].clone(), center_p[1].clone()],
                                    size: [size_p[0].clone(), size_p[1].clone()],
                                    angle_deg: ParamNum::Num(0.0),
                                },
                            }],
                            regions: Vec::new(),
                            interfaces: rect_edge_interfaces(
                                [center_num[0], center_num[1]],
                                [size_num[0], size_num[1]],
                                0.0,
                                ["face x0", "face x1", "face y0", "face y1"],
                                Some(Domain::Fluid),
                            ),
                            mesh_spec: None,
                            node_overrides: Vec::new(),
                            next_feature_id: 0,
                            cad_link: None,
                            cad_source: None,
                            persistent_face_names: Vec::new(),
                            external_script: None,
                        }
                    } else {
                        let mut a =
                            make_box_asset_param(format!("{} Domain", c.name), center_p, size_p, v3_num([0.0; 3]));
                        a.interfaces = box_face_interfaces(
                            center_num,
                            size_num,
                            ["face x0", "face x1", "face y0", "face y1", "face z0", "face z1"],
                            Some(Domain::Fluid),
                        );
                        a
                    };
                    attach_asset(p, &mut c, asset, None);
                }
            }
            "cfd_body" => {
                let sh = s(&take(&mut c, "shape"));
                let pos_v = take(&mut c, "pos");
                let rot_v = take(&mut c, "rot");
                let size_v = take(&mut c, "size");
                let radius_v = take(&mut c, "radius");
                let length_v = take(&mut c, "length");
                let naca_v = take(&mut c, "naca");
                let chord_v = take(&mut c, "chord");
                let span_v = take(&mut c, "span");
                let file_v = take(&mut c, "file");
                let scale_v = take(&mut c, "scale");
                let points_v = take(&mut c, "points");
                if c.geom.is_none() && !sh.is_empty() && sh != "Shape of the wired body" {
                    let pos_p = to_param_v3(pos_v, [0.0; 3]);
                    let rot_p = to_param_v3(rot_v, [0.0; 3]);
                    let (dim, features) = match sh.as_str() {
                        "Box / rectangle" => {
                            let sz_p = to_param_v3(size_v, [0.2, 0.1, 0.1]);
                            (
                                GeomDim::D3,
                                vec![GeomFeature {
                                    id: 1,
                                    name: "Box".into(),
                                    enabled: true,
                                    op: BoolOpOrMod::Union,
                                    region: None,
                                    shape: GeomOp::Box { center: pos_p, size: sz_p, rot_deg: rot_p },
                                }],
                            )
                        }
                        "Sphere / circle" => {
                            let r_p = to_param_num(radius_v, 0.05);
                            (
                                GeomDim::D3,
                                vec![GeomFeature {
                                    id: 1,
                                    name: "Sphere".into(),
                                    enabled: true,
                                    op: BoolOpOrMod::Union,
                                    region: None,
                                    shape: GeomOp::Sphere { center: pos_p, radius: r_p },
                                }],
                            )
                        }
                        "Cylinder" => {
                            let r_p = to_param_num(radius_v, 0.05);
                            let (lo, hi) = half_param_pair(length_v, 0.2);
                            let mut feats = vec![GeomFeature {
                                id: 1,
                                name: "Cylinder".into(),
                                enabled: true,
                                op: BoolOpOrMod::Union,
                                region: None,
                                shape: GeomOp::Cylinder {
                                    a: [ParamNum::Num(0.0), ParamNum::Num(0.0), lo],
                                    b: [ParamNum::Num(0.0), ParamNum::Num(0.0), hi],
                                    radius: r_p,
                                },
                            }];
                            if pos_p != v3_num([0.0; 3]) || rot_p != v3_num([0.0; 3]) {
                                feats.push(GeomFeature {
                                    id: 2,
                                    name: "Placement".into(),
                                    enabled: true,
                                    op: BoolOpOrMod::Modify,
                                    region: None,
                                    shape: GeomOp::Transform {
                                        translate: pos_p,
                                        rot_deg: rot_p,
                                        scale: ParamNum::Num(1.0),
                                    },
                                });
                            }
                            (GeomDim::D3, feats)
                        }
                        "Wing / airfoil (NACA 4-digit)" => {
                            let code = {
                                let t = s(&naca_v);
                                if t.is_empty() { "0012".into() } else { t }
                            };
                            let chord_p = to_param_num(chord_v, 0.2);
                            let span_p = to_param_num(span_v, 0.6);
                            let foil = GeomFeature {
                                id: 1,
                                name: "Airfoil".into(),
                                enabled: true,
                                op: BoolOpOrMod::Union,
                                region: None,
                                shape: GeomOp::AirfoilNaca {
                                    code,
                                    chord: chord_p,
                                    origin: v2_num([0.0, 0.0]),
                                    angle_deg: ParamNum::Num(0.0),
                                    n_pts: 80,
                                },
                            };
                            let half_neg = param_scale(span_p.clone(), -0.5);
                            let origin = [pos_p[0].clone(), pos_p[1].clone(), param_add(pos_p[2].clone(), half_neg)];
                            (
                                GeomDim::D3,
                                vec![GeomFeature {
                                    id: 1,
                                    name: "Wing".into(),
                                    enabled: true,
                                    op: BoolOpOrMod::Union,
                                    region: None,
                                    shape: GeomOp::Extrude2D {
                                        profile: Box::new(ExtrudeTarget::Inline { features: vec![foil] }),
                                        origin,
                                        rot_deg: rot_p,
                                        dir: [ParamNum::Num(0.0), ParamNum::Num(0.0), span_p],
                                    },
                                }],
                            )
                        }
                        "STL file" => {
                            let path = s(&file_v);
                            let scale = eval_or_default_log(
                                p,
                                scale_v.as_ref(),
                                0.001,
                                &c.name,
                                "scale",
                                "ImportSource.scale",
                                &mut log,
                            );
                            let pos_has_expr = pos_p.iter().any(|x| matches!(x, ParamNum::Expr(_)));
                            let offset = if pos_has_expr {
                                [0.0; 3]
                            } else {
                                [
                                    pos_p[0].as_f64().unwrap_or(0.0),
                                    pos_p[1].as_f64().unwrap_or(0.0),
                                    pos_p[2].as_f64().unwrap_or(0.0),
                                ]
                            };
                            let mut feats = vec![GeomFeature {
                                id: 1,
                                name: "STL".into(),
                                enabled: true,
                                op: BoolOpOrMod::Union,
                                region: None,
                                shape: GeomOp::SurfaceImport {
                                    src: ImportSource { path, scale, offset, ..Default::default() },
                                },
                            }];
                            if pos_has_expr || rot_p != v3_num([0.0; 3]) {
                                feats.push(GeomFeature {
                                    id: 2,
                                    name: if pos_has_expr { "Placement" } else { "Rotate" }.into(),
                                    enabled: true,
                                    op: BoolOpOrMod::Modify,
                                    region: None,
                                    shape: GeomOp::Transform {
                                        translate: if pos_has_expr { pos_p } else { v3_num([0.0; 3]) },
                                        rot_deg: rot_p,
                                        scale: ParamNum::Num(1.0),
                                    },
                                });
                            }
                            (GeomDim::D3, feats)
                        }
                        "Polygon (2D)" => {
                            let pts: Vec<[f64; 2]> = parse_rows(&s(&points_v))
                                .into_iter()
                                .filter(|r| r.len() >= 2)
                                .map(|r| [r[0], r[1]])
                                .collect();
                            (
                                GeomDim::D2,
                                vec![GeomFeature {
                                    id: 1,
                                    name: "Polygon".into(),
                                    enabled: true,
                                    op: BoolOpOrMod::Union,
                                    region: None,
                                    shape: GeomOp::Polygon { pts: pts.into_iter().map(v2_num).collect() },
                                }],
                            )
                        }
                        _ => (GeomDim::D3, vec![]),
                    };
                    if !features.is_empty() {
                        let asset = GeometryAsset {
                            id: 1,
                            name: format!("{} Geometry", c.name),
                            dim,
                            plane: Plane::default(),
                            features,
                            regions: Vec::new(),
                            interfaces: Vec::new(),
                            mesh_spec: None,
                            node_overrides: Vec::new(),
                            next_feature_id: 0,
                            cad_link: None,
                            cad_source: None,
                            persistent_face_names: Vec::new(),
                            external_script: None,
                        };
                        attach_asset(p, &mut c, asset, None);
                    }
                }
            }
            "cfd_inlet" => {
                let face_val = s(&take(&mut c, "face"));
                let pos_val = take(&mut c, "pos");
                let sh_val = s(&take(&mut c, "shape"));
                let w_val = take(&mut c, "width");
                let h_val = take(&mut c, "height");
                let d_val = take(&mut c, "diameter");
                let fi = crate::cfd::defs::FACES
                    .iter()
                    .position(|x| *x == face_val)
                    .or_else(|| match face_val.as_str() {
                        "x min" | "face x0" => Some(0),
                        "x max" | "face x1" => Some(1),
                        "y min" | "face y0" => Some(2),
                        "y max" | "face y1" => Some(3),
                        "z min" | "face z0" => Some(4),
                        "z max" | "face z1" => Some(5),
                        _ => None,
                    })
                    .unwrap_or(2);
                let (b0, b1) = match fi / 2 {
                    0 => (1, 2),
                    1 => (0, 2),
                    _ => (0, 1),
                };
                let face_iface = ["face x0", "face x1", "face y0", "face y1", "face z0", "face z1"][fi];
                cfd_inlet_faces.push((id, face_iface.to_string()));
                if c.geom.is_none() {
                    let pos_p = to_param_v3(pos_val, [0.0; 3]);
                    let ctr2 = [pos_p[b0].clone(), pos_p[b1].clone()];
                    let op = if sh_val == "Circle" {
                        let radius = param_scale(to_param_num(d_val, 0.02), 0.5);
                        GeomOp::Circle { center: ctr2, radius }
                    } else {
                        GeomOp::Rect {
                            center: ctr2,
                            size: [to_param_num(w_val, 0.02), to_param_num(h_val, 0.02)],
                            angle_deg: ParamNum::Num(0.0),
                        }
                    };
                    let asset = GeometryAsset {
                        id: 1,
                        name: format!("{} Opening", c.name),
                        dim: GeomDim::D2,
                        plane: Plane::default(),
                        features: vec![GeomFeature {
                            id: 1,
                            name: "Opening".into(),
                            enabled: true,
                            op: BoolOpOrMod::Union,
                            region: None,
                            shape: op,
                        }],
                        regions: Vec::new(),
                        interfaces: Vec::new(),
                        mesh_spec: None,
                        node_overrides: Vec::new(),
                        next_feature_id: 0,
                        cad_link: None,
                        cad_source: None,
                        persistent_face_names: Vec::new(),
                        external_script: None,
                    };
                    attach_asset(p, &mut c, asset, None);
                }
            }
            "gas_rocket_nozzle" => {
                let legacy_json = take(&mut c, "geom");
                if c.geom.is_none() {
                    let src = s(&c.params.get("geom_src").cloned());
                    let mut maybe_asset = None;
                    if src == "2D geometry (profile 'wall')"
                        && let Some(Value::Text(txt)) = &legacy_json
                        && let Ok(g2) = crate::geom2d::Geom2D::from_json(txt)
                    {
                        maybe_asset = Some(from_geom2d(&g2, format!("{} Wall", c.name)));
                    }
                    if maybe_asset.is_none() {
                        let mut spec = crate::gas::nozzle::BellSpec::default();
                        spec.conical = s(&c.params.get("shape").cloned()) == crate::gas::nozzle::SHAPE_CONE;
                        spec.rt = eval_or_default_log(
                            p,
                            c.params.get("r_t"),
                            spec.rt,
                            &c.name,
                            "r_t",
                            "nozzle BellSpec",
                            &mut log,
                        );
                        spec.eps = eval_or_default_log(
                            p,
                            c.params.get("eps"),
                            spec.eps,
                            &c.name,
                            "eps",
                            "nozzle BellSpec",
                            &mut log,
                        );
                        spec.cr = eval_or_default_log(
                            p,
                            c.params.get("cr"),
                            spec.cr,
                            &c.name,
                            "cr",
                            "nozzle BellSpec",
                            &mut log,
                        );
                        spec.theta_c = eval_or_default_log(
                            p,
                            c.params.get("theta_c"),
                            spec.theta_c,
                            &c.name,
                            "theta_c",
                            "nozzle BellSpec",
                            &mut log,
                        );
                        spec.l_cyl = eval_or_default_log(
                            p,
                            c.params.get("l_cyl"),
                            spec.l_cyl,
                            &c.name,
                            "l_cyl",
                            "nozzle BellSpec",
                            &mut log,
                        );
                        spec.l_frac = eval_or_default_log(
                            p,
                            c.params.get("l_frac"),
                            spec.l_frac,
                            &c.name,
                            "l_frac",
                            "nozzle BellSpec",
                            &mut log,
                        );
                        spec.theta_n = eval_or_default_log(
                            p,
                            c.params.get("theta_n"),
                            spec.theta_n,
                            &c.name,
                            "theta_n",
                            "nozzle BellSpec",
                            &mut log,
                        );
                        spec.theta_e = eval_or_default_log(
                            p,
                            c.params.get("theta_e"),
                            spec.theta_e,
                            &c.name,
                            "theta_e",
                            "nozzle BellSpec",
                            &mut log,
                        );
                        spec.half = eval_or_default_log(
                            p,
                            c.params.get("half"),
                            spec.half,
                            &c.name,
                            "half",
                            "nozzle BellSpec",
                            &mut log,
                        );
                        if let Ok(g2) = crate::gas::nozzle::bell_geom(&spec) {
                            maybe_asset = Some(from_geom2d(&g2, format!("{} Wall", c.name)));
                        }
                    }
                    if let Some(mut asset) = maybe_asset {
                        asset.mesh_spec = None;
                        attach_asset(p, &mut c, asset, Some("wall".into()));
                    }
                }
            }
            "ac_domain" => {
                let lo_v = take(&mut c, "lo");
                let hi_v = take(&mut c, "hi");
                let _ = take(&mut c, "size");
                let reg = s(&c.params.get("region").cloned());
                let (ctr_v, r_v) = if reg == "Bounded (cavity)" {
                    (take(&mut c, "center"), take(&mut c, "radius"))
                } else {
                    (c.params.get("center").cloned(), c.params.get("radius").cloned())
                };
                if c.geom.is_none() {
                    let dim3 = s(&c.params.get("adim").cloned()) == "3D";
                    if reg == "Bounded (cavity)" {
                        let lo_p = to_param_v3(lo_v, [0.0; 3]);
                        let hi_p = to_param_v3(hi_v, [1.0, 1.0, 1.0]);
                        let asset = if dim3 {
                            let ctr_p = param_v3_midpoint(&lo_p, &hi_p);
                            let sz_p = param_v3_span(&lo_p, &hi_p, 1e-6);
                            let ctr_num = eval_param_v3_log(
                                p,
                                &ctr_p,
                                [0.5, 0.5, 0.5],
                                &c.name,
                                "lo/hi",
                                "cavity face interfaces",
                                &mut log,
                            );
                            let sz_num = eval_param_v3_log(
                                p,
                                &sz_p,
                                [1.0, 1.0, 1.0],
                                &c.name,
                                "lo/hi",
                                "cavity face interfaces",
                                &mut log,
                            );
                            let mut a =
                                make_box_asset_param(format!("{} Cavity", c.name), ctr_p, sz_p, v3_num([0.0; 3]));
                            a.interfaces = box_face_interfaces(
                                ctr_num,
                                sz_num,
                                ["x min", "x max", "y min", "y max", "z min", "z max"],
                                Some(Domain::Acoustic),
                            );
                            a
                        } else {
                            let ctr2_p = [
                                param_midpoint(lo_p[0].clone(), hi_p[0].clone()),
                                param_midpoint(lo_p[1].clone(), hi_p[1].clone()),
                            ];
                            let sz2_p = [
                                param_span(lo_p[0].clone(), hi_p[0].clone(), 1e-6),
                                param_span(lo_p[1].clone(), hi_p[1].clone(), 1e-6),
                            ];
                            let ctr_num = eval_param_v2_log(
                                p,
                                &ctr2_p,
                                [0.5, 0.5],
                                &c.name,
                                "lo/hi",
                                "cavity edge interfaces",
                                &mut log,
                            );
                            let sz_num = eval_param_v2_log(
                                p,
                                &sz2_p,
                                [1.0, 1.0],
                                &c.name,
                                "lo/hi",
                                "cavity edge interfaces",
                                &mut log,
                            );
                            GeometryAsset {
                                id: 1,
                                name: format!("{} Cavity", c.name),
                                dim: GeomDim::D2,
                                plane: Plane::default(),
                                features: vec![GeomFeature {
                                    id: 1,
                                    name: "Cavity".into(),
                                    enabled: true,
                                    op: BoolOpOrMod::Union,
                                    region: None,
                                    shape: GeomOp::Rect { center: ctr2_p, size: sz2_p, angle_deg: ParamNum::Num(0.0) },
                                }],
                                regions: Vec::new(),
                                interfaces: rect_edge_interfaces(
                                    ctr_num,
                                    sz_num,
                                    0.0,
                                    ["x min", "x max", "y min", "y max"],
                                    Some(Domain::Acoustic),
                                ),
                                mesh_spec: None,
                                node_overrides: Vec::new(),
                                next_feature_id: 0,
                                cad_link: None,
                                cad_source: None,
                                persistent_face_names: Vec::new(),
                                external_script: None,
                            }
                        };
                        attach_asset(p, &mut c, asset, None);
                    } else {
                        let ctr_p = to_param_v3(ctr_v, [0.0; 3]);
                        let r_p = to_param_num(r_v, 0.0);
                        let r_num =
                            eval_param_num_log(p, &r_p, 0.0, &c.name, "radius", "unbounded truncation asset", &mut log);
                        let fe_core_p = to_param_v3(c.params.get("fe_core").cloned(), [0.5, 0.5, 0.5]);
                        let asset = if r_num > 0.0 {
                            GeometryAsset {
                                id: 1,
                                name: format!("{} Domain", c.name),
                                dim: if dim3 { GeomDim::D3 } else { GeomDim::D2 },
                                plane: Plane::default(),
                                features: vec![GeomFeature {
                                    id: 1,
                                    name: "Truncation".into(),
                                    enabled: true,
                                    op: BoolOpOrMod::Union,
                                    region: None,
                                    shape: if dim3 {
                                        GeomOp::Sphere { center: ctr_p, radius: r_p }
                                    } else {
                                        GeomOp::Circle { center: [ctr_p[0].clone(), ctr_p[1].clone()], radius: r_p }
                                    },
                                }],
                                regions: Vec::new(),
                                interfaces: Vec::new(),
                                mesh_spec: None,
                                node_overrides: Vec::new(),
                                next_feature_id: 0,
                                cad_link: None,
                                cad_source: None,
                                persistent_face_names: Vec::new(),
                                external_script: None,
                            }
                        } else if dim3 {
                            make_box_asset_param(
                                format!("{} Domain", c.name),
                                ctr_p,
                                param_v3_scale(&fe_core_p, 2.0),
                                v3_num([0.0; 3]),
                            )
                        } else {
                            GeometryAsset {
                                id: 1,
                                name: format!("{} Domain", c.name),
                                dim: GeomDim::D2,
                                plane: Plane::default(),
                                features: vec![GeomFeature {
                                    id: 1,
                                    name: "Domain".into(),
                                    enabled: true,
                                    op: BoolOpOrMod::Union,
                                    region: None,
                                    shape: GeomOp::Circle {
                                        center: [ctr_p[0].clone(), ctr_p[1].clone()],
                                        radius: ParamNum::Num(1.0),
                                    },
                                }],
                                regions: Vec::new(),
                                interfaces: Vec::new(),
                                mesh_spec: None,
                                node_overrides: Vec::new(),
                                next_feature_id: 0,
                                cad_link: None,
                                cad_source: None,
                                persistent_face_names: Vec::new(),
                                external_script: None,
                            }
                        };
                        attach_asset(p, &mut c, asset, None);
                    }
                }
            }
            "ac_obstacle" => {
                let sh = s(&take(&mut c, "shape"));
                let ctr_v = take(&mut c, "center");
                let rad_v = take(&mut c, "radius");
                let sz_v = take(&mut c, "size");
                let sides_v = take(&mut c, "sides");
                let phase_v = take(&mut c, "phase");
                let verts_v = take(&mut c, "vertices");
                if c.geom.is_none() {
                    let dim3 = is_component_in_3d_acoustic_domain(p, id);
                    let ctr_p = to_param_v3(ctr_v, [0.0; 3]);
                    let rad_p = to_param_num(rad_v, 0.5);
                    let sz_p = to_param_v3(sz_v, [0.5, 0.5, 0.5]);
                    let sides = eval_or_default_log(
                        p,
                        sides_v.as_ref(),
                        6.0,
                        &c.name,
                        "sides",
                        "RegularPolygon.sides",
                        &mut log,
                    )
                    .round()
                    .max(3.0) as usize;
                    let phase_p = to_param_num(phase_v, 0.0);
                    let verts = parse_rows(&s(&verts_v));
                    let (dim, shape, ifaces) = if dim3 {
                        match sh.as_str() {
                            "Rectangle / box" => {
                                let ctr_num = eval_param_v3_log(
                                    p,
                                    &ctr_p,
                                    [0.0; 3],
                                    &c.name,
                                    "center",
                                    "obstacle box interfaces",
                                    &mut log,
                                );
                                let sz_num = eval_param_v3_log(
                                    p,
                                    &sz_p,
                                    [0.5, 0.5, 0.5],
                                    &c.name,
                                    "size",
                                    "obstacle box interfaces",
                                    &mut log,
                                );
                                (
                                    GeomDim::D3,
                                    GeomOp::Box { center: ctr_p, size: sz_p, rot_deg: v3_num([0.0; 3]) },
                                    box_face_interfaces(
                                        ctr_num,
                                        sz_num,
                                        ["x min", "x max", "y min", "y max", "z min", "z max"],
                                        Some(Domain::Acoustic),
                                    ),
                                )
                            }
                            _ => (
                                GeomDim::D3,
                                GeomOp::Sphere { center: ctr_p, radius: rad_p },
                                vec![GeomInterfaceDef {
                                    name: "surface".into(),
                                    entity_kind: GeomEntityKind::Face,
                                    selectors: vec![GeomSelector::All],
                                    surface_only: true,
                                    frame_axis: None,
                                    default_domain: Some(Domain::Acoustic),
                                }],
                            ),
                        }
                    } else {
                        match sh.as_str() {
                            "Rectangle / box" => {
                                let ctr2_p = [ctr_p[0].clone(), ctr_p[1].clone()];
                                let sz2_p = [sz_p[0].clone(), sz_p[1].clone()];
                                let ctr_num = eval_param_v2_log(
                                    p,
                                    &ctr2_p,
                                    [0.0, 0.0],
                                    &c.name,
                                    "center",
                                    "obstacle edge interfaces",
                                    &mut log,
                                );
                                let sz_num = eval_param_v2_log(
                                    p,
                                    &sz2_p,
                                    [0.5, 0.5],
                                    &c.name,
                                    "size",
                                    "obstacle edge interfaces",
                                    &mut log,
                                );
                                (
                                    GeomDim::D2,
                                    GeomOp::Rect { center: ctr2_p, size: sz2_p, angle_deg: ParamNum::Num(0.0) },
                                    rect_edge_interfaces(
                                        ctr_num,
                                        sz_num,
                                        0.0,
                                        ["x min", "x max", "y min", "y max"],
                                        Some(Domain::Acoustic),
                                    ),
                                )
                            }
                            "Regular polygon (2D)" => (
                                GeomDim::D2,
                                GeomOp::RegularPolygon {
                                    center: [ctr_p[0].clone(), ctr_p[1].clone()],
                                    radius: rad_p,
                                    sides,
                                    angle_deg: phase_p,
                                },
                                vec![GeomInterfaceDef {
                                    name: "surface".into(),
                                    entity_kind: GeomEntityKind::Line,
                                    selectors: vec![GeomSelector::All],
                                    surface_only: true,
                                    frame_axis: None,
                                    default_domain: Some(Domain::Acoustic),
                                }],
                            ),
                            "Polygon (vertex list, 2D)" => {
                                let pts: Vec<_> = verts
                                    .into_iter()
                                    .filter(|r| r.len() >= 2)
                                    .map(|r| {
                                        [
                                            param_add(ctr_p[0].clone(), ParamNum::Num(r[0])),
                                            param_add(ctr_p[1].clone(), ParamNum::Num(r[1])),
                                        ]
                                    })
                                    .collect();
                                (
                                    GeomDim::D2,
                                    GeomOp::Polygon { pts },
                                    vec![GeomInterfaceDef {
                                        name: "surface".into(),
                                        entity_kind: GeomEntityKind::Line,
                                        selectors: vec![GeomSelector::All],
                                        surface_only: true,
                                        frame_axis: None,
                                        default_domain: Some(Domain::Acoustic),
                                    }],
                                )
                            }
                            _ => (
                                GeomDim::D2,
                                GeomOp::Circle { center: [ctr_p[0].clone(), ctr_p[1].clone()], radius: rad_p },
                                vec![GeomInterfaceDef {
                                    name: "surface".into(),
                                    entity_kind: GeomEntityKind::Line,
                                    selectors: vec![GeomSelector::All],
                                    surface_only: true,
                                    frame_axis: None,
                                    default_domain: Some(Domain::Acoustic),
                                }],
                            ),
                        }
                    };
                    let asset = GeometryAsset {
                        id: 1,
                        name: format!("{} Geometry", c.name),
                        dim,
                        plane: Plane::default(),
                        features: vec![GeomFeature {
                            id: 1,
                            name: if sh.is_empty() { "Obstacle".into() } else { sh },
                            enabled: true,
                            op: BoolOpOrMod::Union,
                            region: None,
                            shape,
                        }],
                        regions: Vec::new(),
                        interfaces: ifaces,
                        mesh_spec: None,
                        node_overrides: Vec::new(),
                        next_feature_id: 0,
                        cad_link: None,
                        cad_source: None,
                        persistent_face_names: Vec::new(),
                        external_script: None,
                    };
                    attach_asset(p, &mut c, asset, None);
                }
            }
            "ac_block" => {
                let sh = s(&take(&mut c, "shape"));
                let verts_v = take(&mut c, "vertices");
                let corners_v = take(&mut c, "corners");
                let lo_v = take(&mut c, "lo");
                let hi_v = take(&mut c, "hi");
                if c.geom.is_none() {
                    let asset = match sh.as_str() {
                        "Polygon outline (2D)" => {
                            let pts: Vec<_> = parse_rows(&s(&verts_v))
                                .into_iter()
                                .filter(|r| r.len() >= 2)
                                .map(|r| v2_num([r[0], r[1]]))
                                .collect();
                            GeometryAsset {
                                id: 1,
                                name: format!("{} Block", c.name),
                                dim: GeomDim::D2,
                                plane: Plane::default(),
                                features: vec![GeomFeature {
                                    id: 1,
                                    name: "Polygon".into(),
                                    enabled: true,
                                    op: BoolOpOrMod::Union,
                                    region: None,
                                    shape: GeomOp::Polygon { pts },
                                }],
                                regions: Vec::new(),
                                interfaces: Vec::new(),
                                mesh_spec: None,
                                node_overrides: Vec::new(),
                                next_feature_id: 0,
                                cad_link: None,
                                cad_source: None,
                                persistent_face_names: Vec::new(),
                                external_script: None,
                            }
                        }
                        "Hexahedron (8 corners, 3D)" => {
                            let pts: Vec<[f64; 3]> = parse_rows(&s(&corners_v))
                                .into_iter()
                                .filter(|r| r.len() >= 3)
                                .map(|r| [r[0], r[1], r[2]])
                                .collect();
                            if pts.len() >= 8 {
                                let bytes = hex_obj_bytes(&pts[..8]);
                                let src = ImportSource::from_embedded(format!("{}.obj", c.name), &bytes);
                                GeometryAsset {
                                    id: 1,
                                    name: format!("{} HexBlock", c.name),
                                    dim: GeomDim::D3,
                                    plane: Plane::default(),
                                    features: vec![GeomFeature {
                                        id: 1,
                                        name: "Hexahedron".into(),
                                        enabled: true,
                                        op: BoolOpOrMod::Union,
                                        region: None,
                                        shape: GeomOp::SurfaceImport { src },
                                    }],
                                    regions: Vec::new(),
                                    interfaces: hex_face_interfaces(&pts[..8]),
                                    mesh_spec: None,
                                    node_overrides: Vec::new(),
                                    next_feature_id: 0,
                                    cad_link: None,
                                    cad_source: None,
                                    persistent_face_names: Vec::new(),
                                    external_script: None,
                                }
                            } else {
                                make_box_asset(format!("{} Block", c.name), [0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [0.0; 3])
                            }
                        }
                        _ => {
                            let lo_p = to_param_v3(lo_v, [0.0; 3]);
                            let hi_p = to_param_v3(hi_v, [1.0, 1.0, 1.0]);
                            let ctr_p = param_v3_midpoint(&lo_p, &hi_p);
                            let sz_p = param_v3_span(&lo_p, &hi_p, 1e-6);
                            let ctr_num = eval_param_v3_log(
                                p,
                                &ctr_p,
                                [0.5, 0.5, 0.5],
                                &c.name,
                                "lo/hi",
                                "block face interfaces",
                                &mut log,
                            );
                            let sz_num = eval_param_v3_log(
                                p,
                                &sz_p,
                                [1.0, 1.0, 1.0],
                                &c.name,
                                "lo/hi",
                                "block face interfaces",
                                &mut log,
                            );
                            let mut a =
                                make_box_asset_param(format!("{} Block", c.name), ctr_p, sz_p, v3_num([0.0; 3]));
                            a.interfaces = box_face_interfaces(
                                ctr_num,
                                sz_num,
                                ["x min", "x max", "y min", "y max", "z min", "z max"],
                                Some(Domain::Acoustic),
                            );
                            a
                        }
                    };
                    attach_asset(p, &mut c, asset, None);
                }
            }
            "vehicle_terrain" => {
                if c.geom.is_none() {
                    let ty = s(&c.params.get("type").cloned());
                    let length_p = to_param_num(c.params.get("length").cloned(), 200.0);
                    let width_p = to_param_num(c.params.get("width").cloned(), 200.0);
                    let height_p = to_param_num(c.params.get("height").cloned(), 0.0);
                    let file = s(&c.params.get("file").cloned());
                    let maybe_asset = match ty.as_str() {
                        "Rigid box patch" | "SCM deformable soil" => Some(make_box_asset_param(
                            format!("{} Terrain", c.name),
                            [ParamNum::Num(0.0), ParamNum::Num(0.0), param_add(height_p, ParamNum::Num(-0.1))],
                            [length_p, width_p, ParamNum::Num(0.2)],
                            v3_num([0.0; 3]),
                        )),
                        "Rigid mesh (OBJ)" | "Height map (BMP)" if !file.is_empty() => Some(GeometryAsset {
                            id: 1,
                            name: format!("{} Terrain", c.name),
                            dim: GeomDim::D3,
                            plane: Plane::default(),
                            features: vec![GeomFeature {
                                id: 1,
                                name: "Terrain".into(),
                                enabled: true,
                                op: BoolOpOrMod::Union,
                                region: None,
                                shape: GeomOp::SurfaceImport { src: ImportSource::from_path(file) },
                            }],
                            regions: Vec::new(),
                            interfaces: Vec::new(),
                            mesh_spec: None,
                            node_overrides: Vec::new(),
                            next_feature_id: 0,
                            cad_link: None,
                            cad_source: None,
                            persistent_face_names: Vec::new(),
                            external_script: None,
                        }),
                        _ => None,
                    };
                    if let Some(asset) = maybe_asset {
                        attach_asset(p, &mut c, asset, None);
                    }
                }
            }
            "force" => {
                if s(&c.params.get("type").cloned()) == "Torque" {
                    c.params.insert("type".into(), Value::Choice("Moment".into()));
                }
                if c.params.contains_key("body") {
                    c.params.remove("body");
                }
            }
            "beam" => {
                let tip_load = take(&mut c, "tip_load");
                let f = take(&mut c, "tip_fn");
                let has_tip_load = match &tip_load {
                    Some(Value::Vec3(v)) => v.iter().any(|x| *x != 0.0),
                    Some(Value::Param(t)) => !t.trim().is_empty(),
                    _ => false,
                };
                if has_tip_load && let Some(tip_load) = tip_load {
                    let mut prm = vec![("dir".to_string(), tip_load)];
                    if let Some(f) = f {
                        prm.push(("fn".into(), f));
                    }
                    new_bcs.push(("force".into(), prm, "end B".into(), [90.0, 0.0]));
                }
                let a_val = take(&mut c, "a");
                let b_val = take(&mut c, "b");
                let a_p = to_param_v3(a_val, [0.0; 3]);
                let b_p = to_param_v3(b_val, [1.0, 0.0, 0.0]);
                let a_num =
                    eval_param_v3_log(p, &a_p, [0.0; 3], &c.name, "a", "endpoint interface & MeshSpec.size", &mut log);
                let b_num = eval_param_v3_log(
                    p,
                    &b_p,
                    [1.0, 0.0, 0.0],
                    &c.name,
                    "b",
                    "endpoint interface & MeshSpec.size",
                    &mut log,
                );
                let nel = eval_or_default_log(
                    p,
                    take(&mut c, "nel").as_ref(),
                    10.0,
                    &c.name,
                    "nel",
                    "MeshSpec.size",
                    &mut log,
                )
                .max(1.0);
                let len =
                    ((b_num[0] - a_num[0]).powi(2) + (b_num[1] - a_num[1]).powi(2) + (b_num[2] - a_num[2]).powi(2))
                        .sqrt();
                let h = if len > 1e-9 { (len / nel).max(1e-6) } else { 0.1 };
                let asset = GeometryAsset {
                    id: 1,
                    name: format!("{} Geometry", c.name),
                    dim: GeomDim::D1,
                    plane: Plane::default(),
                    features: vec![GeomFeature {
                        id: 1,
                        name: "Line".into(),
                        enabled: true,
                        op: BoolOpOrMod::Union,
                        region: None,
                        shape: GeomOp::Line { a: a_p, b: b_p },
                    }],
                    regions: Vec::new(),
                    interfaces: vec![
                        GeomInterfaceDef {
                            name: "end A".into(),
                            entity_kind: GeomEntityKind::Point,
                            selectors: vec![GeomSelector::Nearest { point: a_num }],
                            surface_only: true,
                            frame_axis: None,
                            default_domain: Some(Domain::Mech),
                        },
                        GeomInterfaceDef {
                            name: "end B".into(),
                            entity_kind: GeomEntityKind::Point,
                            selectors: vec![GeomSelector::Nearest { point: b_num }],
                            surface_only: true,
                            frame_axis: None,
                            default_domain: Some(Domain::Mech),
                        },
                        GeomInterfaceDef {
                            name: "all nodes".into(),
                            entity_kind: GeomEntityKind::Point,
                            selectors: vec![GeomSelector::All],
                            surface_only: true,
                            frame_axis: None,
                            default_domain: Some(Domain::Mech),
                        },
                    ],
                    mesh_spec: Some(MeshSpec {
                        enabled: true,
                        shape: ElemShape::Seg2,
                        preset: None,
                        size: h,
                        min_size: h,
                        growth: 1.3,
                        auto_refine: true,
                        crease_angle: DEFAULT_CREASE_ANGLE,
                        ext: Default::default(),
                        backend: Default::default(),
                    }),
                    node_overrides: Vec::new(),
                    next_feature_id: 0,
                    cad_link: None,
                    cad_source: None,
                    persistent_face_names: Vec::new(),
                    external_script: None,
                };
                attach_asset(p, &mut c, asset, None);
                c.kind = "fe_line".into();
                c.params.insert("element".into(), Value::Choice("Euler beam".into()));
                log.push(format!("{}: converted Straight Euler Beam to an FE Line Part", c.name));
            }
            "cable" => {
                let a_val = take(&mut c, "a");
                let b_val = take(&mut c, "b");
                let a_p = to_param_v3(a_val, [0.0; 3]);
                let b_p = to_param_v3(b_val, [1.0, 0.0, 0.0]);
                let a_num =
                    eval_param_v3_log(p, &a_p, [0.0; 3], &c.name, "a", "endpoint interface & MeshSpec.size", &mut log);
                let b_num = eval_param_v3_log(
                    p,
                    &b_p,
                    [1.0, 0.0, 0.0],
                    &c.name,
                    "b",
                    "endpoint interface & MeshSpec.size",
                    &mut log,
                );
                let nel = eval_or_default_log(
                    p,
                    take(&mut c, "nel").as_ref(),
                    15.0,
                    &c.name,
                    "nel",
                    "MeshSpec.size",
                    &mut log,
                )
                .max(1.0);
                let len =
                    ((b_num[0] - a_num[0]).powi(2) + (b_num[1] - a_num[1]).powi(2) + (b_num[2] - a_num[2]).powi(2))
                        .sqrt();
                let h = if len > 1e-9 { (len / nel).max(1e-6) } else { 0.066 };
                if let Some(d) = take(&mut c, "damping") {
                    c.params.entry("beta".into()).or_insert(d);
                }
                let asset = GeometryAsset {
                    id: 1,
                    name: format!("{} Geometry", c.name),
                    dim: GeomDim::D1,
                    plane: Plane::default(),
                    features: vec![GeomFeature {
                        id: 1,
                        name: "Line".into(),
                        enabled: true,
                        op: BoolOpOrMod::Union,
                        region: None,
                        shape: GeomOp::Line { a: a_p, b: b_p },
                    }],
                    regions: Vec::new(),
                    interfaces: vec![
                        GeomInterfaceDef {
                            name: "end A".into(),
                            entity_kind: GeomEntityKind::Point,
                            selectors: vec![GeomSelector::Nearest { point: a_num }],
                            surface_only: true,
                            frame_axis: None,
                            default_domain: Some(Domain::Mech),
                        },
                        GeomInterfaceDef {
                            name: "end B".into(),
                            entity_kind: GeomEntityKind::Point,
                            selectors: vec![GeomSelector::Nearest { point: b_num }],
                            surface_only: true,
                            frame_axis: None,
                            default_domain: Some(Domain::Mech),
                        },
                        GeomInterfaceDef {
                            name: "all nodes".into(),
                            entity_kind: GeomEntityKind::Point,
                            selectors: vec![GeomSelector::All],
                            surface_only: true,
                            frame_axis: None,
                            default_domain: Some(Domain::Mech),
                        },
                    ],
                    mesh_spec: Some(MeshSpec {
                        enabled: true,
                        shape: ElemShape::Seg2,
                        preset: None,
                        size: h,
                        min_size: h,
                        growth: 1.3,
                        auto_refine: true,
                        crease_angle: DEFAULT_CREASE_ANGLE,
                        ext: Default::default(),
                        backend: Default::default(),
                    }),
                    node_overrides: Vec::new(),
                    next_feature_id: 0,
                    cad_link: None,
                    cad_source: None,
                    persistent_face_names: Vec::new(),
                    external_script: None,
                };
                attach_asset(p, &mut c, asset, None);
                c.kind = "fe_line".into();
                c.params.insert("element".into(), Value::Choice("ANCF cable".into()));
                log.push(format!("{}: converted Straight ANCF Cable to an FE Line Part", c.name));
            }
            "plate" => {
                for e in ["x0", "x1", "y0", "y1"] {
                    if s(&take(&mut c, &format!("bc_{e}"))) == "Fixed" {
                        new_bcs.push(("fixed_support".into(), vec![], format!("edge {e}"), [-90.0, 0.0]));
                    }
                }
                let pr = take(&mut c, "pressure");
                let f = take(&mut c, "pressure_fn");
                let pr_val = match pr {
                    Some(Value::Num(v)) if v != 0.0 => Some(Value::Num(v)),
                    Some(Value::Int(i)) if i != 0 => Some(Value::Num(i as f64)),
                    Some(Value::Param(t)) if !t.trim().is_empty() => Some(Value::Param(t)),
                    _ => None,
                };
                if let Some(pv) = pr_val {
                    // old convention: pressure along +Z; new: positive pushes against the normal
                    let mut prm = vec![("p".to_string(), pv), ("flip".to_string(), Value::Bool(true))];
                    if let Some(f) = f {
                        prm.push(("fn".into(), f));
                    }
                    new_bcs.push(("pressure".into(), prm, "surface".into(), [0.0, 100.0]));
                }
                let orig_p = to_param_v3(take(&mut c, "origin"), [0.0; 3]);
                let lx_p = to_param_num(take(&mut c, "lx"), 1.0);
                let ly_p = to_param_num(take(&mut c, "ly"), 0.5);
                let orig = eval_param_v3_log(
                    p,
                    &orig_p,
                    [0.0; 3],
                    &c.name,
                    "origin",
                    "plate plane & edge interfaces",
                    &mut log,
                );
                let lx_n =
                    eval_param_num_log(p, &lx_p, 1.0, &c.name, "lx", "plate edge interfaces & MeshSpec.size", &mut log)
                        .max(1e-6);
                let ly_n =
                    eval_param_num_log(p, &ly_p, 0.5, &c.name, "ly", "plate edge interfaces & MeshSpec.size", &mut log)
                        .max(1e-6);
                let nx =
                    eval_or_default_log(p, take(&mut c, "nx").as_ref(), 12.0, &c.name, "nx", "MeshSpec.size", &mut log)
                        .max(1.0);
                let ny =
                    eval_or_default_log(p, take(&mut c, "ny").as_ref(), 6.0, &c.name, "ny", "MeshSpec.size", &mut log)
                        .max(1.0);
                let h = (lx_n / nx).min(ly_n / ny).max(1e-6);
                if let Some(d) = take(&mut c, "damping") {
                    c.params.entry("beta".into()).or_insert(d);
                }
                let ctr2 = [orig[0] + 0.5 * lx_n, orig[1] + 0.5 * ly_n];
                let mut ifaces = rect_edge_interfaces(
                    ctr2,
                    [lx_n, ly_n],
                    orig[2],
                    ["edge x0", "edge x1", "edge y0", "edge y1"],
                    Some(Domain::Mech),
                );
                ifaces.push(GeomInterfaceDef {
                    name: "surface".into(),
                    entity_kind: GeomEntityKind::Face,
                    selectors: vec![GeomSelector::All],
                    surface_only: true,
                    frame_axis: None,
                    default_domain: Some(Domain::Mech),
                });
                let plane = Plane { origin: [0.0, 0.0, orig[2]], ..Plane::default() };
                let asset = GeometryAsset {
                    id: 1,
                    name: format!("{} Geometry", c.name),
                    dim: GeomDim::D2,
                    plane,
                    features: vec![GeomFeature {
                        id: 1,
                        name: "Rectangle".into(),
                        enabled: true,
                        op: BoolOpOrMod::Union,
                        region: None,
                        shape: GeomOp::Rect {
                            center: [
                                param_add(orig_p[0].clone(), param_scale(lx_p.clone(), 0.5)),
                                param_add(orig_p[1].clone(), param_scale(ly_p.clone(), 0.5)),
                            ],
                            size: [lx_p, ly_p],
                            angle_deg: ParamNum::Num(0.0),
                        },
                    }],
                    regions: Vec::new(),
                    interfaces: ifaces,
                    mesh_spec: Some(MeshSpec {
                        enabled: true,
                        shape: ElemShape::Quad4,
                        preset: None,
                        size: h,
                        min_size: h,
                        growth: 1.3,
                        auto_refine: true,
                        crease_angle: DEFAULT_CREASE_ANGLE,
                        ext: Default::default(),
                        backend: Default::default(),
                    }),
                    node_overrides: Vec::new(),
                    next_feature_id: 0,
                    cad_link: None,
                    cad_source: None,
                    persistent_face_names: Vec::new(),
                    external_script: None,
                };
                attach_asset(p, &mut c, asset, None);
                c.kind = "fe_shell".into();
                c.params.insert("element".into(), Value::Choice("Reissner shell (4-node)".into()));
                log.push(format!("{}: converted Rectangular Shell Plate to an FE Shell Part", c.name));
            }
            "fe_line" | "fe_shell" | "fe_solid" => {
                if let Some(fe_part) = c.legacy_fe.take()
                    && c.geom.is_none()
                {
                    let def_sz = match fe_part.dim {
                        PartDim::Line => 0.1,
                        PartDim::Shell => 0.05,
                        PartDim::Solid => 0.02,
                    };
                    let sz = eval_or_default_log(
                        p,
                        take(&mut c, "size").as_ref(),
                        def_sz,
                        &c.name,
                        "size",
                        "MeshSpec.size",
                        &mut log,
                    )
                    .max(1e-6);
                    let msz = eval_or_default_log(
                        p,
                        take(&mut c, "min_size").as_ref(),
                        sz,
                        &c.name,
                        "min_size",
                        "MeshSpec.min_size",
                        &mut log,
                    )
                    .max(1e-7);
                    let gr = eval_or_default_log(
                        p,
                        take(&mut c, "growth").as_ref(),
                        1.3,
                        &c.name,
                        "growth",
                        "MeshSpec.growth",
                        &mut log,
                    )
                    .max(1.0);
                    let el = s(&c.params.get("element").cloned());
                    let shape = crate::fe::elem_info(&el).map(|e| e.shape).unwrap_or(match fe_part.dim {
                        PartDim::Line => ElemShape::Seg2,
                        PartDim::Shell => ElemShape::Quad4,
                        PartDim::Solid => ElemShape::Tet4,
                    });
                    let mp = MeshParams { shape, size: sz, min_size: msz, growth: gr };
                    let mut asset = from_fe_part(&fe_part, &mp, format!("{} Geometry", c.name));
                    if fe_part.dim == PartDim::Solid {
                        for (area, gi) in fe_part.areas.iter().zip(asset.interfaces.iter_mut()) {
                            if !area.surface_only {
                                gi.entity_kind = GeomEntityKind::Volume;
                            }
                        }
                    }
                    attach_asset(p, &mut c, asset, None);
                } else {
                    take(&mut c, "size");
                    take(&mut c, "min_size");
                    take(&mut c, "growth");
                }
            }
            "solid" | "thermal_solid" => {
                let o_p = to_param_v3(take(&mut c, "origin"), [0.0; 3]);
                let sz_p = to_param_v3(take(&mut c, "size"), [1.0, 0.1, 0.1]);
                let n_p = to_param_v3(take(&mut c, "n"), [10.0, 2.0, 2.0]);
                let o = eval_param_v3_log(p, &o_p, [0.0; 3], &c.name, "origin", "face interface selectors", &mut log);
                let sz = eval_param_v3_log(
                    p,
                    &sz_p,
                    [1.0, 0.1, 0.1],
                    &c.name,
                    "size",
                    "face interface selectors & MeshSpec.size",
                    &mut log,
                );
                let nv = eval_param_v3_log(p, &n_p, [10.0, 2.0, 2.0], &c.name, "n", "MeshSpec.size", &mut log);
                let h = (0..3).map(|k| sz[k] / nv[k].max(1.0)).fold(f64::INFINITY, f64::min).max(1e-6);
                let mut areas = vec![];
                for (fi, f) in ["x0", "x1", "y0", "y1", "z0", "z1"].iter().enumerate() {
                    let ax = fi / 2;
                    let mut pt = o;
                    if fi % 2 == 1 {
                        pt[ax] += sz[ax];
                    }
                    let mut nrm = [0.0; 3];
                    nrm[ax] = 1.0;
                    areas.push(Area {
                        name: format!("face {f}"),
                        sel: vec![Selector::Plane { point: pt, normal: nrm, tol: 1e-6 * (1.0 + sz[ax]) }],
                        surface_only: true,
                    });
                }
                let center = [o[0] + sz[0] / 2.0, o[1] + sz[1] / 2.0, o[2] + sz[2] / 2.0];
                let mut fe_part = FePart {
                    dim: PartDim::Solid,
                    features: vec![Feature {
                        op: BoolOp::Union,
                        shape: Shape::Box { center, size: sz, rot: [0.0; 3] },
                    }],
                    plane: Plane::default(),
                    areas,
                };
                let thermal = c.kind == "thermal_solid";
                let mode = s(&take(&mut c, "mode"));
                let physics = if !thermal {
                    "Elastic (corotational / ANCF)"
                } else {
                    match mode.as_str() {
                        "Thermal" => "Thermal (multiphysics)",
                        "Elastic" => "Hyperelastic Neo-Hookean (multiphysics)",
                        _ => "Thermo-elastic (multiphysics)",
                    }
                };
                c.params.insert("physics".into(), Value::Choice(physics.into()));
                c.params.insert("element".into(), Value::Choice("Hexa 8 (corotational)".into()));
                for f in ["x0", "x1", "y0", "y1", "z0", "z1"] {
                    let bc = s(&take(&mut c, &format!("bc_{f}")));
                    let v1 = take(&mut c, &format!("v1_{f}"));
                    let v2 = take(&mut c, &format!("v2_{f}"));
                    let interface = format!("face {f}");
                    let fixed = bc == "Fixed" || bc == "Fixed + Temperature";
                    if fixed {
                        new_bcs.push(("fixed_support".into(), vec![], interface.clone(), [-90.0, 0.0]));
                    }
                    match bc.as_str() {
                        "Temperature" | "Fixed + Temperature" => {
                            let val = eval_or_default_log(
                                p,
                                v1.as_ref(),
                                0.0,
                                &c.name,
                                &format!("v1_{f}"),
                                "temperature_bc.T",
                                &mut log,
                            );
                            new_bcs.push((
                                "temperature_bc".into(),
                                vec![("T".into(), Value::Func(FnSpec::Const { v: val }))],
                                interface.clone(),
                                [-90.0, 70.0],
                            ));
                        }
                        "Heat flux" => {
                            let val = eval_or_default_log(
                                p,
                                v1.as_ref(),
                                0.0,
                                &c.name,
                                &format!("v1_{f}"),
                                "heat_flux_bc.q",
                                &mut log,
                            );
                            new_bcs.push((
                                "heat_flux_bc".into(),
                                vec![("q".into(), Value::Func(FnSpec::Const { v: val }))],
                                interface.clone(),
                                [90.0, 0.0],
                            ));
                        }
                        "Convection" => {
                            let h_val = v1
                                .filter(|v| matches!(v, Value::Num(_) | Value::Int(_) | Value::Param(_)))
                                .unwrap_or(Value::Num(0.0));
                            let t_val = eval_or_default_log(
                                p,
                                v2.as_ref(),
                                0.0,
                                &c.name,
                                &format!("v2_{f}"),
                                "convection_bc.Tinf",
                                &mut log,
                            );
                            new_bcs.push((
                                "convection_bc".into(),
                                vec![("h".into(), h_val), ("Tinf".into(), Value::Func(FnSpec::Const { v: t_val }))],
                                interface.clone(),
                                [90.0, 70.0],
                            ));
                        }
                        "Radiation" => {
                            let val = eval_or_default_log(
                                p,
                                v1.as_ref(),
                                0.0,
                                &c.name,
                                &format!("v1_{f}"),
                                "radiation_bc.Tenv",
                                &mut log,
                            );
                            new_bcs.push((
                                "radiation_bc".into(),
                                vec![("Tenv".into(), Value::Func(FnSpec::Const { v: val }))],
                                interface.clone(),
                                [90.0, -70.0],
                            ));
                        }
                        _ => {}
                    }
                }
                if let Some(qv) = take(&mut c, "q_vol") {
                    let q = eval_or_default_log(p, Some(&qv), 0.0, &c.name, "q_vol", "heat_source.q", &mut log);
                    if q != 0.0 {
                        fe_part.areas.push(Area {
                            name: "volume".into(),
                            sel: vec![Selector::All],
                            surface_only: false,
                        });
                        new_bcs.push((
                            "heat_source".into(),
                            vec![("q".into(), Value::Func(FnSpec::Const { v: q }))],
                            "volume".into(),
                            [0.0, 110.0],
                        ));
                    }
                }
                let lf = s(&take(&mut c, "load_face"));
                let load_v = take(&mut c, "load");
                let lfn = take(&mut c, "load_fn");
                if lf != "None" && !lf.is_empty() {
                    let dir_val = match load_v {
                        Some(Value::Param(t)) if !t.trim().is_empty() => Value::Param(t),
                        other => Value::Vec3(vec3(&other, [0.0; 3])),
                    };
                    let mut prm = vec![("dir".to_string(), dir_val)];
                    if let Some(f) = lfn {
                        prm.push(("fn".into(), f));
                    }
                    new_bcs.push(("force".into(), prm, format!("face {lf}"), [90.0, -40.0]));
                }
                let mp = MeshParams { shape: ElemShape::Hex8, size: h, min_size: h, growth: 1.3 };
                let mut asset = from_fe_part(&fe_part, &mp, format!("{} Geometry", c.name));
                if let Some(feat) = asset.features.first_mut() {
                    feat.shape = GeomOp::Box {
                        center: param_v3_add(&o_p, &param_v3_scale(&sz_p, 0.5)),
                        size: sz_p,
                        rot_deg: v3_num([0.0; 3]),
                    };
                }
                for (area, gi) in fe_part.areas.iter().zip(asset.interfaces.iter_mut()) {
                    if !area.surface_only {
                        gi.entity_kind = GeomEntityKind::Volume;
                    }
                }
                attach_asset(p, &mut c, asset, None);
                log.push(format!("{}: converted to an FE Solid Part", c.name));
                c.kind = "fe_solid".into();
            }
            k if crate::library::def(k).map(|d| d.has_location()).unwrap_or(false)
                && c.params.contains_key("pos")
                && !c.params.contains_key("loc_mode") =>
            {
                c.params.insert("loc_mode".into(), Value::Choice("Absolute".into()));
            }
            _ => {}
        }
        let changed = p.comp(id) != Some(&c);
        if changed && let Some(slot) = p.comp_mut(id) {
            *slot = c.clone();
        }
        for (k, prm, interface, off) in new_bcs {
            let nid = p.add(&k, [c.pos[0] + off[0], c.pos[1] + off[1]]);
            for (key, v) in prm {
                p.set(nid, &key, v);
            }
            let to = crate::library::def(&k).map(|d| d.interfaces[0].name.clone()).unwrap_or_default();
            p.connect((nid, &to), (id, &interface));
            log.push(format!(
                "{}: '{interface}' condition moved to a {} component",
                c.name,
                crate::library::def(&k).map(|d| d.name).unwrap_or(&k)
            ));
        }
    }
    cfd_inlet_postpass(p, &cfd_inlet_faces);
    acoustic_geometry_postpass(p, &mut log);
    wbm_frequencies(p, &mut log);
    circuit_setup(p, &mut log);
    circuit_method(p, &mut log);
    let ne = electrode_potentials(p);
    if ne > 0 {
        log.push(format!("{ne} electrode potential(s) stored as a constant function of time"));
    }
    if p.format < 1 {
        renames_v1(p, &mut log);
    }
    if p.format < crate::model::FORMAT && !p.subs.is_empty() {
        migrate_defs(p, &mut log);
    }
    if p.physics_flags.baseline_version.is_empty() {
        p.physics_flags.baseline_version = "0.4.0-legacy".to_string();
    }
    migrate_v4_to_v5(p, &mut log);
    p.format = crate::model::FORMAT;
    sync_geometries(p);
    crate::subassembly::sync_instances(p);
    log
}

/// Format 4 → 5 upgrade: promotes any `AssemblyAsset` with `solidcraft_json: Some(json)` into a
/// first-class [`CadDocument`] in `p.cad_documents` (with stable ID `"cad_1"`, `"cad_2"`, ...),
/// migrates per-instance `material_override`, `physics_role` and `fixed` into
/// `CadDocument::body_physics` (by body name) and joint motors into `CadDocument::joint_motors`
/// (by CAD joint ID), and links matching [`GeometryAsset`]s via `cad_source`.
/// Existing code-only `GeomOp` assets are left intact (converted lazily on first edit).
pub(crate) fn migrate_v4_to_v5(p: &mut Project, log: &mut Vec<String>) {
    if p.assemblies.is_empty() {
        return;
    }
    let assemblies = p.assemblies.clone();
    for asm in &assemblies {
        let Some(ref json) = asm.solidcraft_json else {
            continue;
        };
        if json.trim().is_empty() {
            continue;
        }
        // Idempotency: reuse existing CadDocument if already migrated with matching name and JSON.
        let doc_id = if let Some(existing) =
            p.cad_documents.iter().find(|d| d.name == asm.name && d.design_json == *json)
        {
            existing.id.clone()
        } else {
            let default_material_id = asm
                .parts
                .first()
                .and_then(|pt| pt.material_id.clone())
                .or_else(|| asm.instances.first().and_then(|inst| inst.material_override.clone()));

            let mut body_physics: BTreeMap<String, BodyPhysics> = BTreeMap::new();
            for inst in &asm.instances {
                let material_id = inst
                    .material_override
                    .clone()
                    .or_else(|| asm.part(&inst.part_id).and_then(|pt| pt.material_id.clone()));
                body_physics.insert(
                    cad_body_name(asm, inst),
                    BodyPhysics {
                        material_id,
                        physics_role: Some(inst.physics_role),
                        fixed: Some(inst.fixed),
                    },
                );
            }
            let joint_motors = asm
                .joints
                .iter()
                .filter_map(|j| {
                    let id = j.id.strip_prefix("sc_joint_")?.parse::<u64>().ok()?;
                    Some((id, j.motor.clone()?))
                })
                .collect();

            let doc = CadDocument {
                id: String::new(),
                name: asm.name.clone(),
                design_json: json.clone(),
                body_physics,
                joint_motors,
                default_material_id,
            };
            let assigned_id = p.add_cad_document(doc);
            log.push(format!(
                "assembly '{}': migrated embedded CAD document to first-class CadDocument '{assigned_id}'",
                asm.name
            ));
            assigned_id
        };

        // Link matching GeometryAssets via `cad_source` without modifying existing GeomOp assets.
        for asset in &mut p.geometries {
            if asset.cad_source.is_some() {
                continue;
            }
            if let Some(ref cl) = asset.cad_link
                && cl.assembly_id == asm.name
            {
                let body_name = cl
                    .instance_id
                    .as_ref()
                    .and_then(|iid| asm.instances.iter().find(|i| &i.id == iid))
                    .map_or_else(|| asset.name.clone(), |inst| cad_body_name(asm, inst));
                asset.cad_source = Some(CadSourceRef {
                    doc_id: doc_id.clone(),
                    target: CadSourceTarget::Body { name: body_name, occurrence_id: 0 },
                });
            } else if asset.cad_link.is_none()
                && let Some(inst) = asm.instances.iter().find(|i| i.name == asset.name)
            {
                asset.cad_source = Some(CadSourceRef {
                    doc_id: doc_id.clone(),
                    target: CadSourceTarget::Body { name: cad_body_name(asm, inst), occurrence_id: 0 },
                });
            }
        }
    }
}

/// Adds a [`CadDocument`] for every `AssemblyAsset` with an embedded CAD design and links the matching
/// [`GeometryAsset`]s to it. Assemblies that have their document already are left as they are.
pub fn promote_solidcraft_assemblies(p: &mut Project) {
    migrate_v4_to_v5(p, &mut Vec::new());
}

/// Name of the CAD body that an assembly instance was made from: the mesh of its part keeps it as
/// `solidcraft:<body>`, also when the instance was renamed later.
fn cad_body_name(asm: &omp_cad::AssemblyAsset, inst: &omp_cad::PartInstance) -> String {
    asm.part(&inst.part_id)
        .and_then(|pt| pt.mesh_tag.strip_prefix("solidcraft:"))
        .unwrap_or(&inst.name)
        .to_string()
}

/// Checks whether component `comp_id` connects to an `ac_domain` configured for 3D.
fn is_component_in_3d_acoustic_domain(p: &Project, comp_id: u32) -> bool {
    let mut seen = HashSet::new();
    let mut stack = vec![comp_id];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Some(c) = p.comp(id)
            && c.kind == "ac_domain"
        {
            return s(&c.params.get("adim").cloned()) == "3D";
        }
        for cn in &p.connections {
            if cn.a.comp == id {
                stack.push(cn.b.comp);
            } else if cn.b.comp == id {
                stack.push(cn.a.comp);
            }
        }
    }
    false
}

/// Rewires legacy `cfd_inlet.domain -> cfd_domain.objects` connections onto the corresponding
/// `"face x0..z1"` interface on the domain's `GeometryAsset` when available.
fn cfd_inlet_postpass(p: &mut Project, inlet_faces: &[(u32, String)]) {
    for (inlet_id, face_iface) in inlet_faces {
        for ci in 0..p.connections.len() {
            let (dom_id, dom_iface_is_objects, dom_on_b) =
                if p.connections[ci].a.comp == *inlet_id && p.connections[ci].a.interface == "domain" {
                    (p.connections[ci].b.comp, p.connections[ci].b.interface == "objects", true)
                } else if p.connections[ci].b.comp == *inlet_id && p.connections[ci].b.interface == "domain" {
                    (p.connections[ci].a.comp, p.connections[ci].a.interface == "objects", false)
                } else {
                    continue;
                };
            if !dom_iface_is_objects {
                continue;
            }
            let has_face = p
                .comp(dom_id)
                .filter(|d| d.kind == "cfd_domain")
                .and_then(|d| d.geom.as_ref())
                .and_then(|g| p.geometry(g.asset_id))
                .is_some_and(|a| a.interfaces.iter().any(|i| i.name == *face_iface));
            if has_face {
                if dom_on_b {
                    p.connections[ci].b.interface = face_iface.clone();
                } else {
                    p.connections[ci].a.interface = face_iface.clone();
                }
            }
        }
    }
}

/// Computes an approximate AABB `[min, max]` for a `GeometryAsset` from its enabled union/partition
/// primitive features (returns `None` when bounds cannot be determined analytically, e.g. imports).
fn asset_aabb(asset: &GeometryAsset) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut any = false;
    let mut expand = |p_lo: [f64; 3], p_hi: [f64; 3]| {
        any = true;
        for k in 0..3 {
            lo[k] = lo[k].min(p_lo[k]);
            hi[k] = hi[k].max(p_hi[k]);
        }
    };
    for feat in
        asset.features.iter().filter(|f| f.enabled && !matches!(f.op, BoolOpOrMod::Subtract | BoolOpOrMod::Modify))
    {
        match &feat.shape {
            GeomOp::Box { center, size, .. } => {
                let c = [center[0].as_f64()?, center[1].as_f64()?, center[2].as_f64()?];
                let s = [size[0].as_f64()?.abs(), size[1].as_f64()?.abs(), size[2].as_f64()?.abs()];
                expand(
                    [c[0] - 0.5 * s[0], c[1] - 0.5 * s[1], c[2] - 0.5 * s[2]],
                    [c[0] + 0.5 * s[0], c[1] + 0.5 * s[1], c[2] + 0.5 * s[2]],
                );
            }
            GeomOp::Sphere { center, radius } => {
                let c = [center[0].as_f64()?, center[1].as_f64()?, center[2].as_f64()?];
                let r = radius.as_f64()?.abs();
                expand([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r]);
            }
            GeomOp::Cylinder { a, b, radius } => {
                let pa = [a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?];
                let pb = [b[0].as_f64()?, b[1].as_f64()?, b[2].as_f64()?];
                let r = radius.as_f64()?.abs();
                expand(
                    [pa[0].min(pb[0]) - r, pa[1].min(pb[1]) - r, pa[2].min(pb[2]) - r],
                    [pa[0].max(pb[0]) + r, pa[1].max(pb[1]) + r, pa[2].max(pb[2]) + r],
                );
            }
            GeomOp::Ellipsoid { center, semi } => {
                let c = [center[0].as_f64()?, center[1].as_f64()?, center[2].as_f64()?];
                let s = [semi[0].as_f64()?.abs(), semi[1].as_f64()?.abs(), semi[2].as_f64()?.abs()];
                expand([c[0] - s[0], c[1] - s[1], c[2] - s[2]], [c[0] + s[0], c[1] + s[1], c[2] + s[2]]);
            }
            GeomOp::Rect { center, size, .. } => {
                let c = [center[0].as_f64()?, center[1].as_f64()?];
                let s = [size[0].as_f64()?.abs(), size[1].as_f64()?.abs()];
                expand([c[0] - 0.5 * s[0], c[1] - 0.5 * s[1], 0.0], [c[0] + 0.5 * s[0], c[1] + 0.5 * s[1], 0.0]);
            }
            GeomOp::Circle { center, radius } => {
                let c = [center[0].as_f64()?, center[1].as_f64()?];
                let r = radius.as_f64()?.abs();
                expand([c[0] - r, c[1] - r, 0.0], [c[0] + r, c[1] + r, 0.0]);
            }
            _ => return None,
        }
    }
    any.then_some((lo, hi))
}

fn eval_pn_case0(p: &Project, pn: &ParamNum) -> Option<f64> {
    match pn {
        ParamNum::Num(x) => Some(*x),
        ParamNum::Expr(t) => p.cases.eval(t, 0).ok().filter(|v| v.is_finite()),
    }
}

fn asset_aabb_eval(p: &Project, asset: &GeometryAsset) -> Option<([f64; 3], [f64; 3])> {
    if let Some(b) = asset_aabb(asset) {
        return Some(b);
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut any = false;
    let mut expand = |p_lo: [f64; 3], p_hi: [f64; 3]| {
        any = true;
        for k in 0..3 {
            lo[k] = lo[k].min(p_lo[k]);
            hi[k] = hi[k].max(p_hi[k]);
        }
    };
    for feat in
        asset.features.iter().filter(|f| f.enabled && !matches!(f.op, BoolOpOrMod::Subtract | BoolOpOrMod::Modify))
    {
        match &feat.shape {
            GeomOp::Box { center, size, .. } => {
                let c = [eval_pn_case0(p, &center[0])?, eval_pn_case0(p, &center[1])?, eval_pn_case0(p, &center[2])?];
                let s = [
                    eval_pn_case0(p, &size[0])?.abs(),
                    eval_pn_case0(p, &size[1])?.abs(),
                    eval_pn_case0(p, &size[2])?.abs(),
                ];
                expand(
                    [c[0] - 0.5 * s[0], c[1] - 0.5 * s[1], c[2] - 0.5 * s[2]],
                    [c[0] + 0.5 * s[0], c[1] + 0.5 * s[1], c[2] + 0.5 * s[2]],
                );
            }
            GeomOp::Sphere { center, radius } => {
                let c = [eval_pn_case0(p, &center[0])?, eval_pn_case0(p, &center[1])?, eval_pn_case0(p, &center[2])?];
                let r = eval_pn_case0(p, radius)?.abs();
                expand([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r]);
            }
            GeomOp::Cylinder { a, b, radius } => {
                let pa = [eval_pn_case0(p, &a[0])?, eval_pn_case0(p, &a[1])?, eval_pn_case0(p, &a[2])?];
                let pb = [eval_pn_case0(p, &b[0])?, eval_pn_case0(p, &b[1])?, eval_pn_case0(p, &b[2])?];
                let r = eval_pn_case0(p, radius)?.abs();
                expand(
                    [pa[0].min(pb[0]) - r, pa[1].min(pb[1]) - r, pa[2].min(pb[2]) - r],
                    [pa[0].max(pb[0]) + r, pa[1].max(pb[1]) + r, pa[2].max(pb[2]) + r],
                );
            }
            GeomOp::Ellipsoid { center, semi } => {
                let c = [eval_pn_case0(p, &center[0])?, eval_pn_case0(p, &center[1])?, eval_pn_case0(p, &center[2])?];
                let s = [
                    eval_pn_case0(p, &semi[0])?.abs(),
                    eval_pn_case0(p, &semi[1])?.abs(),
                    eval_pn_case0(p, &semi[2])?.abs(),
                ];
                expand([c[0] - s[0], c[1] - s[1], c[2] - s[2]], [c[0] + s[0], c[1] + s[1], c[2] + s[2]]);
            }
            GeomOp::Rect { center, size, .. } => {
                let c = [eval_pn_case0(p, &center[0])?, eval_pn_case0(p, &center[1])?];
                let s = [eval_pn_case0(p, &size[0])?.abs(), eval_pn_case0(p, &size[1])?.abs()];
                expand([c[0] - 0.5 * s[0], c[1] - 0.5 * s[1], 0.0], [c[0] + 0.5 * s[0], c[1] + 0.5 * s[1], 0.0]);
            }
            GeomOp::Circle { center, radius } => {
                let c = [eval_pn_case0(p, &center[0])?, eval_pn_case0(p, &center[1])?];
                let r = eval_pn_case0(p, radius)?.abs();
                expand([c[0] - r, c[1] - r, 0.0], [c[0] + r, c[1] + r, 0.0]);
            }
            _ => return None,
        }
    }
    any.then_some((lo, hi))
}

fn aabbs_overlap(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> bool {
    (0..3).all(|k| a.1[k] >= b.0[k] - 1e-9 && b.1[k] >= a.0[k] - 1e-9)
}

/// Folds `ac_cutout` components as `Subtract` features into overlapping sibling `ac_obstacle`
/// `GeometryAsset`s (removing every `ac_cutout` component), and promotes `ac_wall` face/edge
/// selections into `GeomInterfaceDef`s on their target `GeometryAsset`s.
fn acoustic_geometry_postpass(p: &mut Project, log: &mut Vec<String>) {
    // 1. Fold ac_cutout -> Subtract feature on overlapping connected ac_obstacle GeometryAsset(s),
    //    and always remove retired ac_cutout components.
    let cutout_ids: Vec<u32> = p.components.iter().filter(|c| c.kind == "ac_cutout").map(|c| c.id).collect();
    for cid in cutout_ids {
        let Some(cut) = p.comp(cid).cloned() else { continue };
        let ctr_p = to_param_v3(cut.params.get("center").cloned(), [0.3, 0.3, 0.3]);
        let sz_p = to_param_v3(cut.params.get("size").cloned(), [0.6, 0.6, 0.6]);
        let ctr = eval_param_v3_log(p, &ctr_p, [0.3, 0.3, 0.3], &cut.name, "center", "ac_cutout overlap check", log);
        let sz = eval_param_v3_log(p, &sz_p, [0.6, 0.6, 0.6], &cut.name, "size", "ac_cutout overlap check", log);
        let cut_aabb = (
            [ctr[0] - 0.5 * sz[0].abs(), ctr[1] - 0.5 * sz[1].abs(), ctr[2] - 0.5 * sz[2].abs()],
            [ctr[0] + 0.5 * sz[0].abs(), ctr[1] + 0.5 * sz[1].abs(), ctr[2] + 0.5 * sz[2].abs()],
        );
        // Find connected ac_domain, then overlapping ac_obstacles connected to that domain
        let mut seen = HashSet::new();
        let mut stack = vec![cid];
        let mut domain_ids = Vec::new();
        while let Some(u) = stack.pop() {
            if !seen.insert(u) {
                continue;
            }
            if let Some(c) = p.comp(u)
                && c.kind == "ac_domain"
            {
                domain_ids.push(u);
                continue;
            }
            for cn in &p.connections {
                if cn.a.comp == u {
                    stack.push(cn.b.comp);
                } else if cn.b.comp == u {
                    stack.push(cn.a.comp);
                }
            }
        }
        let mut target_assets = BTreeSet::new();
        for did in domain_ids {
            for cn in &p.connections {
                let other = if cn.a.comp == did {
                    cn.b.comp
                } else if cn.b.comp == did {
                    cn.a.comp
                } else {
                    continue;
                };
                if let Some(obs) = p.comp(other)
                    && obs.kind == "ac_obstacle"
                    && let Some(gr) = &obs.geom
                    && p.geometry(gr.asset_id)
                        .is_some_and(|a| asset_aabb_eval(p, a).is_none_or(|b| aabbs_overlap(cut_aabb, b)))
                {
                    target_assets.insert(gr.asset_id);
                }
            }
        }
        let folded = !target_assets.is_empty();
        for aid in target_assets {
            if let Some(asset) = p.geometry_mut(aid) {
                let next_fid = asset.features.iter().map(|f| f.id).max().unwrap_or(0) + 1;
                asset.features.push(GeomFeature {
                    id: next_fid,
                    name: cut.name.clone(),
                    enabled: true,
                    op: BoolOpOrMod::Subtract,
                    region: None,
                    shape: GeomOp::Box { center: ctr_p.clone(), size: sz_p.clone(), rot_deg: v3_num([0.0; 3]) },
                });
            }
        }
        p.remove(cid);
        if folded {
            log.push(format!(
                "{}: folded Mesh Cut-out as a Subtract feature on overlapping obstacle Geometry Asset(s)",
                cut.name
            ));
        } else {
            log.push(format!(
                "{}: removed retired Mesh Cut-out (no overlapping acoustic obstacle in domain)",
                cut.name
            ));
        }
    }

    // 2. Rewire ac_wall face/edge selections to GeomInterfaceDefs on target GeometryAssets
    let wall_ids: Vec<u32> = p.components.iter().filter(|c| c.kind == "ac_wall").map(|c| c.id).collect();
    for wid in wall_ids {
        let Some(mut wall) = p.comp(wid).cloned() else { continue };
        let face = s(&take(&mut wall, "face"));
        let edge_v = take(&mut wall, "edge");
        let edge_last_v = take(&mut wall, "edge_last");
        if let Some(wc) = p.comp_mut(wid) {
            *wc = wall.clone();
        }
        if face.is_empty() || face == "Baffle strip (2D)" {
            continue;
        }
        let edge_a = eval_or_default_log(p, edge_v.as_ref(), 1.0, &wall.name, "edge", "Polygon edges selector", log)
            .round()
            .max(1.0) as usize;
        let edge_b = {
            let b = eval_or_default_log(
                p,
                edge_last_v.as_ref(),
                0.0,
                &wall.name,
                "edge_last",
                "Polygon edges selector",
                log,
            )
            .round() as isize;
            if b <= 0 { edge_a } else { (b as usize).max(edge_a) }
        };
        for ci in 0..p.connections.len() {
            let (target_id, target_iface, target_on_b) =
                if p.connections[ci].a.comp == wid && p.connections[ci].a.interface == "domain" {
                    (p.connections[ci].b.comp, p.connections[ci].b.interface.clone(), true)
                } else if p.connections[ci].b.comp == wid && p.connections[ci].b.interface == "domain" {
                    (p.connections[ci].a.comp, p.connections[ci].a.interface.clone(), false)
                } else {
                    continue;
                };
            if target_iface != "walls" && target_iface != "boundaries" {
                continue;
            }
            let Some(asset_id) = p.comp(target_id).and_then(|t| t.geom.as_ref()).map(|g| g.asset_id) else {
                continue;
            };
            let new_iface_name = if face == "Polygon edges (2D)" {
                if edge_b == edge_a { format!("edge {edge_a}") } else { format!("edges {edge_a}..{edge_b}") }
            } else {
                face.clone()
            };
            let aabb = p.geometry(asset_id).and_then(|a| asset_aabb_eval(p, a));
            let need_iface =
                p.geometry(asset_id).is_some_and(|a| !a.interfaces.iter().any(|i| i.name == new_iface_name));
            if need_iface {
                let idef = if let Some(asset_ref) = p.geometry(asset_id) {
                    let asset_dim = asset_ref.dim;
                    let asset_name = asset_ref.name.clone();
                    let idef = if face == "Polygon edges (2D)" {
                        polygon_edges_iface(asset_ref, &new_iface_name, edge_a, edge_b)
                    } else if matches!(face.as_str(), "x min" | "x max" | "y min" | "y max" | "z min" | "z max") {
                        let selectors = if let Some((lo, hi)) = aabb {
                            let cx = 0.5 * (lo[0] + hi[0]);
                            let cy = 0.5 * (lo[1] + hi[1]);
                            let cz = 0.5 * (lo[2] + hi[2]);
                            let (point, normal, span) = match face.as_str() {
                                "x min" => ([lo[0], cy, cz], [1.0, 0.0, 0.0], (hi[0] - lo[0]).abs()),
                                "x max" => ([hi[0], cy, cz], [1.0, 0.0, 0.0], (hi[0] - lo[0]).abs()),
                                "y min" => ([cx, lo[1], cz], [0.0, 1.0, 0.0], (hi[1] - lo[1]).abs()),
                                "y max" => ([cx, hi[1], cz], [0.0, 1.0, 0.0], (hi[1] - lo[1]).abs()),
                                "z min" => ([cx, cy, lo[2]], [0.0, 0.0, 1.0], (hi[2] - lo[2]).abs()),
                                _ => ([cx, cy, hi[2]], [0.0, 0.0, 1.0], (hi[2] - lo[2]).abs()),
                            };
                            vec![GeomSelector::Plane { point, normal, tol: 1e-6 * (1.0 + span) }]
                        } else {
                            log.push(format!(
                                "{}: could not determine bounding box of '{}' for wall face '{}'; falling back to All",
                                wall.name, asset_name, face
                            ));
                            vec![GeomSelector::All]
                        };
                        GeomInterfaceDef {
                            name: new_iface_name.clone(),
                            entity_kind: if asset_dim == GeomDim::D2 {
                                GeomEntityKind::Line
                            } else {
                                GeomEntityKind::Face
                            },
                            selectors,
                            surface_only: true,
                            frame_axis: None,
                            default_domain: Some(Domain::Acoustic),
                        }
                    } else {
                        if !matches!(face.as_str(), "Surface" | "All") {
                            log.push(format!(
                                "{}: unrecognized wall face '{}' on '{}'; falling back to All",
                                wall.name, face, asset_name
                            ));
                        }
                        GeomInterfaceDef {
                            name: new_iface_name.clone(),
                            entity_kind: if asset_dim == GeomDim::D2 {
                                GeomEntityKind::Line
                            } else {
                                GeomEntityKind::Face
                            },
                            selectors: vec![GeomSelector::All],
                            surface_only: true,
                            frame_axis: None,
                            default_domain: Some(Domain::Acoustic),
                        }
                    };
                    Some(idef)
                } else {
                    None
                };
                if let Some(idef) = idef
                    && let Some(asset) = p.geometry_mut(asset_id)
                {
                    asset.interfaces.push(idef);
                }
            }
            if p.geometry(asset_id).is_some() {
                if target_on_b {
                    p.connections[ci].b.interface = new_iface_name;
                } else {
                    p.connections[ci].a.interface = new_iface_name;
                }
            }
        }
    }
}

fn polygon_edges_iface(asset: &GeometryAsset, name: &str, edge_a: usize, edge_b: usize) -> GeomInterfaceDef {
    let mut selectors = Vec::new();
    for feat in &asset.features {
        let vals: Option<Vec<[f64; 2]>> = match &feat.shape {
            GeomOp::Polygon { pts } if pts.len() >= 3 => {
                pts.iter().map(|p| Some([p[0].as_f64()?, p[1].as_f64()?])).collect()
            }
            GeomOp::RegularPolygon { center, radius, sides, angle_deg } if *sides >= 3 => {
                if let (Some(cx), Some(cy), Some(r), Some(a0)) =
                    (center[0].as_f64(), center[1].as_f64(), radius.as_f64(), angle_deg.as_f64())
                {
                    let n = *sides;
                    let a0_rad = a0.to_radians();
                    Some(
                        (0..n)
                            .map(|k| {
                                let th = a0_rad + std::f64::consts::TAU * (k as f64) / (n as f64);
                                [cx + r * th.cos(), cy + r * th.sin()]
                            })
                            .collect(),
                    )
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(vals) = vals {
            for ei in (edge_a - 1)..edge_b.min(vals.len()) {
                let a = vals[ei];
                let b = vals[(ei + 1) % vals.len()];
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let len = (dx * dx + dy * dy).sqrt().max(1e-12);
                selectors.push(GeomSelector::Plane {
                    point: [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.0],
                    normal: [dy / len, -dx / len, 0.0],
                    tol: 1e-6 * (1.0 + len),
                });
            }
        }
    }
    if selectors.is_empty() {
        selectors.push(GeomSelector::All);
    }
    GeomInterfaceDef {
        name: name.to_string(),
        entity_kind: GeomEntityKind::Line,
        selectors,
        surface_only: true,
        frame_axis: None,
        default_domain: Some(Domain::Acoustic),
    }
}

/// Runs the upgrades on the contents of the subassembly definitions (each one as a model of its own).
fn migrate_defs(p: &mut Project, log: &mut Vec<String>) {
    let mut geometries = std::mem::take(&mut p.geometries);
    let mut next_geom_id = p.next_geom_id;
    for i in 0..p.subs.len() {
        let d = &p.subs[i];
        let mut q = Project {
            name: d.name.clone(),
            components: d.components.clone(),
            connections: d.connections.clone(),
            notes: d.notes.clone(),
            next_id: d.next_id,
            cases: p.cases.clone(),
            study: p.study.clone(),
            format: p.format,
            geometries: std::mem::take(&mut geometries),
            next_geom_id,
            ..Project::default()
        };
        let notes = migrate(&mut q);
        geometries = std::mem::take(&mut q.geometries);
        next_geom_id = q.next_geom_id;
        let d = &mut p.subs[i];
        let name = d.name.clone();
        d.components = q.components;
        d.connections = q.connections;
        d.notes = q.notes;
        d.next_id = q.next_id;
        log.extend(notes.into_iter().map(|n| format!("subassembly {name}: {n}")));
    }
    p.geometries = geometries;
    p.next_geom_id = next_geom_id;
}

/// Migrates a standalone subassembly file (`SubFile`) to `crate::model::FORMAT` in place.
/// When `f.model_format > crate::model::FORMAT`, warns without overwriting `f.model_format`.
pub(crate) fn migrate_subfile(f: &mut crate::subassembly::SubFile) -> Vec<String> {
    if f.model_format > crate::model::FORMAT {
        return vec![format!(
            "warning: subassembly '{}' model format v{} is newer than supported format v{} — some features (e.g. geometry assets) may be missing or lost if re-saved",
            f.main,
            f.model_format,
            crate::model::FORMAT
        )];
    }
    let mut renamed = Vec::new();
    let mut n = rename_choice_labels_in_defs(&mut f.defs);
    let targets = case_param_targets(&[], &f.defs);
    for cp in f.choice_case_params.iter_mut() {
        if let Some(t) = targets.get(cp.name.trim()) {
            n += rename_case_labels(t, &mut cp.options, std::slice::from_mut(&mut cp.value));
        }
    }
    let nl: usize = f.defs.iter_mut().map(|d| cfd_domain_lattice(&mut d.components)).sum();
    if n + nl > 0 {
        renamed.push(format!("{} choice value(s) renamed to the current labels", n + nl));
    }
    if f.model_format == crate::model::FORMAT {
        return renamed;
    }
    if f.model_format == 3 {
        f.model_format = crate::model::FORMAT;
        return renamed;
    }
    let cases = crate::model::CaseSetup {
        cases: vec![crate::model::Case { name: "Case 1".into(), active: true }],
        params: f
            .case_params
            .iter()
            .map(|cp| crate::model::CaseParam {
                name: cp.name.clone(),
                unit: cp.unit.clone(),
                description: cp.description.clone(),
                values: vec![cp.value],
            })
            .collect(),
        choice_params: f
            .choice_case_params
            .iter()
            .map(|cp| crate::model::ChoiceCaseParam {
                name: cp.name.clone(),
                description: cp.description.clone(),
                options: cp.options.clone(),
                values: vec![cp.value.clone()],
            })
            .collect(),
    };
    let next_geom_id = f.geometries.iter().map(|g| g.id).max().unwrap_or(0).saturating_add(1).max(1);
    let eff_format = if f.model_format == 0 { 2 } else { f.model_format };
    let mut tmp = Project {
        name: f.main.clone(),
        cases,
        format: eff_format,
        subs: std::mem::take(&mut f.defs),
        geometries: std::mem::take(&mut f.geometries),
        next_geom_id,
        ..Project::default()
    };
    let mut log = renamed;
    migrate_defs(&mut tmp, &mut log);
    sync_geometries(&mut tmp);
    crate::subassembly::sync_instances(&mut tmp);
    f.defs = tmp.subs;
    f.geometries = tmp.geometries;
    f.model_format = crate::model::FORMAT;
    log
}

/// Choice values whose label changed after format 4: (kind, attribute, old label, new label).
/// * `fvm_flow_2d` `hybrid`: the hybrid RANS-LES choice is named after its shielding function (the earlier
///   labels carried the name of a commercial product), the earliest one included.
/// * `fvm_twofluid_2d` `bubble`: the subcooling bubble-diameter law is named after its source paper.
/// * `mag_core` `material`: the core presets named after a manufacturer's grade or trade name are named by material
///   class.
/// * `el_saturable_inductor` / `el_solenoid` `material`: the ferrite preset named after a manufacturer's grade is
///   "MnZn power ferrite".
/// * `ctl_life_bearing` `life_mod`: the life-modification factor is the user's `a_life`, no longer named after a standard.
/// * `vehicle_wheeled` / `vehicle_tracked` `transmission` and `tire`: options that no predefined Chrono model builds
///   were removed (see [`removed_vehicle_options`]); the replacement is what the model ran with.
const RENAMED_CHOICE_LABELS: &[(&str, &str, &str, &str)] = &[
    ("fvm_flow_2d", "hybrid", "SBES (DDES shielding)", "DDES shielding"),
    ("fvm_flow_2d", "hybrid", "SBES (hybrid RANS-LES)", "DDES shielding"),
    ("fvm_twofluid_2d", "bubble", "From the subcooling (Fluent 14-527)", "From the subcooling (Kurul-Podowski)"),
    ("mag_core", "material", "Silicon steel M19", "Non-oriented electrical steel (M19-class)"),
    ("mag_core", "material", "M270-35A", "Non-oriented electrical steel (0.35 mm)"),
    ("mag_core", "material", "Ferrite N87", "MnZn power ferrite"),
    ("mag_core", "material", "Permendur 49", "Fe-49Co-2V alloy"),
    ("el_saturable_inductor", "material", "Ferrite N87", "MnZn power ferrite"),
    ("el_solenoid", "material", "Ferrite N87", "MnZn power ferrite"),
    ("ctl_life_bearing", "life_mod", "Basic L10 (a_ISO = 1)", "Basic L10"),
    ("ctl_life_bearing", "life_mod", "Modified L10m (a1 · a_ISO)", "Modified L10m (a1 · a_life)"),
    ("vehicle_wheeled", "transmission", "Manual (shafts)", "Automatic (simple map)"),
    ("vehicle_wheeled", "tire", "FEA (corotational)", "TMeasy"),
    ("vehicle_tracked", "transmission", "Manual (shafts)", "Automatic (simple map)"),
    ("vehicle_tracked", "transmission", "Automatic (simple CVT)", "Automatic (simple map)"),
];

/// Vehicle options that no predefined Chrono model builds (the wheeled "Manual (shafts)" transmission and the
/// "FEA (corotational)" tire, the tracked "Manual (shafts)" and "Automatic (simple CVT)" transmissions) were offered
/// and ignored: the model ran with its simple-map transmission (a vehicle without tires). They are replaced through
/// [`RENAMED_CHOICE_LABELS`]; this logs a warning for the components that carry them.
fn removed_vehicle_options(p: &Project, log: &mut Vec<String>) {
    const REMOVED: &[(&str, &str, &str)] = &[
        ("vehicle_wheeled", "transmission", "Manual (shafts)"),
        ("vehicle_wheeled", "tire", "FEA (corotational)"),
        ("vehicle_tracked", "transmission", "Manual (shafts)"),
        ("vehicle_tracked", "transmission", "Automatic (simple CVT)"),
    ];
    for c in &p.components {
        for (kind, key, value) in REMOVED {
            if c.kind == *kind && matches!(c.params.get(*key), Some(Value::Choice(v)) if v == value) {
                log.push(format!(
                    "warning: '{}': {key} '{value}' is not available for the {kind} models (Chrono builds no such component; the model used its default): replaced by the option it ran with",
                    c.name
                ));
            }
        }
    }
}

/// The (kind, attribute) pairs that attribute `key` of a component of kind `kind` (an instance of subassembly
/// definition `sub` when that is set) stands for: the attribute itself, or the attributes inside the definition that
/// the exposed parameter is bound to (followed through nested instances).
fn attribute_targets(
    subs: &[crate::subassembly::SubDef],
    kind: &str,
    sub: &Option<crate::subassembly::SubRef>,
    key: &str,
) -> Vec<(String, String)> {
    fn through(subs: &[crate::subassembly::SubDef], def: &str, key: &str, depth: u8, out: &mut Vec<(String, String)>) {
        if depth > 8 {
            return;
        }
        let Some(d) = subs.iter().find(|d| d.name == def) else { return };
        let Some(sp) = d.params.iter().find(|sp| sp.name == key) else { return };
        for t in &sp.targets {
            let Some(c) = d.components.iter().find(|c| c.id == t.comp) else { continue };
            match &c.sub {
                Some(r) => through(subs, &r.def, &t.key, depth + 1, out),
                None => out.push((c.kind.clone(), t.key.clone())),
            }
        }
    }
    match sub {
        Some(r) => {
            let mut out = vec![];
            through(subs, &r.def, key, 0, &mut out);
            out
        }
        None => vec![(kind.to_string(), key.to_string())],
    }
}

/// The new label of `value` when [`RENAMED_CHOICE_LABELS`] renames it for one of the attributes `targets`.
fn renamed_label(targets: &[(String, String)], value: &str) -> Option<&'static str> {
    RENAMED_CHOICE_LABELS
        .iter()
        .find(|(kind, key, old, _)| {
            *old == value && targets.iter().any(|(k, a)| k.as_str() == *kind && a.as_str() == *key)
        })
        .map(|e| e.3)
}

/// Applies [`RENAMED_CHOICE_LABELS`] to the stored choice values of `comps` (of a subassembly instance: the values of
/// its exposed parameters). Returns the number of values changed.
fn rename_choice_labels(comps: &mut [Component], subs: &[crate::subassembly::SubDef]) -> usize {
    let mut n = 0;
    for c in comps.iter_mut() {
        let Component { kind, sub, params, .. } = c;
        for (key, v) in params.iter_mut() {
            if let Value::Choice(val) = v
                && let Some(new) = renamed_label(&attribute_targets(subs, kind, sub, key), val)
            {
                *val = new.to_string();
                n += 1;
            }
        }
    }
    n
}

/// For every case parameter name used as `[name]` by a dropdown attribute of `comps` (and of the components of the
/// definitions `subs`): the (kind, attribute) pairs it drives.
fn case_param_targets(
    comps: &[Component],
    subs: &[crate::subassembly::SubDef],
) -> std::collections::BTreeMap<String, Vec<(String, String)>> {
    let mut out: std::collections::BTreeMap<String, Vec<(String, String)>> = Default::default();
    for c in comps.iter().chain(subs.iter().flat_map(|d| d.components.iter())) {
        for (key, v) in &c.params {
            if let Value::Param(name) = v {
                out.entry(name.trim().to_string()).or_default().extend(attribute_targets(subs, &c.kind, &c.sub, key));
            }
        }
    }
    out
}

/// Renames the options and values of a dropdown case parameter that drives `targets`; removes the duplicates the
/// renaming makes in the options. Returns the number of strings changed.
fn rename_case_labels(targets: &[(String, String)], options: &mut Vec<String>, values: &mut [String]) -> usize {
    let mut n = 0;
    for s in options.iter_mut().chain(values.iter_mut()) {
        if let Some(new) = renamed_label(targets, s) {
            *s = new.to_string();
            n += 1;
        }
    }
    let mut seen = HashSet::new();
    options.retain(|s| seen.insert(s.clone()));
    n
}

/// Applies [`RENAMED_CHOICE_LABELS`] to the subassembly definitions: their components and the defaults of their
/// exposed parameters. Returns the number of values changed.
fn rename_choice_labels_in_defs(subs: &mut [crate::subassembly::SubDef]) -> usize {
    let mut n = 0;
    let snapshot: Vec<crate::subassembly::SubDef> = subs.to_vec();
    for d in subs.iter_mut() {
        n += rename_choice_labels(&mut d.components, &snapshot);
        let name = d.name.clone();
        for sp in d.params.iter_mut() {
            let targets: Vec<(String, String)> = sp
                .targets
                .iter()
                .filter_map(|t| {
                    let c = snapshot.iter().find(|s| s.name == name)?.components.iter().find(|c| c.id == t.comp)?;
                    Some(attribute_targets(&snapshot, &c.kind, &c.sub, &t.key))
                })
                .flatten()
                .collect();
            if let Value::Choice(val) = &mut sp.default
                && let Some(new) = renamed_label(&targets, val)
            {
                *val = new.to_string();
                n += 1;
            }
        }
    }
    n
}

/// Applies [`RENAMED_CHOICE_LABELS`] to the components, the subassembly definitions (components and parameter
/// defaults) and the choice case parameters (their options and the value of every case) of the project. A case
/// parameter is renamed only for the attributes it drives, so that the same label of another kind is left alone.
fn renamed_choice_labels(p: &mut Project, log: &mut Vec<String>) {
    let targets = case_param_targets(&p.components, &p.subs);
    let mut n = rename_choice_labels(&mut p.components, &p.subs);
    n += rename_choice_labels_in_defs(&mut p.subs);
    for cp in p.cases.choice_params.iter_mut() {
        if let Some(t) = targets.get(cp.name.trim()) {
            n += rename_case_labels(t, &mut cp.options, &mut cp.values);
        }
    }
    if n > 0 {
        log.push(format!("{n} choice value(s) renamed to the current labels"));
    }
}

/// `cfd_domain`: the separate `lattice` attribute became a choice of `dim` ("3D (D3Q27)"). `D3Q27` selects that
/// choice unless a 2D set was chosen; the attribute is removed. Idempotent, and applied to every format (the
/// per-component upgrade below only sees files older than format 3). Returns the number of components changed.
fn cfd_domain_lattice(comps: &mut [Component]) -> usize {
    let mut n = 0;
    for c in comps.iter_mut().filter(|c| c.kind == "cfd_domain") {
        if let Some(lat) = take(c, "lattice") {
            if s(&Some(lat)) == "D3Q27" {
                let dim = s(&c.params.get("dim").cloned());
                if dim.is_empty() || dim == "3D (D3Q19)" {
                    c.params.insert("dim".into(), Value::Choice("3D (D3Q27)".into()));
                }
            }
            n += 1;
        }
    }
    n
}

/// Removes the evaluation-window attributes `window_mode` / `cycle_period` of the `ctl_life_mission` components: the
/// mission combiner reads the damage rates its target monitor already projected from its own window, so it has no
/// time window of its own. Returns the number of components that stored a non-default value.
fn drop_mission_window_attrs(comps: &mut [Component]) -> usize {
    let mut n = 0;
    for c in comps.iter_mut().filter(|c| c.kind == "ctl_life_mission") {
        let mode = c.params.remove("window_mode");
        let period = c.params.remove("cycle_period");
        c.units.remove("window_mode");
        c.units.remove("cycle_period");
        c.fn_exprs.retain(|k, _| !k.starts_with("window_mode.") && !k.starts_with("cycle_period."));
        let custom_mode = matches!(&mode, Some(Value::Choice(m)) if m != "Full run (after t_skip)");
        let custom_period = matches!(&period, Some(Value::Num(x)) if *x != 0.0);
        if custom_mode || custom_period {
            n += 1;
        }
    }
    n
}

/// Gear components (`gear_3d`, `elastic_gear`, `gear`, `gearbox`, `planetary`, `rack_pinion`):
/// saved models that predate physical `"Module & teeth"` sizing carry legacy `ra`/`rb`, `ratio`,
/// `t0`, or `radius` without `"sizing"`. Stamps the matching legacy `"sizing"` choice (and
/// `"tooth_form" = "Helical"` if a non-zero helix angle was stored without `"tooth_form"`) so
/// older files open cleanly in the UI without changing physics. Idempotent; no format bump.
fn gear_legacy_sizing(comps: &mut [Component]) -> usize {
    use crate::mechviz::teeth::gear_uses_legacy_sizing;
    let mut n = 0;
    for c in comps.iter_mut() {
        let spec: Option<(&str, &[&str], &[&str], Option<&str>)> = match c.kind.as_str() {
            "gear_3d" => Some(("Pitch radii", &["ra", "rb"], &["teeth_a", "teeth_b"], Some("beta"))),
            "elastic_gear" => Some(("Pitch radii", &["ra", "rb"], &["teeth_a", "teeth_b"], Some("helix_angle_deg"))),
            "gear" | "gearbox" => Some(("Ratio", &["ratio"], &["teeth_in", "teeth_out"], Some("helix_angle_deg"))),
            "planetary" => Some(("Ordinary ratio t0", &["t0"], &["teeth_sun", "teeth_ring"], Some("helix_angle_deg"))),
            "rack_pinion" => Some(("Pitch radius", &["radius"], &["teeth_a"], None)),
            _ => None,
        };
        let Some((legacy_choice, legacy_keys, tooth_keys, helix_key)) = spec else {
            continue;
        };
        let mut changed = false;
        if !c.params.contains_key("sizing")
            && gear_uses_legacy_sizing(c, legacy_choice, legacy_keys, tooth_keys)
        {
            c.params.insert("sizing".into(), Value::Choice(legacy_choice.into()));
            changed = true;
        }
        if let Some(hk) = helix_key
            && !c.params.contains_key("tooth_form")
            && matches!(c.params.get(hk), Some(Value::Num(b)) if b.abs() > 1e-9)
        {
            c.params.insert("tooth_form".into(), Value::Choice("Helical".into()));
            changed = true;
        }
        if !c.params.contains_key("microgeometry") && crate::gears::nvh::gear_microgeometry_enabled(c) {
            c.params.insert("microgeometry".into(), Value::Bool(true));
            changed = true;
        }
        if changed {
            n += 1;
        }
    }
    n
}

/// Upgrades that need no format bump: [`renamed_choice_labels`], [`cfd_domain_lattice`],
/// [`drop_mission_window_attrs`], and [`gear_legacy_sizing`], for the components and the
/// subassembly definitions.
fn format_independent_upgrades(p: &mut Project, log: &mut Vec<String>) {
    let mut n = cfd_domain_lattice(&mut p.components);
    for d in p.subs.iter_mut() {
        n += cfd_domain_lattice(&mut d.components);
    }
    if n > 0 {
        log.push(format!("{n} CFD domain(s): the 'lattice' attribute was merged into the 'dim' choice"));
    }
    let mut n = drop_mission_window_attrs(&mut p.components);
    for d in p.subs.iter_mut() {
        n += drop_mission_window_attrs(&mut d.components);
    }
    if n > 0 {
        log.push(format!(
            "{n} mission combiner(s): 'window_mode' and 'cycle_period' were removed (the window of the target monitor applies)"
        ));
    }
    let mut n = gear_legacy_sizing(&mut p.components);
    for d in p.subs.iter_mut() {
        n += gear_legacy_sizing(&mut d.components);
    }
    if n > 0 {
        log.push(format!("{n} gear component(s): legacy sizing preserved explicitly"));
    }
    removed_vehicle_options(p, log);
    renamed_choice_labels(p, log);
}

/// Renames attribute `old` of the components of kind `kind` to `new` and multiplies its value by `scale` (a change
/// of the stored unit; 1 = none). The unit it is shown in, its parameterized function fields and the control blocks
/// that drive it ('Component | attribute') follow. Returns the number of components changed.
fn rename_param(p: &mut Project, kind: &str, old: &str, new: &str, scale: f64) -> usize {
    let mut owners = vec![];
    for c in p.components.iter_mut().filter(|c| c.kind == kind) {
        let mut hit = false;
        if let Some(v) = c.params.remove(old) {
            let v = match v {
                Value::Num(x) if scale != 1.0 => Value::Num(x * scale),
                Value::Int(x) if scale != 1.0 => Value::Num(x as f64 * scale),
                Value::Param(t) if scale != 1.0 => Value::Param(format!("({t})*{scale}")),
                v => v,
            };
            c.params.entry(new.to_string()).or_insert(v);
            hit = true;
        }
        if let Some(u) = c.units.remove(old) {
            c.units.entry(new.to_string()).or_insert(u);
            hit = true;
        }
        let prefix = format!("{old}.");
        let keys: Vec<String> = c.fn_exprs.keys().filter(|k| k.starts_with(&prefix)).cloned().collect();
        for k in keys {
            if let Some(t) = c.fn_exprs.remove(&k) {
                c.fn_exprs.insert(format!("{new}.{}", &k[prefix.len()..]), t);
                hit = true;
            }
        }
        if hit {
            owners.push(c.name.clone());
        }
    }
    let all: Vec<String> = p.components.iter().filter(|c| c.kind == kind).map(|c| c.name.clone()).collect();
    for c in p.components.iter_mut().filter(|c| c.kind == "ctl_pid") {
        if let Some(Value::Text(t)) = c.params.get_mut("target") {
            let renamed = t
                .split_once('|')
                .filter(|(a, b)| b.trim() == old && all.iter().any(|n| n == a.trim()))
                .map(|(a, _)| format!("{} | {new}", a.trim()));
            if let Some(r) = renamed {
                *t = r;
            }
        }
    }
    owners.len()
}

/// Renames interface `old` of the components of kind `kind` to `new` in the connections and in the interface
/// positions moved by the user. Returns the number of components that have the kind.
fn rename_interface(p: &mut Project, kind: &str, old: &str, new: &str) -> usize {
    let ids: Vec<u32> = p.components.iter().filter(|c| c.kind == kind).map(|c| c.id).collect();
    for c in p.components.iter_mut().filter(|c| c.kind == kind) {
        if let Some(place) = c.interface_places.remove(old) {
            c.interface_places.entry(new.to_string()).or_insert(place);
        }
    }
    for k in p.connections.iter_mut() {
        for r in [&mut k.a, &mut k.b] {
            if r.interface == old && ids.contains(&r.comp) {
                r.interface = new.to_string();
            }
        }
    }
    ids.len()
}

/// Renames the value `old` of choice attribute `key` of the components of kind `kind` to `new`.
fn rename_choice(p: &mut Project, kind: &str, key: &str, old: &str, new: &str) -> usize {
    let mut n = 0;
    for c in p.components.iter_mut().filter(|c| c.kind == kind) {
        if let Some(Value::Choice(v)) = c.params.get_mut(key)
            && v.as_str() == old
        {
            *v = new.to_string();
            n += 1;
        }
    }
    n
}

/// Format 1: attributes, interfaces and choice values renamed for consistency between the physics domains
/// ("port" became "interface" in the choice texts; temperatures are `T_…`; chemistry pressures in Pa; and more, see
/// the tables).
fn renames_v1(p: &mut Project, log: &mut Vec<String>) {
    // (kind, key, old value, new value) of renamed choice values
    const CHOICES: &[(&str, &str, &str, &str)] = &[
        ("gas_valve", "control", "Crank angle (cycle, crank port)", "Crank angle (cycle, crank interface)"),
        ("gas_throttle", "control", "ECU (cmd port)", "ECU (cmd interface)"),
        ("ref_compressor", "drive", "Thermostat on / off (sensor port)", "Thermostat on / off (sensor interface)"),
        ("ref_compressor", "drive", "Shaft (shaft port)", "Shaft (shaft interface)"),
        ("ref_condenser", "secondary", "Wall at the heat port temperature", "Wall at the heat interface temperature"),
        ("ref_evaporator", "secondary", "Wall at the heat port temperature", "Wall at the heat interface temperature"),
    ];
    // (kind, old key, new key, scale) of renamed attributes; scale converts the stored value (bar → Pa: 1e5)
    const PARAMS: &[(&str, &str, &str, f64)] = &[
        // chemistry pressures were stored in bar (a pressure sweep bound is a pressure whatever the sweep variable)
        ("chem_equilibrium", "p0", "p0", 1e5),
        ("chem_properties", "p0", "p0", 1e5),
        ("chem_transport", "p0", "p0", 1e5),
        ("chem_ignition", "p0", "p0", 1e5),
        ("chem_flame", "p0", "p0", 1e5),
        ("chem_reactor", "p0", "p0", 1e5),
        ("chem_equilibrium", "p_a", "p_a", 1e5),
        ("chem_equilibrium", "p_b", "p_b", 1e5),
        ("chem_flame", "p_a", "p_a", 1e5),
        ("chem_flame", "p_b", "p_b", 1e5),
        // temperatures are `T_…` (`t_…` is a time)
        ("gas_volume", "t_wall", "T_wall", 1.0),
        ("gas_combustor", "t_wall", "T_wall", 1.0),
        ("gas_cylinder", "t_wall", "T_wall", 1.0),
        ("gas_pipe", "t_wall", "T_wall", 1.0),
        ("gas_duct", "t_wall", "T_wall", 1.0),
        ("chem_reactor", "t_wall", "T_wall", 1.0),
        ("ref_condenser", "t_in", "T_in", 1.0),
        ("ref_evaporator", "t_in", "T_in", 1.0),
        ("ref_compressor", "t_cut_in", "T_cut_in", 1.0),
        ("ref_compressor", "t_cut_out", "T_cut_out", 1.0),
        ("th_heat_pipe", "t_min", "T_min", 1.0),
        ("th_heat_pipe", "t_max", "T_max", 1.0),
        ("el_thermostat", "t_hi", "T_hi", 1.0),
        ("el_thermostat", "t_lo", "T_lo", 1.0),
        ("el_peltier", "t_rated", "T_rated", 1.0),
        ("el_pv", "t_cell", "T_cell", 1.0),
        ("el_resistor", "t_ref", "T_ref", 1.0),
        ("el_inductor", "t_ref", "T_ref", 1.0),
        ("el_battery", "t_ref", "T_ref", 1.0),
        ("el_voice_coil", "t_ref", "T_ref", 1.0),
        ("el_pmsm", "t_ref", "T_ref", 1.0),
        ("el_induction", "t_ref", "T_ref", 1.0),
        ("el_dc_motor", "t_ref", "T_ref", 1.0),
        // the moving mass of a voice coil (`j` is the inertia of the machines)
        ("el_voice_coil", "j", "mms", 1.0),
        // specific heat of an FE solid part ([J/(kg·K)]; `c` is a damping coefficient or a heat capacity elsewhere)
        ("fe_solid", "c", "cp", 1.0),
    ];
    // (kind, old name, new name) of renamed interfaces
    const INTERFACES: &[(&str, &str, &str)] = &[
        ("gas_cylinder", "block", "housing"),
        ("gas_ambient", "port", "node"),
        ("gas_injector", "port", "node"),
        ("gas_source", "port", "node"),
        ("gas_helmholtz", "port", "node"),
        ("gas_quarter_wave", "port", "node"),
        ("gas_fuel_injector", "port", "node"),
        ("gas_mic", "port", "node"),
    ];
    let mut n = 0;
    for (kind, key, old, new) in CHOICES {
        n += rename_choice(p, kind, key, old, new);
    }
    for (kind, old, new, scale) in PARAMS {
        n += rename_param(p, kind, old, new, *scale);
    }
    for (kind, old, new) in INTERFACES {
        let wired = p.connections.iter().any(|k| {
            [&k.a, &k.b].iter().any(|r| r.interface == *old && p.comp(r.comp).is_some_and(|c| c.kind == *kind))
        });
        rename_interface(p, kind, old, new);
        n += wired as usize;
    }
    n += cylinder_wiebe(p);
    n += ecu_speed_measurements(p);
    if n > 0 {
        log.push(format!("{n} attribute(s), choice(s) or interface(s) renamed to the current names"));
    }
}

/// `gas_cylinder`: the spark-ignition combustion model had a copy of the Wiebe parameters (`wiebe_a_si`,
/// `wiebe_m_si`); both combustion models use `wiebe_a` and `wiebe_m` now. With spark ignition stored, the copy's value
/// becomes the parameter; the copies are removed in every case.
fn cylinder_wiebe(p: &mut Project) -> usize {
    let mut n = 0;
    for c in p.components.iter_mut().filter(|c| c.kind == "gas_cylinder") {
        let spark = matches!(c.params.get("comb"), Some(Value::Choice(m)) if m == "Spark ignition (spark plug / ECU)");
        for (si, key) in [("wiebe_a_si", "wiebe_a"), ("wiebe_m_si", "wiebe_m")] {
            let (v, u) = (c.params.remove(si), c.units.remove(si));
            if spark {
                if let Some(v) = v {
                    c.params.insert(key.to_string(), v);
                    n += 1;
                }
                if let Some(u) = u {
                    c.units.insert(key.to_string(), u);
                }
            }
        }
    }
    n
}

/// The engine speed channel of an Engine Control Unit (`gas_ecu`) is called 'engine speed (rpm)': the measured
/// channel of control blocks ('Component | engine speed') follows.
fn ecu_speed_measurements(p: &mut Project) -> usize {
    let ecus: Vec<String> = p.components.iter().filter(|c| c.kind == "gas_ecu").map(|c| c.name.clone()).collect();
    let mut n = 0;
    for c in p.components.iter_mut().filter(|c| c.kind == "ctl_pid") {
        if let Some(Value::Text(t)) = c.params.get_mut("meas") {
            let renamed = t
                .split_once('|')
                .filter(|(a, b)| b.trim() == "engine speed" && ecus.iter().any(|e| e == a.trim()))
                .map(|(a, _)| format!("{} | engine speed (rpm)", a.trim()));
            if let Some(r) = renamed {
                *t = r;
                n += 1;
            }
        }
    }
    n
}

/// The potential of an electrode (`voltage_bc`, 'V') is a function of time: a stored number becomes a constant function
/// of the same value (case parameters stay, they are read as constants).
fn electrode_potentials(p: &mut Project) -> usize {
    let mut n = 0;
    for c in p.components.iter_mut().filter(|c| c.kind == "voltage_bc") {
        if let Some(Value::Num(v)) = c.params.get("V").cloned() {
            c.params.insert("V".into(), Value::Func(FnSpec::Const { v }));
            n += 1;
        }
    }
    n
}

/// Acoustics (WBM) analyses: pressure fields are stored at every frequency ("store_fields"
/// replaces the number of field frequencies), and the analysis has its own frequency range only
/// in a transient study. A static / modal model with one moves that range into the study sweep
/// (which the analysis now uses), and an acoustic-only model becomes a frequency-domain study.
fn wbm_frequencies(p: &mut Project, log: &mut Vec<String>) {
    use crate::model::StudyKind;
    let mut sweep = None;
    for c in p.components.iter_mut().filter(|c| c.kind == "wbm_acoustics") {
        if let Some(v) = c.params.remove("field_freqs") {
            if v == Value::Int(0) {
                c.params.insert("store_fields".into(), Value::Bool(false));
            }
            log.push(format!("{}: pressure fields are now stored at every analysis frequency", c.name));
        }
        if sweep.is_none() && c.params.contains_key("f_min") {
            let num = |k: &str, d: f64| match c.params.get(k) {
                Some(Value::Num(v)) => *v,
                Some(Value::Int(v)) => *v as f64,
                _ => d,
            };
            let log_sp = matches!(c.params.get("spacing"), Some(Value::Choice(s)) if s == "Logarithmic");
            sweep = Some((
                c.name.clone(),
                num("f_min", 50.0),
                num("f_max", 500.0),
                num("n_freq", 12.0).max(1.0) as usize,
                log_sp,
            ));
        }
    }
    if !matches!(p.study.kind, StudyKind::Static | StudyKind::Modal) {
        return;
    }
    let Some((name, lo, hi, n, lg)) = sweep else { return };
    let s = &mut p.study;
    (s.f_min, s.f_max, s.n_freq, s.freq_log) = (lo, hi, n, lg);
    // moved, not copied: later edits of the study sweep must survive reloading
    if let Some(c) = p.components.iter_mut().find(|c| c.kind == "wbm_acoustics" && c.name == name) {
        for k in ["f_min", "f_max", "n_freq", "spacing"] {
            c.params.remove(k);
        }
    }
    let acoustic_only = p.components.iter().all(|c| c.kind == "wbm_acoustics" || crate::wbm_link::is_acoustic(&c.kind));
    if acoustic_only {
        p.study.kind = StudyKind::Frequency;
        log.push(format!("{name}: acoustic-only model now runs as a frequency-domain study over its {n} frequencies"));
    } else {
        log.push(format!("{name}: its frequency range moved to the study's frequency sweep (Run Setup)"));
    }
}

/// The Circuit Setup component (`el_setup`) became the Electrical circuits section of the Run Setup
/// (`Study::circuit`): its settings move there and the component is removed.
fn circuit_setup(p: &mut Project, log: &mut Vec<String>) {
    let Some(i) = p.components.iter().position(|c| c.kind == "el_setup") else { return };
    let c = p.components.remove(i);
    let num = |k: &str| match c.params.get(k) {
        Some(Value::Num(v)) => Some(*v),
        Some(Value::Int(v)) => Some(*v as f64),
        _ => None,
    };
    let cs = &mut p.study.circuit;
    if let Some(Value::Choice(m)) = c.params.get("method") {
        cs.trapezoidal = Some(m != "Backward Euler");
    }
    if let Some(v) = num("step") {
        cs.step = v;
    }
    if let Some(v) = num("sw_points") {
        cs.sw_points = v;
    }
    if let Some(v) = num("max_iter") {
        cs.max_iter = v.max(5.0) as usize;
    }
    if let Some(Value::Choice(m)) = c.params.get("init") {
        cs.dc_init = m == "DC operating point";
    }
    if let Some(v) = num("t_amb") {
        cs.t_amb = v;
    }
    // other Circuit Setup components were ignored
    p.components.retain(|c| c.kind != "el_setup");
    log.push(format!("{}: the circuit settings moved to the Run Setup", c.name));
}

/// Older files stored the circuit integration rule as a flag (`trapezoidal`): backward Euler stays
/// backward Euler, the trapezoidal rule (the former default) becomes the current default method.
fn circuit_method(p: &mut Project, log: &mut Vec<String>) {
    if let Some(tr) = p.study.circuit.trapezoidal.take()
        && !tr
    {
        p.study.circuit.method = crate::model::CircuitMethod::BackwardEuler;
        log.push("circuit settings: integration rule kept as backward Euler".to_string());
    }
}
