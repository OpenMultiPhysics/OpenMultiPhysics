//! Upgrades models saved by earlier versions:
//! * rigid bodies: `size` → shape-specific dimensions
//! * joints and motors with an explicit `pos` → location mode "Absolute"
//! * boundary conditions and loads stored on objects (plate / solid edges and faces, beam
//!   tip loads, plate pressure, thermal face conditions) → boundary-condition components
//! * elastic and thermo-elastic bricks → FE Solid Parts with face connection areas

use crate::fe::{Area, BoolOp, FePart, Feature, PartDim, Plane, Selector, Shape};
use crate::model::{Component, FnSpec, Project, Value};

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

/// Applies all upgrades in place; returns a description of what changed.
pub fn migrate(p: &mut Project) -> Vec<String> {
    let mut log = vec![];
    let ids: Vec<u32> = p.components.iter().map(|c| c.id).collect();
    for id in ids {
        let Some(c) = p.comp(id).cloned() else { continue };
        let mut c = c;
        let mut new_bcs: Vec<(String, Vec<(String, Value)>, String, [f32; 2])> = vec![]; // (kind, params, port on c, offset)
        match c.kind.as_str() {
            "wbm_acoustics" if matches!(c.params.get("mode"), Some(Value::Choice(m)) if m == "Radiation of the connected rigid body") => {
                c.params.insert("mode".into(), Value::Choice("Radiation of the connected body (rigid or FE solid)".into()));
                log.push(format!("{}: analysis mode renamed to 'Radiation of the connected body (rigid or FE solid)'", c.name));
            }
            "body" => {
                if let Some(Value::Vec3(sz)) = c.params.get("size").cloned() {
                    match s(&c.params.get("shape").cloned()).as_str() {
                        "Sphere" if !c.params.contains_key("radius") => {
                            c.params.insert("radius".into(), Value::Num(sz[0]));
                        }
                        "Cylinder" if !c.params.contains_key("radius") => {
                            c.params.insert("radius".into(), Value::Num(sz[0]));
                            c.params.insert("length".into(), Value::Num(sz[1]));
                            c.params.insert("cyl_axis".into(), Value::Choice("Z".into()));
                        }
                        _ => {}
                    }
                }
                if let Some(Value::Num(m)) = c.params.get("mass").cloned()
                    && m > 0.0 && !c.params.contains_key("mass_mode") {
                        c.params.insert("mass_mode".into(), Value::Choice("Given mass (scaled inertia)".into()));
                    }
                // "fixed" (an immovable body) used to become a Fixed Support component; it is a body
                // attribute again with the same meaning (ChBody::SetFixed), so it stays as it is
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
                let load = vec3(&take(&mut c, "tip_load"), [0.0; 3]);
                let f = take(&mut c, "tip_fn");
                if load.iter().any(|x| *x != 0.0) {
                    let mut prm = vec![("dir".to_string(), Value::Vec3(load))];
                    if let Some(f) = f {
                        prm.push(("fn".into(), f));
                    }
                    new_bcs.push(("force".into(), prm, "end B".into(), [90.0, 0.0]));
                }
            }
            "plate" => {
                for e in ["x0", "x1", "y0", "y1"] {
                    if s(&take(&mut c, &format!("bc_{e}"))) == "Fixed" {
                        new_bcs.push(("fixed_support".into(), vec![], format!("edge {e}"), [-90.0, 0.0]));
                    }
                }
                let pr = take(&mut c, "pressure");
                let f = take(&mut c, "pressure_fn");
                if let Some(Value::Num(v)) = pr
                    && v != 0.0 {
                        // old convention: pressure along +Z; new: positive pushes against the normal
                        let mut prm = vec![("p".to_string(), Value::Num(v)), ("flip".to_string(), Value::Bool(true))];
                        if let Some(f) = f {
                            prm.push(("fn".into(), f));
                        }
                        new_bcs.push(("pressure".into(), prm, "surface".into(), [0.0, 100.0]));
                    }
            }
            "solid" | "thermal_solid" => {
                let o = vec3(&take(&mut c, "origin"), [0.0; 3]);
                let sz = vec3(&take(&mut c, "size"), [1.0, 0.1, 0.1]);
                let nv = vec3(&take(&mut c, "n"), [10.0, 2.0, 2.0]);
                let h = (0..3).map(|k| sz[k] / nv[k].max(1.0)).fold(f64::INFINITY, f64::min);
                let mut areas = vec![];
                for (fi, f) in ["x0", "x1", "y0", "y1", "z0", "z1"].iter().enumerate() {
                    let ax = fi / 2;
                    let mut pt = o;
                    if fi % 2 == 1 {
                        pt[ax] += sz[ax];
                    }
                    let mut nrm = [0.0; 3];
                    nrm[ax] = 1.0;
                    areas.push(Area { name: format!("face {f}"), sel: vec![Selector::Plane { point: pt, normal: nrm, tol: 1e-6 * (1.0 + sz[ax]) }], surface_only: true });
                }
                let center = [o[0] + sz[0] / 2.0, o[1] + sz[1] / 2.0, o[2] + sz[2] / 2.0];
                c.fe = Some(FePart { dim: PartDim::Solid, features: vec![Feature { op: BoolOp::Union, shape: Shape::Box { center, size: sz, rot: [0.0; 3] } }], plane: Plane::default(), areas });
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
                c.params.insert("size".into(), Value::Num(h));
                c.params.insert("min_size".into(), Value::Num(h));
                for f in ["x0", "x1", "y0", "y1", "z0", "z1"] {
                    let bc = s(&take(&mut c, &format!("bc_{f}")));
                    let v1 = take(&mut c, &format!("v1_{f}"));
                    let v2 = take(&mut c, &format!("v2_{f}"));
                    let port = format!("face {f}");
                    let n = |v: &Option<Value>| match v {
                        Some(Value::Num(x)) => *x,
                        _ => 0.0,
                    };
                    let fixed = bc == "Fixed" || bc == "Fixed + Temperature";
                    if fixed {
                        new_bcs.push(("fixed_support".into(), vec![], port.clone(), [-90.0, 0.0]));
                    }
                    match bc.as_str() {
                        "Temperature" | "Fixed + Temperature" => new_bcs.push(("temperature_bc".into(), vec![("T".into(), Value::Func(FnSpec::Const { v: n(&v1) }))], port.clone(), [-90.0, 70.0])),
                        "Heat flux" => new_bcs.push(("heat_flux_bc".into(), vec![("q".into(), Value::Func(FnSpec::Const { v: n(&v1) }))], port.clone(), [90.0, 0.0])),
                        "Convection" => new_bcs.push(("convection_bc".into(), vec![("h".into(), Value::Num(n(&v1))), ("Tinf".into(), Value::Func(FnSpec::Const { v: n(&v2) }))], port.clone(), [90.0, 70.0])),
                        "Radiation" => new_bcs.push(("radiation_bc".into(), vec![("Tenv".into(), Value::Func(FnSpec::Const { v: n(&v1) }))], port.clone(), [90.0, -70.0])),
                        _ => {}
                    }
                }
                if let Some(Value::Num(q)) = take(&mut c, "q_vol")
                    && q != 0.0 {
                        c.fe.as_mut().unwrap().areas.push(Area { name: "volume".into(), sel: vec![Selector::All], surface_only: false });
                        new_bcs.push(("heat_source".into(), vec![("q".into(), Value::Func(FnSpec::Const { v: q }))], "volume".into(), [0.0, 110.0]));
                    }
                let lf = s(&take(&mut c, "load_face"));
                let load = vec3(&take(&mut c, "load"), [0.0; 3]);
                let lfn = take(&mut c, "load_fn");
                if lf != "None" && !lf.is_empty() {
                    let mut prm = vec![("dir".to_string(), Value::Vec3(load))];
                    if let Some(f) = lfn {
                        prm.push(("fn".into(), f));
                    }
                    new_bcs.push(("force".into(), prm, format!("face {lf}"), [90.0, -40.0]));
                }
                log.push(format!("{}: converted to an FE Solid Part", c.name));
                c.kind = "fe_solid".into();
            }
            k if crate::library::def(k).map(|d| d.has_location()).unwrap_or(false)
                && c.params.contains_key("pos") && !c.params.contains_key("loc_mode") => {
                    c.params.insert("loc_mode".into(), Value::Choice("Absolute".into()));
                }
            _ => {}
        }
        let changed = p.comp(id) != Some(&c);
        if changed {
            *p.comp_mut(id).unwrap() = c.clone();
        }
        for (k, prm, port, off) in new_bcs {
            let nid = p.add(&k, [c.pos[0] + off[0], c.pos[1] + off[1]]);
            for (key, v) in prm {
                p.set(nid, &key, v);
            }
            let to = crate::library::def(&k).map(|d| d.ports[0].name.clone()).unwrap_or_default();
            p.connect((nid, &to), (id, &port));
            log.push(format!("{}: '{port}' condition moved to a {} component", c.name, crate::library::def(&k).map(|d| d.name).unwrap_or(&k)));
        }
    }
    wbm_frequencies(p, &mut log);
    circuit_setup(p, &mut log);
    circuit_method(p, &mut log);
    log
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
            sweep = Some((c.name.clone(), num("f_min", 50.0), num("f_max", 500.0), num("n_freq", 12.0).max(1.0) as usize, log_sp));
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
        && !tr {
            p.study.circuit.method = crate::model::CircuitMethod::BackwardEuler;
            log.push("circuit settings: integration rule kept as backward Euler".to_string());
        }
}
