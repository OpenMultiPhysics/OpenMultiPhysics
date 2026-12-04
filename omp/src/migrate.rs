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
        let mut new_bcs: Vec<(String, Vec<(String, Value)>, String, [f32; 2])> = vec![]; // (kind, params, interface on c, offset)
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
            "cfd_domain" => {
                // the output plane of the field frames is chosen in the CFD result view now
                let had = take(&mut c, "slice").is_some() | take(&mut c, "slice_pos").is_some();
                if had {
                    log.push(format!("{}: 'Field output plane' and 'Plane position' were removed: the CFD result view chooses the plane (stored plane, or x / y / z across the box cut from the volume output)", c.name));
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
                    let interface = format!("face {f}");
                    let n = |v: &Option<Value>| match v {
                        Some(Value::Num(x)) => *x,
                        _ => 0.0,
                    };
                    let fixed = bc == "Fixed" || bc == "Fixed + Temperature";
                    if fixed {
                        new_bcs.push(("fixed_support".into(), vec![], interface.clone(), [-90.0, 0.0]));
                    }
                    match bc.as_str() {
                        "Temperature" | "Fixed + Temperature" => new_bcs.push(("temperature_bc".into(), vec![("T".into(), Value::Func(FnSpec::Const { v: n(&v1) }))], interface.clone(), [-90.0, 70.0])),
                        "Heat flux" => new_bcs.push(("heat_flux_bc".into(), vec![("q".into(), Value::Func(FnSpec::Const { v: n(&v1) }))], interface.clone(), [90.0, 0.0])),
                        "Convection" => new_bcs.push(("convection_bc".into(), vec![("h".into(), Value::Num(n(&v1))), ("Tinf".into(), Value::Func(FnSpec::Const { v: n(&v2) }))], interface.clone(), [90.0, 70.0])),
                        "Radiation" => new_bcs.push(("radiation_bc".into(), vec![("Tenv".into(), Value::Func(FnSpec::Const { v: n(&v1) }))], interface.clone(), [90.0, -70.0])),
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
        for (k, prm, interface, off) in new_bcs {
            let nid = p.add(&k, [c.pos[0] + off[0], c.pos[1] + off[1]]);
            for (key, v) in prm {
                p.set(nid, &key, v);
            }
            let to = crate::library::def(&k).map(|d| d.interfaces[0].name.clone()).unwrap_or_default();
            p.connect((nid, &to), (id, &interface));
            log.push(format!("{}: '{interface}' condition moved to a {} component", c.name, crate::library::def(&k).map(|d| d.name).unwrap_or(&k)));
        }
    }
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
    p.format = crate::model::FORMAT;
    crate::subassembly::sync_instances(p);
    log
}

/// Runs the upgrades on the contents of the subassembly definitions (each one as a model of its own).
fn migrate_defs(p: &mut Project, log: &mut Vec<String>) {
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
            ..Project::default()
        };
        let notes = migrate(&mut q);
        let d = &mut p.subs[i];
        let name = d.name.clone();
        d.components = q.components;
        d.connections = q.connections;
        d.notes = q.notes;
        d.next_id = q.next_id;
        log.extend(notes.into_iter().map(|n| format!("subassembly {name}: {n}")));
    }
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
            let renamed = t.split_once('|').filter(|(a, b)| b.trim() == old && all.iter().any(|n| n == a.trim())).map(|(a, _)| format!("{} | {new}", a.trim()));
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
        let wired = p.connections.iter().any(|k| [&k.a, &k.b].iter().any(|r| r.interface == *old && p.comp(r.comp).is_some_and(|c| c.kind == *kind)));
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
            let renamed = t.split_once('|').filter(|(a, b)| b.trim() == "engine speed" && ecus.iter().any(|e| e == a.trim())).map(|(a, _)| format!("{} | engine speed (rpm)", a.trim()));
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
