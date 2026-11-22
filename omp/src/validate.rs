//! Model validation rules. They are evaluated continuously while the model is edited
//! (issues are shown on the map; a connection that would introduce a new error is refused)
//! and again before every run (errors block the run).

use crate::library::{self, Cat, Domain};
use crate::model::{PortRef, Project, StudyKind, Value};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, PartialEq)]
pub struct Issue {
    pub error: bool,
    pub comp: Option<u32>,
    pub conn: Option<usize>,
    pub msg: String,
}

impl Issue {
    pub fn text(&self, p: &Project) -> String {
        match self.comp.and_then(|c| p.comp(c)) {
            Some(c) => format!("{}: {}", c.name, self.msg),
            None => self.msg.clone(),
        }
    }
}

/// What a port contributes to its connection node.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Owner {
    Ground,
    Body,
    /// single FEA node (rotational?)
    Node,
    /// node set: (has displacement, thermal, scalar field, has surface facets)
    Set { mech: bool, thermal: bool, scalar: bool, surface: bool, electro: bool },
    Shaft,
    Vehicle,
}

fn owner_of(c: &crate::model::Component, port: &str) -> Option<Owner> {
    let def = library::def(&c.kind)?;
    let pdef = library::ports_of(c).into_iter().find(|p| p.name == port)?;
    if !pdef.owner {
        return None;
    }
    let physics = match c.params.get("physics") {
        Some(Value::Choice(s)) => s.clone(),
        _ => def.param("physics").map(|p| p.default.display()).unwrap_or_default(),
    };
    Some(match c.kind.as_str() {
        "ground" | "conveyor" => Owner::Ground,
        "body" | "floor" => Owner::Body,
        "shaft" | "shaft_ground" => Owner::Shaft,
        k if crate::vehicle::is_vehicle(k) => {
            if port == "chassis" { Owner::Body } else { Owner::Vehicle }
        }
        "beam" | "cable" if port != "all nodes" => Owner::Node,
        "beam" | "cable" => Owner::Set { mech: true, thermal: false, scalar: false, surface: false, electro: false },
        "plate" => Owner::Set { mech: true, thermal: false, scalar: false, surface: port == "surface", electro: false },
        "fe_line" => Owner::Set { mech: true, thermal: false, scalar: false, surface: false, electro: false },
        "fe_shell" => Owner::Set { mech: true, thermal: false, scalar: false, surface: true, electro: false },
        "fe_solid" => {
            let scalar = physics.starts_with("Scalar");
            let electro = physics.contains("electro");
            Owner::Set {
                mech: !scalar && physics != "Thermal (multiphysics)",
                thermal: physics == "Thermal (multiphysics)" || physics == "Thermo-elastic (multiphysics)" || (scalar && !electro),
                scalar,
                surface: true,
                electro,
            }
        }
        _ => match pdef.domain {
            Domain::Shaft => Owner::Shaft,
            Domain::Vehicle | Domain::Acoustic | Domain::Electric | Domain::Signal | Domain::Heat => Owner::Vehicle,
            Domain::Mech => Owner::Body,
        },
    })
}

/// Port groups (connection nodes) of the project.
struct Net {
    group_of: HashMap<(u32, String), usize>,
    members: Vec<Vec<(u32, String)>>,
}

fn net(p: &Project) -> Net {
    let mut keys: Vec<(u32, String)> = vec![];
    for c in &p.components {
        for port in library::ports_of(c) {
            keys.push((c.id, port.name.clone()));
        }
    }
    let idx: HashMap<(u32, String), usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
    let mut parent: Vec<usize> = (0..keys.len()).collect();
    fn find(p: &mut [usize], i: usize) -> usize {
        let mut r = i;
        while p[r] != r {
            r = p[r];
        }
        p[i] = r;
        r
    }
    for con in &p.connections {
        if let (Some(&a), Some(&b)) = (idx.get(&(con.a.comp, con.a.port.clone())), idx.get(&(con.b.comp, con.b.port.clone()))) {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            parent[ra] = rb;
        }
    }
    let mut map: HashMap<usize, usize> = HashMap::new();
    let mut members: Vec<Vec<(u32, String)>> = vec![];
    let mut group_of = HashMap::new();
    for (i, k) in keys.iter().enumerate() {
        let r = find(&mut parent, i);
        let g = *map.entry(r).or_insert_with(|| {
            members.push(vec![]);
            members.len() - 1
        });
        members[g].push(k.clone());
        group_of.insert(k.clone(), g);
    }
    Net { group_of, members }
}

impl Net {
    fn owners(&self, p: &Project, c: u32, port: &str) -> Vec<Owner> {
        let Some(g) = self.group_of.get(&(c, port.to_string())) else { return vec![] };
        self.members[*g].iter().filter_map(|(cid, pn)| p.comp(*cid).and_then(|cc| owner_of(cc, pn))).collect()
    }
    fn connected(&self, c: u32, port: &str) -> bool {
        self.group_of.get(&(c, port.to_string())).map(|g| self.members[*g].len() > 1).unwrap_or(false)
    }
    fn same_group(&self, c: u32, a: &str, b: &str) -> bool {
        match (self.group_of.get(&(c, a.to_string())), self.group_of.get(&(c, b.to_string()))) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        }
    }
}

fn num(c: &crate::model::Component, key: &str) -> Option<f64> {
    match c.params.get(key).cloned().or_else(|| library::def(&c.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()))? {
        Value::Num(v) => Some(v),
        Value::Int(i) => Some(i as f64),
        _ => None,
    }
}

fn choice(c: &crate::model::Component, key: &str) -> String {
    match c.params.get(key).cloned().or_else(|| library::def(&c.kind).and_then(|d| d.param(key)).map(|p| p.default.clone())) {
        Some(Value::Choice(s)) | Some(Value::Text(s)) => s,
        Some(v) => v.display(),
        None => String::new(),
    }
}

/// All issues of the project (fast checks; meshing is not attempted).
pub fn validate(p: &Project) -> Vec<Issue> {
    let mut out = vec![];
    let err = |out: &mut Vec<Issue>, c: Option<u32>, m: String| out.push(Issue { error: true, comp: c, conn: None, msg: m });
    let warn = |out: &mut Vec<Issue>, c: Option<u32>, m: String| out.push(Issue { error: false, comp: c, conn: None, msg: m });
    // names
    let mut seen = HashSet::new();
    for c in &p.components {
        if !seen.insert(c.name.clone()) {
            err(&mut out, Some(c.id), "duplicate component name (result channels are identified by name)".into());
        }
        if library::def(&c.kind).is_none() {
            err(&mut out, Some(c.id), format!("unknown component type '{}'", c.kind));
        }
    }
    // connections
    let mut pairs = HashSet::new();
    for (i, con) in p.connections.iter().enumerate() {
        let pa = p.comp(con.a.comp).and_then(|c| library::ports_of(c).into_iter().find(|x| x.name == con.a.port));
        let pb = p.comp(con.b.comp).and_then(|c| library::ports_of(c).into_iter().find(|x| x.name == con.b.port));
        let issue = |m: String| Issue { error: true, comp: None, conn: Some(i), msg: m };
        match (pa, pb) {
            (Some(a), Some(b)) => {
                let (ka, kb) = (p.comp(con.a.comp).map(|c| c.kind.as_str()).unwrap_or(""), p.comp(con.b.comp).map(|c| c.kind.as_str()).unwrap_or(""));
                if a.domain != b.domain && !crate::thermal_net::heat_fe_pair(ka, &a, kb, &b) {
                    out.push(issue(format!("connection joins a {} port to a {} port", a.domain.name(), b.domain.name())));
                }
            }
            _ => out.push(issue(format!("connection to a missing port ({} / {})", con.a.port, con.b.port))),
        }
        if con.a.comp == con.b.comp {
            out.push(issue("a component is connected to itself".into()));
        }
        let key = if con.a < con.b { (con.a.clone(), con.b.clone()) } else { (con.b.clone(), con.a.clone()) };
        if !pairs.insert(key) {
            out.push(Issue { error: false, comp: None, conn: Some(i), msg: "duplicate connection".into() });
        }
    }
    let n = net(p);
    for c in &p.components {
        let Some(def) = library::def(&c.kind) else { continue };
        let id = Some(c.id);
        let ports = library::ports_of(c);
        let mech_conn: Vec<&library::PortDef> = ports.iter().filter(|x| !x.owner && x.domain == Domain::Mech).collect();
        // ------------------------------------------------ connections category
        if def.cat == Cat::Connection && mech_conn.len() == 2 {
            let (a, b) = (&mech_conn[0].name, &mech_conn[1].name);
            if !n.connected(c.id, a) && !n.connected(c.id, b) {
                err(&mut out, id, "both sides are unconnected (ground to ground): connect at least one side to a part".into());
            } else if n.connected(c.id, a) && n.connected(c.id, b) && n.same_group(c.id, a, b) {
                err(&mut out, id, "both sides are connected to the same part".into());
            }
            for port in [a, b] {
                for o in n.owners(p, c.id, port) {
                    if let Owner::Set { scalar: true, .. } = o {
                        err(&mut out, id, format!("port '{port}' is connected to a scalar-field part, which has no displacements"));
                    }
                    if let Owner::Set { mech: false, .. } = o {
                        err(&mut out, id, format!("port '{port}' is connected to a thermal-only part"));
                    }
                }
            }
            let body_only = ["tsda", "rsda", "bushing", "gear_3d", "pulley", "screw", "rack_pinion", "hydraulic_actuator", "rev_sph", "rev_trans", "universal", "point_line", "point_plane", "oldham", "rev_prismatic", "align"];
            if body_only.contains(&def.kind) {
                for port in [a, b] {
                    if n.owners(p, c.id, port).iter().any(|o| matches!(o, Owner::Node | Owner::Set { .. })) {
                        warn(&mut out, id, format!("'{port}' acts on FEA nodes through an automatic rigid connector frame"));
                    }
                }
            }
        }
        if c.kind == "shaft_body" || c.kind == "shaft_body_trans" || c.kind == "gearbox" {
            let mp = if c.kind == "gearbox" { "housing" } else { "body" };
            if !n.connected(c.id, mp) {
                warn(&mut out, id, format!("port '{mp}' is unconnected: it acts on ground"));
            }
        }
        // ------------------------------------------------ boundary conditions
        if def.cat == Cat::Boundary && !mech_conn.is_empty() {
            let port = &mech_conn[0].name;
            if !n.connected(c.id, port) {
                err(&mut out, id, "is not connected: boundary conditions act on the object they are wired to".into());
            } else {
                let owners = n.owners(p, c.id, port);
                let has = |f: &dyn Fn(&Owner) -> bool| owners.iter().any(f);
                if owners.is_empty() {
                    err(&mut out, id, "is connected only to other connectors, not to a part".into());
                }
                match c.kind.as_str() {
                    "pressure" => {
                        if !has(&|o| matches!(o, Owner::Set { surface: true, mech: true, .. })) {
                            err(&mut out, id, "needs a surface: a shell part, the plate surface or a connection area of a solid".into());
                        }
                    }
                    "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc" | "heat_source" => {
                        if !has(&|o| matches!(o, Owner::Set { thermal: true, .. })) {
                            err(&mut out, id, "needs a thermal part (multiphysics thermal / thermo-elastic or scalar heat conduction)".into());
                        }
                        if matches!(c.kind.as_str(), "convection_bc" | "radiation_bc") && has(&|o| matches!(o, Owner::Set { scalar: true, .. })) {
                            err(&mut out, id, "convection and radiation need a multiphysics thermal part (not Tetra 4_P)".into());
                        }
                    }
                    "voltage_bc" => {
                        if !has(&|o| matches!(o, Owner::Set { electro: true, .. })) {
                            err(&mut out, id, "needs an electrostatics part (Scalar field: electrostatics)".into());
                        }
                    }
                    "fixed_support" | "force" | "prescribed_motion" => {
                        if has(&|o| matches!(o, Owner::Set { mech: false, .. })) {
                            err(&mut out, id, "is connected to a part without displacements (thermal or scalar field)".into());
                        }
                        if owners.iter().all(|o| *o == Owner::Ground) && !owners.is_empty() {
                            err(&mut out, id, "is connected to ground only".into());
                        }
                        if c.kind == "force" && choice(c, "type") == "Moment" && has(&|o| matches!(o, Owner::Set { .. } | Owner::Node)) {
                            warn(&mut out, id, "moments on FEA nodes act through an automatic rigid connector frame".into());
                        }
                    }
                    _ => {}
                }
            }
        }
        // ------------------------------------------------ analyses
        match c.kind.as_str() {
            "point_probe" if !n.connected(c.id, "at") => err(&mut out, id, "is not connected".into()),
            "relative_probe" if !n.connected(c.id, "A") || !n.connected(c.id, "B") => err(&mut out, id, "both ports must be connected to bodies".into()),
            "wbm_acoustics" if choice(c, "mode").starts_with("Radiation") => {
                let fe_solid = p.connections.iter().any(|x| {
                    let other = if x.a.comp == c.id && x.a.port == "body" { Some(x.b.comp) } else if x.b.comp == c.id && x.b.port == "body" { Some(x.a.comp) } else { None };
                    other.and_then(|o| p.comp(o)).map(|o| o.kind == "fe_solid").unwrap_or(false)
                });
                if !fe_solid && !n.owners(p, c.id, "body").contains(&Owner::Body) {
                    err(&mut out, id, "radiation needs the 'body' port connected to a rigid body or to a connection area of an FE Solid Part".into());
                }
                if !matches!(p.study.kind, StudyKind::Transient | StudyKind::Frequency) {
                    err(&mut out, id, "radiation needs a transient study (the vibration is Fourier transformed) or a frequency-domain study".into());
                }
            }
            "wbm_acoustics" if choice(c, "mode").contains("file") && choice(c, "file").is_empty() => err(&mut out, id, "choose a WBM model file".into()),
            "vehicle_terrain" | "vehicle_driver" if !n.connected(c.id, "vehicle") => err(&mut out, id, "is not connected to a vehicle".into()),
            k if crate::vehicle::is_vehicle(k) => {
                let mates: Vec<String> = n.group_of.get(&(c.id, "systems".to_string())).map(|g| n.members[*g].iter().filter_map(|(cid, _)| p.comp(*cid).map(|x| x.kind.clone())).collect()).unwrap_or_default();
                if !mates.iter().any(|k| k == "vehicle_terrain") {
                    warn(&mut out, id, "no terrain connected: flat rigid ground will be used".into());
                }
                if !mates.iter().any(|k| k == "vehicle_driver") {
                    warn(&mut out, id, "no driver connected: all driver inputs are zero".into());
                }
                if mates.iter().filter(|k| *k == "vehicle_terrain").count() > 1 || mates.iter().filter(|k| *k == "vehicle_driver").count() > 1 {
                    err(&mut out, id, "only one terrain and one driver can be connected".into());
                }
                let cnt = |k: &str| mates.iter().filter(|m| *m == k).count();
                if k == "vehicle_custom" {
                    for (kind, what) in [("veh_chassis", "a Chassis"), ("veh_driveline", "a Driveline"), ("veh_engine", "an Engine"), ("veh_transmission", "a Transmission"), ("veh_tire", "a Tires")] {
                        match cnt(kind) {
                            0 => err(&mut out, id, format!("needs {what} component on its systems port")),
                            1 => {}
                            _ => err(&mut out, id, format!("has more than one {} component", &what[what.find(' ').map(|i| i + 1).unwrap_or(0)..])),
                        }
                    }
                    if cnt("veh_axle") == 0 {
                        err(&mut out, id, "needs at least one Axle component on its systems port".into());
                    }
                } else if mates.iter().any(|m| crate::vehicle::is_subsystem(m)) {
                    err(&mut out, id, "subsystem templates can only be wired to an Assembled Wheeled Vehicle".into());
                }
            }
            k if crate::vehicle::is_subsystem(k) && !n.connected(c.id, "vehicle") => err(&mut out, id, "is not connected to an assembled vehicle".into()),
            "vehicle_metrics" if !n.connected(c.id, "vehicle") => err(&mut out, id, "is not connected to a vehicle".into()),
            k if crate::wbm_link::is_acoustic(k) && k != "ac_domain" && !n.connected(c.id, "domain") => err(&mut out, id, "is not wired to an Acoustic Fluid Domain".into()),
            "wbm_acoustics" if choice(c, "mode") == "Acoustic model built on the map" && !n.connected(c.id, "model") => err(&mut out, id, "wire the model port to an Acoustic Fluid Domain".into()),
            _ => {}
        }
        // ------------------------------------------------ physical values
        let pos = |k: &str| num(c, k).map(|v| v > 0.0).unwrap_or(true);
        match c.kind.as_str() {
            "body" => {
                let shape = choice(c, "shape");
                let mm = choice(c, "mass_mode");
                if mm == "From density" && shape != "Point mass" && !pos("density") {
                    err(&mut out, id, "density must be positive".into());
                }
                if (mm != "From density" || shape == "Point mass") && !pos("mass") {
                    err(&mut out, id, "mass must be positive".into());
                }
                if mm == "Given mass, COM and inertia" && shape != "Mesh (OBJ)" {
                    err(&mut out, id, "the center of mass can only be given for a mesh body (shape 'Mesh (OBJ)')".into());
                }
                let bad = match shape.as_str() {
                    "Box" => matches!(c.params.get("size"), Some(Value::Vec3(v)) if v.iter().any(|x| *x <= 0.0)),
                    "Sphere" => !pos("radius"),
                    "Cylinder" => !pos("radius") || !pos("length"),
                    "Ellipsoid" => matches!(c.params.get("semi"), Some(Value::Vec3(v)) if v.iter().any(|x| *x <= 0.0)),
                    "Mesh (OBJ)" | "Convex hull (points file)" => choice(c, "file").is_empty(),
                    _ => false,
                };
                if bad {
                    err(&mut out, id, "geometry dimensions must be positive (or choose a file)".into());
                }
                let file = choice(c, "file");
                if shape == "Mesh (OBJ)" && crate::fe::io::is_cad(&file) && !crate::chrono::cad_available() {
                    err(&mut out, id, "STEP / IGES / BREP import needs OpenCASCADE: install it and rebuild, or export the CAD model to STL / OBJ".into());
                }
                let nc = ports.iter().filter(|x| n.connected(c.id, &x.name)).count();
                if nc == 0 && p.study.kind == StudyKind::Static {
                    err(&mut out, id, "is unconstrained: a static analysis needs every body to be supported".into());
                }
            }
            "fe_line" | "fe_shell" | "fe_solid" => {
                for k in ["size", "rho"] {
                    if !pos(k) {
                        err(&mut out, id, format!("'{k}' must be positive"));
                    }
                }
                if num(c, "growth").map(|g| g < 1.0).unwrap_or(false) {
                    err(&mut out, id, "growth rate must be ≥ 1".into());
                }
                if let (Some(a), Some(b)) = (num(c, "min_size"), num(c, "size"))
                    && a > b {
                        warn(&mut out, id, "minimum size is larger than the element size".into());
                    }
                if let Some(nu) = num(c, "nu")
                    && !(0.0..0.5).contains(&nu) {
                        err(&mut out, id, "Poisson ratio must be in [0, 0.5)".into());
                    }
                let el = choice(c, "element");
                let ct = choice(c, "contact");
                if !ct.is_empty() && ct != "None" {
                    let ph = choice(c, "physics");
                    if ph.starts_with("Scalar") || ph.starts_with("Thermal") {
                        err(&mut out, id, format!("contact needs a deforming part: '{ph}' has no displacements"));
                    }
                    if c.kind != "fe_line" && ct.starts_with("Segments") {
                        err(&mut out, id, "segment contact is for beams and cables (FE Line Part)".into());
                    }
                    if c.kind == "fe_line" && ct.starts_with("Surface") && !el.contains("Euler") && !el.contains("ANCF") && !el.contains("Cable") && !el.contains("cable") {
                        warn(&mut out, id, "surface contact of beams supports Euler, ANCF and cable elements; use 'Segments' or 'Node cloud' otherwise".into());
                    }
                    if ph.contains("multiphysics") && ct.starts_with("Segments") {
                        err(&mut out, id, "multiphysics parts support surface or node-cloud contact".into());
                    }
                    if c.params.get("reduce").map(|v| matches!(v, crate::model::Value::Bool(true))).unwrap_or(false) {
                        err(&mut out, id, "contact is not available on modally reduced parts".into());
                    }
                    if num(c, "contact_radius").map(|r| r < 0.0).unwrap_or(false) {
                        err(&mut out, id, "sphere-swept thickness must be ≥ 0".into());
                    }
                }
                match crate::fe::elem_info(&el) {
                    None => err(&mut out, id, format!("unknown element type '{el}'")),
                    Some(info) => {
                        if c.kind == "fe_solid" {
                            let ph = choice(c, "physics");
                            if ph.contains("multiphysics") && !(info.code == 40 || info.code == 42) {
                                err(&mut out, id, format!("{ph} needs 'Tetra 4 (corotational)' or 'Hexa 8 (corotational)' elements"));
                            }
                            if !ph.starts_with("Scalar") && info.code == 47 {
                                err(&mut out, id, "Tetra 4_P is a scalar element: choose a scalar-field physics".into());
                            }
                            if (44..=46).contains(&info.code) {
                                warn(&mut out, id, "ANCF hexahedra assume brick-shaped elements: use a box geometry".into());
                            }
                        }
                        if (21..=23).contains(&info.code) {
                            warn(&mut out, id, "ANCF shells assume rectangular elements: best with a single rectangle geometry".into());
                        }
                    }
                }
                match &c.fe {
                    None => err(&mut out, id, "the part has no geometry".into()),
                    Some(fe) => {
                        if fe.features.is_empty() {
                            err(&mut out, id, "the part has no geometry".into());
                        }
                        for ft in &fe.features {
                            if let crate::fe::Shape::SurfaceMesh { path, .. } = &ft.shape
                                && crate::fe::io::is_cad(path) && !crate::chrono::cad_available() {
                                    err(&mut out, id, "STEP / IGES / BREP import needs OpenCASCADE: install it and rebuild, or export the CAD model to STL / OBJ".into());
                                }
                        }
                        let mut names = HashSet::new();
                        for a in &fe.areas {
                            if !names.insert(a.name.clone()) || library::def(&c.kind).map(|d| d.port(&a.name).is_some()).unwrap_or(false) {
                                err(&mut out, id, format!("duplicate connection area name '{}'", a.name));
                            }
                            if a.sel.is_empty() {
                                warn(&mut out, id, format!("connection area '{}' has no selection", a.name));
                            }
                        }
                        if num(c, "n_modes").is_some() && matches!(c.params.get("reduce"), Some(Value::Bool(true))) && fe.areas.is_empty() {
                            err(&mut out, id, "modal reduction needs connection areas (boundary nodes)".into());
                        }
                    }
                }
                if !ports.iter().any(|x| n.connected(c.id, &x.name)) && p.study.kind == StudyKind::Static {
                    warn(&mut out, id, "part is not connected to anything".into());
                }
            }
            "beam" | "cable" | "plate" => {
                for k in ["E", "rho"] {
                    if !pos(k) {
                        err(&mut out, id, format!("'{k}' must be positive"));
                    }
                }
            }
            "shaft" if !pos("inertia") => err(&mut out, id, "inertia must be positive".into()),
            _ => {}
        }
    }
    // study
    let st = &p.study;
    if st.kind == StudyKind::Transient {
        if st.t_end <= 0.0 {
            err(&mut out, None, "Run Setup: end time must be positive".into());
        }
        if !st.dt.is_finite() || st.dt < crate::model::MIN_TIME_STEP {
            err(&mut out, None, format!("Run Setup: time step must be at least {} s (negative, zero and smaller values are not allowed)", crate::model::fmt_sci(crate::model::MIN_TIME_STEP)));
        }
        if !st.out_dt.is_finite() || st.out_dt < crate::model::MIN_TIME_STEP {
            err(&mut out, None, format!("Run Setup: output interval must be at least {} s", crate::model::fmt_sci(crate::model::MIN_TIME_STEP)));
        } else if st.out_dt < st.dt {
            warn(&mut out, None, "Run Setup: output interval is smaller than the time step".into());
        }
    }
    if st.kind == StudyKind::Modal && st.n_modes == 0 {
        err(&mut out, None, "Run Setup: number of modes must be ≥ 1".into());
    }
    if p.components.is_empty() {
        err(&mut out, None, "the model is empty".into());
    }
    let solver = st.linear_solver();
    if !solver.available() {
        out.push(Issue { error: false, comp: None, conn: None, msg: format!("{} is not compiled into this build (Chrono without that module): ChSolverSparseLU is used instead", solver.name()) });
    }
    if st.multicore == crate::model::MulticoreMode::On {
        if !crate::chrono::multicore_available() {
            out.push(Issue { error: false, comp: None, conn: None, msg: "Chrono::Multicore is not compiled into this build: the standard Chrono system is used".into() });
        } else if let Err(e) = crate::assemble::multicore_compatible(p) {
            err(&mut out, None, format!("Run Setup → Multicore is On, but {e} (set it to Auto or Off)"));
        }
    }
    // frequency-domain study: harmonic inputs and what the linearization leaves out
    if st.kind == StudyKind::Frequency {
        let loads = p.components.iter().any(|c| library::HARMONIC_LOADS.iter().any(|(k, _, _)| *k == c.kind));
        let acoustic_model = p.components.iter().any(|c| c.kind == "wbm_acoustics" && !choice(c, "mode").starts_with("Radiation")) || p.components.iter().any(|c| crate::circuit::is_circuit(&c.kind));
        if !loads && !acoustic_model {
            out.push(Issue { error: false, comp: None, conn: None, msg: "frequency-domain study without a harmonic load (Force / Moment, Pressure, Torque Source, Applied Torque): the response is zero".into() });
        }
        if st.f_min <= 0.0 || st.f_max < st.f_min {
            err(&mut out, None, "frequency-domain study: the frequency range must satisfy 0 < f_min ≤ f_max".into());
        }
        for c in &p.components {
            let msg = match c.kind.as_str() {
                "prescribed_motion" | "motor_rot" | "motor_lin" | "motor_speed" | "motor_angle" => Some("imposed motions are held at their initial state in the frequency-domain study (they are constraints, not harmonic inputs)"),
                "floor" | "conveyor" | "particle_cloud" | "granular" => Some("contact is not part of the linearized frequency-domain model"),
                "peri_solid" => Some("peridynamic matter is not linearized in the frequency-domain study"),
                k if crate::vehicle::is_vehicle(k) => Some("vehicles (tires, terrain contact, drivers) are not linearized in the frequency-domain study"),
                _ => None,
            };
            if let Some(m) = msg {
                warn(&mut out, Some(c.id), m.into());
            }
        }
    }
    // mesh quality of FE parts (from their latest mesh: preview, FE editor or run)
    for c in p.components.iter().filter(|c| c.kind.starts_with("fe_")) {
        if let Some(part) = &c.fe {
            for w in crate::fe::mesh_warnings(part).into_iter().filter(|w| w.starts_with("jagged")) {
                out.push(Issue { error: false, comp: Some(c.id), conn: None, msg: format!("mesh: {w}") });
            }
        }
    }
    for c in &p.components {
        let slip = matches!(c.kind.as_str(), "clutch" | "brake" | "freewheel") || (c.kind == "vehicle_tracked" || c.kind == "vehicle_json") || (c.kind == "vehicle_wheeled" && choice(c, "brake") == "Shafts");
        if slip && solver.is_direct() && st.kind == StudyKind::Transient {
            warn(&mut out, Some(c.id), "direct solvers treat clutch / brake friction limits as rigid (no slip): choose ChSolverBB, APGD or PSOR in the Run Setup for slipping clutches and brakes (rigid / shaft systems)".into());
        }
        let rigid_vi = matches!(solver, crate::model::LinearSolver::BarzilaiBorwein | crate::model::LinearSolver::Apgd | crate::model::LinearSolver::Psor);
        // tracked vehicles (kinematic track-shoe joints, no tires), drivers and rigid terrains
        // run with the VI solvers, as in Chrono's btest_VEH_m113Acc (NSC + PSOR)
        let veh_rigid = matches!(c.kind.as_str(), "vehicle_tracked" | "vehicle_driver" | "vehicle_metrics") || (c.kind == "vehicle_terrain" && !choice(c, "type").contains("SCM"));
        let stiff = matches!(c.kind.as_str(), "elastic_gear" | "bushing" | "fe_line" | "fe_shell" | "fe_solid" | "beam" | "cable" | "plate") || (crate::vehicle::is_vehicle(&c.kind) && !veh_rigid);
        if rigid_vi && stiff {
            err(&mut out, Some(c.id), "this component has stiffness matrices (FEA, compliant loads, vehicle tires): ChSolverBB / APGD / PSOR handle rigid systems only — use a direct solver or ChSolverADMM".into());
        }
        if c.kind != "vehicle_wheeled" && slip && solver == crate::model::LinearSolver::Admm && st.kind == StudyKind::Transient {
            warn(&mut out, Some(c.id), "ChSolverADMM does not enforce clutch / brake friction limits (they stay locked); ChSolverBB, APGD or PSOR do, for systems without FEA".into());
        }
        if crate::vehicle::is_vehicle(&c.kind) && c.kind != "vehicle_tracked" && solver == crate::model::LinearSolver::SparseLU {
            err(&mut out, Some(c.id), "Chrono::Vehicle models contain redundant constraints: use ChSolverSparseQR or an iterative solver (Run Setup)".into());
        }
    }
    // NSC (complementarity) contact needs a VI solver
    if st.contact_method == crate::model::ContactMethod::Nsc && st.kind == StudyKind::Transient {
        let has_contact = p.components.iter().any(|c| {
            matches!(c.kind.as_str(), "floor" | "conveyor" | "particle_cloud" | "peri_solid" | "feeder")
                || (c.kind == "body" && matches!(c.params.get("collide"), Some(Value::Bool(true))))
                || (matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid") && choice(c, "contact") != "None" && !choice(c, "contact").is_empty())
                || crate::vehicle::is_vehicle(&c.kind)
        });
        if has_contact && solver.is_direct() {
            err(&mut out, None, "NSC contact is a complementarity problem: choose ChSolverBB, APGD or PSOR (rigid systems) or ChSolverADMM (with FEA / compliant items) in the Run Setup".into());
        }
        if p.components.iter().any(|c| crate::vehicle::is_vehicle(&c.kind)) {
            warn(&mut out, None, "Chrono::Vehicle models are tuned for SMC contact in this application; NSC tires and tracks need small steps and many solver iterations".into());
        }
    }
    if st.contact_method == crate::model::ContactMethod::Smc {
        for c in p.components.iter().filter(|c| c.kind == "feeder") {
            err(&mut out, Some(c.id), "ChFeeder works with NSC contact only: select NSC in the Run Setup".into());
        }
    }
    crate::circuit::link::validate(p, &mut out);
    crate::thermal_net::validate(p, &mut out);
    for r in p.referenced_params() {
        if !p.cases.params.iter().any(|x| x.name == r) {
            err(&mut out, None, format!("case parameter [{r}] is used but not defined in the Case Setup"));
        }
    }
    if !p.cases.cases.iter().any(|c| c.active) {
        err(&mut out, None, "no active case in the Case Setup".into());
    }
    out
}

/// Checks a connection before it is made: returns the reason it is refused, if the new
/// connection would introduce an error.
pub fn check_connection(p: &Project, a: &PortRef, b: &PortRef) -> Result<(), String> {
    if a.comp == b.comp {
        return Err("a component cannot be connected to itself".into());
    }
    let pa = p.comp(a.comp).and_then(|c| library::ports_of(c).into_iter().find(|x| x.name == a.port));
    let pb = p.comp(b.comp).and_then(|c| library::ports_of(c).into_iter().find(|x| x.name == b.port));
    let (Some(pa), Some(pb)) = (pa, pb) else { return Err("unknown port".into()) };
    let (ka, kb) = (p.comp(a.comp).map(|c| c.kind.as_str()).unwrap_or(""), p.comp(b.comp).map(|c| c.kind.as_str()).unwrap_or(""));
    if pa.domain != pb.domain && !crate::thermal_net::heat_fe_pair(ka, &pa, kb, &pb) {
        if pa.domain == Domain::Heat || pb.domain == Domain::Heat {
            return Err("a heat port connects to other heat ports or to a painted surface (connection area) of an FE Solid Part".into());
        }
        return Err(format!("cannot connect a {} port to a {} port", pa.domain.name(), pb.domain.name()));
    }
    if pa.owner && pb.owner {
        let (oa, ob) = (owner_of(p.comp(a.comp).unwrap(), &a.port), owner_of(p.comp(b.comp).unwrap(), &b.port));
        let scal = |o: Option<Owner>| matches!(o, Some(Owner::Set { scalar: true, .. }) | Some(Owner::Set { mech: false, .. }));
        if scal(oa) || scal(ob) {
            return Err("thermal-only and scalar-field parts cannot be welded to other parts".into());
        }
    }
    let before: HashSet<String> = validate(p).into_iter().filter(|i| i.error).map(|i| i.text(p)).collect();
    let mut q = p.clone();
    q.connect((a.comp, &a.port), (b.comp, &b.port));
    let new: Vec<String> = validate(&q)
        .into_iter()
        .filter(|i| i.error && i.conn.is_none() && (i.comp == Some(a.comp) || i.comp == Some(b.comp)))
        .map(|i| i.text(&q))
        .filter(|t| !before.contains(t))
        .collect();
    match new.first() {
        Some(m) => Err(m.clone()),
        None => Ok(()),
    }
}

/// Valid port pairs for a connection between components `a` and `b` (optionally with a fixed
/// port on either side), best first: unconnected ports before used ones, a connector wired to
/// an owner before two owners, then library order.
pub fn port_pairs(p: &Project, a: u32, pa: Option<&str>, b: u32, pb: Option<&str>) -> Vec<(String, String)> {
    scored_pairs(p, a, pa, b, pb).into_iter().map(|(_, x, y)| (x, y)).collect()
}

/// (score class, port of a, port of b), best first.
fn scored_pairs(p: &Project, a: u32, pa: Option<&str>, b: u32, pb: Option<&str>) -> Vec<(i32, String, String)> {
    if a == b {
        return vec![];
    }
    let used = |c: u32, port: &str| p.connections.iter().any(|x| (x.a.comp == c && x.a.port == port) || (x.b.comp == c && x.b.port == port));
    let (ports_a, ports_b) = (p.ports(a), p.ports(b));
    let mut out: Vec<(i32, usize, String, String)> = vec![];
    for (ia, x) in ports_a.iter().enumerate() {
        if pa.is_some_and(|n| n != x.name) {
            continue;
        }
        for (ib, y) in ports_b.iter().enumerate() {
            if pb.is_some_and(|n| n != y.name) {
                continue;
            }
            let (ra, rb) = (PortRef { comp: a, port: x.name.clone() }, PortRef { comp: b, port: y.name.clone() });
            if p.connections.iter().any(|c| (c.a == ra && c.b == rb) || (c.a == rb && c.b == ra)) || check_connection(p, &ra, &rb).is_err() {
                continue;
            }
            let mut score = 0;
            // a connector port (joint end, boundary condition) takes one owner: prefer free ones
            if !used(a, &x.name) || x.owner {
                score += 4;
            }
            if !used(b, &y.name) || y.owner {
                score += 4;
            }
            if x.owner != y.owner {
                score += 2;
            }
            out.push((score, ia + ib, x.name.clone(), y.name.clone()));
        }
    }
    out.sort_by(|u, v| v.0.cmp(&u.0).then(u.1.cmp(&v.1)));
    out.into_iter().map(|(sc, _, x, y)| (sc, x, y)).collect()
}

/// The port pair to use without asking: the only valid pair, or the best one when it is better
/// than all others, or the first free end of a two-ended connector (its "A" end before "B").
/// None if the user should choose (or nothing fits).
pub fn obvious_pair(p: &Project, a: u32, pa: Option<&str>, b: u32, pb: Option<&str>) -> Option<(String, String)> {
    let pairs = scored_pairs(p, a, pa, b, pb);
    let best = pairs.first()?;
    let top: Vec<_> = pairs.iter().filter(|x| x.0 == best.0).collect();
    if top.len() == 1 {
        return Some((best.1.clone(), best.2.clone()));
    }
    let ab = |n: &String| n == "A" || n == "B";
    let same_a = top.iter().all(|x| x.1 == best.1);
    let same_b = top.iter().all(|x| x.2 == best.2);
    if (same_a && top.iter().all(|x| ab(&x.2))) || (same_b && top.iter().all(|x| ab(&x.1))) {
        return Some((best.1.clone(), best.2.clone()));
    }
    None
}
