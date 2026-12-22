//! Liquid hydraulic and coolant networks (`hyd_*` components): pipes and hoses, junctions, pumps, valves,
//! thermostats, cold plates, heat exchangers, tanks, accumulators, check and relief valves, cylinders.
//!
//! * [`fluid`]: temperature-dependent liquid properties behind the [`fluid::LiquidModel`] trait (water, glycol
//!   solutions, oils), bulk modulus with entrained air, pressure wave speed.
//! * [`friction`]: Darcy friction factor (Colebrook, Churchill, Haaland) and Nusselt numbers, and the user-code
//!   (`omp_friction`, `omp_htc`) replacements of both for pipes.
//! * [`net`]: the network solver: Newton iteration on the node pressures with monotone branch laws, upwind
//!   energy transport, valves, poppets, pumps, heat exchangers, tanks and vapour cavities.
//! * [`wave`]: method-of-characteristics pipes (water hammer, column separation, unsteady friction).
//! * [`bubble`]: Rayleigh–Plesset bubble dynamics (single bubble, junction nuclei); the bubbly mixture of the wave
//!   pipes (Rayleigh–Plesset nuclei with Henry's-law gas release and absorption) is in [`wave`].
//! * [`defs`]: component library entries.
//! * [`link`]: assembly of a model into the solver, coupling to the thermal network and Chrono, result channels.
//!
//! The wiring of a model is a graph: every wire joins liquid interfaces into one *node*; every pipe, valve, pump,
//! cold plate, heat exchanger side, orifice or poppet is a *branch* between the nodes of its two interfaces.

pub mod bubble;
pub mod defs;
pub mod fluid;
pub mod friction;
pub mod link;
pub mod net;
pub mod wave;

pub use defs::{channel_notes, defs, dynamic_interfaces, int_param, is_hyd, notes, specific_help};

use crate::comp_types::Domain;
use crate::issue::Issue;
use crate::library;
use crate::model::{Component, Project, StudyKind, Value};
use std::collections::HashMap;

/// Nodes of the liquid wiring: every group of liquid interfaces joined by wires.
pub struct Topo {
    /// node index of a liquid interface (component id, interface)
    pub node_of: HashMap<(u32, String), usize>,
    /// the interfaces of every node
    pub members: Vec<Vec<(u32, String)>>,
}

impl Topo {
    /// Node of an interface.
    pub fn node(&self, comp: u32, interface: &str) -> Option<usize> {
        self.node_of.get(&(comp, interface.to_string())).copied()
    }
}

fn find(parent: &mut [usize], i: usize) -> usize {
    let mut r = i;
    while parent[r] != r {
        r = parent[r];
    }
    let mut j = i;
    while parent[j] != r {
        let next = parent[j];
        parent[j] = r;
        j = next;
    }
    r
}

/// Whether `c` is a fluid-domain inlet (`cfd_inlet` or `sph_inlet`) with a wired `liquid` interface.
pub fn is_liquid_domain_inlet(p: &Project, c: &crate::model::Component) -> bool {
    matches!(c.kind.as_str(), "cfd_inlet" | "sph_inlet")
        && p.connections
            .iter()
            .any(|x| (x.a.comp == c.id && x.a.interface == "liquid") || (x.b.comp == c.id && x.b.interface == "liquid"))
}

/// Groups the liquid interfaces of the model into nodes (an unwired interface is a node of its own).
pub fn topology(p: &Project) -> Topo {
    let mut keys: Vec<(u32, String)> = vec![];
    for c in p.components.iter().filter(|c| is_hyd(&c.kind) || is_liquid_domain_inlet(p, c)) {
        for i in library::interfaces_of(c) {
            if i.domain == Domain::Liquid {
                keys.push((c.id, i.name.clone()));
            }
        }
    }
    let idx: HashMap<(u32, String), usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
    let mut parent: Vec<usize> = (0..keys.len()).collect();
    for con in &p.connections {
        if let (Some(&a), Some(&b)) =
            (idx.get(&(con.a.comp, con.a.interface.clone())), idx.get(&(con.b.comp, con.b.interface.clone())))
        {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            parent[ra] = rb;
        }
    }
    let mut map: HashMap<usize, usize> = HashMap::new();
    let mut members: Vec<Vec<(u32, String)>> = vec![];
    let mut node_of = HashMap::new();
    for (i, k) in keys.iter().enumerate() {
        let r = find(&mut parent, i);
        let g = *map.entry(r).or_insert_with(|| {
            members.push(vec![]);
            members.len() - 1
        });
        members[g].push(k.clone());
        node_of.insert(k.clone(), g);
    }
    Topo { node_of, members }
}

/// Choice attribute of a component (stored value, else the default of the definition).
pub fn choice_of(c: &Component, key: &str) -> String {
    match c.params.get(key) {
        Some(Value::Choice(s)) | Some(Value::Text(s)) => s.clone(),
        _ => library::def(&c.kind).and_then(|d| d.param(key)).map(|d| d.default.display()).unwrap_or_default(),
    }
}

/// Boolean attribute of a component (stored value, else the default of the definition).
pub fn bool_of(c: &Component, key: &str) -> bool {
    match c.params.get(key) {
        Some(Value::Bool(b)) => *b,
        Some(_) => false,
        None => matches!(
            library::def(&c.kind).and_then(|d| d.param(key)).map(|d| d.default.clone()),
            Some(Value::Bool(true))
        ),
    }
}

/// Number attribute of a component (stored value, else the default of the definition; expressions of case
/// parameters are not resolved here).
pub fn num_of(c: &Component, key: &str) -> Option<f64> {
    match c.params.get(key) {
        Some(Value::Num(v)) => Some(*v),
        Some(Value::Int(i)) => Some(*i as f64),
        Some(Value::Bool(b)) => Some(f64::from(*b)),
        Some(_) => None,
        None => match library::def(&c.kind).and_then(|d| d.param(key)).map(|d| d.default.clone()) {
            Some(Value::Num(v)) => Some(v),
            Some(Value::Int(i)) => Some(i as f64),
            _ => None,
        },
    }
}

/// Branches of a component as pairs of liquid interfaces (flow from the first to the second interface).
pub fn branch_ends(c: &Component) -> Vec<(&'static str, &'static str)> {
    match c.kind.as_str() {
        "hyd_pipe" | "hyd_pump" | "hyd_turbine" | "hyd_valve_2way" | "hyd_cold_plate" | "hyd_orifice"
        | "hyd_check_valve" | "hyd_relief_valve" | "hyd_plunger" => vec![("in", "out")],
        "hyd_valve_3way" => vec![("common", "a"), ("common", "b")],
        "hyd_thermostat" => vec![("common", "rad"), ("common", "byp")],
        "hyd_valve_4way" => vec![("p", "a"), ("b", "t"), ("p", "b"), ("a", "t")],
        "hyd_hx" => {
            if choice_of(c, "secondary") == defs::HX_SECONDARY[0] {
                vec![("in", "out"), ("in2", "out2")]
            } else {
                vec![("in", "out")]
            }
        }
        _ => vec![],
    }
}

/// Model checks of the liquid networks.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    if !p.components.iter().any(|c| is_hyd(&c.kind) || is_liquid_domain_inlet(p, c)) {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: true, comp: id, conn: None, msg: m })
    };
    let warn = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: false, comp: id, conn: None, msg: m })
    };
    if !matches!(p.study.kind, StudyKind::Transient | StudyKind::Static) {
        err(out, None, "liquid hydraulic networks run in the Transient and Static studies".into());
    }
    if p.components.iter().filter(|c| c.kind == "hyd_setup").count() > 1 {
        err(out, None, "the model has more than one Hydraulic Settings component".into());
    }
    let topo = topology(p);
    let wired = |id: u32, interface: &str| {
        p.connections
            .iter()
            .any(|x| (x.a.comp == id && x.a.interface == interface) || (x.b.comp == id && x.b.interface == interface))
    };
    // nodes joined through branches: one pressure level (and one liquid) per group
    let mut parent: Vec<usize> = (0..topo.members.len()).collect();
    let mut has_branch = vec![false; topo.members.len()];
    let mut first_branch: HashMap<usize, u32> = HashMap::new();
    for c in p.components.iter().filter(|c| is_hyd(&c.kind)) {
        for (a, b) in branch_ends(c) {
            for end in [a, b] {
                if !wired(c.id, end) {
                    err(
                        out,
                        Some(c.id),
                        format!(
                            "the liquid interface '{end}' is not wired: connect it to the line (a Junction, or another component)"
                        ),
                    );
                }
            }
            if let (Some(na), Some(nb)) = (topo.node(c.id, a), topo.node(c.id, b)) {
                let (ra, rb) = (find(&mut parent, na), find(&mut parent, nb));
                parent[ra] = rb;
                has_branch[na] = true;
                has_branch[nb] = true;
                first_branch.entry(na).or_insert(c.id);
                first_branch.entry(nb).or_insert(c.id);
                if na == nb {
                    warn(
                        out,
                        Some(c.id),
                        format!("'{a}' and '{b}' are wired to the same node: the branch is short-circuited"),
                    );
                }
            }
        }
    }
    // references and liquids per group
    let mut refs: HashMap<usize, usize> = HashMap::new();
    let mut fluids: HashMap<usize, String> = HashMap::new();
    let mut fixed_at: HashMap<usize, u32> = HashMap::new();
    for c in p.components.iter().filter(|c| matches!(c.kind.as_str(), "hyd_tank" | "hyd_ambient")) {
        let Some(n) = topo.node(c.id, "node") else { continue };
        let g = find(&mut parent, n);
        let pressure_ref = match c.kind.as_str() {
            "hyd_tank" => true,
            _ => choice_of(c, "mode") == defs::AMBIENT_MODES[0],
        };
        if pressure_ref {
            *refs.entry(g).or_default() += 1;
            let fixed = c.kind == "hyd_ambient" || bool_of(c, "vented");
            if fixed && let Some(other) = fixed_at.insert(n, c.id) {
                let name = p.comp(other).map(|o| o.name.clone()).unwrap_or_default();
                err(
                    out,
                    Some(c.id),
                    format!("two pressure references ('{name}' and this one) are wired to the same node: keep one"),
                );
            }
        }
        let f = choice_of(c, "fluid");
        match fluids.get(&g) {
            Some(prev) if *prev != f => err(
                out,
                Some(c.id),
                format!(
                    "the line has two different liquids ({prev} and {f}): a line carries one liquid; separate lines meet only in a heat exchanger"
                ),
            ),
            _ => {
                fluids.insert(g, f);
            }
        }
    }
    for c in p.components.iter().filter(|c| is_liquid_domain_inlet(p, c)) {
        let Some(n) = topo.node(c.id, "liquid") else { continue };
        let g = find(&mut parent, n);
        *refs.entry(g).or_default() += 1;
        if let Some(other) = fixed_at.insert(n, c.id) {
            let name = p.comp(other).map(|o| o.name.clone()).unwrap_or_default();
            err(
                out,
                Some(c.id),
                format!("two pressure references ('{name}' and this one) are wired to the same node: keep one"),
            );
        }
    }
    let mut reported: Vec<usize> = vec![];
    for n in 0..topo.members.len() {
        if !has_branch[n] {
            continue;
        }
        let g = find(&mut parent, n);
        if refs.get(&g).copied().unwrap_or(0) == 0 && !reported.contains(&g) {
            reported.push(g);
            err(
                out,
                first_branch.get(&n).copied(),
                "this liquid line has no pressure reference: add a Tank or an Ambient (reservoir) to it".into(),
            );
        }
    }
    for c in p.components.iter().filter(|c| is_hyd(&c.kind)) {
        match c.kind.as_str() {
            "hyd_pump" => {
                if choice_of(c, "drive") == defs::PUMP_DRIVES[1] && !wired(c.id, "shaft") {
                    err(out, Some(c.id), "the shaft drive needs a shaft wired to the 'shaft' interface".into());
                }
                if choice_of(c, "drive") != defs::PUMP_DRIVES[1] && wired(c.id, "shaft") {
                    warn(
                        out,
                        Some(c.id),
                        format!(
                            "the 'shaft' interface is wired, but 'Drive' is '{}' — the shaft connection is ignored (switch 'Drive' to '{}' to use it)",
                            choice_of(c, "drive"),
                            defs::PUMP_DRIVES[1]
                        ),
                    );
                }
            }
            "hyd_turbine" => {
                if choice_of(c, "drive") == defs::TURBINE_DRIVES[1] && !wired(c.id, "shaft") {
                    err(
                        out,
                        Some(c.id),
                        "the shaft drive needs a shaft wired to the 'shaft' interface (a generator or load on it)"
                            .into(),
                    );
                }
                if choice_of(c, "drive") != defs::TURBINE_DRIVES[1] && wired(c.id, "shaft") {
                    warn(
                        out,
                        Some(c.id),
                        format!(
                            "the 'shaft' interface is wired, but 'Drive' is '{}' — the shaft connection is ignored (switch 'Drive' to '{}' to use it)",
                            choice_of(c, "drive"),
                            defs::TURBINE_DRIVES[1]
                        ),
                    );
                }
                for (k, what) in [("h_r", "rated head"), ("q_r", "rated flow"), ("n_rated", "rated speed")] {
                    if num_of(c, k).is_some_and(|v| v <= 0.0) {
                        err(out, Some(c.id), format!("the turbine {what} must be positive"));
                    }
                }
                if num_of(c, "eta_max").is_some_and(|v| !(0.05..=0.98).contains(&v)) {
                    warn(out, Some(c.id), "the efficiency at the rated point is limited to 0.05 … 0.98".into());
                }
                if let (Some(y), Some(Value::Func(crate::model::FnSpec::Const { v: g }))) =
                    (num_of(c, "y_rated"), c.params.get("gate"))
                    && *g > y * 1.5
                {
                    warn(out, Some(c.id), "the commanded gate opening is far above the rated opening: the flow exceeds 1.5 times the rated flow".into());
                }
            }
            "hyd_hx" => {
                if choice_of(c, "secondary") == defs::HX_SECONDARY[1] && (wired(c.id, "in2") || wired(c.id, "out2")) {
                    warn(
                        out,
                        Some(c.id),
                        format!(
                            "secondary liquid interface ('in2'/'out2') is wired, but 'Side 2' is '{}' — the liquid connections are ignored (switch 'Side 2' to '{}' to use them)",
                            defs::HX_SECONDARY[1],
                            defs::HX_SECONDARY[0]
                        ),
                    );
                }
            }
            "hyd_pipe" => {
                for (k, what) in [("len", "length"), ("d", "diameter")] {
                    if num_of(c, k).is_some_and(|v| v <= 0.0) {
                        err(out, Some(c.id), format!("the pipe {what} must be positive"));
                    }
                }
                if choice_of(c, "mode") == defs::PIPE_MODES[1] && p.study.dt <= 0.0 {
                    err(out, Some(c.id), "a wave pipe needs a positive study time step".into());
                }
                // user-code correlations: the module has to load, export the entry and serve the pipe (probe over Re)
                let (d_m, rough_m) = (num_of(c, "d").unwrap_or(0.0) * 1e-3, num_of(c, "rough").unwrap_or(0.0) * 1e-6);
                if choice_of(c, "corr") == friction::USER_FRICTION {
                    if let Err(m) = friction::UserFriction::new(
                        &choice_of(c, "friction_module"),
                        &choice_of(c, "friction_params"),
                        if d_m > 0.0 { rough_m / d_m } else { 0.0 },
                        Default::default(),
                    ) {
                        err(out, Some(c.id), format!("friction factor: {m}"));
                    }
                }
                if choice_of(c, "htc_model") == defs::USER_HTC {
                    let l_over_d = if d_m > 0.0 { num_of(c, "len").unwrap_or(0.0) / d_m } else { 0.0 };
                    if let Err(m) = friction::UserHtc::new(
                        &choice_of(c, "htc_module"),
                        &choice_of(c, "htc_params"),
                        d_m.max(1e-6),
                        l_over_d,
                        Default::default(),
                    ) {
                        err(out, Some(c.id), format!("heat transfer coefficient: {m}"));
                    }
                    if !wired(c.id, "heat") && !(1..=defs::MAX_SUB).any(|j| wired(c.id, &format!("heat_{j}"))) {
                        warn(out, Some(c.id), "the heat transfer module has no effect: no 'heat' interface of the pipe is wired to a thermal node".into());
                    }
                    if choice_of(c, "wall_bc") != friction::WALL_BCS[0] || bool_of(c, "entry_length") {
                        warn(out, Some(c.id), "'Wall thermal condition' and 'Thermal entry length' have no effect: the film coefficient comes from the user-code module".into());
                    }
                }
            }
            "hyd_cylinder" => {
                for end in ["a", "b"] {
                    if !wired(c.id, end) {
                        err(out, Some(c.id), format!("the cylinder chamber '{end}' is not wired to a line"));
                    }
                }
                if let (Some(bore), Some(rod)) = (num_of(c, "bore"), num_of(c, "rod_d"))
                    && rod >= bore
                {
                    err(out, Some(c.id), "the rod diameter must be smaller than the bore".into());
                }
                if wired(c.id, "rod") && !wired(c.id, "housing") {
                    warn(
                        out,
                        Some(c.id),
                        "the rod is wired to a body and the housing is open: the reaction force acts on the ground"
                            .into(),
                    );
                }
            }
            "hyd_plunger" => {
                if num_of(c, "d_p").is_some_and(|v| v <= 0.0) {
                    err(out, Some(c.id), "the plunger diameter must be positive".into());
                }
                if choice_of(c, "drive") == defs::PLUNGER_DRIVES[1] && !wired(c.id, "shaft") {
                    err(out, Some(c.id), "the shaft drive needs a cam shaft wired to the 'shaft' interface".into());
                }
                if choice_of(c, "drive") != defs::PLUNGER_DRIVES[1] && wired(c.id, "shaft") {
                    warn(
                        out,
                        Some(c.id),
                        format!(
                            "the 'shaft' interface is wired, but 'Cam drive' is '{}' — the shaft connection is ignored (switch 'Cam drive' to '{}' to use it)",
                            choice_of(c, "drive"),
                            defs::PLUNGER_DRIVES[1]
                        ),
                    );
                }
                if let (Some(Value::Func(crate::model::FnSpec::Const { v: hs })), Some(hc)) =
                    (c.params.get("h_spill"), num_of(c, "h_close"))
                    && *hs <= hc
                {
                    warn(out, Some(c.id), "the spill lift is below the port-closing lift: the plunger delivers nothing (zero effective stroke)".into());
                }
            }
            "hyd_injector" => {
                if !wired(c.id, "in") {
                    err(
                        out,
                        Some(c.id),
                        "the liquid interface 'in' is not wired: connect the injector to its supply line".into(),
                    );
                }
                let peer_ids_of_kind = |interface: &str, kind: &str| -> std::collections::HashSet<u32> {
                    p.connections
                        .iter()
                        .filter_map(|x| {
                            let other = if x.a.comp == c.id && x.a.interface == interface {
                                Some(x.b.comp)
                            } else if x.b.comp == c.id && x.b.interface == interface {
                                Some(x.a.comp)
                            } else {
                                None
                            };
                            other.filter(|&oid| p.comp(oid).is_some_and(|o| o.kind == kind))
                        })
                        .collect()
                };
                let piezos = peer_ids_of_kind("act", "el_piezo");
                if choice_of(c, "drive") == defs::INJ_DRIVES[1] && piezos.is_empty() {
                    err(out, Some(c.id), "the piezo drive needs the 'act' interface wired to the 'act' interface of an Piezo Stack Actuator".into());
                }
                if piezos.len() > 1 {
                    err(out, Some(c.id), "wire 'act' to at most one Piezo Stack Actuator".into());
                }
                if choice_of(c, "drive") != defs::INJ_DRIVES[1] && wired(c.id, "act") {
                    warn(
                        out,
                        Some(c.id),
                        format!(
                            "the 'act' interface is wired, but 'Needle drive' is '{}' — the piezo actuator connection is ignored (switch 'Needle drive' to '{}' to use it)",
                            choice_of(c, "drive"),
                            defs::INJ_DRIVES[1]
                        ),
                    );
                }
                let cyls = peer_ids_of_kind("cyl", "gas_cylinder");
                if wired(c.id, "cyl") && cyls.is_empty() {
                    err(out, Some(c.id), "wire 'cyl' to the 'inj' interface of an Engine Cylinder".into());
                }
                if cyls.len() > 1 {
                    err(out, Some(c.id), "wire 'cyl' to at most one Engine Cylinder".into());
                }
            }
            "hyd_setup" => {
                if choice_of(c, "air_model") == defs::AIR_MODELS[2] {
                    if num_of(c, "n_nuc").is_some_and(|v| v <= 0.0) || num_of(c, "r_nuc").is_some_and(|v| v <= 0.0) {
                        err(
                            out,
                            Some(c.id),
                            "the bubbly mixture needs a positive nuclei density and nucleus radius".into(),
                        );
                    }
                    if p.study.dt > 0.0 && p.study.dt > 1e-3 {
                        warn(out, Some(c.id), "the bubbly mixture resolves the gas release and the bubble dynamics with the hydraulic step: a study step above 1 ms is coarse for it".into());
                    }
                }
            }
            "hyd_thermostat" => {
                if num_of(c, "dT_full").is_some_and(|v| v <= 0.0) {
                    err(out, Some(c.id), "the full-open range of the thermostat must be positive".into());
                }
            }
            _ => {}
        }
    }
    for c in p.components.iter().filter(|c| c.kind == "el_piezo") {
        let injs: std::collections::HashSet<u32> = p
            .connections
            .iter()
            .filter_map(|x| {
                let other = if x.a.comp == c.id && x.a.interface == "act" {
                    Some(x.b.comp)
                } else if x.b.comp == c.id && x.b.interface == "act" {
                    Some(x.a.comp)
                } else {
                    None
                };
                other.filter(|&oid| p.comp(oid).is_some_and(|o| o.kind == "hyd_injector"))
            })
            .collect();
        if injs.len() > 1 {
            warn(
                out,
                Some(c.id),
                "piezo actuator 'act' is wired to multiple Injector Nozzles (use one actuator per injector)".into(),
            );
        }
    }
}
