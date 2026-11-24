//! Lumped heat transfer network (`th_*` components) and its coupling to circuits and thermal FE parts.
//!
//! * Heat ports wired together form a thermal node. Thermal Masses give a node its heat capacity,
//!   a Fixed Temperature holds it, Heat Flow Sources feed it; Conduction, Convection and Radiation
//!   carry heat between two nodes (or to a fluid / environment temperature when their second port
//!   is left open); a Coolant Flow carries the enthalpy of a moving fluid from its `in` node to its
//!   `out` node (upwind, one-way, with optional pump losses). Nodes without heat capacity are
//!   algebraic (steady heat balance).
//! * Circuit components with a heat port (resistors, inductors, power semiconductors, motors) put
//!   their losses into the node they are wired to and take its temperature (the case temperature
//!   of a power device); with the self-heating model on, their heat capacity is added to the node.
//! * A heat port may also be wired to a painted surface (connection area) of a multiphysics thermal
//!   or thermo-elastic FE part. That surface is then a node whose temperature is the area-weighted
//!   mean of the FE surface: conduction / convection / radiation to it become Chrono face loads
//!   (ChLoaderHeatConvection with h = G/A, ChLoaderHeatRadiation) whose fluid / environment
//!   temperature is the other end, heat sources and circuit losses become a heat flux P/A
//!   (ChLoaderHeatFlux), and a Fixed Temperature fixes the surface nodes.
//! * Time stepping (staggered co-simulation, one exchange per Run Setup step): the FE loads take the
//!   network temperatures at the start of the step, Chrono advances the FE parts, then the network is
//!   advanced with backward Euler over the step using the new FE surface temperatures and the circuit
//!   losses of the step (radiation linearized, Newton iterations), and the circuit components get
//!   their new temperatures. Static study: steady state of the network (without FE coupling).
//!
//! Temperatures of the network are in kelvin (like the FE parts); circuit components keep °C.

use crate::assemble::{Ctx, NodeSet, Probe, Target, P};
use crate::circuit::engine::{self as eng, Circuit};
use crate::circuit::linalg::{Lu, Mat};
use crate::library::{choice, func, num, port, text, Cat, CompDef, Dim, Domain, ParamDef, PortDef, Side};
use crate::model::{FnSpec, Project, StudyKind, Value};
use crate::validate::Issue;
use std::collections::HashMap;
use std::sync::Arc;

/// Stefan–Boltzmann constant [W/(m²·K⁴)].
pub const SIGMA: f64 = 5.670_374_419e-8;
/// 0 °C in kelvin.
pub const K0: f64 = 273.15;
/// Heat capacity given to every node [J/K]: keeps nodes without a thermal mass solvable.
const C_MIN: f64 = 1e-9;

pub const COND_MODES: &[&str] = &["Thermal resistance", "Geometry (k·A / L)", "Thermal conductance"];
pub const MASS_MODES: &[&str] = &["Heat capacity", "Mass × specific heat"];

/// Whether `kind` is a lumped heat transfer component.
pub fn is_thermal(kind: &str) -> bool {
    kind.starts_with("th_")
}

fn hp(name: &str, side: Side) -> PortDef {
    port(name, Domain::Heat, false, side)
}

/// Primary object of the built-in lumped thermal network that computes the component.
fn network_object(kind: &str) -> &'static str {
    match kind {
        "th_mass" => "Thermal network: thermal node with lumped heat capacity (C·dT/dt = ΣQ)",
        "th_temperature" => "Thermal network: fixed-temperature node (Dirichlet boundary of the network)",
        "th_heat_source" => "Thermal network: heat flow source (nodal heat input)",
        "th_conduction" => "Thermal network: conductance between two nodes (Q = G·ΔT)",
        "th_convection" => "Thermal network: convective conductance h·A between a surface and a fluid node",
        "th_radiation" => "Thermal network: radiative conductance ε·F·σ·A·(T⁴ − T_env⁴) between a surface and its environment",
        "th_flow" => "Thermal network: advective coolant-flow link (ṁ·c_p, upwind between two nodes)",
        _ => "Thermal network: node or conductance of the lumped thermal network",
    }
}

fn ct(kind: &'static str, name: &'static str, icon: &'static str, description: &'static str, ports: Vec<PortDef>, params: Vec<ParamDef>) -> CompDef {
    CompDef { kind, name, dim: Dim::D0, cat: Cat::Thermal, also: &[Dim::D3], icon, chrono: network_object(kind), description, ports, params }
}

fn t_fn(key: &'static str, label: &'static str) -> ParamDef {
    func(key, label, "Main", "t [s]", "K", FnSpec::Const { v: 293.15 })
}

pub fn defs() -> Vec<CompDef> {
    let area_help = "Exchange area of a lumped surface. On a painted surface of a thermal FE part the area of the painted faces is used instead.";
    vec![
        ct(
            "th_mass",
            "Thermal Mass",
            "▣",
            "Heat capacity of a lumped body (heat sink, housing, coolant volume, …): C·dT/dt equals the net heat flow into its node. Wire its port to the other heat ports of the node.",
            vec![hp("node", Side::Top)],
            vec![
                choice("mode", "Definition", "Main", MASS_MODES, "Heat capacity"),
                num("c", "Heat capacity C", "Main", "J/K", 100.0).when("mode", &["Heat capacity"]),
                num("m", "Mass", "Main", "kg", 0.1).when("mode", &["Mass × specific heat"]),
                num("cp", "Specific heat c_p", "Main", "J/(kg·K)", 900.0).when("mode", &["Mass × specific heat"]).help("≈ 900 aluminium, 385 copper, 460 steel, 4180 water."),
                num("T0", "Initial temperature", "Initial state", "K", 293.15),
            ],
        ),
        ct(
            "th_temperature",
            "Fixed Temperature",
            "T",
            "Holds its node at a temperature T(t) (ambient air, cold plate, coolant supply); on a painted FE surface it fixes the surface nodes. Channel 'heat flow out' is the heat it absorbs from the network.",
            vec![hp("node", Side::Top)],
            vec![t_fn("T", "Temperature")],
        ),
        ct(
            "th_heat_source",
            "Heat Flow Source",
            "Q",
            "Heat flow P(t) into its node (a dissipating component without a circuit model); on a painted FE surface it becomes a uniform heat flux P/A.",
            vec![hp("node", Side::Top)],
            vec![func("P", "Heat flow", "Main", "t [s]", "W", FnSpec::Const { v: 10.0 })],
        ),
        ct(
            "th_conduction",
            "Conduction",
            "▭",
            "Conductive heat path between a and b: Q = (T_a − T_b)/R, with R given directly, from the geometry R = L/(k·A) (bar, pad, wall) or as a conductance G = 1/R (thermal interface material, contact). Either end may be a lumped node or a painted surface of a thermal FE part.",
            vec![hp("a", Side::Left), hp("b", Side::Right)],
            vec![
                choice("mode", "Definition", "Main", COND_MODES, "Thermal resistance"),
                num("r", "Thermal resistance R", "Main", "K/W", 1.0).when("mode", &["Thermal resistance"]),
                num("g", "Thermal conductance G", "Main", "W/K", 1.0).when("mode", &["Thermal conductance"]),
                num("k", "Thermal conductivity k", "Main", "W/(m·K)", 200.0).when("mode", &["Geometry (k·A / L)"]).help("≈ 200 aluminium, 390 copper, 50 steel, 1–5 thermal pads / grease."),
                num("area", "Cross-section area A", "Main", "m²", 1e-4).when("mode", &["Geometry (k·A / L)"]),
                num("length", "Length L", "Main", "m", 0.01).when("mode", &["Geometry (k·A / L)"]),
            ],
        ),
        ct(
            "th_convection",
            "Convection",
            "≋",
            "Convective heat transfer from a surface to a fluid: Q = h·A·(T_surface − T_fluid). The fluid is the node wired to 'fluid', or, with 'fluid' open, a fluid temperature T_f(t). On a painted FE surface it acts as a convective heat load on those faces.",
            vec![hp("surface", Side::Left), hp("fluid", Side::Right)],
            vec![
                num("h", "Film coefficient h", "Main", "W/(m²·K)", 10.0).help("≈ 5–25 natural convection in air, 25–250 forced air, 500–10 000 liquid cooling."),
                num("area", "Area A", "Main", "m²", 0.01).help(area_help),
                t_fn("Tf", "Fluid temperature (fluid port open)"),
            ],
        ),
        ct(
            "th_radiation",
            "Radiation",
            "☀",
            "Thermal radiation from a surface to its surroundings: Q = ε·F·σ·A·(T_surface⁴ − T_env⁴). The environment is the node wired to 'env', or, with 'env' open, a temperature T_env(t). On a painted FE surface it acts as a radiative heat load on those faces.",
            vec![hp("surface", Side::Left), hp("env", Side::Right)],
            vec![
                num("emissivity", "Emissivity ε", "Main", "-", 0.9).help("≈ 0.05 polished aluminium, 0.8–0.9 anodized / painted, 0.95 black."),
                num("view", "View factor F", "Main", "-", 1.0),
                num("area", "Area A", "Main", "m²", 0.01).help(area_help),
                t_fn("Tenv", "Environment temperature (env port open)"),
            ],
        ),
        ct(
            "th_flow",
            "Coolant Flow",
            "⇉",
            "Directed coolant stream from 'in' to 'out' (a pump, or a hose / pipe section of the loop). The fluid carries the enthalpy flow ṁ·c_p·T of the upstream node into the downstream node: Q = ṁ·c_p·(T_in − T_out) in the heat balance of a well-mixed volume. Wire the lumped coolant volumes (Thermal Masses) into a ring with one Coolant Flow per section. Optionally, it adds the pump losses to the fluid leaving it.",
            vec![hp("in", Side::Left), hp("out", Side::Right)],
            vec![
                text("same_as", "Same flow as (component)", "Main", "").help("Name of another Coolant Flow (the pump) whose flow rate, speed and fluid data this section uses: all sections of a series loop carry the same flow. Empty: use the attributes below."),
                num("q", "Flow rate at full speed", "Main", "L/min", 5.0),
                func("speed", "Pump speed (fraction of full)", "Main", "t [s]", "-", FnSpec::Const { v: 1.0 }).help("Multiplies the flow rate: 1 full speed, 0 pump off. Used with the flow rate above."),
                num("p_heat", "Heat added to the fluid", "Main", "W", 0.0).help("Pump losses (motor and hydraulic) that end up in the fluid leaving this component. Zero for the hose sections."),
                num("rho", "Density ρ", "Fluid", "kg/m³", 850.0).help("≈ 850 mineral oil, 1000 water, 1070 water-glycol 50 %."),
                num("cp", "Specific heat c_p", "Fluid", "J/(kg·K)", 1900.0).help("≈ 1900 mineral oil, 4180 water, 3300 water-glycol 50 %."),
            ],
        ),
    ]
}

/// Usage notes of a heat transfer component kind (component documentation).
pub fn notes(kind: &str) -> &'static str {
    if !is_thermal(kind) {
        return "";
    }
    "Heat ports wired together form a thermal node (kelvin).\n\nA heat port wired to a painted surface (connection area) of a multiphysics thermal or thermo-elastic FE part couples the network to that surface. The surface temperature is its area-weighted mean, and conduction, convection, radiation, heat sources and circuit losses act on the FE faces. The network exchanges data with the finite element parts once per Run Setup step: the FE loads use the network temperatures of the start of the step.\n\nCircuit components with a heat port (resistor, inductor, diode, MOSFET, IGBT, motors) feed their losses into the node they are wired to.\n\nA Coolant Flow carries heat with a moving fluid between two lumped nodes (upwind: the downstream node receives ṁ·c_p·T of the upstream node). For a liquid cooling loop, wire Thermal Masses (coolant volumes) and Coolant Flows into a ring. A flow named in 'Same flow as' follows the pump."
}

// ------------------------------------------------------------------------------------------ model

/// One end of a heat path or the place a source acts.
#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    Node(usize),
    Surf(usize),
    /// open port: the fluid / environment temperature function of the component
    Free,
}

#[derive(Clone, Debug)]
struct Node {
    t: f64,
    c: f64,
    fixed: Option<FnSpec>,
}

/// A painted surface of a thermal FE part.
#[derive(Clone, Debug)]
struct Surf {
    mp: i32,
    /// node lists and areas of the faces
    faces: Vec<(Vec<i32>, f64)>,
    area: f64,
    /// area-weighted mean temperature and mean of T⁴
    t: f64,
    t4: f64,
}

#[derive(Clone, Copy, Debug)]
enum Path {
    /// conductance [W/K] (conduction and convection)
    Lin(f64),
    /// ε·F·σ·A [W/K⁴]
    Rad(f64),
    /// coolant stream a → b: ṁ·c_p [W/K] at full speed (the stream carries G·T_a, upwind)
    Adv(f64),
}

#[derive(Clone, Debug)]
struct Link {
    comp: String,
    kind: &'static str,
    path: Path,
    a: End,
    b: End,
    /// temperature of an open end
    free: FnSpec,
    /// settable fluid / environment temperature of the FE face loads on end a / b (-1: none)
    fn_a: i32,
    fn_b: i32,
    /// heat flow a → b [W] and its integral [J]
    q: f64,
    e: f64,
    rad: bool,
    /// coolant stream: speed fraction of time, flow rate at full speed [L/min] and heat added to
    /// the fluid [W]
    speed: FnSpec,
    lpm: f64,
    heat: f64,
}

#[derive(Clone, Debug)]
struct Source {
    comp: String,
    at: End,
    p: FnSpec,
    /// settable heat flux of the FE face load (-1: lumped)
    fn_q: i32,
    q: f64,
}

#[derive(Clone, Debug)]
struct Fixed {
    comp: String,
    at: End,
    q: f64,
}

/// A circuit component on the network.
#[derive(Clone, Debug)]
struct Attach {
    elem: usize,
    at: End,
    fn_q: i32,
    /// loss of the last step [W]
    p: f64,
}

/// The thermal network of a model.
pub struct Runtime {
    nodes: Vec<Node>,
    surfs: Vec<Surf>,
    links: Vec<Link>,
    sources: Vec<Source>,
    fixed: Vec<Fixed>,
    attach: Vec<Attach>,
    /// masses: (component, node) for channels / metrics, peak temperature
    masses: Vec<(String, usize, f64)>,
    pub out: Vec<f64>,
    pub t: f64,
    iterations: usize,
    /// no Chrono parts (circuit and heat transfer components only)
    pub pure: bool,
}

/// Groups of heat ports (thermal nets): members and the FE areas among them.
pub(crate) struct HeatNets {
    net_of: HashMap<(u32, String), usize>,
    pub(crate) members: Vec<Vec<(u32, String)>>,
    /// FE areas wired to each net: (part component, area name)
    fe: Vec<Vec<(u32, String)>>,
}

fn find(p: &mut [usize], i: usize) -> usize {
    let mut r = i;
    while p[r] != r {
        r = p[r];
    }
    p[i] = r;
    r
}

/// Whether a connection between ports `a` (of a `ka` component) and `b` (of a `kb` component)
/// links a heat port to a painted surface (connection area) of an FE solid part.
pub fn heat_fe_pair(ka: &str, a: &PortDef, kb: &str, b: &PortDef) -> bool {
    let fe = |k: &str, p: &PortDef| k == "fe_solid" && p.owner && p.domain == Domain::Mech;
    (a.domain == Domain::Heat && fe(kb, b)) || (b.domain == Domain::Heat && fe(ka, a))
}

impl HeatNets {
    pub(crate) fn new(project: &Project) -> HeatNets {
        let mut keys: Vec<(u32, String)> = vec![];
        for c in &project.components {
            for pt in crate::library::ports_of(c) {
                if pt.domain == Domain::Heat {
                    keys.push((c.id, pt.name.clone()));
                }
            }
        }
        let idx: HashMap<(u32, String), usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
        let mut parent: Vec<usize> = (0..keys.len()).collect();
        let mut fe_of: Vec<(usize, (u32, String))> = vec![];
        for con in &project.connections {
            let ka = (con.a.comp, con.a.port.clone());
            let kb = (con.b.comp, con.b.port.clone());
            match (idx.get(&ka), idx.get(&kb)) {
                (Some(&i), Some(&j)) => {
                    let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                    parent[ri] = rj;
                }
                (Some(&i), None) if project.comp(kb.0).map(|c| c.kind == "fe_solid").unwrap_or(false) => fe_of.push((i, kb)),
                (None, Some(&j)) if project.comp(ka.0).map(|c| c.kind == "fe_solid").unwrap_or(false) => fe_of.push((j, ka)),
                _ => {}
            }
        }
        let mut root_net: HashMap<usize, usize> = HashMap::new();
        let mut net_of = HashMap::new();
        let mut members: Vec<Vec<(u32, String)>> = vec![];
        let mut fe: Vec<Vec<(u32, String)>> = vec![];
        for (i, k) in keys.iter().enumerate() {
            let r = find(&mut parent, i);
            let n = *root_net.entry(r).or_insert_with(|| {
                members.push(vec![]);
                fe.push(vec![]);
                members.len() - 1
            });
            members[n].push(k.clone());
            net_of.insert(k.clone(), n);
        }
        for (i, area) in fe_of {
            let n = net_of[&keys[i]];
            if !fe[n].contains(&area) {
                fe[n].push(area);
            }
        }
        HeatNets { net_of, members, fe }
    }

    pub(crate) fn net(&self, comp: u32, port: &str) -> Option<usize> {
        self.net_of.get(&(comp, port.to_string())).copied()
    }

    /// Whether a heat port is wired to anything (another heat port or an FE surface).
    pub(crate) fn wired(&self, comp: u32, port: &str) -> bool {
        self.net(comp, port).map(|n| self.members[n].len() > 1 || !self.fe[n].is_empty()).unwrap_or(false)
    }
}

/// Whether a model has a lumped network or heat ports in use.
fn uses_network(project: &Project) -> bool {
    project.components.iter().any(|c| is_thermal(&c.kind))
        || project.connections.iter().any(|x| {
            let heat = |id: u32, port: &str| project.comp(id).and_then(|c| crate::library::ports_of(c).into_iter().find(|p| p.name == port)).map(|p| p.domain == Domain::Heat).unwrap_or(false);
            heat(x.a.comp, &x.a.port) || heat(x.b.comp, &x.b.port)
        })
}

/// Builds the network; None when the model has no heat transfer components or wired heat ports.
pub(crate) fn build(cx: &mut Ctx, project: &Project, case: usize, targets: &HashMap<(u32, String), Target>, circuit: &mut Option<crate::circuit::link::Runtime>) -> Result<Option<Runtime>, String> {
    if !uses_network(project) {
        return Ok(None);
    }
    let nets = HeatNets::new(project);
    let transient = project.study.kind == StudyKind::Transient;
    // surfaces and lumped nodes of the nets
    let mut surfs: Vec<Surf> = vec![];
    let mut nodes: Vec<Node> = vec![];
    let mut end_of_net: Vec<End> = vec![];
    for areas in nets.fe.iter() {
        if areas.len() > 1 {
            return Err(format!("a heat node is wired to {} FE surfaces: connect FE surfaces through a Conduction (or Convection / Radiation) component", areas.len()));
        }
        if let Some((pid, area)) = areas.first() {
            let pname = project.comp(*pid).map(|c| c.name.clone()).unwrap_or_default();
            let set: Arc<NodeSet> = match targets.get(&(*pid, area.clone())) {
                Some(Target::Set(s)) => s.clone(),
                _ => return Err(format!("{pname}:{area} is not a surface of an FE part")),
            };
            let (Some(mp), true) = (set.mp, set.thermal) else {
                return Err(format!("{pname}:{area}: heat ports need a multiphysics thermal or thermo-elastic part (Physics attribute)"));
            };
            if !transient {
                return Err(format!("{pname}:{area}: the thermal network is coupled to FE parts in the Transient study only"));
            }
            let faces: Vec<(Vec<i32>, f64)> = set.facets.iter().map(|(ns, a)| (ns.clone(), (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt())).collect();
            let area_sum: f64 = faces.iter().map(|f| f.1).sum();
            if faces.is_empty() || area_sum <= 0.0 {
                return Err(format!("{pname}:{area} has no boundary faces (paint the area on the part's surface)"));
            }
            surfs.push(Surf { mp, faces, area: area_sum, t: 293.15, t4: 293.15f64.powi(4) });
            end_of_net.push(End::Surf(surfs.len() - 1));
        } else {
            nodes.push(Node { t: f64::NAN, c: 0.0, fixed: None });
            end_of_net.push(End::Node(nodes.len() - 1));
        }
    }
    let end = |comp: u32, port: &str| -> End {
        if !nets.wired(comp, port) {
            return End::Free;
        }
        nets.net(comp, port).map(|n| end_of_net[n]).unwrap_or(End::Free)
    };
    let mut rt = Runtime { nodes, surfs, links: vec![], sources: vec![], fixed: vec![], attach: vec![], masses: vec![], out: vec![], t: 0.0, iterations: 0, pure: project.components.iter().all(|c| is_thermal(&c.kind) || crate::circuit::is_circuit(&c.kind)) };
    for s in rt.surfs.iter_mut() {
        s.refresh(&mut cx.sim);
    }
    // settable constant function (fresh, not shared through the function cache)
    let settable = |cx: &mut Ctx, v: f64| cx.sim.function(0, &[v]);
    let mut fe_sets: HashMap<usize, Arc<NodeSet>> = HashMap::new();
    for (n, areas) in nets.fe.iter().enumerate() {
        if let (Some((pid, area)), End::Surf(si)) = (areas.first(), end_of_net[n])
            && let Some(Target::Set(s)) = targets.get(&(*pid, area.clone())) {
                fe_sets.insert(si, s.clone());
            }
    }
    let face_load = |cx: &mut Ctx, si: usize, ty: i32, par: f64, fun: i32| -> Result<(), String> {
        let s = &fe_sets[&si];
        let nc = s.facet_elems.first().map(|x| x.1.len()).unwrap_or(0);
        let elems: Vec<i32> = s.facet_elems.iter().map(|x| x.0).collect();
        let corners: Vec<i32> = s.facet_elems.iter().flat_map(|x| x.1.clone()).collect();
        cx.sim.mp_faces_bc(s.mp.unwrap_or(0), &elems, &corners, nc, ty, &[par], fun)
    };

    for c in project.components.iter().filter(|c| is_thermal(&c.kind)) {
        let p = P { comp: c, project, case };
        let name = c.name.clone();
        let ctx = |e: String| format!("{name}: {e}");
        match c.kind.as_str() {
            "th_mass" => {
                let cap = if p.choice("mode") == "Mass × specific heat" { p.num("m").map_err(ctx)? * p.num("cp").map_err(ctx)? } else { p.num("c").map_err(ctx)? };
                match end(c.id, "node") {
                    End::Surf(_) => return Err(ctx("a Thermal Mass cannot sit on an FE surface (the part has its own heat capacity): wire it through a Conduction component".into())),
                    End::Node(i) => {
                        rt.nodes[i].c += cap.max(0.0);
                        if rt.nodes[i].t.is_nan() {
                            rt.nodes[i].t = p.num("T0").map_err(ctx)?;
                        }
                        rt.masses.push((name.clone(), i, 0.0));
                    }
                    End::Free => {
                        // an isolated mass: its own node
                        rt.nodes.push(Node { t: p.num("T0").map_err(ctx)?, c: cap.max(0.0), fixed: None });
                        let i = rt.nodes.len() - 1;
                        rt.masses.push((name.clone(), i, 0.0));
                    }
                }
            }
            "th_temperature" => {
                let f = p.func("T");
                let at = end(c.id, "node");
                match at {
                    End::Node(i) => {
                        if rt.nodes[i].fixed.is_some() {
                            return Err(ctx("two Fixed Temperatures on the same node".into()));
                        }
                        rt.nodes[i].fixed = Some(f.clone());
                        rt.nodes[i].t = f.eval(0.0);
                    }
                    End::Surf(si) => {
                        let s = &fe_sets[&si];
                        let fid = cx.func(&f)?;
                        cx.sim.mp_nodes_bc(s.mp.unwrap_or(0), &s.nodes, 1, 1.0, fid)?;
                    }
                    End::Free => {}
                }
                rt.fixed.push(Fixed { comp: name.clone(), at, q: 0.0 });
            }
            "th_heat_source" => {
                let f = p.func("P");
                let at = end(c.id, "node");
                let mut fn_q = -1;
                if let End::Surf(si) = at {
                    fn_q = settable(cx, f.eval(0.0) / rt.surfs[si].area)?;
                    face_load(cx, si, 2, 0.0, fn_q)?;
                }
                rt.sources.push(Source { comp: name.clone(), at, p: f, fn_q, q: 0.0 });
            }
            "th_conduction" | "th_convection" | "th_radiation" => {
                let (pa, pb) = match c.kind.as_str() {
                    "th_conduction" => ("a", "b"),
                    "th_convection" => ("surface", "fluid"),
                    _ => ("surface", "env"),
                };
                let (a, b) = (end(c.id, pa), end(c.id, pb));
                if a == End::Free {
                    return Err(ctx(format!("port '{pa}' is not connected")));
                }
                if c.kind == "th_conduction" && b == End::Free {
                    return Err(ctx("port 'b' is not connected: conduction needs both ends".into()));
                }
                // exchange area: the painted FE surface, else the attribute
                let fe_area = [a, b].iter().find_map(|e| if let End::Surf(s) = e { Some(rt.surfs[*s].area) } else { None });
                let (path, free, rad) = match c.kind.as_str() {
                    "th_conduction" => {
                        let g = match p.choice("mode").as_str() {
                            "Geometry (k·A / L)" => p.num("k").map_err(ctx)? * p.num("area").map_err(ctx)? / p.num("length").map_err(ctx)?.max(1e-12),
                            "Thermal conductance" => p.num("g").map_err(ctx)?,
                            _ => 1.0 / p.num("r").map_err(ctx)?.max(1e-12),
                        };
                        (Path::Lin(g.max(0.0)), FnSpec::Const { v: 293.15 }, false)
                    }
                    "th_convection" => {
                        let area = fe_area.unwrap_or(p.num("area").map_err(ctx)?);
                        (Path::Lin((p.num("h").map_err(ctx)? * area).max(0.0)), p.func("Tf"), false)
                    }
                    _ => {
                        let area = fe_area.unwrap_or(p.num("area").map_err(ctx)?);
                        let k = p.num("emissivity").map_err(ctx)? * p.num("view").map_err(ctx)? * SIGMA * area;
                        (Path::Rad(k.max(0.0)), p.func("Tenv"), true)
                    }
                };
                // FE face loads on surface ends: convection with h = G/A or radiation with ε_eff = K/(σ·A)
                let mut fns = [-1, -1];
                for (k, e) in [a, b].iter().enumerate() {
                    if let End::Surf(si) = *e {
                        let area = rt.surfs[si].area;
                        let fid = settable(cx, 293.15)?;
                        match path {
                            Path::Lin(g) => face_load(cx, si, 3, g / area, fid)?,
                            Path::Rad(kr) => face_load(cx, si, 5, kr / (SIGMA * area), fid)?,
                            Path::Adv(_) => {}
                        }
                        fns[k] = fid;
                    }
                }
                let kind: &'static str = match c.kind.as_str() {
                    "th_conduction" => "th_conduction",
                    "th_convection" => "th_convection",
                    _ => "th_radiation",
                };
                rt.links.push(Link { comp: name.clone(), kind, path, a, b, free, fn_a: fns[0], fn_b: fns[1], q: 0.0, e: 0.0, rad, speed: FnSpec::Const { v: 1.0 }, lpm: 0.0, heat: 0.0 });
            }
            "th_flow" => {
                let (a, b) = (end(c.id, "in"), end(c.id, "out"));
                if !matches!((a, b), (End::Node(_), End::Node(_))) {
                    return Err(ctx("ports 'in' and 'out' must both be wired to lumped heat nodes (a coolant stream cannot end on an FE surface or an open port)".into()));
                }
                // flow data: this component's own, or those of the pump named in 'same_as'
                let leader = p.text("same_as");
                let lp = if leader.trim().is_empty() {
                    None
                } else {
                    let lc = project.components.iter().find(|x| x.kind == "th_flow" && x.name == leader.trim()).ok_or_else(|| ctx(format!("'{}' is not a Coolant Flow component", leader.trim())))?;
                    Some(P { comp: lc, project, case })
                };
                let src = lp.as_ref().unwrap_or(&p);
                let lpm = src.num("q").map_err(ctx)?.max(0.0);
                let speed = src.func("speed");
                let k = lpm / 60000.0 * src.num("rho").map_err(ctx)? * src.num("cp").map_err(ctx)?;
                let heat = p.num("p_heat").map_err(ctx)?.max(0.0);
                rt.links.push(Link { comp: name.clone(), kind: "th_flow", path: Path::Adv(k.max(0.0)), a, b, free: FnSpec::Const { v: 293.15 }, fn_a: -1, fn_b: -1, q: 0.0, e: 0.0, rad: false, speed, lpm, heat });
            }
            _ => {}
        }
    }
    // circuit components with a wired heat port
    if let Some(crt) = circuit.as_mut() {
        let t_amb = crt.circuit.opts.t_amb;
        for c in project.components.iter().filter(|c| crate::circuit::is_circuit(&c.kind) && nets.wired(c.id, "heat")) {
            let at = end(c.id, "heat");
            let idx: Vec<usize> = crt.circuit.elems.iter().enumerate().filter(|(_, e)| e.comp == c.name && e.tag.is_empty()).map(|(i, _)| i).collect();
            let Some(&elem) = idx.iter().find(|i| eng::heat_of(&crt.circuit.elems[**i].kind).is_some() || matches!(&crt.circuit.elems[**i].kind, eng::Kind::Sw(s) if s.ext_case)) else {
                cx.log.push(format!("{}: the heat port is wired, but this device model has no losses (ignored)", c.name));
                continue;
            };
            let (cap, t0) = match eng::heat_of(&crt.circuit.elems[elem].kind) {
                Some(h) => (h.c, h.t + K0),
                None => (0.0, t_amb + K0),
            };
            let mut fn_q = -1;
            match at {
                End::Node(i) => {
                    rt.nodes[i].c += cap;
                    if rt.nodes[i].t.is_nan() {
                        rt.nodes[i].t = t0;
                    }
                }
                End::Surf(si) => {
                    fn_q = settable(cx, 0.0)?;
                    face_load(cx, si, 2, 0.0, fn_q)?;
                }
                End::Free => continue,
            }
            rt.attach.push(Attach { elem, at, fn_q, p: 0.0 });
        }
        for a in &rt.attach {
            let t = rt.temp(a.at, 0.0) - K0;
            eng::set_heat_temp(&mut crt.circuit.elems[a.elem].kind, t);
        }
    }
    // remaining nodes without an initial temperature: room temperature
    for n in rt.nodes.iter_mut() {
        if n.t.is_nan() {
            n.t = 293.15;
        }
    }
    // keep the Chrono clock running for a model without Chrono parts
    if circuit.is_none() && rt.pure {
        cx.sim.shaft_add(1.0, 0.0, 0.0, false)?;
    }
    rt.outputs();
    for (i, (c, n, u)) in rt.labels().into_iter().enumerate() {
        cx.ch(&c, &n, &u, Probe::Thermal(i));
    }
    cx.log.push(format!("thermal network: {} node(s), {} FE surface(s), {} heat path(s), {} circuit component(s) on heat ports", rt.nodes.len(), rt.surfs.len(), rt.links.len(), rt.attach.len()));
    Ok(Some(rt))
}

impl Surf {
    /// Area-weighted mean temperature (and mean T⁴) of the painted faces from the FE part.
    fn refresh(&mut self, sim: &mut crate::chrono::Sim) {
        let v = sim.mp_nodes(self.mp);
        self.read(&v);
    }

    fn read(&mut self, v: &[f64]) {
        let (mut st, mut st4, mut sa) = (0.0, 0.0, 0.0);
        for (ns, a) in &self.faces {
            let (mut m, mut m4, mut k) = (0.0, 0.0, 0.0);
            for n in ns {
                let i = 4 * *n as usize + 3;
                if let Some(t) = v.get(i)
                    && *t > 0.0 {
                        m += t;
                        m4 += t.powi(4);
                        k += 1.0;
                    }
            }
            if k > 0.0 {
                st += a * m / k;
                st4 += a * m4 / k;
                sa += a;
            }
        }
        if sa > 0.0 {
            self.t = st / sa;
            self.t4 = st4 / sa;
        }
    }
}

impl Runtime {
    /// Temperature [K] at an end (open ends: the function of the given link, room temperature here).
    fn temp(&self, e: End, _t: f64) -> f64 {
        match e {
            End::Node(i) => self.nodes[i].t,
            End::Surf(s) => self.surfs[s].t,
            End::Free => 293.15,
        }
    }

    fn end_temp(&self, l: &Link, e: End, t: f64) -> f64 {
        match e {
            End::Free => l.free.eval(t),
            _ => self.temp(e, t),
        }
    }

    /// T⁴ seen at an end (FE surfaces: the mean of T⁴ over the faces).
    fn end_t4(&self, l: &Link, e: End, t: f64) -> f64 {
        match e {
            End::Surf(s) => self.surfs[s].t4,
            _ => self.end_temp(l, e, t).powi(4),
        }
    }

    /// Before the Chrono step from `t`: circuit losses of the step just computed, FE face loads.
    pub fn before(&mut self, sim: &mut crate::chrono::Sim, circuit: Option<&mut Circuit>, t: f64, dt: f64) {
        if let Some(c) = circuit {
            for a in self.attach.iter_mut() {
                a.p = eng::take_heat(&mut c.elems[a.elem].kind) / dt.max(1e-300);
            }
        }
        for a in &self.attach {
            if let End::Surf(s) = a.at {
                sim.function_set_const(a.fn_q, a.p / self.surfs[s].area);
            }
        }
        for s in &self.sources {
            if let End::Surf(si) = s.at {
                sim.function_set_const(s.fn_q, s.p.eval(t + dt) / self.surfs[si].area);
            }
        }
        for l in &self.links {
            for (fid, other) in [(l.fn_a, l.b), (l.fn_b, l.a)] {
                if fid < 0 {
                    continue;
                }
                let v = if l.rad { self.end_t4(l, other, t).max(0.0).powf(0.25) } else { self.end_temp(l, other, t) };
                sim.function_set_const(fid, v);
            }
        }
    }

    /// After the Chrono step to `t1`: FE surface temperatures, network step, circuit temperatures.
    pub fn after(&mut self, sim: &mut crate::chrono::Sim, circuit: Option<&mut Circuit>, t1: f64, dt: f64) -> Result<(), String> {
        let mut cache: HashMap<i32, Vec<f64>> = HashMap::new();
        for s in self.surfs.iter_mut() {
            let v = cache.entry(s.mp).or_insert_with(|| sim.mp_nodes(s.mp));
            s.read(v);
        }
        self.solve(t1, Some(dt))?;
        self.t = t1;
        if let Some(c) = circuit {
            for a in &self.attach {
                eng::set_heat_temp(&mut c.elems[a.elem].kind, self.temp(a.at, t1) - K0);
            }
        }
        for l in self.links.iter_mut() {
            l.e += l.q * dt;
        }
        self.outputs();
        Ok(())
    }

    /// Steady state of the network (Static study; circuit losses are not included).
    pub fn steady(&mut self) -> Result<(), String> {
        self.solve(0.0, None)?;
        self.outputs();
        Ok(())
    }

    /// Backward Euler step of length `dt` to `t1` (None: steady state), radiation by Newton iteration.
    fn solve(&mut self, t1: f64, dt: Option<f64>) -> Result<(), String> {
        let n = self.nodes.len();
        for nd in self.nodes.iter_mut() {
            if let Some(f) = &nd.fixed {
                nd.t = f.eval(t1);
            }
        }
        // heat input of sources and circuit components per node
        let mut q_in = vec![0.0; n];
        for s in self.sources.iter_mut() {
            s.q = s.p.eval(t1);
            if let End::Node(i) = s.at {
                q_in[i] += s.q;
            }
        }
        for a in &self.attach {
            if let End::Node(i) = a.at {
                q_in[i] += a.p;
            }
        }
        // pump losses heat the fluid leaving the stream
        for l in &self.links {
            if let (Path::Adv(_), End::Node(i)) = (l.path, l.b) {
                q_in[i] += l.heat;
            }
        }
        let old: Vec<f64> = self.nodes.iter().map(|x| x.t).collect();
        let unknown = |i: usize, nodes: &[Node]| nodes[i].fixed.is_none();
        let has_rad = self.links.iter().any(|l| l.rad);
        let mut it_t: Vec<f64> = old.clone();
        for it in 0..30 {
            self.iterations += 1;
            let mut a = Mat::zeros(n);
            let mut rhs = vec![0.0; n];
            for i in 0..n {
                if !unknown(i, &self.nodes) {
                    a.add(i, i, 1.0);
                    rhs[i] = self.nodes[i].t;
                    continue;
                }
                let c = self.nodes[i].c + C_MIN;
                match dt {
                    Some(h) => {
                        a.add(i, i, c / h);
                        rhs[i] += c / h * old[i];
                    }
                    None => {
                        a.add(i, i, 1e-9);
                        rhs[i] += 1e-9 * old[i];
                    }
                }
                rhs[i] += q_in[i];
            }
            for l in &self.links {
                if let Path::Adv(k) = l.path {
                    // upwind stream a → b: node a loses g·T_a, node b gains it
                    let g = k * l.speed.eval(t1).max(0.0);
                    if let (End::Node(ia), End::Node(ib)) = (l.a, l.b) {
                        if self.nodes[ia].fixed.is_none() {
                            a.add(ia, ia, g);
                            if self.nodes[ib].fixed.is_none() {
                                a.add(ib, ia, -g);
                            }
                        } else if self.nodes[ib].fixed.is_none() {
                            rhs[ib] += g * self.nodes[ia].t;
                        }
                    }
                    continue;
                }
                // heat flow a → b = G·(φa − φb), φ = α·T + β (T unknown) or the known value
                let (g, lin) = match l.path {
                    Path::Lin(g) => (g, true),
                    Path::Rad(k) => (k, false),
                    Path::Adv(_) => continue,
                };
                let phi = |e: End| -> (Option<usize>, f64, f64) {
                    match e {
                        End::Node(i) if self.nodes[i].fixed.is_none() => {
                            if lin {
                                (Some(i), 1.0, 0.0)
                            } else {
                                let t0 = it_t[i].max(1.0);
                                (Some(i), 4.0 * t0.powi(3), -3.0 * t0.powi(4))
                            }
                        }
                        _ => (None, 0.0, if lin { self.end_temp(l, e, t1) } else { self.end_t4(l, e, t1) }),
                    }
                };
                let (ia, aa, ba) = phi(l.a);
                let (ib, ab, bb) = phi(l.b);
                if let Some(i) = ia {
                    a.add(i, i, g * aa);
                    if let Some(j) = ib {
                        a.add(i, j, -g * ab);
                    }
                    rhs[i] -= g * (ba - bb);
                }
                if let Some(j) = ib {
                    a.add(j, j, g * ab);
                    if let Some(i) = ia {
                        a.add(j, i, -g * aa);
                    }
                    rhs[j] -= g * (bb - ba);
                }
            }
            let Some(lu) = Lu::factor(&a) else { return Err("the thermal network equations are singular".into()) };
            let x = lu.solve(&rhs);
            let dev = x.iter().zip(&it_t).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
            it_t = x.iter().map(|v| v.clamp(1.0, 5000.0)).collect();
            if !has_rad || dev < 1e-7 || it > 28 {
                break;
            }
        }
        for (nd, t) in self.nodes.iter_mut().zip(&it_t) {
            nd.t = *t;
        }
        // heat flows of the paths at the new temperatures, reactions of fixed temperatures
        let mut flows: Vec<f64> = vec![];
        for l in &self.links {
            let q = match l.path {
                Path::Lin(g) => g * (self.end_temp(l, l.a, t1) - self.end_temp(l, l.b, t1)),
                Path::Rad(k) => k * (self.end_t4(l, l.a, t1) - self.end_t4(l, l.b, t1)),
                // enthalpy flow of the stream relative to 0 °C: ṁ·c_p·(T_in − 273.15 K)
                Path::Adv(k) => k * l.speed.eval(t1).max(0.0) * (self.end_temp(l, l.a, t1) - K0),
            };
            flows.push(q);
        }
        for (l, q) in self.links.iter_mut().zip(&flows) {
            l.q = *q;
        }
        for f in self.fixed.iter_mut() {
            // heat absorbed by the fixed temperature: what the paths carry into its node minus what sources put in
            f.q = 0.0;
            if let End::Node(i) = f.at {
                for l in &self.links {
                    if l.b == End::Node(i) {
                        f.q += l.q;
                    }
                    if l.a == End::Node(i) {
                        f.q -= l.q;
                    }
                }
                f.q += q_in[i];
            }
        }
        for m in self.masses.iter_mut() {
            m.2 = m.2.max(self.nodes[m.1].t);
        }
        Ok(())
    }

    fn labels(&self) -> Vec<(String, String, String)> {
        let mut v = vec![];
        let lab = |v: &mut Vec<(String, String, String)>, c: &str, n: &str, u: &str| v.push((c.to_string(), n.to_string(), u.to_string()));
        for (c, _, _) in &self.masses {
            lab(&mut v, c, "temperature", "K");
            lab(&mut v, c, "temperature (°C)", "°C");
        }
        for f in &self.fixed {
            lab(&mut v, &f.comp, "heat flow out", "W");
            lab(&mut v, &f.comp, "temperature", "K");
            lab(&mut v, &f.comp, "heat flow in", "W");
        }
        for s in &self.sources {
            lab(&mut v, &s.comp, "temperature", "K");
            lab(&mut v, &s.comp, "heat flow", "W");
        }
        for l in &self.links {
            let (a, b) = match l.kind {
                "th_radiation" => ("surface temperature", "environment temperature"),
                "th_convection" => ("surface temperature", "fluid temperature"),
                "th_flow" => ("temperature in", "temperature out"),
                _ => ("temperature a", "temperature b"),
            };
            lab(&mut v, &l.comp, if l.kind == "th_flow" { "enthalpy flow (rel. 0 °C)" } else { "heat flow" }, "W");
            lab(&mut v, &l.comp, a, "K");
            lab(&mut v, &l.comp, b, "K");
            lab(&mut v, &l.comp, "heat transferred", "J");
            if l.kind == "th_flow" {
                lab(&mut v, &l.comp, "flow rate", "L/min");
            }
        }
        v
    }

    fn outputs(&mut self) {
        let t = self.t;
        let mut o = vec![];
        for (_, i, _) in &self.masses {
            o.push(self.nodes[*i].t);
            o.push(self.nodes[*i].t - K0);
        }
        for f in &self.fixed {
            o.push(f.q);
            o.push(self.temp(f.at, t));
            o.push(-f.q);
        }
        for s in &self.sources {
            o.push(self.temp(s.at, t));
            o.push(s.p.eval(t));
        }
        for l in &self.links {
            o.push(l.q);
            o.push(if l.rad { self.end_t4(l, l.a, t).max(0.0).powf(0.25) } else { self.end_temp(l, l.a, t) });
            o.push(if l.rad { self.end_t4(l, l.b, t).max(0.0).powf(0.25) } else { self.end_temp(l, l.b, t) });
            o.push(l.e);
            if matches!(l.path, Path::Adv(_)) {
                o.push(l.lpm * l.speed.eval(t).max(0.0));
            }
        }
        self.out = o;
    }

    /// Scalar results: peak temperatures of the masses, mean heat flows of the paths.
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        let t = self.t.max(1e-12);
        for (c, _, tmax) in &self.masses {
            out.push((c.clone(), "peak temperature".into(), *tmax, "K".into()));
        }
        for l in &self.links {
            if self.t > 0.0 {
                out.push((l.comp.clone(), "average heat flow".into(), l.e / t, "W".into()));
            } else {
                out.push((l.comp.clone(), "heat flow".into(), l.q, "W".into()));
            }
        }
    }

    pub fn summary(&self) -> String {
        format!("thermal network: {} node(s), {} FE surface(s), {} heat path(s), {} solver iterations", self.nodes.len(), self.surfs.len(), self.links.len(), self.iterations)
    }
}

// ------------------------------------------------------------------------------------------ checks

/// Model checks of the heat transfer components and heat ports.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    if !uses_network(p) {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: Option<u32>, m: String| out.push(Issue { error: true, comp: id, conn: None, msg: m });
    let warn = |out: &mut Vec<Issue>, id: Option<u32>, m: String| out.push(Issue { error: false, comp: id, conn: None, msg: m });
    let nets = HeatNets::new(p);
    let fe_physics = |pid: u32| p.comp(pid).map(|c| match c.params.get("physics") {
        Some(Value::Choice(s)) => s.clone(),
        _ => crate::library::def("fe_solid").and_then(|d| d.param("physics")).map(|d| d.default.display()).unwrap_or_default(),
    });
    let mut any_fe = false;
    for (n, areas) in nets.fe.iter().enumerate() {
        if areas.is_empty() {
            continue;
        }
        any_fe = true;
        let first = nets.members[n].first().map(|m| m.0);
        if areas.len() > 1 {
            err(out, first, "this heat node is wired to several FE surfaces: connect FE surfaces through a Conduction (or Convection / Radiation) component".into());
        }
        for (pid, _) in areas {
            let ph = fe_physics(*pid).unwrap_or_default();
            if ph != "Thermal (multiphysics)" && ph != "Thermo-elastic (multiphysics)" {
                err(out, first, format!("heat ports need a multiphysics thermal or thermo-elastic FE part ({} is '{ph}')", p.comp(*pid).map(|c| c.name.as_str()).unwrap_or("")));
            }
        }
        for (cid, _) in &nets.members[n] {
            if p.comp(*cid).map(|c| c.kind == "th_mass").unwrap_or(false) {
                err(out, Some(*cid), "a Thermal Mass cannot sit on an FE surface (the part has its own heat capacity): wire it through a Conduction component".into());
            }
        }
    }
    if any_fe && p.study.kind != StudyKind::Transient {
        err(out, None, "the thermal network is coupled to FE parts in the Transient study only".into());
    }
    let pure = p.components.iter().all(|c| is_thermal(&c.kind) || crate::circuit::is_circuit(&c.kind));
    let has_circuit = p.components.iter().any(|c| crate::circuit::is_circuit(&c.kind));
    if matches!(p.study.kind, StudyKind::Modal | StudyKind::Frequency) {
        if pure && !has_circuit {
            err(out, None, "a heat transfer network alone needs a Transient or Static study".into());
        } else {
            warn(out, None, "heat transfer components take no part in modal and frequency-domain studies".into());
        }
    }
    // nodes that receive heat but can neither store nor pass it on
    for (n, mem) in nets.members.iter().enumerate() {
        if !nets.fe[n].is_empty() || mem.len() < 2 {
            continue;
        }
        let kind = |id: u32| p.comp(id).map(|c| c.kind.as_str()).unwrap_or("");
        let heated = mem.iter().any(|(id, _)| kind(*id) == "th_heat_source" || crate::circuit::is_circuit(kind(*id)));
        let outlet = mem.iter().any(|(id, _)| matches!(kind(*id), "th_mass" | "th_temperature") || matches!(kind(*id), "th_conduction" | "th_convection" | "th_radiation" | "th_flow"));
        if heated && !outlet {
            warn(out, mem.first().map(|m| m.0), "a heated node has no thermal mass and no heat path: its temperature grows without bound".into());
        }
    }
    let mut fixed_on: HashMap<usize, u32> = HashMap::new();
    for c in p.components.iter().filter(|c| is_thermal(&c.kind)) {
        let id = Some(c.id);
        let num = |k: &str| match c.params.get(k) {
            Some(Value::Num(v)) => Some(*v),
            None => crate::library::def(&c.kind).and_then(|d| d.param(k)).and_then(|d| if let Value::Num(v) = d.default { Some(v) } else { None }),
            _ => None,
        };
        let neg = |k: &str| num(k).map(|v| v < 0.0).unwrap_or(false);
        let nonpos = |k: &str| num(k).map(|v| v <= 0.0).unwrap_or(false);
        match c.kind.as_str() {
            "th_mass" | "th_temperature" | "th_heat_source" => {
                if !nets.wired(c.id, "node") {
                    warn(out, id, "the port is not connected: it acts on a node of its own".into());
                }
                if c.kind == "th_mass" && (neg("c") || neg("m") || neg("cp")) {
                    err(out, id, "the heat capacity must not be negative".into());
                }
                if c.kind == "th_temperature"
                    && let Some(n) = nets.net(c.id, "node").filter(|_| nets.wired(c.id, "node"))
                        && let Some(other) = fixed_on.insert(n, c.id) {
                            let _ = other;
                            err(out, id, "two Fixed Temperatures on the same node".into());
                        }
            }
            "th_conduction" => {
                if !nets.wired(c.id, "a") || !nets.wired(c.id, "b") {
                    err(out, id, "conduction needs both ports a and b connected".into());
                }
                let mode = match c.params.get("mode") {
                    Some(Value::Choice(s)) => s.clone(),
                    _ => COND_MODES[0].into(),
                };
                let bad = match mode.as_str() {
                    "Geometry (k·A / L)" => nonpos("k") || nonpos("area") || nonpos("length"),
                    "Thermal conductance" => neg("g"),
                    _ => nonpos("r"),
                };
                if bad {
                    err(out, id, "the thermal resistance / conductance data must be positive".into());
                }
            }
            "th_flow" => {
                if !nets.wired(c.id, "in") || !nets.wired(c.id, "out") {
                    err(out, id, "a coolant flow needs both ports in and out wired to heat nodes".into());
                }
                if ["in", "out"].iter().any(|pt| nets.net(c.id, pt).map(|n| !nets.fe[n].is_empty()).unwrap_or(false)) {
                    err(out, id, "a coolant stream cannot end on an FE surface: wire it to a Thermal Mass and connect that to the surface through a Conduction or Convection".into());
                }
                let lead = match c.params.get("same_as") {
                    Some(Value::Text(s)) => s.trim().to_string(),
                    _ => String::new(),
                };
                if !lead.is_empty() {
                    match p.components.iter().find(|x| x.kind == "th_flow" && x.name == lead) {
                        None => err(out, id, format!("'{lead}' is not a Coolant Flow component")),
                        Some(l) if l.id == c.id => err(out, id, "a Coolant Flow cannot follow itself".into()),
                        Some(l) if matches!(l.params.get("same_as"), Some(Value::Text(s)) if !s.trim().is_empty()) => err(out, id, format!("'{lead}' itself follows another Coolant Flow: name the pump directly")),
                        _ => {}
                    }
                }
                if neg("q") || nonpos("rho") || nonpos("cp") || neg("p_heat") {
                    err(out, id, "flow rate and pump heat must not be negative; density and specific heat must be positive".into());
                }
            }
            "th_convection" | "th_radiation" => {
                if !nets.wired(c.id, "surface") {
                    err(out, id, "the 'surface' port is not connected".into());
                }
                if nonpos("area") {
                    err(out, id, "the area must be positive".into());
                }
                if c.kind == "th_convection" && neg("h") {
                    err(out, id, "the film coefficient must not be negative".into());
                }
                if c.kind == "th_radiation" && (num("emissivity").map(|e| !(0.0..=1.0).contains(&e)).unwrap_or(false) || num("view").map(|e| !(0.0..=1.0).contains(&e)).unwrap_or(false)) {
                    err(out, id, "emissivity and view factor must be in [0, 1]".into());
                }
            }
            _ => {}
        }
    }
    // circuit heat ports on devices without a loss model
    for c in p.components.iter().filter(|c| crate::circuit::is_circuit(&c.kind) && nets.wired(c.id, "heat")) {
        if c.kind == "el_diode" && matches!(c.params.get("mode"), Some(Value::Choice(m)) if m.starts_with("Shockley")) {
            warn(out, Some(c.id), "the Shockley diode model has no loss model: its heat port is ignored".into());
        }
    }
}
