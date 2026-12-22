//! Glue between the model map and the gas dynamics network: interface nodes, building the runtime from
//! the `gas_*` components, the co-simulation with Chrono (crank shafts, piston bodies, thrust
//! mounts, turbomachinery spools), the frequency-domain acoustic analysis and model checks.

use super::acoustic::{self, AcElem, AcNet, Medium, Mic, TermKind};
use super::chem::{CHEM_DUCT, Chem, ChemKind};
use super::defs::{COMP_MODES, MECHS, TERMS, is_gas};
use super::engine::EngineTarget;
use super::net::{
    Comb, Cyl, CylValveDef, End, FlowKind, Friction, Kin, LiveCatalyst, LiveFuelCellGas, MicRt, NodeRef, Runtime,
    Shaft, Side, Track,
};
use super::params as gp;
use super::rotary::{PortDef, RotaryChamber, RotaryGeom, RotaryRotor};
use super::thermo::{self, Mech};
use crate::assemble::{Built, Ctx, Probe};
use crate::chrono::FrameRef;
use crate::comp_types::Domain;
use crate::issue::Issue;
use crate::library;
use crate::model::{FnSpec, Project, StudyKind, Value};
use crate::params::P;
use std::collections::HashMap;
use std::f64::consts::PI;

/// Settings of the Gas Setup component (defaults without one).
pub struct Setup {
    pub file: String,
    pub phase: String,
    pub oxidizer: String,
    pub p_amb: f64,
    pub t_amb: f64,
    pub cfl: f64,
    pub chem_tmin: f64,
    pub rtol: f64,
    pub atol: f64,
    pub species_out: String,
}

pub fn setup(project: &Project, case: usize) -> Result<Setup, String> {
    let mut s = Setup {
        file: "gri30.yaml".into(),
        phase: String::new(),
        oxidizer: "O2:1, N2:3.76".into(),
        p_amb: 101325.0,
        t_amb: 300.0,
        cfl: 0.8,
        chem_tmin: 700.0,
        rtol: 1e-7,
        atol: 1e-14,
        species_out: "O2, CO2, H2O, CO, NO".into(),
    };
    if let Some(c) = project.components.iter().find(|c| c.kind == "gas_setup") {
        let sp = gp::GasSetupParams::try_read(&P { comp: c, project, case })?;
        if sp.mech == MECHS[MECHS.len() - 1] {
            (s.file, s.phase) = (sp.file, sp.phase);
            if s.file.trim().is_empty() {
                return Err(format!("{}: choose a mechanism file", c.name));
            }
        } else {
            s.file = sp.mech.split_whitespace().next().unwrap_or("gri30.yaml").to_string();
            s.phase = crate::chem::preset_phase(&s.file).to_string();
        }
        (s.oxidizer, s.p_amb, s.t_amb) = (sp.oxidizer, sp.p_amb, sp.t_amb);
        (s.cfl, s.chem_tmin, s.rtol, s.atol, s.species_out) =
            (sp.cfl.clamp(0.05, 1.0), sp.chem_tmin, sp.rtol, sp.atol, sp.species_out);
    }
    Ok(s)
}

/// Mass fractions of the composition attributes (comp, fuel, phi, x) of a component.
pub fn composition(p: &P, mech: &Mech, oxidizer: &str) -> Result<Vec<f64>, String> {
    let name = &p.comp.name;
    let r = match p.choice("comp").as_str() {
        m if m == COMP_MODES[1] => mech.fuel_air(&p.text("fuel"), oxidizer, p.num("phi")?),
        m if m == COMP_MODES[2] => burned_composition(mech, &p.text("fuel"), oxidizer, p.num("phi")?),
        m if m == COMP_MODES[3] => mech.y_of_x(&p.text("x")),
        m if m == COMP_MODES[4] => mech.y_of_y(&p.text("x")),
        _ => mech.y_of_x(oxidizer),
    };
    r.map_err(|e| format!("{name}: {e}"))
}

/// Mass fractions of the complete-combustion products of the fuel-air mixture at equivalence ratio `phi`, in the species
/// of `mech`. A compacted mechanism keeps only the products of such a component (the fuel is not an active species), so
/// the mixture and its stoichiometry are evaluated on the full mechanism and the products are mapped by species name.
fn burned_composition(mech: &Mech, fuel: &str, oxidizer: &str, phi: f64) -> Result<Vec<f64>, String> {
    let burn = |m: &Mech| m.fuel_air(fuel, oxidizer, phi).and_then(|y| m.complete_combustion(&y));
    if mech.n() >= mech.full_n {
        return burn(mech);
    }
    let full = thermo::load(&mech.file, &mech.phase)?;
    let yf = burn(&full)?;
    let mut y = vec![0.0; mech.n()];
    for (k, &yk) in yf.iter().enumerate() {
        if yk <= 0.0 {
            continue;
        }
        let sp = &full.species[k].name;
        match mech.index(sp) {
            Some(j) => y[j] = yk,
            None => return Err(format!("burned mixture species {sp} is not an active species of the compacted mechanism")),
        }
    }
    Ok(y)
}

/// Role of a gas interface.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Member {
    Vol(usize),
    End(usize, usize),
    Flow,
    Mic,
    /// ECU sensor (reads the node, takes no part in it)
    Sensor,
}

fn find(p: &mut [usize], i: usize) -> usize {
    let mut r = i;
    while p[r] != r {
        r = p[r];
    }
    p[i] = r;
    r
}

/// Groups of wired gas interfaces.
struct GasNets {
    net_of: HashMap<(u32, String), usize>,
    members: Vec<Vec<(u32, String)>>,
}

impl GasNets {
    fn new(project: &Project) -> GasNets {
        GasNets::of(project, Domain::Gas)
    }

    /// Groups of wired interfaces of one domain (gas flow, or the control signals of the engine parts).
    fn of(project: &Project, domain: Domain) -> GasNets {
        let mut keys: Vec<(u32, String)> = vec![];
        for c in project
            .components
            .iter()
            .filter(|c| {
                is_gas(&c.kind)
                    || c.kind == crate::cfd::defs::INLET
                    || c.kind == "th_reaction"
                    || crate::electrochem::comps::is_live_gas_echem(project, c)
            })
        {
            for pt in library::interfaces_of(c) {
                if pt.domain == domain {
                    keys.push((c.id, pt.name.clone()));
                }
            }
        }
        let idx: HashMap<(u32, String), usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
        let mut parent: Vec<usize> = (0..keys.len()).collect();
        for con in &project.connections {
            if let (Some(&i), Some(&j)) =
                (idx.get(&(con.a.comp, con.a.interface.clone())), idx.get(&(con.b.comp, con.b.interface.clone())))
            {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                parent[ri] = rj;
            }
        }
        let mut root: HashMap<usize, usize> = HashMap::new();
        let mut net_of = HashMap::new();
        let mut members: Vec<Vec<(u32, String)>> = vec![];
        for (i, k) in keys.iter().enumerate() {
            let r = find(&mut parent, i);
            let n = *root.entry(r).or_insert_with(|| {
                members.push(vec![]);
                members.len() - 1
            });
            members[n].push(k.clone());
            net_of.insert(k.clone(), n);
        }
        GasNets { net_of, members }
    }
}

/// Face areas of a pipe of `n` cells.
fn pipe_areas(p: &P, n: usize, len: f64) -> Result<Vec<f64>, String> {
    let (da, db) = (p.num("d_a")?, p.num("d_b")?);
    let prof = p.choice("profile");
    let tab = p.func("area_tab");
    (0..=n)
        .map(|i| {
            let s = i as f64 / n as f64;
            let a = match prof.as_str() {
                "Exponential horn" => {
                    let (aa, ab) = (0.25 * PI * da * da, 0.25 * PI * db * db);
                    aa * (ab / aa).powf(s)
                }
                "Area table A(x)" => tab.eval(s * len),
                _ => {
                    let d = da + (db - da) * s;
                    0.25 * PI * d * d
                }
            };
            if a > 0.0 { Ok(a) } else { Err(format!("{}: the pipe area must be positive", p.comp.name)) }
        })
        .collect()
}

fn ncells(p: &P, len: f64, dx_key: &str) -> Result<usize, String> {
    let n = p.int("ncells").unwrap_or(0);
    Ok(if n > 0 { n as usize } else { (len / p.num(dx_key)?.max(1e-4)).ceil().max(2.0) as usize })
}

fn parse_list(s: &str) -> Vec<f64> {
    s.split([',', ';', ' ']).filter_map(|t| t.trim().parse::<f64>().ok()).collect()
}

fn chem_of(s: &str) -> ChemKind {
    match s {
        x if x.starts_with("Equilibrium") => ChemKind::Equilibrium,
        x if x.starts_with("Detailed") => ChemKind::Detailed,
        x if x.starts_with("Global one-step") => ChemKind::OneStep { scale: 1.0, ea: None },
        _ => ChemKind::None,
    }
}

fn quat_rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    crate::assemble::qrot(q, v)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The gas network of a model and its acoustic description.
pub struct GasRt {
    pub net: Runtime,
    /// termination kind of every ambient volume (frequency-domain study)
    pub(crate) terms: HashMap<usize, String>,
    /// acoustic sources: (flow index, amplitude, anechoic, area)
    pub(crate) sources: Vec<(usize, f64, bool, f64)>,
    pub(crate) mic_defs: Vec<(String, u32, f64, bool)>,
    /// mic → ambient volume of its node
    pub(crate) mic_vol: Vec<Option<usize>>,
    pub pure: bool,
    /// geometry of the network on the model map (Flow view)
    pub layout: super::viz::FlowLayout,
    /// wall heat interfaces coupled to the thermal network
    heat: Vec<HeatLink>,
    /// rocket nozzles: pipes of the network with thrust, performance channels and the steady analysis
    pub nozzles: Vec<super::nozzle::NozzleRt>,
    /// rocket nozzles with the 2D axisymmetric or 3D finite-volume model
    pub fv: Vec<super::nozzle_fv::FvRt>,
    /// Decomposition gas vent injectors wired from `th_reaction`: `(th_reaction comp_id, flow_idx)`.
    vent_links: Vec<(u32, usize)>,
    /// Live Faraday gas ports wired from `echem_fuel_cell`: `(fc_comp_id, flow_idx, is_anode)`.
    fc_gas_links: Vec<(u32, usize, bool)>,
    /// Multi-substep macro-step accumulation state when `gas_dt < macro_dt`.
    macro_sub: MacroSubState,
    /// `true` when gas state has advanced since `net.out` (and nozzle outputs) were last populated.
    outputs_dirty: bool,
}

/// Tracks an in-progress multi-substep gas macro step (`gas_dt < macro_dt`) across repeated
/// [`Built::gas_step`] invocations within one outer co-simulation step.
#[derive(Default)]
struct MacroSubState {
    active: bool,
    t0: f64,
    sub_idx: usize,
    n_sub: usize,
    nz_thrust_int: Vec<f64>,
    fv_loads_int: Vec<[f64; 6]>,
}

/// Builds the gas network; None without gas components.
pub(crate) fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_interfaces: &HashMap<(u32, String), i32>,
    mech_interfaces: &HashMap<(u32, String), FrameRef>,
    thermal: &mut Option<crate::thermal_net::Runtime>,
) -> Result<Option<GasRt>, String> {
    // a hot-gas inlet of a CFD domain or a venting `th_reaction` takes part when its gas interface is wired
    let rx_gas_wired = |id: u32| {
        project.connections.iter().any(|x| {
            (x.a.comp == id && x.a.interface == "gas") || (x.b.comp == id && x.b.interface == "gas")
        })
    };
    let comps: Vec<&crate::model::Component> = project
        .components
        .iter()
        .filter(|c| {
            is_gas(&c.kind)
                || (c.kind == crate::cfd::defs::INLET && crate::cfd::defs::inlet_gas_wired(project, c.id))
                || (c.kind == "th_reaction" && rx_gas_wired(c.id))
                || crate::electrochem::comps::is_live_gas_echem(project, c)
        })
        .collect();
    if comps.iter().all(|c| c.kind == "gas_setup") {
        return Ok(None);
    }
    let su = setup(project, case)?;
    let full_mech = thermo::load(&su.file, &su.phase)?;
    let ox = su.oxidizer.clone();
    // Cantera needed at runtime for equilibrium / detailed kinetics
    let want_rt = comps.iter().any(|c| {
        let p = P { comp: c, project, case };
        match c.kind.as_str() {
            "gas_volume" | "gas_combustor" | "gas_pipe" | "gas_duct" => {
                matches!(chem_of(&p.choice("chem")), ChemKind::Equilibrium | ChemKind::Detailed)
            }
            "gas_cylinder" | "gas_rotary_rotor" => p.choice("comb").starts_with("Detailed"),
            super::nozzle::KIND => p.choice("chem") != super::nozzle::CHEM_FROZEN,
            _ => false,
        }
    });
    // Compact the mechanism to only species that can ever become nonzero when no runtime Cantera
    // equilibrium/kinetics or steady-nozzle solver requires the full mechanism species vector.
    // Calibrated one-step ducts run calibrate() and cj_speed() with `full_mech` during build(),
    // then run the compacted active-species mechanism in the FVM solver.
    let need_full_mech = want_rt
        || comps.iter().any(|c| {
            let p = P { comp: c, project, case };
            c.kind == super::nozzle::KIND && p.boolean("steady")
        });
    let mech = if !need_full_mech && full_mech.n() > 8 {
        let mut active = vec![false; full_mech.n()];
        let mark = |y: &[f64], active: &mut [bool]| {
            for (k, &yk) in y.iter().enumerate() {
                if yk > 0.0 {
                    active[k] = true;
                }
            }
        };
        if let Ok(y) = full_mech.y_of_x(&ox) {
            mark(&y, &mut active);
        }
        for s in su.species_out.split([',', ' ', ';']).filter(|s| !s.trim().is_empty()) {
            if let Some(k) = full_mech.index(s.trim()) {
                active[k] = true;
            }
        }
        for c in &comps {
            let p = P { comp: c, project, case };
            match c.kind.as_str() {
                "gas_ambient"
                | "gas_volume"
                | "gas_combustor"
                | "gas_pipe"
                | "gas_duct"
                | "gas_cylinder"
                | "gas_rotary_rotor"
                | super::nozzle::KIND => {
                    if let Ok(y) = composition(&p, &full_mech, &ox) {
                        mark(&y, &mut active);
                        if c.kind == "gas_duct"
                            && p.boolean("ignite")
                            && let Ok(yb) = full_mech.complete_combustion(&y)
                        {
                            mark(&yb, &mut active);
                        }
                    }
                    if c.kind == "gas_combustor"
                        && let Ok(yf) = full_mech.y_of_x(&p.text("fuel_in"))
                    {
                        mark(&yf, &mut active);
                    }
                    if c.kind == "gas_cylinder"
                        && p.choice("fueling") == "Direct injection"
                        && let Ok(yf) = full_mech.y_of_x(&p.text("inj_fuel"))
                    {
                        mark(&yf, &mut active);
                    }
                }
                "gas_injector" | "gas_fuel_injector" => {
                    if let Ok(yf) = full_mech.y_of_x(&p.text("species")) {
                        mark(&yf, &mut active);
                    }
                }
                "th_reaction" => {
                    if let Ok(yf) = full_mech.y_of_x(&p.text("vent_species")) {
                        mark(&yf, &mut active);
                    }
                }
                crate::electrochem::comps::CATALYST_BRICK => {
                    for sp in ["CO", "CO2", "O2", "N2", "NO", "NO2", "NH3", "H2O"] {
                        if let Some(k) = full_mech.index(sp) {
                            active[k] = true;
                        }
                    }
                }
                crate::electrochem::comps::FUEL_CELL => {
                    for sp in ["H2", "O2", "H2O", "N2"] {
                        if let Some(k) = full_mech.index(sp) {
                            active[k] = true;
                        }
                    }
                }
                _ => {}
            }
        }
        for c in project.components.iter().filter(|c| c.kind == "hyd_injector") {
            let p = P { comp: c, project, case };
            if let Ok(yf) = full_mech.y_of_x(&p.text("species")) {
                mark(&yf, &mut active);
            }
        }
        // Any burnable species present may produce global combustion / complete-combustion products
        // for the elements carried by those fuels (only keeping products whose elements occur).
        let (mut any_fuel, mut has_c, mut has_h, mut has_n) = (false, false, false, false);
        for k in 0..full_mech.n() {
            if active[k] && full_mech.is_fuel(k) {
                any_fuel = true;
                let s = &full_mech.species[k];
                if s.atoms("C") > 0.0 {
                    has_c = true;
                }
                if s.atoms("H") > 0.0 {
                    has_h = true;
                }
                if s.atoms("N") > 0.0 {
                    has_n = true;
                }
            }
        }
        if any_fuel {
            if let Some(k) = full_mech.index("O2") {
                active[k] = true;
            }
            if has_c {
                for name in ["CO2", "CO"] {
                    if let Some(k) = full_mech.index(name) {
                        active[k] = true;
                    }
                }
            }
            if has_h {
                for name in ["H2O", "H2"] {
                    if let Some(k) = full_mech.index(name) {
                        active[k] = true;
                    }
                }
            }
            if has_n && let Some(k) = full_mech.index("N2") {
                active[k] = true;
            }
        }
        let keep: Vec<usize> = active.iter().enumerate().filter_map(|(k, &a)| a.then_some(k)).collect();
        if !keep.is_empty() && keep.len() < full_mech.n() { full_mech.subset(&keep) } else { full_mech.clone() }
    } else {
        full_mech.clone()
    };
    let mut chem = Chem::new(mech.clone(), want_rt)?;
    chem.rtol = su.rtol;
    chem.atol = su.atol;
    for n in chem.notes.clone() {
        cx.log.push(format!("gas dynamics: {n}"));
    }
    let mut rt = Runtime::new(mech.clone(), chem);
    rt.cfl = su.cfl;
    rt.chem_tmin = su.chem_tmin;
    rt.report_species = su
        .species_out
        .split([',', ' ', ';'])
        .filter(|s| !s.trim().is_empty())
        .filter_map(|s| mech.index(s.trim()))
        .collect();
    let y_air = mech.y_of_x(&ox).map_err(|e| format!("Gas Setup oxidizer: {e}"))?;
    let mut member: HashMap<(u32, String), Member> = HashMap::new();
    let mut terms: HashMap<usize, String> = HashMap::new();
    let mut cfd_inlet_vols: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let fixed = |v: f64| FnSpec::Const { v };

    let mut nozzles: Vec<super::nozzle::NozzleRt> = vec![];
    let mut fvs: Vec<super::nozzle_fv::FvRt> = vec![];
    // Lazy full-mechanism Cantera context used only during build() for duct calibration & CJ speed
    // when the runtime FVM solver uses a compacted active-species mechanism.
    let mut build_chem: Option<Chem> = None;
    // ---------------------------------------------------------------- pass 1: volumes and pipes
    for c in &comps {
        let p = P { comp: c, project, case };
        let name = c.name.clone();
        let ctx = |e: String| if e.starts_with(&name) { e } else { format!("{name}: {e}") };
        match c.kind.as_str() {
            k if k == crate::cfd::defs::INLET => {
                // hot-gas inlet of a CFD domain: a reservoir at the ambient pressure of the Gas Setup; the CFD domain sets its
                // pressure and temperature to those of the fluid at the opening and injects what flows into it
                let (pf, tf) = (fixed(su.p_amb), fixed(su.t_amb));
                let vi = rt.add_vol(&name, "", 1.0, su.p_amb, su.t_amb, y_air.clone(), Some((pf, tf)));
                cfd_inlet_vols.insert(vi);
                member.insert((c.id, "gas".into()), Member::Vol(vi));
            }
            "gas_ambient" => {
                let y = composition(&p, &mech, &ox)?;
                let (fp, ft) = (p.func("p"), p.func("T"));
                let vi = rt.add_vol(&name, "", 1.0, fp.eval(0.0), ft.eval(0.0), y, Some((fp, ft)));
                terms.insert(vi, p.choice("term"));
                member.insert((c.id, "node".into()), Member::Vol(vi));
            }
            "gas_volume" | "gas_combustor" => {
                let y = composition(&p, &mech, &ox)?;
                let v = p.num("v").map_err(ctx)?;
                if v <= 0.0 {
                    return Err(ctx("the volume must be positive".into()));
                }
                let vi = rt.add_vol(&name, "", v, p.num("p0").map_err(ctx)?, p.num("T0").map_err(ctx)?, y, None);
                rt.vols[vi].chem = chem_of(&p.choice("chem"));
                if c.kind == "gas_volume" {
                    if p.choice("wall") != "Adiabatic" {
                        rt.vols[vi].wall = Some((p.num("h_wall")? * p.num("a_wall")?, p.num("T_wall")?));
                    }
                    for interface in ["a", "b", "c"] {
                        member.insert((c.id, interface.into()), Member::Vol(vi));
                    }
                } else {
                    rt.vols[vi].chem_t0 = p.num("ignite")?;
                    if p.choice("wall") != "Adiabatic" {
                        rt.vols[vi].wall = Some((p.num("h_wall")? * p.num("a_wall")?, p.num("T_wall")?));
                    }
                    for interface in ["in", "out"] {
                        member.insert((c.id, interface.into()), Member::Vol(vi));
                    }
                    // fuel injector of the combustor
                    let yf = mech.y_of_x(&p.text("fuel_in")).map_err(ctx)?;
                    let h = mech.mix(&yf).h(p.num("fuel_T")?);
                    if rt.fuel_y.is_none() {
                        rt.fuel_y = Some(yf.clone());
                    }
                    rt.add_flow(
                        &name,
                        NodeRef::Vol(vi),
                        None,
                        1.0,
                        FlowKind::Injector { flow: p.func("fuel_flow"), y: yf, h, total: 0.0 },
                    );
                    let fi = rt.flows.len() - 1;
                    rt.flows[fi].comp = name.clone();
                    rt.flows[fi].report = false;
                }
            }
            "gas_pipe" | "gas_duct" => {
                let len = p.num("length").map_err(ctx)?;
                if len <= 0.0 {
                    return Err(ctx("the length must be positive".into()));
                }
                let (n, af) = if c.kind == "gas_pipe" {
                    let n = ncells(&p, len, "dx")?;
                    (n, pipe_areas(&p, n, len)?)
                } else {
                    let n = p.int("ncells")?.max(4) as usize;
                    (n, vec![p.num("area")?; n + 1])
                };
                let y = composition(&p, &mech, &ox)?;
                let pi = rt.add_pipe(&name, len, af, p.num("p0")?, p.num("T0")?, p.num("u0")?, &y);
                let pp = &mut rt.pipes[pi];
                pp.friction = match p.choice("friction").as_str() {
                    "Smooth wall (Blasius)" => Friction::Blasius,
                    "Constant Darcy factor" => Friction::Darcy(p.num("f_d")?),
                    _ => Friction::None,
                };
                pp.k_len = p.num("k_loss")? / len;
                if p.choice("heat") != "Adiabatic" {
                    pp.t_wall = Some(p.num("T_wall")?);
                }
                if c.kind == "gas_pipe" {
                    pp.losses = p.boolean("losses");
                }
                pp.probes = parse_list(&p.text("probes"))
                    .into_iter()
                    .filter(|x| *x >= 0.0 && *x <= len)
                    .map(|x| (x, ((x / pp.dx) as usize).min(n - 1)))
                    .collect();
                let chem_s = p.choice("chem");
                pp.chem = chem_of(&chem_s);
                member.insert((c.id, "a".into()), Member::End(pi, 0));
                member.insert((c.id, "b".into()), Member::End(pi, 1));
                if c.kind == "gas_duct" {
                    let periodic = p.boolean("periodic");
                    if periodic {
                        pp.ends = [End::Pipe(pi, 1), End::Pipe(pi, 0)];
                        pp.track = Some(Track::default());
                        member.remove(&(c.id, "a".to_string()));
                        member.remove(&(c.id, "b".to_string()));
                    }
                    pp.side = Some(Side {
                        feed: None,
                        exit: None,
                        inj: p.num("inj_area")? * p.num("inj_cd")?,
                        out: p.num("exit_area")? * p.num("exit_cd")?,
                    });
                    member.insert((c.id, "feed".into()), Member::Flow);
                    member.insert((c.id, "exit".into()), Member::Flow);
                    if p.boolean("ignite") {
                        let yb = mech.complete_combustion(&y).map_err(ctx)?;
                        let (x0, x1) = (p.num("inert_x0")?, p.num("inert_x1")?);
                        if x1 > x0 {
                            rt.set_cells(pi, x0, x1, p.num("p0")?, p.num("T0")?, 0.0, &yb);
                        }
                        rt.set_cells(
                            pi,
                            p.num("ign_x0")?,
                            p.num("ign_x1")?,
                            p.num("ign_p")?,
                            p.num("ign_T")?,
                            p.num("ign_u")?,
                            &yb,
                        );
                    }
                    let use_rt_chem = mech.n() == full_mech.n() && rt.chem.has_cantera();
                    let y_full = if use_rt_chem { None } else { Some(composition(&p, &full_mech, &ox)?) };
                    if !use_rt_chem && build_chem.is_none() {
                        if let Ok(c) = Chem::new(full_mech.clone(), true) {
                            build_chem = Some(c);
                        }
                    }
                    if chem_s == CHEM_DUCT[2] {
                        let (t1, t2, pc) = (p.num("cal_T1")?, p.num("cal_T2")?, p.num("cal_p")?);
                        let cal_res = if use_rt_chem {
                            rt.chem.calibrate(&y, pc, t1, t2)
                        } else if let (Some(bc), Some(yf)) = (build_chem.as_mut(), y_full.as_deref()) {
                            bc.calibrate(yf, pc, t1, t2)
                        } else {
                            Err("calibration needs Cantera".into())
                        };
                        match cal_res {
                            Ok((scale, ea, tau1, tau2)) => {
                                rt.pipes[pi].chem = ChemKind::OneStep { scale, ea: Some(ea) };
                                cx.log.push(format!(
                                    "{name}: one-step chemistry calibrated to Cantera ignition delays {} s at {t1} K and {} s at {t2} K ({} Pa): rate × {}, Ea = {} kJ/mol",
                                    crate::model::fmt_num(tau1),
                                    crate::model::fmt_num(tau2),
                                    crate::model::fmt_num(pc),
                                    crate::model::fmt_num(scale),
                                    crate::model::fmt_num(ea / 1e6)
                                ));
                            }
                            Err(e) => cx
                                .log
                                .push(format!("{name}: calibration not possible ({e}): Westbrook–Dryer rate used")),
                        }
                    }
                    let (t0, p0) = (p.num("T0")?, p.num("p0")?);
                    let cj = if use_rt_chem {
                        rt.chem.cj_speed(&y, t0, p0)
                    } else if let (Some(bc), Some(yf)) = (build_chem.as_ref(), y_full.as_deref()) {
                        bc.cj_speed(yf, t0, p0)
                    } else {
                        super::chem::cj_speed(&mech, &y, t0, p0).map(|d| (d, false))
                    };
                    if let Ok((d, eq)) = cj {
                        cx.log.push(format!(
                            "{name}: Chapman–Jouguet speed of the fresh mixture ≈ {} m/s ({})",
                            crate::model::fmt_num(d),
                            if eq {
                                "equilibrium products, Cantera"
                            } else {
                                "frozen complete-combustion products: an upper bound without Cantera"
                            }
                        ));
                    }
                }
            }
            super::nozzle::KIND if p.choice("model") != super::nozzle::MODEL_Q1D => {
                // 2D / 3D finite-volume model: flows of the chamber and back-pressure nodes (pass 2)
                member.insert((c.id, "in".into()), Member::Flow);
                member.insert((c.id, "out".into()), Member::Flow);
            }
            super::nozzle::KIND => {
                let mut notes = vec![];
                let mut nz = super::nozzle::build(&mut rt, &p, &ox, &mut notes)?;
                cx.log.extend(notes);
                member.insert((c.id, "in".into()), Member::End(nz.pipe, 0));
                member.insert((c.id, "out".into()), Member::End(nz.pipe, 1));
                // thrust on the body wired to 'mount', along the thrust direction in its frame
                nz.body = match mech_interfaces.get(&(c.id, "mount".to_string())).and_then(|f| f.body_id()) {
                    Some(bid) if bid >= 0 => {
                        let d = p.vec3("dir")?;
                        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
                        let f = cx.sim.function(0, &[0.0])?;
                        cx.sim.body_load(bid, false, [0.0; 3], [d[0] / l, d[1] / l, d[2] / l], true, f)?;
                        Some((bid, f))
                    }
                    _ => None,
                };
                nozzles.push(nz);
            }
            "gas_helmholtz" => {
                let hp = gp::GasHelmholtzParams::try_read(&p)?;
                let l = if hp.end_corr { hp.neck_l + (0.85 + 0.61) * 0.5 * hp.neck_d } else { hp.neck_l };
                let n = hp.ncells.max(2) as usize;
                let pi =
                    rt.add_pipe(&name, l, vec![0.25 * PI * hp.neck_d * hp.neck_d; n + 1], su.p_amb, hp.t0, 0.0, &y_air);
                rt.pipes[pi].friction = Friction::Blasius;
                rt.pipes[pi].report = false;
                let vi = rt.add_vol(&name, "cavity", hp.v, su.p_amb, hp.t0, y_air.clone(), None);
                rt.pipes[pi].ends[1] = End::Vol(vi);
                member.insert((c.id, "node".into()), Member::End(pi, 0));
            }
            "gas_quarter_wave" => {
                let qp = gp::GasQuarterWaveParams::try_read(&p)?;
                let n = (qp.length / qp.dx.max(1e-4)).ceil().max(2.0) as usize;
                let pi =
                    rt.add_pipe(&name, qp.length, vec![0.25 * PI * qp.d * qp.d; n + 1], su.p_amb, qp.t0, 0.0, &y_air);
                rt.pipes[pi].friction = Friction::Blasius;
                member.insert((c.id, "node".into()), Member::End(pi, 0));
            }
            "gas_muffler" => {
                let mp = gp::GasMufflerParams::try_read(&p)?;
                let n = (mp.length / mp.dx.max(1e-4)).ceil().max(2.0) as usize;
                let pi =
                    rt.add_pipe(&name, mp.length, vec![0.25 * PI * mp.d * mp.d; n + 1], su.p_amb, mp.t0, 0.0, &y_air);
                rt.pipes[pi].losses = mp.losses;
                member.insert((c.id, "in".into()), Member::End(pi, 0));
                member.insert((c.id, "out".into()), Member::End(pi, 1));
            }
            "gas_cylinder" => {
                let y = composition(&p, &mech, &ox)?;
                let (bore, stroke, cr) = (p.num("bore")?, p.num("stroke")?, p.num("cr")?);
                if bore <= 0.0 || stroke <= 0.0 || cr <= 1.0 {
                    return Err(ctx("bore and stroke must be positive and the compression ratio above 1".into()));
                }
                let area = 0.25 * PI * bore * bore;
                let vc = area * stroke / (cr - 1.0);
                let vi = rt.add_vol(&name, "", vc, p.num("p0")?, p.num("T0")?, y, None);
                rt.vols[vi].report = true;
                for interface in ["intake", "exhaust"] {
                    member.insert((c.id, interface.into()), Member::Flow);
                }
            }
            "gas_rotary_rotor" => {
                let y = composition(&p, &mech, &ox)?;
                let (e, r_gen, width, rc) = (p.num("e")?, p.num("r_gen")?, p.num("width")?, p.num("rc")?);
                if e <= 0.0 || r_gen <= 3.0 * e || width <= 0.0 || rc <= 1.0 {
                    return Err(ctx(
                        "eccentricity and width must be positive, R > 3·e, and compression ratio > 1".into()
                    ));
                }
                let geom = RotaryGeom::new(e, r_gen, width, rc);
                let (p0, t0) = (p.num("p0")?, p.num("T0")?);
                for j in 1..=3 {
                    let tag = format!("ch{j}");
                    let vi = rt.add_vol(&name, &tag, geom.vc, p0, t0, y.clone(), None);
                    rt.vols[vi].report = false;
                }
                for interface in ["intake", "exhaust"] {
                    member.insert((c.id, interface.into()), Member::Flow);
                }
            }
            "gas_orifice" | "gas_valve" | "gas_nozzle" | "gas_compressor" | "gas_turbine" => {
                for pt in library::interfaces_of(c).iter().filter(|x| x.domain == Domain::Gas) {
                    member.insert((c.id, pt.name.clone()), Member::Flow);
                }
            }
            "gas_injector" | "gas_source" => {
                member.insert((c.id, "node".into()), Member::Flow);
            }
            "th_reaction" => {
                member.insert((c.id, "gas".into()), Member::Flow);
            }
            crate::electrochem::comps::CATALYST_BRICK => {
                member.insert((c.id, "gas".into()), Member::Flow);
                member.insert((c.id, "gas_out".into()), Member::Flow);
            }
            crate::electrochem::comps::FUEL_CELL => {
                if crate::electrochem::comps::iface_wired(project, c.id, "gas") {
                    member.insert((c.id, "gas".into()), Member::Flow);
                }
                if crate::electrochem::comps::iface_wired(project, c.id, "cathode") {
                    member.insert((c.id, "cathode".into()), Member::Flow);
                }
            }
            "gas_throttle" => {
                for interface in ["a", "b"] {
                    member.insert((c.id, interface.into()), Member::Flow);
                }
            }
            "gas_fuel_injector" => {
                if !p.choice("mode").starts_with("Direct") {
                    member.insert((c.id, "node".into()), Member::Flow);
                }
            }
            "gas_ecu" => {
                for interface in ["map", "lambda"] {
                    member.insert((c.id, interface.into()), Member::Sensor);
                }
            }
            "gas_mic" => {
                member.insert((c.id, "node".into()), Member::Mic);
            }
            _ => {}
        }
    }

    // ---------------------------------------------------------------- nodes
    let nets = GasNets::new(project);
    let mut node_of_net: Vec<Option<NodeRef>> = vec![None; nets.members.len()];
    let mut ambient: Option<usize> = None;
    let mut amb = |rt: &mut Runtime| -> usize {
        *ambient.get_or_insert_with(|| {
            let vi = rt.add_vol(
                "Ambient",
                "",
                1.0,
                su.p_amb,
                su.t_amb,
                y_air.clone(),
                Some((fixed(su.p_amb), fixed(su.t_amb))),
            );
            rt.vols[vi].report = false;
            vi
        })
    };
    let lbl = |m: &(u32, String)| project.comp(m.0).map(|c| format!("{}:{}", c.name, m.1)).unwrap_or_default();
    for (ni, mem) in nets.members.iter().enumerate() {
        let roles: Vec<(&(u32, String), Member)> = mem.iter().filter_map(|m| member.get(m).map(|r| (m, *r))).collect();
        let mut vols: Vec<usize> =
            roles.iter().filter_map(|(_, r)| if let Member::Vol(v) = r { Some(*v) } else { None }).collect();
        vols.dedup();
        vols.sort();
        vols.dedup();
        let ends: Vec<(usize, usize)> =
            roles.iter().filter_map(|(_, r)| if let Member::End(p, e) = r { Some((*p, *e)) } else { None }).collect();
        let flows = roles.iter().filter(|(_, r)| *r == Member::Flow).count();
        let node = if vols.len() > 1 {
            return Err(format!(
                "{}: two volumes are wired together directly: connect volumes through a pipe, orifice or valve",
                roles.iter().map(|r| lbl(r.0)).collect::<Vec<_>>().join(", ")
            ));
        } else if let Some(&v) = vols.first() {
            if cfd_inlet_vols.contains(&v) {
                // A CFD Gas Inlet is a one-way mass source into the lattice (the lattice solver
                // has no volumetric mass sink). Couple attached pipe ends through a one-way check
                // valve (Benson characteristic BC) so reverse flow when p_pipe < p_cfd closes
                // cleanly with zero mass and enthalpy transfer instead of creating phantom gas.
                for &(p, e) in &ends {
                    let a_end = rt.pipes[p].af[if e == 0 { 0 } else { rt.pipes[p].n }];
                    rt.pipes[p].ends[e] = End::Flow;
                    let fi = rt.add_flow(
                        &format!("{} check", rt.vols[v].comp),
                        NodeRef::End(p, e),
                        Some(NodeRef::Vol(v)),
                        1.0,
                        FlowKind::Valve { area: a_end, f: fixed(1.0), cam: None, check: true },
                    );
                    rt.flows[fi].report = false;
                }
            } else {
                for (p, e) in &ends {
                    rt.pipes[*p].ends[*e] = End::Vol(v);
                }
            }
            Some(NodeRef::Vol(v))
        } else if ends.is_empty() {
            if flows == 0 {
                None
            } else if flows == 1 {
                Some(NodeRef::Vol(amb(&mut rt)))
            } else {
                let vi = rt.add_vol(&format!("Junction{}", ni + 1), "", 1e-4, su.p_amb, su.t_amb, y_air.clone(), None);
                rt.vols[vi].junction = true;
                rt.vols[vi].report = false;
                cx.log.push(format!(
                    "gas: {} are wired without a pipe or volume between them: a 0.1 L junction volume was added",
                    roles.iter().map(|r| lbl(r.0)).collect::<Vec<_>>().join(", ")
                ));
                Some(NodeRef::Vol(vi))
            }
        } else if ends.len() == 1 && flows == 0 {
            None
        } else if ends.len() == 1 {
            rt.pipes[ends[0].0].ends[ends[0].1] = End::Flow;
            Some(NodeRef::End(ends[0].0, ends[0].1))
        } else if ends.len() == 2 && flows == 0 && {
            // equal areas: joined directly (exact Riemann coupling); an area jump becomes a lumped
            // junction (pressure continuity, conserved mass and energy flow)
            let ar = |(p, e): (usize, usize)| rt.pipes[p].af[if e == 0 { 0 } else { rt.pipes[p].n }];
            let (a1, a2) = (ar(ends[0]), ar(ends[1]));
            a1.max(a2) / a1.min(a2) < 1.05
        } {
            let (a, b) = (ends[0], ends[1]);
            rt.pipes[a.0].ends[a.1] = End::Pipe(b.0, b.1);
            rt.pipes[b.0].ends[b.1] = End::Pipe(a.0, a.1);
            None
        } else {
            // junction volume: half of the adjacent end cells
            let mut v = 0.0;
            let (mut pr, mut tt) = (0.0, 0.0);
            let mut y = vec![0.0; mech.n()];
            for (p, e) in &ends {
                let pp = &rt.pipes[*p];
                let c = if *e == 0 { 0 } else { pp.n - 1 };
                v += 0.5 * pp.ac[c] * pp.dx;
                pr += pp.prim[c].p / ends.len() as f64;
                tt += pp.prim[c].t / ends.len() as f64;
                for k in 0..mech.n() {
                    y[k] += pp.y[c * mech.n() + k] / ends.len() as f64;
                }
            }
            let name = mem.first().and_then(|m| project.comp(m.0)).map(|c| c.name.clone()).unwrap_or_default();
            let vi = rt.add_vol(&format!("{name} junction"), "", v, pr, tt, y, None);
            rt.vols[vi].junction = true;
            rt.vols[vi].report = false;
            for (p, e) in &ends {
                rt.pipes[*p].ends[*e] = End::Vol(vi);
            }
            Some(NodeRef::Vol(vi))
        };
        node_of_net[ni] = node;
    }
    let node = |rt: &mut Runtime, comp: u32, interface: &str, amb: &mut dyn FnMut(&mut Runtime) -> usize| -> NodeRef {
        match nets.net_of.get(&(comp, interface.to_string())).and_then(|n| node_of_net[*n]) {
            Some(n) => n,
            None => NodeRef::Vol(amb(rt)),
        }
    };

    // ---------------------------------------------------------------- shafts
    let gs = cx.ground_shaft_id();
    let mut shaft_idx: HashMap<(i32, i32), usize> = HashMap::new();
    // `housing`: the interface whose body takes the reaction of the shaft torque (engine block, casing), with the axis
    let mut shaft_of = |rt: &mut Runtime,
                        cx: &mut Ctx,
                        comp: u32,
                        interface: &str,
                        rpm: f64,
                        housing: Option<(&str, [f64; 3])>|
     -> Result<usize, String> {
        if let Some(&sid) = shaft_interfaces.get(&(comp, interface.to_string()))
            && Some(sid) != gs
        {
            let g = match housing {
                Some((hp, axis)) => cx.reaction_shaft(comp, hp, axis)?,
                None => cx.ground_shaft()?,
            };
            if let Some(i) = shaft_idx.get(&(sid, g)) {
                return Ok(*i);
            }
            let item = cx.sim.shaft_couple_add(12, sid, g, -1, &[], -1, -1)?;
            let mut s = cx.sim.shaft_get(sid);
            let housing_sid = (Some(g) != cx.ground_shaft_id()).then_some(g);
            if let Some(h) = housing_sid {
                let sh = cx.sim.shaft_get(h);
                for k in 0..3 {
                    s[k] -= sh[k];
                }
            }
            rt.shafts.push(Shaft {
                th0: s[0],
                w0: s[1],
                a0: 0.0,
                t_int: 0.0,
                chrono: Some((sid, item)),
                housing: housing_sid,
            });
            shaft_idx.insert((sid, g), rt.shafts.len() - 1);
            return Ok(rt.shafts.len() - 1);
        }
        rt.shafts.push(Shaft { th0: 0.0, w0: rpm * PI / 30.0, a0: 0.0, t_int: 0.0, chrono: None, housing: None });
        Ok(rt.shafts.len() - 1)
    };

    // ---------------------------------------------------------------- pass 2: flow elements, cylinders, mics
    let mut sources = vec![];
    let mut mic_defs = vec![];
    let mut vent_links: Vec<(u32, usize)> = vec![];
    let mut fc_gas_links: Vec<(u32, usize, bool)> = vec![];
    for c in &comps {
        let p = P { comp: c, project, case };
        let name = c.name.clone();
        let ctx = |e: String| format!("{name}: {e}");
        match c.kind.as_str() {
            "gas_orifice" => {
                let op = gp::GasOrificeParams::try_read(&p)?;
                let (a, b) = (node(&mut rt, c.id, "a", &mut amb), node(&mut rt, c.id, "b", &mut amb));
                rt.add_flow(
                    &name,
                    a,
                    Some(b),
                    op.cd,
                    FlowKind::Orifice { area: 0.25 * PI * op.d * op.d, open: op.open },
                );
            }
            "gas_valve" => {
                let vp = gp::GasValveParams::try_read(&p)?;
                let (a, b) = (node(&mut rt, c.id, "a", &mut amb), node(&mut rt, c.id, "b", &mut amb));
                let (f, cam) = if vp.control.starts_with("Crank") {
                    (vp.cam, Some((shaft_of(&mut rt, cx, c.id, "crank", 0.0, None)?, vp.period)))
                } else {
                    (vp.f, None)
                };
                rt.add_flow(
                    &name,
                    a,
                    Some(b),
                    vp.cd,
                    FlowKind::Valve { area: 0.25 * PI * vp.d * vp.d, f, cam, check: vp.check },
                );
            }
            super::nozzle::KIND if p.choice("model") != super::nozzle::MODEL_Q1D => {
                let a = node(&mut rt, c.id, "in", &mut amb);
                let b = node(&mut rt, c.id, "out", &mut amb);
                let (NodeRef::Vol(va), NodeRef::Vol(vb)) = (a, b) else {
                    return Err(ctx("wire 'in' to the chamber (Combustor or Volume) and 'out' to an Ambient or Volume (the back pressure)".into()));
                };
                let wall = super::nozzle::contour_of(&p)?;
                let y0 = composition(&p, &mech, &ox)?;
                let sp = super::nozzle_fv::Spec {
                    dim3: p.choice("model") == super::nozzle::MODEL_3D,
                    n_ax: p.int("n_ax")?.max(20) as usize,
                    n_rad: p.int("n_rad")?.max(4) as usize,
                    n_theta: p.int("n_theta")?.max(8) as usize,
                    cfl: p.num("cfl")?,
                    chem: p.choice("chem"),
                    n_chem: p.int("n_chem")?.max(1) as usize,
                    init_steady: p.choice("init") == super::nozzle::INIT_STEADY,
                    dir: p.vec3("dir")?,
                    pos: p.vec3("pos")?,
                    side: p.vec3("side")?,
                    asym: p.num("pb_asym")?,
                    p0: p.num("p0")?,
                    t0: p.num("T0")?,
                    y0: y0.clone(),
                    field_every: p.int("field_every")?.max(1) as usize,
                    steady: p.boolean("steady"),
                    kinetic: p.boolean("kinetic"),
                    opts: super::nozzle::Opts {
                        n: p.int("n_steady").unwrap_or(200).max(10) as usize,
                        n_kin: p.int("n_kin").unwrap_or(200).max(4) as usize,
                        m_freeze: p.num("m_freeze").unwrap_or(1.1).max(1.0),
                    },
                    ext: if p.choice("domain") == super::nozzle::DOMAIN_EXT {
                        let re = wall.r[wall.r.len() - 1];
                        Some(super::nozzle_fv::grid::Ext {
                            nx: p.int("ext_nx")?.max(2) as usize,
                            nr: p.int("ext_nr")?.max(1) as usize,
                            len: p.num("ext_len")?.max(0.5) * re,
                            rad: p.num("ext_rad")?.max(1.1) * re,
                        })
                    } else {
                        None
                    },
                    v_amb: p.vec3("v_amb")?,
                    double_flux: p.choice("contact") == super::nozzle::CONTACT_DF,
                };
                if sp.chem != super::nozzle::CHEM_FROZEN
                    && sp.chem != super::nozzle::CHEM_EQ
                    && !super::cantera::available()
                {
                    cx.log.push(format!("{name}: the finite-rate kinetics are native; Cantera is not linked, so they are not checked against it"));
                }
                let ch = super::nozzle::Chamber { p0: rt.vols[va].p, t0: rt.vols[va].t, y0: rt.vols[va].y.clone() };
                let amb0 =
                    super::nozzle_fv::AmbientState { p: rt.vols[vb].p, t: rt.vols[vb].t, y: rt.vols[vb].y.clone() };
                let mut fv = super::nozzle_fv::FvRt::new(
                    &name,
                    wall,
                    &sp,
                    rt.mech.clone(),
                    rt.report_species.clone(),
                    &ch,
                    &amb0,
                    &mut cx.log,
                )?;
                fv.dump_case = case;
                fv.vol_in = va;
                fv.vol_out = vb;
                fv.flow_in = rt.add_flow(&name, a, None, 1.0, FlowKind::Source { q: FnSpec::Const { v: 0.0 } });
                fv.flow_out = rt.add_flow(
                    &name,
                    b,
                    None,
                    1.0,
                    FlowKind::Injector { flow: FnSpec::Const { v: 0.0 }, y: y0, h: 0.0, total: 0.0 },
                );
                rt.flows[fv.flow_in].report = false;
                rt.flows[fv.flow_out].report = false;
                // force and moment on the body wired to 'mount', in its frame (they turn with the body)
                if let Some(bid) =
                    mech_interfaces.get(&(c.id, "mount".to_string())).and_then(|f| f.body_id()).filter(|b| *b >= 0)
                {
                    let mut fid = [0i32; 6];
                    for (k, slot) in fid.iter_mut().enumerate() {
                        let f = cx.sim.function(0, &[0.0])?;
                        let mut e = [0.0; 3];
                        e[k % 3] = 1.0;
                        cx.sim.body_load(bid, k >= 3, [0.0; 3], e, true, f)?;
                        *slot = f;
                    }
                    fv.body = Some((bid, fid));
                    fv.viz.body = Some(bid);
                }
                fvs.push(fv);
            }
            "gas_nozzle" => {
                let np = gp::GasNozzleParams::try_read(&p)?;
                let (a, b) = (node(&mut rt, c.id, "in", &mut amb), node(&mut rt, c.id, "out", &mut amb));
                if np.a_t <= 0.0 || np.a_e < np.a_t {
                    return Err(ctx(
                        "the throat area must be positive and the exit area at least the throat area".into()
                    ));
                }
                let body = match mech_interfaces.get(&(c.id, "mount".to_string())).and_then(|f| f.body_id()) {
                    Some(bid) if bid >= 0 => {
                        let d = np.dir;
                        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
                        let f = cx.sim.function(0, &[0.0])?;
                        cx.sim.body_load(bid, false, [0.0; 3], [d[0] / l, d[1] / l, d[2] / l], true, f)?;
                        Some((bid, f))
                    }
                    _ => None,
                };
                rt.add_flow(
                    &name,
                    a,
                    Some(b),
                    np.cd,
                    FlowKind::Nozzle { at: np.a_t, ae: np.a_e, thrust: 0.0, t_int: 0.0, body, ue: 0.0, me: 0.0 },
                );
            }
            "gas_compressor" => {
                let cp = gp::GasCompressorParams::try_read(&p)?;
                let (a, b) = (node(&mut rt, c.id, "in", &mut amb), node(&mut rt, c.id, "out", &mut amb));
                let si = shaft_of(&mut rt, cx, c.id, "shaft", cp.rpm, Some(("housing", cp.housing_axis)))?;
                rt.add_flow(
                    &name,
                    a,
                    Some(b),
                    1.0,
                    FlowKind::Compressor {
                        r_tip: cp.r_tip,
                        area: cp.area,
                        len: cp.len.max(1e-3),
                        psi0: cp.psi0,
                        hh: cp.h,
                        w: cp.w.max(1e-3),
                        eta_max: cp.eta_max.clamp(1e-3, 1.0),
                        phi_opt: cp.phi_opt,
                        phi_w: cp.phi_w.max(1e-3),
                        shaft: si,
                        off: 0,
                        eta: 0.0,
                        pr: 1.0,
                        power: 0.0,
                        power_int: 0.0,
                        power_mean: 0.0,
                        phi: 0.0,
                        diag: Default::default(),
                    },
                );
            }
            "gas_turbine" => {
                let tp = gp::GasTurbineParams::try_read(&p)?;
                let (a, b) = (node(&mut rt, c.id, "in", &mut amb), node(&mut rt, c.id, "out", &mut amb));
                let si = shaft_of(&mut rt, cx, c.id, "shaft", tp.rpm, Some(("housing", tp.housing_axis)))?;
                rt.add_flow(
                    &name,
                    a,
                    Some(b),
                    tp.cd,
                    FlowKind::Turbine {
                        area: tp.area,
                        r_tip: tp.r_tip,
                        eta_max: tp.eta_max.clamp(1e-3, 1.0),
                        bsr_opt: tp.bsr_opt.max(1e-3),
                        shaft: si,
                        eta_mech: tp.eta_mech.clamp(0.0, 1.0),
                        c_drag: tp.c_drag.max(0.0),
                        eta: 0.0,
                        pr: 1.0,
                        power: 0.0,
                        power_int: 0.0,
                        power_mean: 0.0,
                        diag: Default::default(),
                    },
                );
            }
            "gas_injector" => {
                let ip = gp::GasInjectorParams::try_read(&p)?;
                let a = node(&mut rt, c.id, "node", &mut amb);
                let y = mech.y_of_x(&ip.species).map_err(ctx)?;
                let h = mech.mix(&y).h(ip.t);
                if rt.fuel_y.is_none() && (0..mech.n()).any(|k| y[k] > 0.0 && mech.is_fuel(k)) {
                    rt.fuel_y = Some(y.clone());
                }
                rt.add_flow(&name, a, None, 1.0, FlowKind::Injector { flow: ip.flow, y, h, total: 0.0 });
            }
            "th_reaction" => {
                let vent_yield = p.num("vent_gas_yield").unwrap_or(0.0);
                if vent_yield > 0.0 {
                    let a = node(&mut rt, c.id, "gas", &mut amb);
                    let y = mech.y_of_x(&p.text("vent_species")).map_err(ctx)?;
                    let h = mech.mix(&y).h(su.t_amb);
                    let fi = rt.add_flow(
                        &format!("{name} vent"),
                        a,
                        None,
                        1.0,
                        FlowKind::Injector { flow: FnSpec::Const { v: 0.0 }, y, h, total: 0.0 },
                    );
                    rt.flows[fi].report = false;
                    vent_links.push((c.id, fi));
                }
            }
            crate::electrochem::comps::CATALYST_BRICK => {
                let spec = crate::electrochem::comps::build_live_catalyst_spec(&p).map_err(ctx)?;
                let a = node(&mut rt, c.id, "gas", &mut amb);
                let b = node(&mut rt, c.id, "gas_out", &mut amb);
                let doc = spec.has_doc.then(|| {
                    crate::electrochem::aftertreatment::CatalystBrick::new(
                        spec.geom.clone(),
                        crate::electrochem::aftertreatment::CatalystKind::Doc(Default::default()),
                        spec.n_cells,
                        spec.t_init_k,
                    )
                });
                let scr = spec.has_scr.then(|| {
                    crate::electrochem::aftertreatment::CatalystBrick::new(
                        spec.geom.clone(),
                        crate::electrochem::aftertreatment::CatalystKind::Scr(Default::default()),
                        spec.n_cells,
                        spec.t_init_k,
                    )
                });
                let dpf = spec
                    .dpf
                    .map(|(dcfg, soot)| crate::electrochem::aftertreatment::WallFlowDpf::new(dcfg, soot, spec.t_init_k));
                let a_open = (spec.geom.frontal_area_m2 * spec.geom.void_fraction).max(1e-6);
                let y_init: Vec<f64> = match a {
                    NodeRef::Vol(vi) => rt.vols[vi].y.clone(),
                    NodeRef::End(pi, e) => {
                        let cell = if e == 0 { 0 } else { rt.pipes[pi].n - 1 };
                        rt.pipes[pi].y[cell * mech.n()..(cell + 1) * mech.n()].to_vec()
                    }
                };
                let h_init = mech.mix(&y_init).h(spec.t_init_k);
                let cat = LiveCatalyst {
                    doc,
                    scr,
                    dpf,
                    i_co: mech.index("CO"),
                    i_co2: mech.index("CO2"),
                    i_o2: mech.index("O2"),
                    i_no: mech.index("NO"),
                    i_no2: mech.index("NO2"),
                    i_nh3: mech.index("NH3"),
                    i_h2o: mech.index("H2O"),
                    i_n2: mech.index("N2"),
                    default_y_co: spec.default_y_co,
                    default_y_no: spec.default_y_no,
                    default_y_no2: spec.default_y_no2,
                    default_y_nh3: spec.default_y_nh3,
                    a_open,
                    y_out: y_init,
                    h_out: h_init,
                    t_out: spec.t_init_k,
                    t_solid: spec.t_init_k,
                    dp_pa: 0.0,
                    conv_co: 0.0,
                    conv_nox: 0.0,
                    y_co_out_ppm: spec.default_y_co * 1e6,
                    exotherm_w: 0.0,
                    q_mean: 0.0,
                    ha_mean: 0.0,
                    q_int: 0.0,
                    ha_int: 0.0,
                    m_tot_kg: 0.0,
                    exotherm_j: 0.0,
                    wall_heat_in_j: 0.0,
                };
                rt.add_flow(&name, a, Some(b), 1.0, FlowKind::Catalyst(Box::new(cat)));
            }
            crate::electrochem::comps::FUEL_CELL => {
                let cfg = crate::electrochem::comps::build_live_fuel_cell_config(&p).map_err(ctx)?;
                let is_we = cfg.tech == crate::electrochem::fuel_cell::FuelCellTech::Pemwe;
                if crate::electrochem::comps::iface_wired(project, c.id, "gas") {
                    let a = node(&mut rt, c.id, "gas", &mut amb);
                    let fi = rt.add_flow(
                        &format!("{name} anode"),
                        a,
                        None,
                        1.0,
                        FlowKind::FuelCellGas(LiveFuelCellGas {
                            comp_id: c.id,
                            is_anode: true,
                            is_electrolyzer: is_we,
                            mdot_h2: 0.0,
                            mdot_o2: 0.0,
                            mdot_h2o: 0.0,
                            t_stack: cfg.temp_k,
                            i_h2: mech.index("H2"),
                            i_o2: mech.index("O2"),
                            i_h2o: mech.index("H2O"),
                            total_h2: 0.0,
                        }),
                    );
                    rt.flows[fi].report = false;
                    fc_gas_links.push((c.id, fi, true));
                }
                if crate::electrochem::comps::iface_wired(project, c.id, "cathode") {
                    let b = node(&mut rt, c.id, "cathode", &mut amb);
                    let fi = rt.add_flow(
                        &format!("{name} cathode"),
                        b,
                        None,
                        1.0,
                        FlowKind::FuelCellGas(LiveFuelCellGas {
                            comp_id: c.id,
                            is_anode: false,
                            is_electrolyzer: is_we,
                            mdot_h2: 0.0,
                            mdot_o2: 0.0,
                            mdot_h2o: 0.0,
                            t_stack: cfg.temp_k,
                            i_h2: mech.index("H2"),
                            i_o2: mech.index("O2"),
                            i_h2o: mech.index("H2O"),
                            total_h2: 0.0,
                        }),
                    );
                    rt.flows[fi].report = false;
                    fc_gas_links.push((c.id, fi, false));
                }
            }
            "gas_source" => {
                let sp = gp::GasSourceParams::try_read(&p)?;
                let a = node(&mut rt, c.id, "node", &mut amb);
                let q = if project.study.kind == StudyKind::Frequency { FnSpec::Const { v: 0.0 } } else { sp.q };
                let fi = rt.add_flow(&name, a, None, 1.0, FlowKind::Source { q });
                sources.push((fi, sp.q_amp, sp.anechoic, sp.area));
            }
            "gas_duct" => {
                let Some(pi) = rt.pipes.iter().position(|x| x.comp == name) else { continue };
                // side interfaces count only when wired (an unwired feed is not an ambient supply)
                let side = |interface: &str| {
                    nets.net_of
                        .get(&(c.id, interface.to_string()))
                        .filter(|n| nets.members[**n].len() > 1)
                        .and_then(|n| node_of_net[*n])
                };
                let feed = side("feed");
                let exit = side("exit");
                let exit = exit.or_else(|| {
                    if p.num("exit_area").unwrap_or(0.0) > 0.0 { Some(NodeRef::Vol(amb(&mut rt))) } else { None }
                });
                if let Some(s) = rt.pipes[pi].side.as_mut() {
                    s.feed = feed;
                    s.exit = exit;
                }
            }
            "gas_cylinder" => {
                let vi = rt
                    .vols
                    .iter()
                    .position(|v| v.comp == name && v.tag.is_empty() && v.fixed.is_none())
                    .ok_or("cylinder volume")?;
                let (bore, stroke, cr) = (p.num("bore")?, p.num("stroke")?, p.num("cr")?);
                let area = 0.25 * PI * bore * bore;
                let four = p.choice("strokes") == "4-stroke";
                let period = if four { 720.0 } else { 360.0 };
                let phase = p.num("phase")?.to_radians();
                let piston =
                    mech_interfaces.get(&(c.id, "piston".to_string())).and_then(|f| f.body_id()).filter(|b| *b >= 0);
                let crank_wired = shaft_interfaces.get(&(c.id, "crank".to_string())).is_some_and(|s| Some(*s) != gs);
                let kin = match piston {
                    None => Kin::Crank(shaft_of(
                        &mut rt,
                        cx,
                        c.id,
                        "crank",
                        p.num("rpm")?,
                        Some(("housing", p.vec3("housing_axis")?)),
                    )?),
                    Some(body) => {
                        let block = mech_interfaces
                            .get(&(c.id, "housing".to_string()))
                            .and_then(|f| f.body_id())
                            .filter(|b| *b >= 0);
                        let ax = p.vec3("axis")?;
                        let l = (dot(ax, ax)).sqrt().max(1e-12);
                        let axis = [ax[0] / l, ax[1] / l, ax[2] / l];
                        let shaft =
                            if crank_wired { Some(shaft_of(&mut rt, cx, c.id, "crank", 0.0, None)?) } else { None };
                        let th0 = match shaft {
                            Some(si) => rt.shafts[si].th0 + phase,
                            None => p.num("theta0")?.to_radians(),
                        };
                        let bp = cx.sim.body_get(body);
                        let (bpos, bq) = ([bp[0], bp[1], bp[2]], [bp[3], bp[4], bp[5], bp[6]]);
                        let (gpos, gq) = match block {
                            Some(bk) => {
                                let s = cx.sim.body_get(bk);
                                ([s[0], s[1], s[2]], [s[3], s[4], s[5], s[6]])
                            }
                            None => ([0.0; 3], [1.0, 0.0, 0.0, 0.0]),
                        };
                        let s0 = dot([bpos[0] - gpos[0], bpos[1] - gpos[1], bpos[2] - gpos[2]], axis);
                        let tmp = Cyl::geometry_only(bore, stroke, p.num("rod")?);
                        let (x0, _) = tmp.kinematics(th0);
                        // body-frame directions of the loads (force on the piston away from the head)
                        let inv = |q: [f64; 4]| [q[0], -q[1], -q[2], -q[3]];
                        // `axis` is absolute at the start; it turns with the block afterwards (the step rotates the
                        // stored axis by the block's current orientation), so the block-frame axis is kept
                        let axis_blk = quat_rot(inv(gq), axis);
                        let dp = quat_rot(inv(bq), [-axis[0], -axis[1], -axis[2]]);
                        let fp = cx.sim.function(0, &[0.0])?;
                        cx.sim.body_load(body, false, [0.0; 3], dp, true, fp)?;
                        let fb = match block {
                            Some(bk) => {
                                let f = cx.sim.function(0, &[0.0])?;
                                // the reaction is collinear with the piston force: it acts on the line of the bore (through the
                                // piston body, along the axis), whose point in the block frame gives the moment about the block
                                let bore_pt =
                                    quat_rot(inv(gq), [bpos[0] - gpos[0], bpos[1] - gpos[1], bpos[2] - gpos[2]]);
                                cx.sim.body_load(bk, false, bore_pt, axis_blk, true, f)?;
                                f
                            }
                            None => -1,
                        };
                        Kin::Piston {
                            body,
                            block,
                            axis: axis_blk,
                            s_tdc: s0 + x0,
                            s0,
                            v0: 0.0,
                            a0: 0.0,
                            f_int: 0.0,
                            fns: (fp, fb),
                            shaft,
                            th_prev: th0,
                            w_est: 0.0,
                        }
                    }
                };
                let valve = |pre: &str| -> Result<CylValveDef, String> {
                    Ok(CylValveDef {
                        open: p.num(&format!("{pre}_open"))?,
                        close: p.num(&format!("{pre}_close"))?,
                        lift: p.num(&format!("{pre}_lift"))?,
                        d: p.num(&format!("{pre}_d"))?,
                        n: p.num(&format!("{pre}_n"))?,
                    })
                };
                let comb = match p.choice("comb").as_str() {
                    s if s.starts_with("Wiebe") => Comb::Wiebe {
                        soc: p.num("soc")?,
                        dur: p.num("dur")?.max(1.0),
                        a: p.num("wiebe_a")?,
                        m: p.num("wiebe_m")?,
                        eta: p.num("eta_c")?.clamp(0.0, 1.0),
                    },
                    s if s.starts_with("Spark") => Comb::Spark {
                        dur0: p.num("burn_dur")?.max(1.0),
                        a: p.num("wiebe_a")?,
                        m: p.num("wiebe_m")?,
                        eta: p.num("eta_c")?.clamp(0.0, 1.0),
                    },
                    s if s.starts_with("Detailed") => Comb::Kinetics(ChemKind::Detailed),
                    s if s.starts_with("Global") => Comb::Kinetics(ChemKind::OneStep { scale: 1.0, ea: None }),
                    _ => Comb::Motored,
                };
                if let Comb::Kinetics(k) = comb {
                    rt.vols[vi].chem = k;
                }
                rt.vols[vi].cyl = Some(rt.cyls.len());
                let di = if p.choice("fueling") == "Direct injection" {
                    let y = mech.y_of_x(&p.text("inj_fuel")).map_err(ctx)?;
                    let h = mech.mix(&y).h(p.num("inj_T")?);
                    if rt.fuel_y.is_none() {
                        rt.fuel_y = Some(y.clone());
                    }
                    Some((y, p.num("inj_mass")?, p.num("soi")?, p.num("inj_dur")?.max(0.1), h))
                } else {
                    None
                };
                let ht = match p.choice("ht").as_str() {
                    "Woschni" => 1,
                    "Hohenberg" => 2,
                    _ => 0,
                };
                let mut cy = Cyl::geometry_only(bore, stroke, p.num("rod")?);
                cy.comp = name.clone();
                cy.vol = vi;
                cy.area = area;
                cy.vc = area * stroke / (cr - 1.0);
                cy.period = period;
                cy.phase = phase;
                cy.kin = kin;
                cy.p_cc = p.num("p_cc")?;
                cy.valves = [valve("iv")?, valve("ev")?];
                cy.comb = comb;
                cy.di = di;
                cy.ht = (ht, p.num("T_wall")?, p.num("ht_mult")?);
                cy.friction = p.choice("friction").starts_with("Chen").then(|| p.num("fric_mult")).transpose()?;
                let ci = rt.cyls.len();
                rt.cyls.push(cy);
                // initial angle, speed, volume and cycle angle
                let (th, w) = match &rt.cyls[ci].kin {
                    Kin::Crank(si) => (rt.shafts[*si].th0 + phase, rt.shafts[*si].w0),
                    Kin::Piston { shaft: Some(si), th_prev, .. } => (*th_prev, rt.shafts[*si].w0),
                    Kin::Piston { shaft: None, th_prev, w_est, .. } => (*th_prev, *w_est),
                };
                let (x, _) = rt.cyls[ci].kinematics(th);
                rt.cyls[ci].theta = th;
                rt.cyls[ci].omega = w;
                rt.cyls[ci].phi_prev = rt.cyls[ci].cycle_deg(th);
                rt.cyls[ci].x = x;
                let v = rt.cyls[ci].vc + area * x;
                let vol = &mut rt.vols[vi];
                let scale = v / vol.v;
                vol.v = v;
                // keep the initial pressure and temperature: scale the mass
                let o = vol.off;
                for k in 0..rt.ns + 1 {
                    rt.x[o + k] *= scale;
                }
                let ia = node(&mut rt, c.id, "intake", &mut amb);
                let ie = node(&mut rt, c.id, "exhaust", &mut amb);
                let cd = [p.num("iv_cd")?, p.num("ev_cd")?];
                rt.add_flow(&name, NodeRef::Vol(vi), Some(ia), cd[0], FlowKind::CylValve { cyl: ci, which: 0 });
                rt.add_flow(&name, NodeRef::Vol(vi), Some(ie), cd[1], FlowKind::CylValve { cyl: ci, which: 1 });
            }
            "gas_rotary_rotor" => {
                let find_ch = |tag: &str| {
                    rt.vols
                        .iter()
                        .position(|v| v.comp == name && v.tag == tag && v.fixed.is_none())
                        .ok_or_else(|| format!("{name}: chamber volume {tag} missing"))
                };
                let vols = [find_ch("ch1")?, find_ch("ch2")?, find_ch("ch3")?];
                let (e, r_gen, width, rc) = (p.num("e")?, p.num("r_gen")?, p.num("width")?, p.num("rc")?);
                let geom = RotaryGeom::new(e, r_gen, width, rc);
                let phase = p.num("phase_deg")?.to_radians();
                let shaft =
                    shaft_of(&mut rt, cx, c.id, "shaft", p.num("rpm")?, Some(("housing", p.vec3("housing_axis")?)))?;
                let (a_in, cd_in, a_ex, cd_ex) = (
                    p.num("a_in")?.max(0.0),
                    p.num("cd_in")?.max(0.0),
                    p.num("a_ex")?.max(0.0),
                    p.num("cd_ex")?.max(0.0),
                );
                let ports = match p.choice("port_type").as_str() {
                    s if s.starts_with("Peripheral") => {
                        [PortDef::peripheral_intake(a_in, cd_in), PortDef::peripheral_exhaust(a_ex, cd_ex)]
                    }
                    s if s.starts_with("Side") => {
                        [PortDef::side_intake(a_in, cd_in), PortDef::side_exhaust(a_ex, cd_ex)]
                    }
                    _ => [
                        PortDef {
                            open: p.num("in_open")?,
                            close: p.num("in_close")?,
                            area: a_in,
                            cd: cd_in,
                            ramp: 30.0,
                        },
                        PortDef {
                            open: p.num("ex_open")?,
                            close: p.num("ex_close")?,
                            area: a_ex,
                            cd: cd_ex,
                            ramp: 30.0,
                        },
                    ],
                };
                let comb = match p.choice("comb").as_str() {
                    s if s.starts_with("Wiebe") => Comb::Wiebe {
                        soc: p.num("soc")?,
                        dur: p.num("burn_dur")?.max(1.0),
                        a: p.num("wiebe_a")?,
                        m: p.num("wiebe_m")?,
                        eta: p.num("eta_c")?.clamp(0.0, 1.0),
                    },
                    s if s.starts_with("Spark") => Comb::Spark {
                        dur0: p.num("burn_dur")?.max(1.0),
                        a: p.num("wiebe_a")?,
                        m: p.num("wiebe_m")?,
                        eta: p.num("eta_c")?.clamp(0.0, 1.0),
                    },
                    _ => Comb::Motored,
                };
                let ht_model = if p.choice("ht") == "Adiabatic" { 0 } else { 1 };
                let ht = (ht_model, p.num("t_wall")?, p.num("ht_mult")?);
                let fmep_c = [p.num("fmep_c0")?, p.num("fmep_cp")?, p.num("fmep_c1")?, p.num("fmep_c2")?];
                let th = rt.shafts[shaft].th0;
                let w = rt.shafts[shaft].w0;
                let a0 = RotaryRotor::cycle_deg_1080(th + phase);
                let a1 = RotaryRotor::cycle_deg_1080(th + phase + 2.0 * PI);
                let a2 = RotaryRotor::cycle_deg_1080(th + phase + 4.0 * PI);
                let ch =
                    [RotaryChamber::new(vols[0], a0), RotaryChamber::new(vols[1], a1), RotaryChamber::new(vols[2], a2)];
                for (vi, &alpha) in vols.iter().zip([a0, a1, a2].iter()) {
                    let (v, _) = geom.vol_dv(alpha.to_radians());
                    let vol = &mut rt.vols[*vi];
                    let scale = v / vol.v;
                    vol.v = v;
                    let o = vol.off;
                    for k in 0..rt.ns + 1 {
                        rt.x[o + k] *= scale;
                    }
                }
                let ri = rt.rotors.len();
                rt.rotors.push(RotaryRotor {
                    comp: name.clone(),
                    geom,
                    vols,
                    phase,
                    shaft,
                    p_cc: p.num("p_cc")?,
                    ports,
                    apex_area: p.num("apex_clearance")?.max(0.0) * width,
                    apex_cd: 0.65,
                    comb,
                    spark_split_deg: p.num("spark_split_deg")?,
                    lead_frac: p.num("lead_frac")?.clamp(0.0, 1.0),
                    ht,
                    fmep_c,
                    theta: th,
                    omega: w,
                    phi_prev: RotaryRotor::cycle_deg_360(th + phase),
                    t_ind: 0.0,
                    t_fric: 0.0,
                    t_net: 0.0,
                    q_wall_total: 0.0,
                    ha_total: 0.0,
                    blowby_flow: 0.0,
                    g_blowby: [0.0; 3],
                    ch,
                    spark: None,
                    last: None,
                });
                let ia = node(&mut rt, c.id, "intake", &mut amb);
                let ie = node(&mut rt, c.id, "exhaust", &mut amb);
                rt.add_flow(
                    &name,
                    NodeRef::Vol(vols[0]),
                    Some(ia),
                    1.0,
                    FlowKind::RotaryPort { rotor: ri, which: 0, g_ch: [0.0; 3] },
                );
                rt.add_flow(
                    &name,
                    NodeRef::Vol(vols[0]),
                    Some(ie),
                    1.0,
                    FlowKind::RotaryPort { rotor: ri, which: 1, g_ch: [0.0; 3] },
                );
            }
            "gas_mic" => {
                let mp = gp::GasMicParams::try_read(&p)?;
                mic_defs.push((name.clone(), c.id, mp.r, mp.half_space));
                let net = nets.net_of.get(&(c.id, "node".to_string())).copied();
                let ends: Vec<(usize, usize)> = net
                    .map(|n| {
                        nets.members[n]
                            .iter()
                            .filter_map(|m| {
                                if let Some(Member::End(pi, e)) = member.get(m) { Some((*pi, *e)) } else { None }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if ends.is_empty() {
                    return Err(ctx(
                        "wire the microphone to the node of an open pipe end (tail pipe and Ambient)".into()
                    ));
                }
                let mix = mech.mix(&y_air);
                rt.mics.push(MicRt {
                    comp: name.clone(),
                    ends,
                    r: mp.r.max(1e-3),
                    half: mp.half_space,
                    rho0: su.p_amb / (mix.r * su.t_amb),
                    c0: mix.sound(su.t_amb),
                    t_start: mp.t_start,
                    hist: vec![],
                    p: 0.0,
                    q: 0.0,
                    p_hist: vec![],
                });
            }
            _ => {}
        }
    }
    // ---------------------------------------------------------------- pass 3: engine control
    let sig = GasNets::of(project, Domain::Signal);
    // the component (id) of `kind` whose `interface` shares the signal net of (id, interface)
    let peers = |id: u32, interface: &str, kind: &str, peer_interface: &str| -> Vec<u32> {
        sig.net_of
            .get(&(id, interface.to_string()))
            .map(|n| {
                sig.members[*n]
                    .iter()
                    .filter(|m| m.1 == peer_interface && project.comp(m.0).is_some_and(|c| c.kind == kind))
                    .map(|m| m.0)
                    .collect()
            })
            .unwrap_or_default()
    };
    let cyl_index =
        |rt: &Runtime, id: u32| project.comp(id).and_then(|c| rt.cyls.iter().position(|y| y.comp == c.name));
    let rotor_index =
        |rt: &Runtime, id: u32| project.comp(id).and_then(|c| rt.rotors.iter().position(|r| r.comp == c.name));
    // a sensor reads its node, or the pipe end it is wired to
    let sensor =
        |rt: &mut Runtime, amb: &mut dyn FnMut(&mut Runtime) -> usize, id: u32, interface: &str| -> Option<NodeRef> {
            let n = *nets.net_of.get(&(id, interface.to_string()))?;
            if nets.members[n].len() < 2 {
                return None;
            }
            node_of_net[n]
                .or_else(|| {
                    nets.members[n].iter().find_map(|m| {
                        if let Some(Member::End(pi, e)) = member.get(m) { Some(NodeRef::End(*pi, *e)) } else { None }
                    })
                })
                .or_else(|| Some(NodeRef::Vol(amb(rt))))
        };
    let mut flow_of: HashMap<u32, usize> = HashMap::new();
    for c in &comps {
        let p = P { comp: c, project, case };
        let name = c.name.clone();
        let ctx = |e: String| format!("{name}: {e}");
        match c.kind.as_str() {
            "gas_throttle" => {
                let tp = gp::GasThrottleParams::try_read(&p)?;
                let a = node(&mut rt, c.id, "a", &mut amb);
                let b = node(&mut rt, c.id, "b", &mut amb);
                let pos = (tp.control == super::defs::THROTTLE_CTRL[0]).then_some(tp.pos);
                let f0 = pos.as_ref().map(|f| f.eval(0.0) / 100.0).unwrap_or(0.05).clamp(0.0, 1.0);
                let th = super::engine::Throttle {
                    d: tp.d,
                    theta0: tp.theta0.clamp(0.0, 30.0),
                    bypass: tp.bypass.max(0.0),
                    pos,
                    tau: tp.tau.max(0.0),
                    cmd: f0,
                    frac: f0,
                };
                flow_of.insert(c.id, rt.add_flow(&name, a, Some(b), tp.cd, FlowKind::Throttle(th)));
            }
            "gas_fuel_injector" => {
                let fp = gp::GasFuelInjectorParams::try_read(&p)?;
                let direct = fp.mode.starts_with("Direct");
                let target = if let Some(ci) =
                    peers(c.id, "cyl", "gas_cylinder", "inj").first().and_then(|id| cyl_index(&rt, *id))
                {
                    EngineTarget::Cyl(ci)
                } else if let Some(ri) =
                    peers(c.id, "cyl", "gas_rotary_rotor", "inj").first().and_then(|id| rotor_index(&rt, *id))
                {
                    EngineTarget::Rotor(ri)
                } else {
                    return Err(ctx("wire 'cyl' to the 'inj' interface of an Engine Cylinder or Rotary Engine Rotor (its cycle times the injection)".into()));
                };
                let a = if direct {
                    match target {
                        EngineTarget::Cyl(ci) => NodeRef::Vol(rt.cyls[ci].vol),
                        EngineTarget::Rotor(ri) => NodeRef::Vol(rt.rotors[ri].vols[0]),
                    }
                } else {
                    node(&mut rt, c.id, "node", &mut amb)
                };
                let y = mech.y_of_x(&fp.species).map_err(ctx)?;
                let h = mech.mix(&y).h(fp.t);
                if rt.fuel_y.is_none() {
                    rt.fuel_y = Some(y.clone());
                }
                let inj = super::engine::Injector {
                    target,
                    y,
                    h,
                    rate: fp.rate.max(1e-9),
                    mass: fp.mass.max(0.0),
                    eoi: fp.eoi,
                    direct,
                    film_x: if direct { 0.0 } else { fp.film_x },
                    film_tau: if direct { 0.0 } else { fp.film_tau },
                    film: 0.0,
                    inj_rate: 0.0,
                    delivered: 0.0,
                    pulse: None,
                    armed: true,
                    latched: 0.0,
                    cut: false,
                    ecu: None,
                    ext: None,
                };
                flow_of.insert(c.id, rt.add_flow(&name, a, None, 1.0, FlowKind::FuelInj(inj)));
            }
            "gas_spark_plug" => {
                let sp = gp::GasSparkPlugParams::try_read(&p)?;
                if let Some(&cid) = peers(c.id, "cyl", "gas_cylinder", "spark").first() {
                    let ci =
                        cyl_index(&rt, cid).ok_or_else(|| ctx("its cylinder is not part of the gas network".into()))?;
                    let cc = project.comp(cid).unwrap();
                    let octane = P { comp: cc, project, case }.num("octane").unwrap_or(95.0);
                    if !matches!(rt.cyls[ci].comb, Comb::Spark { .. }) {
                        cx.log.push(format!("warning: {name}: cylinder {} does not use the 'Spark ignition' combustion model: the spark plug only reports its timing", cc.name));
                    }
                    rt.cyls[ci].spark = Some(super::engine::Spark {
                        advance: sp.advance,
                        delay_ms: sp.delay.max(0.0),
                        cut: false,
                        soc: None,
                        dur: 45.0,
                        since: 1e9,
                        misfires: 0,
                        knock: 0.0,
                        knock_last: 0.0,
                        knock_onset: None,
                        knock_onset_last: None,
                        octane,
                        ecu: None,
                        phi_charge: 0.0,
                    });
                } else if let Some(&rid) = peers(c.id, "cyl", "gas_rotary_rotor", "spark").first() {
                    let ri = rotor_index(&rt, rid)
                        .ok_or_else(|| ctx("its rotary rotor is not part of the gas network".into()))?;
                    let rc_comp = project.comp(rid).unwrap();
                    let octane = P { comp: rc_comp, project, case }.num("octane").unwrap_or(98.0);
                    if !matches!(rt.rotors[ri].comb, Comb::Spark { .. }) {
                        cx.log.push(format!("warning: {name}: rotor {} does not use the 'Spark ignition' combustion model: the spark plug only reports its timing", rc_comp.name));
                    }
                    rt.rotors[ri].spark = Some(super::engine::Spark {
                        advance: sp.advance,
                        delay_ms: sp.delay.max(0.0),
                        cut: false,
                        soc: None,
                        dur: 68.0,
                        since: 1e9,
                        misfires: 0,
                        knock: 0.0,
                        knock_last: 0.0,
                        knock_onset: None,
                        knock_onset_last: None,
                        octane,
                        ecu: None,
                        phi_charge: 0.0,
                    });
                } else {
                    return Err(ctx(
                        "wire 'cyl' to the 'spark' interface of an Engine Cylinder or Rotary Engine Rotor".into(),
                    ));
                }
            }
            _ => {}
        }
    }
    // Enforce strictly one-way flow into every CFD Gas Inlet boundary reservoir (`cfd_inlet`).
    // Because the LBM `SOURCE` operator only injects mass (m >= 0) and cannot extract mass from
    // the lattice, allowing reverse flow out of a fixed-pressure CFD inlet reservoir into the gas
    // network when p_net < p_cfd would inject uncompensated mass and enthalpy from nothing.
    // Closing the opening for reverse flow guarantees exact conservation across flow reversals:
    //   mdot_gas_to_cfd = mdot_cfd_in >= 0,   hdot_gas_to_cfd = hdot_cfd_in.
    if !cfd_inlet_vols.is_empty() {
        let n_flows = rt.flows.len();
        for fi in 0..n_flows {
            let (a, b) = (rt.flows[fi].a, rt.flows[fi].b);
            let a_inlet = matches!(a, NodeRef::Vol(v) if cfd_inlet_vols.contains(&v));
            let b_inlet = matches!(b, Some(NodeRef::Vol(v)) if cfd_inlet_vols.contains(&v));
            if !a_inlet && !b_inlet {
                continue;
            }
            if !rt.flows[fi].report && b_inlet && matches!(rt.flows[fi].kind, FlowKind::Valve { check: true, .. }) {
                continue;
            }
            let target_vi = match (a, b) {
                (_, Some(NodeRef::Vol(v))) if b_inlet => v,
                (NodeRef::Vol(v), _) => v,
                _ => continue,
            };
            enum InletFix {
                None,
                OrificeToValve { area: f64, open: FnSpec, swap: Option<NodeRef> },
                ValveCheck { swap: Option<NodeRef>, block: bool },
                Isolate,
            }
            let fix = match &rt.flows[fi].kind {
                FlowKind::Orifice { area, open } => InletFix::OrificeToValve {
                    area: *area,
                    open: open.clone(),
                    swap: if a_inlet && !b_inlet { b } else { None },
                },
                FlowKind::Valve { check, .. } => {
                    if b_inlet && !a_inlet {
                        InletFix::ValveCheck { swap: None, block: false }
                    } else if a_inlet && !b_inlet {
                        if *check {
                            InletFix::ValveCheck { swap: None, block: true }
                        } else {
                            InletFix::ValveCheck { swap: b, block: false }
                        }
                    } else {
                        InletFix::None
                    }
                }
                FlowKind::Nozzle { .. } if b_inlet && !a_inlet => InletFix::None,
                FlowKind::Injector { .. } | FlowKind::Source { .. } | FlowKind::FuelCellGas(_) => InletFix::None,
                FlowKind::Catalyst(_) if b_inlet && !a_inlet => InletFix::None,
                _ => InletFix::Isolate,
            };
            match fix {
                InletFix::None => {}
                InletFix::OrificeToValve { area, open, swap } => {
                    if let Some(other) = swap {
                        rt.flows[fi].a = other;
                        rt.flows[fi].b = Some(NodeRef::Vol(target_vi));
                    }
                    rt.flows[fi].kind = FlowKind::Valve { area, f: open, cam: None, check: true };
                }
                InletFix::ValveCheck { swap, block } => {
                    if let Some(other) = swap {
                        rt.flows[fi].a = other;
                        rt.flows[fi].b = Some(NodeRef::Vol(target_vi));
                    }
                    if let FlowKind::Valve { f, cam, check, .. } = &mut rt.flows[fi].kind {
                        if block {
                            *f = fixed(0.0);
                            *cam = None;
                        } else {
                            *check = true;
                        }
                    }
                }
                InletFix::Isolate => {
                    let v_in = &rt.vols[target_vi];
                    let (p0, t0, y0, nm) = (v_in.p, v_in.t, v_in.y.clone(), v_in.comp.clone());
                    let vj = rt.add_vol(&format!("{nm} check junction"), "", 1e-5, p0, t0, y0, None);
                    rt.vols[vj].junction = true;
                    rt.vols[vj].report = false;
                    if b_inlet {
                        rt.flows[fi].b = Some(NodeRef::Vol(vj));
                    }
                    if a_inlet {
                        rt.flows[fi].a = NodeRef::Vol(vj);
                    }
                    let chk = rt.add_flow(
                        &format!("{nm} check"),
                        NodeRef::Vol(vj),
                        Some(NodeRef::Vol(target_vi)),
                        1.0,
                        FlowKind::Valve { area: 1e-3, f: fixed(1.0), cam: None, check: true },
                    );
                    rt.flows[chk].report = false;
                }
            }
        }
    }
    // liquid injectors (hyd_injector) spraying into a cylinder: a fuel flow whose rate the hydraulics sets every step
    // (the signal nets of the gas network hold gas components only, so the wire is looked up in the connections)
    for c in project.components.iter().filter(|c| c.kind == "hyd_injector") {
        let p = P { comp: c, project, case };
        let name = c.name.clone();
        let ctx = |e: String| format!("{name}: {e}");
        let peer = project.connections.iter().find_map(|con| {
            let other = if con.a.comp == c.id && con.a.interface == "cyl" {
                &con.b
            } else if con.b.comp == c.id && con.b.interface == "cyl" {
                &con.a
            } else {
                return None;
            };
            (other.interface == "inj" && project.comp(other.comp).is_some_and(|x| x.kind == "gas_cylinder"))
                .then_some(other.comp)
        });
        let Some(cyl) = peer.and_then(|id| cyl_index(&rt, id)) else { continue };
        let y = mech.y_of_x(&p.text("species")).map_err(ctx)?;
        let h: f64 = mech.mix(&y).h(p.num("T_vap")?) - p.num("h_fg")? * 1e3;
        if rt.fuel_y.is_none() {
            rt.fuel_y = Some(y.clone());
        }
        let inj = super::engine::Injector {
            target: EngineTarget::Cyl(cyl),
            y,
            h,
            rate: 1e-9,
            mass: 0.0,
            eoi: 0.0,
            direct: true,
            film_x: 0.0,
            film_tau: 0.0,
            film: 0.0,
            inj_rate: 0.0,
            delivered: 0.0,
            pulse: None,
            armed: false,
            latched: 0.0,
            cut: false,
            ecu: None,
            ext: Some(0.0),
        };
        let vol = rt.cyls[cyl].vol;
        rt.add_flow(&c.name, NodeRef::Vol(vol), None, 1.0, FlowKind::FuelInj(inj));
    }
    for c in comps.iter().filter(|c| c.kind == "gas_ecu") {
        let p = P { comp: c, project, case };
        let name = c.name.clone();
        let ei = rt.ecus.len();
        let throttles: Vec<usize> =
            peers(c.id, "throttle", "gas_throttle", "cmd").iter().filter_map(|id| flow_of.get(id).copied()).collect();
        let injectors: Vec<usize> = peers(c.id, "injection", "gas_fuel_injector", "ecu")
            .iter()
            .filter_map(|id| flow_of.get(id).copied())
            .collect();
        let plugs: Vec<u32> = peers(c.id, "ignition", "gas_spark_plug", "ecu");
        let mut cyls: Vec<usize> = vec![];
        let mut rotors: Vec<usize> = vec![];
        for id in &plugs {
            if let Some(ci) = peers(*id, "cyl", "gas_cylinder", "spark").first().and_then(|cid| cyl_index(&rt, *cid)) {
                if let Some(sp) = rt.cyls[ci].spark.as_mut() {
                    sp.ecu = Some(ei);
                }
                cyls.push(ci);
            }
            if let Some(ri) =
                peers(*id, "cyl", "gas_rotary_rotor", "spark").first().and_then(|rid| rotor_index(&rt, *rid))
            {
                if let Some(sp) = rt.rotors[ri].spark.as_mut() {
                    sp.ecu = Some(ei);
                }
                rotors.push(ri);
            }
        }
        let mut fa_stoich = 0.0;
        for fi in &injectors {
            if let FlowKind::FuelInj(inj) = &mut rt.flows[*fi].kind {
                inj.ecu = Some(ei);
                match inj.target {
                    EngineTarget::Cyl(ci) => cyls.push(ci),
                    EngineTarget::Rotor(ri) => rotors.push(ri),
                }
                if rt.fuel_y.is_none() {
                    rt.fuel_y = Some(inj.y.clone());
                }
                if fa_stoich == 0.0 {
                    // stoichiometric mixture of this fuel with the oxidizer
                    let xf: String = inj
                        .y
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| **v > 0.0)
                        .map(|(k, v)| format!("{}:{}", mech.species[k].name, v / mech.species[k].w))
                        .collect::<Vec<_>>()
                        .join(", ");
                    if let Ok(y) = mech.fuel_air(&xf, &ox, 1.0) {
                        let yf: f64 = (0..mech.n()).filter(|k| mech.is_fuel(*k)).map(|k| y[k]).sum();
                        fa_stoich = yf / (1.0 - yf).max(1e-9);
                    }
                }
            }
        }
        for fi in &throttles {
            if let FlowKind::Throttle(th) = &mut rt.flows[*fi].kind
                && th.pos.is_some()
            {
                cx.log.push(format!("warning: {name}: throttle {} takes its position from its time function (set 'Position from' to ECU)", rt.flows[*fi].comp));
            }
        }
        cyls.sort();
        cyls.dedup();
        rotors.sort();
        rotors.dedup();
        if cyls.is_empty() && rotors.is_empty() {
            cyls = (0..rt.cyls.len()).collect();
            rotors = (0..rt.rotors.len()).collect();
        }
        let n_units = (cyls.len() + rotors.len()).max(1) as f64;
        let vd = (cyls.iter().map(|ci| rt.cyls[*ci].vd()).sum::<f64>()
            + rotors.iter().map(|ri| rt.rotors[*ri].geom.vd).sum::<f64>())
            / n_units;
        let ep = gp::GasEcuParams::try_read(&p)?;
        let adv_const = (ep.adv_mode == super::defs::ADVANCE_MODES[0]).then_some(ep.advance);
        let map = sensor(&mut rt, &mut amb, c.id, "map");
        let lambda = sensor(&mut rt, &mut amb, c.id, "lambda");
        if map.is_none() {
            cx.log.push(format!("warning: {name}: 'map' is not wired: the fueling assumes ambient manifold pressure"));
        }
        let (map_p, map_t) = map
            .map(|n| {
                let u = rt.up(n);
                (u.p, u.t0)
            })
            .unwrap_or((su.p_amb, su.t_amb));
        rt.ecus.push(super::engine::Ecu {
            comp: name.clone(),
            map,
            lambda,
            pedal: ep.pedal,
            idle_rpm: ep.idle_rpm,
            idle_base: ep.idle_base,
            accel_enrich: ep.accel_enrich,
            map_rate: 0.0,
            rpm_lp: 0.0,
            cl_hold: 0.0,
            map_slow: map_p,
            idle_kp: ep.idle_kp,
            idle_ki: ep.idle_ki,
            thr_min: ep.thr_min,
            rev_limit: ep.rev_limit,
            phi_target: ep.phi_target.max(0.05),
            ve: ep.ve,
            ve_load: ep.ve_load,
            eoi: ep.eoi,
            closed_loop: ep.closed_loop,
            cl_gain: ep.cl_gain,
            cl_start: ep.cl_start,
            dfco: ep.dfco,
            film_comp: ep.film_comp,
            adv_const,
            adv_table: ep.adv_table,
            adv_load: ep.adv_load,
            adv_offset: ep.adv_offset,
            p_amb: su.p_amb,
            fa_stoich,
            vd,
            throttles,
            injectors,
            cyls,
            rotors,
            idle_i: 0.0,
            trim: 0.0,
            rev_cut: false,
            decel_cut: false,
            rpm: 0.0,
            map_p,
            map_t,
            lambda_meas: f64::NAN,
            throttle_cmd: 0.0,
            advance: 0.0,
            fuel_mass: 0.0,
            pulse_ms: 0.0,
            pedal_now: 0.0,
        });
        cx.log.push(format!("{name}: engine control of {} cylinder(s), {} rotor(s), {} injector(s), {} throttle(s); stoichiometric fuel/air = 1/{}", rt.ecus[ei].cyls.len(), rt.ecus[ei].rotors.len(), rt.ecus[ei].injectors.len(), rt.ecus[ei].throttles.len(), crate::model::fmt_num(1.0 / fa_stoich.max(1e-9))));
    }
    let mic_vol: Vec<Option<usize>> = mic_defs
        .iter()
        .map(|(_, id, _, _)| {
            nets.net_of
                .get(&(*id, "node".to_string()))
                .and_then(|n| node_of_net[*n])
                .and_then(|n| if let NodeRef::Vol(v) = n { Some(v) } else { None })
        })
        .collect();
    let pure = project
        .components
        .iter()
        .all(|c| {
            is_gas(&c.kind)
                || crate::circuit::is_circuit(&c.kind)
                || crate::thermal_net::is_thermal(&c.kind)
                || crate::electrochem::comps::is_live_echem(project, c)
        });
    if pure {
        // keeps the Chrono clock running for a model without mechanical parts (the circuit and the
        // thermal network add none when gas components are present)
        cx.sim.shaft_add(1.0, 0.0, 0.0, false)?;
    }
    // heat interfaces of the walls: coupled to the node of the lumped thermal network they are wired to
    let mut heat = vec![];
    if let Some(th) = thermal.as_mut() {
        for c in &comps {
            if !matches!(
                c.kind.as_str(),
                "gas_volume"
                    | "gas_combustor"
                    | "gas_pipe"
                    | "gas_cylinder"
                    | "gas_rotary_rotor"
                    | super::nozzle::KIND
                    | crate::electrochem::comps::CATALYST_BRICK
            ) {
                continue;
            }
            let h_iface = if c.kind == crate::electrochem::comps::CATALYST_BRICK { "thermal" } else { "heat" };
            let Some(i) = th.ext_attach(c.id, h_iface).map_err(|e| format!("{}: {e}", c.name))? else { continue };
            let target = match c.kind.as_str() {
                "gas_pipe" => rt.pipes.iter().position(|x| x.comp == c.name).map(HeatOf::Pipe),
                super::nozzle::KIND => nozzles.iter().find(|n| n.comp == c.name).map(|n| HeatOf::Pipe(n.pipe)),
                "gas_cylinder" => rt.cyls.iter().position(|x| x.comp == c.name).map(HeatOf::Cyl),
                "gas_rotary_rotor" => rt.rotors.iter().position(|x| x.comp == c.name).map(HeatOf::Rotary),
                crate::electrochem::comps::CATALYST_BRICK => rt
                    .flows
                    .iter()
                    .position(|f| f.comp == c.name && matches!(f.kind, FlowKind::Catalyst(_)))
                    .map(HeatOf::Catalyst),
                _ => rt
                    .vols
                    .iter()
                    .position(|v| v.comp == c.name && v.tag.is_empty() && v.fixed.is_none())
                    .map(HeatOf::Vol),
            };
            let Some(target) = target else { continue };
            let p = P { comp: c, project, case };
            match target {
                HeatOf::Vol(vi) if rt.vols[vi].wall.is_none() => {
                    // a wired interface exchanges heat through the wall conductance even when 'Wall' is adiabatic
                    rt.vols[vi].wall = Some((p.num("h_wall")? * p.num("a_wall")?, 293.15));
                    cx.log.push(format!(
                        "{}: the heat interface is wired: wall heat transfer h·A = {} W/K to its thermal node",
                        c.name,
                        crate::model::fmt_num(p.num("h_wall")? * p.num("a_wall")?)
                    ));
                }
                HeatOf::Pipe(pi) if rt.pipes[pi].t_wall.is_none() => {
                    rt.pipes[pi].t_wall = Some(293.15);
                    let model = if rt.pipes[pi].bartz.is_some() { "Bartz (1957)" } else { "Dittus–Boelter" };
                    cx.log.push(format!(
                        "{}: the heat interface is wired: {model} wall heat transfer to its thermal node",
                        c.name
                    ));
                }
                HeatOf::Cyl(ci) if rt.cyls[ci].ht.0 == 0 => {
                    cx.log.push(format!("warning: {}: the heat interface is wired but the wall heat transfer is 'Adiabatic': choose Woschni or Hohenberg", c.name));
                }
                HeatOf::Rotary(ri) if rt.rotors[ri].ht.0 == 0 => {
                    cx.log.push(format!("warning: {}: the heat interface is wired but the wall heat transfer is 'Adiabatic': choose Woschni", c.name));
                }
                _ => {}
            }
            heat.push(HeatLink {
                target,
                ext: i,
                debt: 0.0,
                q_gas: 0.0,
                dt: 0.0,
                th_e_prev: 0.0,
                th_t_prev: 0.0,
                acc_q: 0.0,
                acc_ha: 0.0,
                acc_dt: 0.0,
            });
        }
    }
    rt.pure = pure;
    rt.make_labels();
    if let Some(th) = thermal.as_ref() {
        set_wall_temps(&mut rt, &heat, th);
    }
    for nz in nozzles.iter_mut() {
        if rt.pipes[nz.pipe].t_wall.is_some() {
            nz.wall_heat_active = true;
        }
        nz.update(&rt);
        nz.labels(&rt.mech, &mut rt.labels);
    }
    for f in fvs.iter_mut() {
        f.update(&rt);
        f.labels(&rt.mech, &mut rt.labels);
    }
    rt.init_outputs()?;
    rt.outputs();
    for nz in &nozzles {
        nz.outputs(&mut rt.out);
    }
    for f in &fvs {
        f.outputs(&mut rt.out);
    }
    for (i, (c, n, u)) in rt.labels.clone().into_iter().enumerate() {
        cx.ch(&c, &n, &u, Probe::Gas(i));
    }
    cx.log.push(rt.summary());
    // map layout of the network for the Flow view
    let role = |m: &(u32, String)| -> Option<super::viz::Role> {
        member.get(m).map(|r| match r {
            Member::Vol(_) => super::viz::Role::Vol,
            Member::End(..) => super::viz::Role::End,
            Member::Flow => super::viz::Role::Flow,
            Member::Mic => super::viz::Role::Mic,
            Member::Sensor => super::viz::Role::Sensor,
        })
    };
    let mut vol_net: HashMap<usize, usize> = HashMap::new();
    for (ni, n) in node_of_net.iter().enumerate() {
        if let Some(NodeRef::Vol(v)) = n {
            vol_net.entry(*v).or_insert(ni);
        }
    }
    let mut layout =
        super::viz::layout(project, &rt, &nets.members, &nets.net_of, &role, &vol_net, &sig.members, su.p_amb);
    for nz in &nozzles {
        nz.annotate(&mut layout);
    }
    // the network flows of the finite-volume nozzles are not drawn as flow elements
    for f in &fvs {
        for fi in [f.flow_in, f.flow_out] {
            if let Some(fg) = layout.flows.get_mut(fi) {
                fg.show = false;
            }
        }
    }
    Ok(Some(GasRt {
        net: rt,
        terms,
        sources,
        mic_defs,
        mic_vol,
        pure,
        layout,
        heat,
        nozzles,
        fv: fvs,
        vent_links,
        fc_gas_links,
        macro_sub: MacroSubState::default(),
        outputs_dirty: false,
    }))
}

/// Gas element whose wall exchanges heat with a thermal network node.
#[derive(Clone, Copy, Debug)]
enum HeatOf {
    Vol(usize),
    Pipe(usize),
    Cyl(usize),
    Rotary(usize),
    Catalyst(usize),
}

/// Heat interface of a gas wall: target, external coupling of the thermal network, the energy the node still
/// owes the gas [J] (the linearized exchange of the last step against what the gas received) and the
/// mean heat into the gas of the last step [W].
#[derive(Clone, Copy, Debug)]
struct HeatLink {
    target: HeatOf,
    ext: usize,
    debt: f64,
    q_gas: f64,
    /// length of the step of `q_gas`
    dt: f64,
    /// Cumulative thermal energy [J] and elapsed thermal time [s] at the previous settlement,
    /// guarding against double-settlement across gas sub-steps or skipped thermal super-steps.
    th_e_prev: f64,
    th_t_prev: f64,
    /// Wall heat energy [J], conductance-time [J/K], and duration [s] accumulated across gas
    /// macro steps while waiting for a super-stepping thermal network (`thermal_dt > macro_dt`).
    acc_q: f64,
    acc_ha: f64,
    acc_dt: f64,
}

impl Cyl {
    /// A cylinder with only its crank geometry set (kinematics helper).
    pub fn geometry_only(bore: f64, stroke: f64, rod: f64) -> Cyl {
        Cyl {
            comp: String::new(),
            vol: 0,
            bore,
            stroke,
            rod: rod.max(0.5 * stroke * 1.01),
            area: 0.25 * PI * bore * bore,
            vc: 0.0,
            period: 720.0,
            phase: 0.0,
            kin: Kin::Crank(0),
            p_cc: 101325.0,
            valves: [
                CylValveDef { open: 0.0, close: 0.0, lift: 0.0, d: 0.0, n: 0.0 },
                CylValveDef { open: 0.0, close: 0.0, lift: 0.0, d: 0.0, n: 0.0 },
            ],
            comb: Comb::Motored,
            di: None,
            ht: (0, 400.0, 1.0),
            theta: 0.0,
            omega: 0.0,
            torque: 0.0,
            force: 0.0,
            x: 0.0,
            phi_prev: 0.0,
            burn: vec![],
            xb: 0.0,
            burning: false,
            comb_seen: false,
            cyc_supplied: 0.0,
            ivc: None,
            q_rate: 0.0,
            h_coef: 0.0,
            q_wall: 0.0,
            cyc_work: 0.0,
            cyc_work_gross: 0.0,
            cyc_work_pump: 0.0,
            cyc_fuel: 0.0,
            cyc_pmax: (0.0, 0.0),
            cyc_q: 0.0,
            cyc_ca10: None,
            cyc_ca50: None,
            cyc_ca90: None,
            cyc_q_trace: Vec::new(),
            cyc_dp_dtheta_max: 0.0,
            cyc_p_prev: None,
            last: None,
            cycles: 0,
            lift: [0.0; 2],
            ext: [None, None],
            spark: None,
            friction: None,
            t_fric: 0.0,
        }
    }
}

// ----------------------------------------------------------------------------------- co-simulation

fn set_wall_temps(rt: &mut Runtime, heat: &[HeatLink], th: &crate::thermal_net::Runtime) {
    for h in heat {
        let tw = th.ext_temp(h.ext);
        match h.target {
            HeatOf::Vol(vi) => {
                if let Some(w) = rt.vols[vi].wall.as_mut() {
                    w.1 = tw;
                }
            }
            HeatOf::Pipe(pi) => rt.pipes[pi].t_wall = Some(tw),
            HeatOf::Cyl(ci) => rt.cyls[ci].ht.1 = tw,
            HeatOf::Rotary(ri) => rt.rotors[ri].ht.1 = tw,
            HeatOf::Catalyst(fi) => {
                if let FlowKind::Catalyst(cat) = &mut rt.flows[fi].kind {
                    cat.set_wall_temp_k(tw);
                }
            }
        }
    }
}

fn settle_thermal_debt(heat: &mut [HeatLink], th: &crate::thermal_net::Runtime) {
    // Reconcile the energy the thermal network actually removed from each coupled wall node since
    // the last settlement against the wall heat energy the gas received. Guarded on `dt_th > 0`
    // so intermediate gas sub-steps or skipped thermal super-steps never double-settle stale heat.
    for h in heat.iter_mut() {
        let (e_cum, t_cum, dt_last_macro) = th.ext_energy(h.ext);
        let dt_th = t_cum - h.th_t_prev;
        if h.dt > 0.0 && dt_th > 1e-15 {
            if (dt_th - h.dt).abs() <= 1e-9 * h.dt && (dt_th - dt_last_macro).abs() <= 1e-9 * h.dt {
                // Single-rate aligned fast path: bit-identical to `(h.q_gas - th.ext_heat(h.ext)) * h.dt`.
                h.debt += (h.q_gas - th.ext_heat(h.ext)) * h.dt;
            } else {
                h.debt += h.q_gas * h.dt - (e_cum - h.th_e_prev);
            }
            h.q_gas = 0.0;
            h.dt = 0.0;
            h.th_e_prev = e_cum;
            h.th_t_prev = t_cum;
        } else if h.dt == 0.0 {
            h.th_e_prev = e_cum;
            h.th_t_prev = t_cum;
        }
    }
}

impl GasRt {
    /// One study step: shaft and piston states from Chrono, the network over the step, the mean
    /// torques and forces of the step applied to Chrono (which then steps).
    /// Wall temperatures of the heat interfaces from their thermal nodes.
    fn wall_temps(&mut self, th: &crate::thermal_net::Runtime) {
        set_wall_temps(&mut self.net, &self.heat, th);
    }

    /// Heat flows of the last step (or accumulated multi-rate window) to the thermal nodes: implicit
    /// in the node temperature (mean conductance `h·A` [W/K]), exact at the wall temperature the
    /// gas saw (`T_ref = T_w - q_bar / ha_bar`), plus settlement of any running energy debt
    /// `debt / dt_tot` [W].
    ///
    /// When `publish == true` and no earlier un-published accumulation is pending (`acc_dt == 0`),
    /// executes the exact single-rate path (bit-identical for `n_substeps == 1`).
    fn wall_heat_publish(&mut self, th: &mut crate::thermal_net::Runtime, dt: f64, publish: bool) {
        let rt = &self.net;
        for h in self.heat.iter_mut() {
            let (q, ha, q_int, ha_int) = match h.target {
                HeatOf::Vol(vi) => {
                    let v = &rt.vols[vi];
                    (v.q_mean, v.ha_mean, v.q_int, v.ha_int)
                }
                HeatOf::Cyl(ci) => {
                    let v = &rt.vols[rt.cyls[ci].vol];
                    (v.q_mean, v.ha_mean, v.q_int, v.ha_int)
                }
                HeatOf::Rotary(ri) => {
                    let r = &rt.rotors[ri];
                    (
                        r.vols.iter().map(|&vi| rt.vols[vi].q_mean).sum(),
                        r.vols.iter().map(|&vi| rt.vols[vi].ha_mean).sum(),
                        r.vols.iter().map(|&vi| rt.vols[vi].q_int).sum(),
                        r.vols.iter().map(|&vi| rt.vols[vi].ha_int).sum(),
                    )
                }
                HeatOf::Pipe(pi) => {
                    let p = &rt.pipes[pi];
                    (p.q_mean, p.ha_mean, p.q_int, p.ha_int)
                }
                HeatOf::Catalyst(fi) => {
                    if let FlowKind::Catalyst(cat) = &rt.flows[fi].kind {
                        (cat.q_mean, cat.ha_mean, cat.q_int, cat.ha_int)
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    }
                }
            };
            if publish && h.acc_dt == 0.0 {
                h.q_gas = q;
                h.dt = dt;
                let tw = th.ext_temp(h.ext);
                // The energy the node still owes the gas is settled in this step; the debt is a
                // running total: what the node pays here is part of its exchange of this step, so
                // the next update books it against the debt.
                let extra = h.debt / dt;
                if ha > 1e-12 {
                    th.ext_set(h.ext, ha, tw - q / ha, extra);
                } else {
                    th.ext_set(h.ext, 0.0, tw, q + extra);
                }
            } else {
                h.acc_q += q_int;
                h.acc_ha += ha_int;
                h.acc_dt += dt;
                if publish && h.acc_dt > 0.0 {
                    let dt_tot = h.acc_dt;
                    let q_bar = h.acc_q / dt_tot;
                    let ha_bar = h.acc_ha / dt_tot;
                    h.q_gas = q_bar;
                    h.dt = dt_tot;
                    h.acc_q = 0.0;
                    h.acc_ha = 0.0;
                    h.acc_dt = 0.0;
                    let tw = th.ext_temp(h.ext);
                    let extra = h.debt / dt_tot;
                    if ha_bar > 1e-12 {
                        th.ext_set(h.ext, ha_bar, tw - q_bar / ha_bar, extra);
                    } else {
                        th.ext_set(h.ext, 0.0, tw, q_bar + extra);
                    }
                }
            }
        }
    }

    /// Returns `true` when at least one gas element has a wall-heat link to the thermal network.
    pub(crate) fn has_thermal_coupling(&self) -> bool {
        !self.heat.is_empty()
    }

    /// Updates decomposition gas vent injectors wired from `th_reaction` components:
    /// each `(comp_id, mdot [kg/s], t_vent [K])` sets the injector mass flow and gas enthalpy.
    pub fn set_reaction_vents(&mut self, vents: &[(u32, f64, f64)]) {
        for &(cid, mdot, t_vent) in vents {
            for &(vcid, fi) in &self.vent_links {
                if vcid == cid
                    && let Some(fl) = self.net.flows.get_mut(fi)
                    && let FlowKind::Injector { flow, y, h, .. } = &mut fl.kind
                {
                    *flow = FnSpec::Const { v: mdot.max(0.0) };
                    *h = self.net.mech.mix(y).h(t_vent.max(1.0));
                }
            }
        }
    }

    /// True when at least one live `echem_fuel_cell` is wired to this gas network.
    #[inline]
    pub fn has_fuel_cell_links(&self) -> bool {
        !self.fc_gas_links.is_empty()
    }

    /// Pushes macro-step Faraday species flow rates from `echem_fuel_cell` circuit elements into
    /// their wired gas network nodes: `(comp_id, mdot_h2, mdot_o2, mdot_h2o, temp_k, is_electrolyzer)`.
    pub fn set_fuel_cell_flows(&mut self, flows: &[(u32, f64, f64, f64, f64, bool)]) {
        for &(cid, mh2, mo2, mh2o, tk, is_we) in flows {
            for &(fcid, fi, _) in &self.fc_gas_links {
                if fcid == cid
                    && let Some(fl) = self.net.flows.get_mut(fi)
                    && let FlowKind::FuelCellGas(fc) = &mut fl.kind
                {
                    fc.mdot_h2 = mh2.max(0.0);
                    fc.mdot_o2 = mo2.max(0.0);
                    fc.mdot_h2o = mh2o.max(0.0);
                    fc.t_stack = tk.max(200.0);
                    fc.is_electrolyzer = is_we;
                }
            }
        }
    }

    /// Reads live anode `(p_pa, y_h2)` and cathode `(p_pa, y_o2)` gas states for each wired
    /// `echem_fuel_cell`, returning `(comp_id, anode_state, cathode_state)` for Nernst feedback.
    pub fn fuel_cell_states(&self) -> Vec<(u32, Option<(f64, f64)>, Option<(f64, f64)>)> {
        let mut by_comp: HashMap<u32, (Option<(f64, f64)>, Option<(f64, f64)>)> = HashMap::new();
        for &(cid, fi, is_anode) in &self.fc_gas_links {
            let Some(fl) = self.net.flows.get(fi) else { continue };
            let (p_pa, y_sp) = match fl.a {
                NodeRef::Vol(vi) => {
                    let v = &self.net.vols[vi];
                    let x = self.net.mech.y_to_x(&v.y);
                    let idx = if is_anode { self.net.mech.index("H2") } else { self.net.mech.index("O2") };
                    let y = idx.and_then(|k| x.get(k).copied()).unwrap_or(1.0).clamp(1e-4, 1.0);
                    (v.p.max(100.0), y)
                }
                NodeRef::End(pi, e) => {
                    let p = &self.net.pipes[pi];
                    let cell = if e == 0 { 0 } else { p.n - 1 };
                    let ns = self.net.mech.n();
                    let y_slice = &p.y[cell * ns..(cell + 1) * ns];
                    let x = self.net.mech.y_to_x(y_slice);
                    let idx = if is_anode { self.net.mech.index("H2") } else { self.net.mech.index("O2") };
                    let y = idx.and_then(|k| x.get(k).copied()).unwrap_or(1.0).clamp(1e-4, 1.0);
                    (p.prim[cell].p.max(100.0), y)
                }
            };
            let entry = by_comp.entry(cid).or_insert((None, None));
            if is_anode {
                entry.0 = Some((p_pa, y_sp));
            } else {
                entry.1 = Some((p_pa, y_sp));
            }
        }
        by_comp.into_iter().map(|(cid, (a, c))| (cid, a, c)).collect()
    }

    /// Marks deferred output state after an off-thread `net.advance_ex(_, compute_outputs)` call.
    pub(crate) fn set_outputs_dirty(&mut self, dirty: bool) {
        self.outputs_dirty = dirty;
    }

    /// Recomputes gas network and nozzle channel output buffers if deferred on non-output steps.
    pub fn flush_outputs(&mut self) {
        if !self.outputs_dirty {
            return;
        }
        self.net.outputs();
        for nz in self.nozzles.iter_mut() {
            nz.outputs(&mut self.net.out);
        }
        for f in self.fv.iter_mut() {
            f.outputs(&mut self.net.out);
        }
        self.outputs_dirty = false;
    }

    pub fn step(
        &mut self,
        sim: &mut crate::chrono::Sim,
        thermal: Option<&mut crate::thermal_net::Runtime>,
        dt: f64,
    ) -> Result<(), String> {
        self.step_with_publish_ex(sim, thermal, dt, true, true)
    }

    fn step_with_publish_ex(
        &mut self,
        sim: &mut crate::chrono::Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        dt: f64,
        publish_thermal: bool,
        need_outputs: bool,
    ) -> Result<(), String> {
        if let Some(th) = thermal.as_deref_mut()
            && !self.heat.is_empty()
        {
            settle_thermal_debt(&mut self.heat, th);
            self.wall_temps(th);
        }
        let rt = &mut self.net;
        for s in rt.shafts.iter_mut() {
            if let Some((sid, _)) = s.chrono {
                let mut v = sim.shaft_get(sid);
                if let Some(h) = s.housing {
                    let vh = sim.shaft_get(h);
                    for k in 0..3 {
                        v[k] -= vh[k];
                    }
                }
                s.th0 = v[0];
                s.w0 = v[1];
                s.a0 = v[2];
            }
        }
        for c in rt.cyls.iter_mut() {
            if let Kin::Piston { body, block, axis, s0, v0, a0, .. } = &mut c.kin {
                let b = sim.body_get(*body);
                let (mut pos, mut vel, mut acc) = ([b[0], b[1], b[2]], [b[7], b[8], b[9]], [b[13], b[14], b[15]]);
                let mut ax = *axis;
                if let Some(bk) = block {
                    let g = sim.body_get(*bk);
                    ax = quat_rot([g[3], g[4], g[5], g[6]], *axis);
                    let w = [g[10], g[11], g[12]];
                    for k in 0..3 {
                        pos[k] -= g[k];
                        vel[k] -= g[7 + k];
                        acc[k] -= g[13 + k];
                    }
                    // subtract block rotational velocity ω_blk × (r_piston − r_blk) at the offset bore point
                    let wxr =
                        [w[1] * pos[2] - w[2] * pos[1], w[2] * pos[0] - w[0] * pos[2], w[0] * pos[1] - w[1] * pos[0]];
                    for k in 0..3 {
                        vel[k] -= wxr[k];
                    }
                }
                *s0 = dot(pos, ax);
                *v0 = dot(vel, ax);
                *a0 = dot(acc, ax);
            }
        }
        // finite-volume nozzles: the flow over the step from the chamber state of its start; their chamber
        // outflow and exit inflow are network flows of the step
        for f in self.fv.iter_mut() {
            f.advance(rt, dt)?;
        }
        rt.advance_ex(dt, need_outputs)?;
        // rocket nozzles: thrust and performance of the step, thrust on the mount body
        for nz in self.nozzles.iter_mut() {
            nz.update(rt);
            if need_outputs {
                nz.outputs(&mut rt.out);
            }
            if let Some((_, fid)) = nz.body {
                sim.function_set_const(fid, nz.thrust);
            }
        }
        for f in self.fv.iter_mut() {
            f.update(rt);
            if need_outputs {
                f.outputs(&mut rt.out);
            }
            if let Some((_, fid)) = f.body {
                let l = f.mount_loads();
                for k in 0..6 {
                    sim.function_set_const(fid[k], l[k]);
                }
            }
        }
        for s in &rt.shafts {
            if let Some((_, item)) = s.chrono {
                sim.shaft_torque_set(item, s.t_int / dt);
            }
        }
        for c in &rt.cyls {
            if let Kin::Piston { f_int, fns, .. } = &c.kin {
                sim.function_set_const(fns.0, f_int / dt);
                if fns.1 >= 0 {
                    sim.function_set_const(fns.1, f_int / dt);
                }
            }
        }
        for f in &rt.flows {
            if let FlowKind::Nozzle { t_int, body: Some((_, fid)), .. } = &f.kind {
                sim.function_set_const(*fid, t_int / dt);
            }
        }
        if let Some(th) = thermal
            && !self.heat.is_empty()
        {
            self.wall_heat_publish(th, dt, publish_thermal);
        }
        self.outputs_dirty = !need_outputs;
        Ok(())
    }

    /// Multi-rate gas sub-step (`gas_dt < macro_dt`): gathers Chrono kinematics and settles thermal
    /// debt once on the first sub-step of `[t_macro, t_macro + macro_dt]`, accumulates shaft torque,
    /// piston force, nozzle thrust/mount loads, and wall heat/conductance integrals across all
    /// `n_sub` sub-steps, and applies the macro-step means (`integral / sum_dt`) to Chrono and the
    /// thermal network once on the final sub-step.
    #[allow(clippy::too_many_arguments)]
    fn step_macro_substep_ex(
        &mut self,
        sim: &mut crate::chrono::Sim,
        mut thermal: Option<&mut crate::thermal_net::Runtime>,
        t_macro: f64,
        macro_dt: f64,
        dt_sub: f64,
        n_sub: usize,
        publish_thermal: bool,
        need_outputs: bool,
    ) -> Result<(), String> {
        let new_macro = !self.macro_sub.active
            || (t_macro - self.macro_sub.t0).abs() > 1e-12 * macro_dt.max(1.0)
            || self.macro_sub.n_sub != n_sub;
        if new_macro {
            self.macro_sub.active = true;
            self.macro_sub.t0 = t_macro;
            self.macro_sub.sub_idx = 0;
            self.macro_sub.n_sub = n_sub;
            self.macro_sub.nz_thrust_int.clear();
            self.macro_sub.nz_thrust_int.resize(self.nozzles.len(), 0.0);
            self.macro_sub.fv_loads_int.clear();
            self.macro_sub.fv_loads_int.resize(self.fv.len(), [0.0; 6]);
        }
        let is_first = self.macro_sub.sub_idx == 0;
        let next_idx = self.macro_sub.sub_idx + 1;
        let is_last = next_idx >= self.macro_sub.n_sub;
        self.macro_sub.sub_idx = next_idx;
        if is_last {
            self.macro_sub.active = false;
        }

        let res = (|| -> Result<(), String> {
            if is_first {
                if let Some(th) = thermal.as_deref_mut()
                    && !self.heat.is_empty()
                {
                    settle_thermal_debt(&mut self.heat, th);
                    self.wall_temps(th);
                }
                self.net.gather_sim_kinematics(sim);
                self.net.begin_macro_step();
            }

            for f in self.fv.iter_mut() {
                f.advance(&mut self.net, dt_sub)?;
            }
            self.net.advance_macro_substep(dt_sub)?;

            for (i, nz) in self.nozzles.iter_mut().enumerate() {
                nz.update(&self.net);
                self.macro_sub.nz_thrust_int[i] += nz.thrust * dt_sub;
            }
            for (i, f) in self.fv.iter_mut().enumerate() {
                f.update(&self.net);
                let l = f.mount_loads();
                for k in 0..6 {
                    self.macro_sub.fv_loads_int[i][k] += l[k] * dt_sub;
                }
            }

            if is_last {
                let dt_tot = self.net.finish_macro_step(need_outputs);
                let denom = dt_tot.max(1e-300);
                for (i, nz) in self.nozzles.iter_mut().enumerate() {
                    if need_outputs {
                        nz.outputs(&mut self.net.out);
                    }
                    if let Some((_, fid)) = nz.body {
                        sim.function_set_const(fid, self.macro_sub.nz_thrust_int[i] / denom);
                    }
                }
                for (i, f) in self.fv.iter_mut().enumerate() {
                    if need_outputs {
                        f.outputs(&mut self.net.out);
                    }
                    if let Some((_, fid)) = f.body {
                        for k in 0..6 {
                            sim.function_set_const(fid[k], self.macro_sub.fv_loads_int[i][k] / denom);
                        }
                    }
                }
                self.net.scatter_sim_loads(sim, denom);
                if let Some(th) = thermal
                    && !self.heat.is_empty()
                {
                    self.wall_heat_publish(th, dt_tot, publish_thermal);
                }
                self.outputs_dirty = !need_outputs;
            } else {
                self.outputs_dirty = true;
            }
            Ok(())
        })();

        if res.is_err() {
            self.macro_sub.active = false;
            self.net.cancel_macro_step();
        }
        res
    }
}

impl GasRt {
    /// Stores the cell fields of the finite-volume nozzles at a result frame.
    pub fn record_fields(&mut self, t: f64) {
        for f in self.fv.iter_mut() {
            f.record(t);
        }
    }

    /// Emits spatial gas-pipe pressure curves (final and peak-pressure axial profiles).
    pub fn curves(&self, out: &mut Vec<crate::result::Curve>) {
        self.net.curves(out);
    }
}

impl Built {
    /// Advances the valvetrain (its valve lifts drive the cylinder valves) and the gas network over a study step (before
    /// the thermal network and the Chrono step). When `gas_dt < macro_dt`, accumulates gas mechanical loads and wall
    /// heat across all sub-steps of the macro step before applying macro-averaged loads to Chrono and thermal.
    /// Defers gas/nozzle channel output formatting when `need_outputs == false` while still advancing state,
    /// mechanical loads, thermal heat, and cycle integrators on every step.
    pub(crate) fn gas_step_ex(&mut self, dt_sub: f64, need_outputs: bool) -> Result<(), String> {
        let macro_dt = self.mr.last_dt;
        let t_macro = self.sim.time() + self.mr.mech_acc;
        let is_sub = macro_dt > 0.0 && dt_sub < macro_dt * (1.0 - 1e-9);
        let thermal_will_run = if macro_dt > 0.0 {
            self.domains.has(crate::domain_runtime::DomainId::Thermal)
                && crate::cosim::MultiRateSchedule::will_run(macro_dt, self.substeps.thermal_dt, self.mr.thermal_acc)
        } else {
            true
        };
        if let Some(mut v) = self.domains.take_typed::<crate::valvetrain::link::VtRt>() {
            let r = v.step(&mut self.sim, dt_sub, self.domains.get_mut_typed::<GasRt>());
            self.domains.put_typed(v);
            r?;
        }
        if let Some(mut g) = self.domains.take_typed::<GasRt>() {
            let th = self.domains.get_mut_typed::<crate::thermal_net::Runtime>();
            let r = if !is_sub {
                g.step_with_publish_ex(&mut self.sim, th, dt_sub, thermal_will_run, need_outputs)
            } else {
                let n_sub = (macro_dt / dt_sub).round().max(1.0) as usize;
                g.step_macro_substep_ex(&mut self.sim, th, t_macro, macro_dt, dt_sub, n_sub, thermal_will_run, need_outputs)
            };
            self.domains.put_typed(g);
            r?;
        }
        Ok(())
    }
}

// ----------------------------------------------------------------------------------- acoustics

/// Frequency-domain acoustic analysis of the gas network (Steady State study): the plane-wave
/// network linearized about the initial state. Returns true for a model without Chrono parts.
pub fn run_freq(
    b: &mut Built,
    st: &crate::model::Study,
    res: &mut crate::run::CaseResult,
    say: &mut dyn FnMut(String),
) -> Result<bool, String> {
    let Some(g) = b.gas() else { return Ok(false) };
    let rt = &g.net;
    let freqs = crate::model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
    let medium =
        |rho: f64, c: f64, t: f64, gamma: f64| Medium { rho, c, nu: thermo::viscosity(t) / rho, gamma, pr: 0.7 };
    let mut net = AcNet::default();
    let mut n_nodes = 0usize;
    let mut new_node = || {
        n_nodes += 1;
        n_nodes - 1
    };
    let vnode: Vec<usize> = rt.vols.iter().map(|_| new_node()).collect();
    // pipe end nodes
    let mut enode: Vec<[usize; 2]> = vec![[usize::MAX; 2]; rt.pipes.len()];
    for (pi, p) in rt.pipes.iter().enumerate() {
        for e in 0..2 {
            if enode[pi][e] != usize::MAX {
                continue;
            }
            enode[pi][e] = match p.ends[e] {
                End::Vol(v) => vnode[v],
                End::Pipe(pj, ej) => {
                    let n = new_node();
                    enode[pj][ej] = n;
                    n
                }
                _ => new_node(),
            };
        }
    }
    let vol_medium = |v: &super::net::Vol| {
        let mix = v.mix.unwrap();
        medium(v.rho, mix.sound(v.t), v.t, mix.gamma(v.t))
    };
    for (pi, p) in rt.pipes.iter().enumerate() {
        let n = p.n.max(1);
        let rho = p.prim.iter().map(|q| q.rho).sum::<f64>() / n as f64;
        let c = p.prim.iter().map(|q| q.c).sum::<f64>() / n as f64;
        let t = p.prim.iter().map(|q| q.t).sum::<f64>() / n as f64;
        let gamma = p.prim.iter().map(|q| q.gamma).sum::<f64>() / n as f64;
        net.elems.push(AcElem::Duct {
            comp: p.comp.clone(),
            a: enode[pi][0],
            b: enode[pi][1],
            segs: p.ac.iter().map(|a| (*a, p.dx)).collect(),
            m: medium(rho, c, t, gamma),
            losses: p.losses,
        });
    }
    // end area attached to a volume (open-end radiation)
    let area_at = |vi: usize| -> f64 {
        rt.pipes
            .iter()
            .flat_map(|p| {
                (0..2).filter(move |e| p.ends[*e] == End::Vol(vi)).map(move |e| p.af[if e == 0 { 0 } else { p.n }])
            })
            .sum()
    };
    let mut term_of: HashMap<usize, usize> = HashMap::new();
    for (vi, v) in rt.vols.iter().enumerate() {
        let m = vol_medium(v);
        if v.junction {
            // pipe-to-pipe joint: the ducts already span the full lengths, so the junction is a plain node
            // (pressure and volume velocity continuous); its time-domain volume (half of the end cells)
            // would add their compliance a second time and lower every resonance
            continue;
        }
        if v.fixed.is_some() {
            let a = area_at(vi);
            let kind = match g.terms.get(&vi).map(|s| s.as_str()) {
                Some(s) if s == TERMS[1] => TermKind::Flanged,
                Some(s) if s == TERMS[2] => TermKind::PressureRelease,
                Some(s) if s == TERMS[3] => TermKind::Anechoic,
                _ => TermKind::Unflanged,
            };
            let kind = if a <= 0.0 { TermKind::PressureRelease } else { kind };
            term_of.insert(vi, net.elems.len());
            net.elems.push(AcElem::Term { comp: v.comp.clone(), node: vnode[vi], kind, area: a.max(1e-9), m });
        } else {
            net.elems.push(AcElem::Volume {
                comp: if v.tag.is_empty() { v.comp.clone() } else { format!("{} {}", v.comp, v.tag) },
                node: vnode[vi],
                v: v.v,
                m,
            });
        }
    }
    let node_of = |n: NodeRef| -> usize {
        match n {
            NodeRef::Vol(v) => vnode[v],
            NodeRef::End(p, e) => enode[p][e],
        }
    };
    for (fi, f) in rt.flows.iter().enumerate() {
        let up = |n: NodeRef| -> Medium {
            match n {
                NodeRef::Vol(v) => vol_medium(&rt.vols[v]),
                NodeRef::End(p, e) => {
                    let q = rt.pipes[p].prim[if e == 0 { 0 } else { rt.pipes[p].n - 1 }];
                    medium(q.rho, q.c, q.t, q.gamma)
                }
            }
        };
        let area = match &f.kind {
            FlowKind::Orifice { area, open } => area * open.eval(0.0).clamp(0.0, 1.0) * f.cd,
            FlowKind::Valve { area, f: ff, cam, .. } => {
                area * if cam.is_some() { 1.0 } else { ff.eval(0.0).clamp(0.0, 1.0) } * f.cd
            }
            FlowKind::CylValve { cyl, which } => {
                let c = &rt.cyls[*cyl];
                let vd = &c.valves[*which];
                (PI * vd.d * c.lift[*which]).min(0.25 * PI * vd.d * vd.d) * vd.n * f.cd
            }
            FlowKind::RotaryPort { rotor, which, .. } => {
                let r = &rt.rotors[*rotor];
                (0..3)
                    .map(|j| {
                        let a = RotaryRotor::cycle_deg_1080(r.theta + r.phase + (j as f64) * 2.0 * PI);
                        r.ports[*which].eff_area(a)
                    })
                    .sum()
            }
            FlowKind::Nozzle { at, .. } => at * f.cd,
            FlowKind::Turbine { area, .. } => area * f.cd,
            FlowKind::Compressor { area, .. } => *area,
            FlowKind::Source { .. } => {
                let (_, q, anechoic, a) =
                    g.sources.iter().find(|s| s.0 == fi).copied().unwrap_or((fi, 0.0, false, 0.0));
                let node = node_of(f.a);
                let a = if a > 0.0 {
                    a
                } else {
                    match f.a {
                        NodeRef::End(p, e) => rt.pipes[p].af[if e == 0 { 0 } else { rt.pipes[p].n }],
                        NodeRef::Vol(v) => area_at(v).max(1e-4),
                    }
                };
                net.elems.push(AcElem::Source { comp: f.comp.clone(), node, q, area: a, m: up(f.a), anechoic });
                continue;
            }
            FlowKind::Throttle(th) => th.area() * f.cd,
            FlowKind::Catalyst(cat) => cat.a_open,
            FlowKind::Injector { .. } | FlowKind::FuelInj(_) | FlowKind::FuelCellGas(_) => continue,
        };
        if area <= 0.0 {
            continue;
        }
        let Some(b) = f.b else { continue };
        // thin aperture: flanged end correction 0.85·r on both sides, l_eff = 1.7·r = 0.85·d
        let l_eff = 0.85 * (4.0 * area / PI).sqrt();
        net.elems.push(AcElem::Neck {
            comp: f.comp.clone(),
            a: node_of(f.a),
            b: Some(node_of(b)),
            area,
            l_eff,
            r: 0.0,
            m: up(f.a),
        });
    }
    for (mi, (name, _, r, half)) in g.mic_defs.iter().enumerate() {
        match g.mic_vol[mi].and_then(|v| term_of.get(&v)) {
            Some(&t) => net.mics.push(Mic { comp: name.clone(), term: t, r: *r, half_space: *half }),
            None => {
                say(format!("{name}: no open end (Ambient) at its node: no radiated sound in the frequency domain"))
            }
        }
    }
    net.n_nodes = n_nodes;
    say(format!(
        "gas acoustics: plane-wave network of {} nodes, {} elements, {} frequencies {}–{} Hz",
        net.n_nodes,
        net.elems.len(),
        freqs.len(),
        crate::model::fmt_num(freqs[0]),
        crate::model::fmt_num(*freqs.last().unwrap())
    ));
    let specs = acoustic::solve(&net, &freqs)?;
    let n = specs.len();
    for (comp, name, unit, data) in specs {
        res.spectra.push(crate::wbm_link::Spectrum { comp, name, unit, freq: freqs.clone(), data });
    }
    if n == 0 {
        return Err("the acoustic analysis has no excitation: add an Acoustic Source to the gas network".into());
    }
    say(format!("gas acoustics: {n} spectra"));
    Ok(g.pure)
}

// ----------------------------------------------------------------------------------- checks

/// Model checks of the gas components.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&crate::model::Component> = p.components.iter().filter(|c| is_gas(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: true, comp: id, conn: None, msg: m })
    };
    let warn = |out: &mut Vec<Issue>, id: Option<u32>, m: String| {
        out.push(Issue { error: false, comp: id, conn: None, msg: m })
    };
    if comps.iter().filter(|c| c.kind == "gas_setup").count() > 1 {
        warn(out, None, "several Gas Setup components: the first one is used".into());
    }
    match setup(p, 0).and_then(|s| thermo::load(&s.file, &s.phase).map(|_| ())) {
        Ok(()) => {}
        Err(e) => err(out, comps.iter().find(|c| c.kind == "gas_setup").map(|c| c.id), e),
    }
    if matches!(p.study.kind, StudyKind::Static | StudyKind::Modal) {
        warn(
            out,
            None,
            "gas dynamics components take part in Transient and Steady State (acoustic) studies only".into(),
        );
    }
    let nets = GasNets::new(p);
    let wired = |id: u32, interface: &str| {
        nets.net_of.get(&(id, interface.to_string())).map(|n| nets.members[*n].len() > 1).unwrap_or(false)
    };
    let any_wired = |id: u32, interface: &str| {
        p.connections
            .iter()
            .any(|k| (k.a.comp == id && k.a.interface == interface) || (k.b.comp == id && k.b.interface == interface))
    };
    let num = |c: &crate::model::Component, k: &str| -> Option<f64> {
        match c.params.get(k) {
            Some(Value::Num(v)) => Some(*v),
            None => library::def(&c.kind)
                .and_then(|d| d.param(k))
                .and_then(|d| if let Value::Num(v) = d.default { Some(v) } else { None }),
            _ => None,
        }
    };
    let txt = |c: &crate::model::Component, k: &str| -> String {
        match c.params.get(k) {
            Some(Value::Choice(s)) | Some(Value::Text(s)) => s.clone(),
            _ => library::def(&c.kind).and_then(|d| d.param(k)).map(|d| d.default.display()).unwrap_or_default(),
        }
    };
    let is_vol = |id: u32| {
        p.comp(id)
            .map(|c| {
                matches!(c.kind.as_str(), "gas_volume" | "gas_ambient" | "gas_combustor")
                    || c.kind == crate::cfd::defs::INLET
            })
            .unwrap_or(false)
    };
    for mem in &nets.members {
        let vols: Vec<u32> = mem
            .iter()
            .filter(|m| is_vol(m.0))
            .map(|m| m.0)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        if vols.len() > 1 {
            err(
                out,
                Some(vols[1]),
                "two volumes are wired together directly: connect them through a pipe, orifice or valve".into(),
            );
        }
    }
    let has_source = comps.iter().any(|c| c.kind == "gas_source");
    if p.study.kind == StudyKind::Frequency && !has_source {
        warn(out, None, "the frequency-domain gas acoustics needs an Acoustic Source".into());
    }
    for c in &comps {
        let id = Some(c.id);
        let pos = |k: &str| num(c, k).map(|v| v > 0.0).unwrap_or(true);
        match c.kind.as_str() {
            "gas_pipe" => {
                if !pos("length") || !pos("d_a") || !pos("d_b") {
                    err(out, id, "length and diameters must be positive".into());
                }
                if !wired(c.id, "a") && !wired(c.id, "b") {
                    warn(out, id, "both ends are closed and nothing is connected: the gas stays at rest. Wire an end to an Ambient / Open End, a Volume or a flow element (orifice, valve, source)".into());
                }
            }
            "gas_volume" => {
                let heat = p.connections.iter().any(|k| {
                    (k.a.comp == c.id && k.a.interface == "heat") || (k.b.comp == c.id && k.b.interface == "heat")
                });
                if !["a", "b", "c"].iter().any(|pt| wired(c.id, pt))
                    && txt(c, "chem").starts_with("None")
                    && !heat
                    && txt(c, "wall") == "Adiabatic"
                {
                    warn(out, id, "no gas interface is connected and the chemistry is frozen: the volume stays in its initial state. Wire it through a pipe, orifice or valve to the rest of the network".into());
                }
            }
            "gas_duct" => {
                if !pos("length") || !pos("area") {
                    err(out, id, "length and area must be positive".into());
                }
                if txt(c, "periodic") == "true" && (wired(c.id, "a") || wired(c.id, "b")) {
                    warn(out, id, "an annulus has its ends joined: the wires to interfaces a / b are ignored".into());
                }
                if num(c, "inj_area").unwrap_or(0.0) > 0.0 && !wired(c.id, "feed") {
                    warn(
                        out,
                        id,
                        "the injectors are not fed: wire 'feed' to a plenum (Volume) or a supply (Ambient)".into(),
                    );
                }
            }
            "gas_cylinder" => {
                if !pos("bore") || !pos("stroke") || num(c, "cr").map(|v| v <= 1.0).unwrap_or(false) {
                    err(out, id, "bore and stroke must be positive and the compression ratio above 1".into());
                }
                if num(c, "rod").zip(num(c, "stroke")).map(|(r, s)| r <= 0.5 * s).unwrap_or(false) {
                    err(out, id, "the connecting rod must be longer than the crank radius (half the stroke)".into());
                }
                if txt(c, "comb").starts_with("Detailed") && !super::cantera::available() {
                    warn(out, id, "detailed kinetics need Cantera (scripts/build_cantera.sh): the global one-step model is used instead".into());
                }
                let sig = GasNets::of(p, Domain::Signal);
                let plugs: std::collections::HashSet<u32> = sig
                    .net_of
                    .get(&(c.id, "spark".to_string()))
                    .map(|n| {
                        sig.members[*n]
                            .iter()
                            .filter_map(|m| p.comp(m.0).filter(|x| x.kind == "gas_spark_plug").map(|x| x.id))
                            .collect()
                    })
                    .unwrap_or_default();
                if plugs.len() > 1 {
                    err(out, id, "only one Spark Plug can be wired to 'spark'".into());
                }
                if txt(c, "comb").starts_with("Spark") {
                    if plugs.is_empty() {
                        warn(
                            out,
                            id,
                            "spark-ignition combustion without a Spark Plug wired to 'spark': the charge never ignites"
                                .into(),
                        );
                    }
                } else if any_wired(c.id, "spark") {
                    warn(
                        out,
                        id,
                        format!(
                            "the 'spark' interface is wired, but 'Combustion model' is '{}' — the spark timing is ignored (switch 'Combustion model' to '{}' to use it)",
                            txt(c, "comb"),
                            super::defs::COMBUSTION[1]
                        ),
                    );
                }
                if !wired(c.id, "intake") || !wired(c.id, "exhaust") {
                    warn(out, id, "an unconnected valve interface opens to the ambient of the Gas Setup".into());
                }
            }
            "gas_rotary_rotor" => {
                let e = num(c, "e").unwrap_or(0.015);
                let r_gen = num(c, "r_gen").unwrap_or(0.105);
                if e <= 0.0 || r_gen <= 3.0 * e || !pos("width") || num(c, "rc").map(|v| v <= 1.0).unwrap_or(false) {
                    err(
                        out,
                        id,
                        "eccentricity and width must be positive, R > 3·e, and compression ratio above 1".into(),
                    );
                }
                if !pos("a_in") || !pos("a_ex") || !pos("cd_in") || !pos("cd_ex") {
                    err(out, id, "intake and exhaust port areas and discharge coefficients must be positive".into());
                }
                let sig = GasNets::of(p, Domain::Signal);
                let plugs: std::collections::HashSet<u32> = sig
                    .net_of
                    .get(&(c.id, "spark".to_string()))
                    .map(|n| {
                        sig.members[*n]
                            .iter()
                            .filter_map(|m| p.comp(m.0).filter(|x| x.kind == "gas_spark_plug").map(|x| x.id))
                            .collect()
                    })
                    .unwrap_or_default();
                if plugs.len() > 1 {
                    err(out, id, "only one Spark Plug can be wired to 'spark'".into());
                }
                if txt(c, "comb").starts_with("Spark") {
                    if plugs.is_empty() {
                        warn(
                            out,
                            id,
                            "spark-ignition combustion without a Spark Plug wired to 'spark': the charge never ignites"
                                .into(),
                        );
                    }
                } else if any_wired(c.id, "spark") {
                    warn(
                        out,
                        id,
                        format!(
                            "the 'spark' interface is wired, but 'Combustion model' is '{}' — the spark timing is ignored (switch 'Combustion model' to '{}' to use it)",
                            txt(c, "comb"),
                            super::defs::COMBUSTION[1]
                        ),
                    );
                }
                if !wired(c.id, "intake") || !wired(c.id, "exhaust") {
                    warn(out, id, "an unconnected port interface opens to the ambient of the Gas Setup".into());
                }
            }
            "gas_spark_plug" | "gas_fuel_injector" => {
                let sig = GasNets::of(p, Domain::Signal);
                let targets: std::collections::HashSet<u32> = sig
                    .net_of
                    .get(&(c.id, "cyl".to_string()))
                    .map(|n| {
                        sig.members[*n]
                            .iter()
                            .filter_map(|m| {
                                p.comp(m.0)
                                    .filter(|x| matches!(x.kind.as_str(), "gas_cylinder" | "gas_rotary_rotor"))
                                    .map(|x| x.id)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if targets.is_empty() {
                    err(
                        out,
                        id,
                        format!(
                            "wire 'cyl' to the '{}' interface of an Engine Cylinder or Rotary Engine Rotor",
                            if c.kind == "gas_spark_plug" { "spark" } else { "inj" }
                        ),
                    );
                } else if targets.len() > 1 {
                    err(out, id, "wire 'cyl' to a single Engine Cylinder or Rotary Engine Rotor".into());
                }
                if c.kind == "gas_fuel_injector" && !txt(c, "mode").starts_with("Direct") && !wired(c.id, "node") {
                    err(out, id, "a port injector sprays into the node its 'node' interface is wired to: wire it to the intake runner end".into());
                }
            }
            "gas_throttle" => {
                let sig = GasNets::of(p, Domain::Signal);
                let ecu = sig.net_of.get(&(c.id, "cmd".to_string())).is_some_and(|n| sig.members[*n].len() > 1);
                if txt(c, "control").starts_with("ECU") && !ecu {
                    err(out, id, "position from the ECU, but 'cmd' is not wired to an ECU 'throttle' interface".into());
                }
                if txt(c, "control") == super::defs::THROTTLE_CTRL[0] && any_wired(c.id, "cmd") {
                    warn(
                        out,
                        id,
                        format!(
                            "the 'cmd' interface is wired, but 'Position from' is '{}' — the ECU command is ignored (switch 'Position from' to '{}' to use it)",
                            super::defs::THROTTLE_CTRL[0],
                            super::defs::THROTTLE_CTRL[1]
                        ),
                    );
                }
            }
            "gas_ecu" => {
                if !wired(c.id, "map") {
                    warn(out, id, "'map' is not wired: wire it to the intake plenum (speed-density fueling assumes ambient pressure)".into());
                }
            }
            "gas_mic" => {
                if !wired(c.id, "node") {
                    err(
                        out,
                        id,
                        "wire the microphone to the node of an open pipe end (the tail pipe and its Ambient)".into(),
                    );
                }
            }
            "gas_nozzle" => {
                if num(c, "a_e").zip(num(c, "a_t")).map(|(e, t)| e < t).unwrap_or(false) {
                    err(out, id, "the exit area must be at least the throat area".into());
                }
            }
            "gas_orifice" | "gas_valve" | "gas_turbine" | "gas_compressor" => {
                for pt in ["a", "b", "in", "out"] {
                    if library::def(&c.kind).and_then(|d| d.interface(pt)).is_some() && !wired(c.id, pt) {
                        warn(out, id, format!("interface '{pt}' is not connected: it opens to the ambient"));
                    }
                }
                if c.kind == "gas_valve" && txt(c, "control") == super::defs::VALVE_CTRL[0] && any_wired(c.id, "crank")
                {
                    warn(
                        out,
                        id,
                        format!(
                            "the 'crank' interface is wired, but 'Opening from' is '{}' — the shaft angle is ignored (switch 'Opening from' to '{}' to use it)",
                            super::defs::VALVE_CTRL[0],
                            super::defs::VALVE_CTRL[1]
                        ),
                    );
                }
            }
            _ => {}
        }
        if matches!(c.kind.as_str(), "gas_volume" | "gas_combustor")
            && txt(c, "chem").starts_with("Detailed")
            && !super::cantera::available()
        {
            warn(
                out,
                id,
                "detailed kinetics need Cantera (scripts/build_cantera.sh): the global one-step model is used instead"
                    .into(),
            );
        }
    }
}
