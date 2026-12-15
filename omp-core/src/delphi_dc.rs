//! Electronics compact thermal modeling (`th_delphi`: JEDEC JESD51-14 2-Resistor & full 7-port
//! DELPHI star+shunt networks) and Data-Center thermal subassembly macros (`dc_rack_macro`,
//! `dc_crac_macro`, `dc_perforated_tile_macro`) (A1-G13a).
//!
//! # Governing equations (SI units)
//!
//! ## 1. JEDEC 2-Resistor & DELPHI Compact Thermal Model (`th_delphi`)
//! * **2-Resistor (JEDEC JESD51-14)**:
//!   Junction node $J$ with thermal capacitance $C_j$ [J/K] and internal power dissipation
//!   $P_{\text{diss}}(t)$ [W] connects to `case` ($C$) and `board` ($B$) through conductances
//!   $G_{jc} = 1/R_{jc}$ and $G_{jb} = 1/R_{jb}$ [W/K]:
//!   $$C_j \frac{dT_j}{dt} + \frac{T_j - T_c}{R_{jc}} + \frac{T_j - T_b}{R_{jb}} = P_{\text{diss}}(t).$$
//!   At steady state with fixed boundary temperatures $T_c, T_b$:
//!   $$T_j = \frac{P_{\text{diss}} + T_c / R_{jc} + T_b / R_{jb}}{1/R_{jc} + 1/R_{jb}}, \qquad
//!     Q_c = \frac{T_j - T_c}{R_{jc}}, \qquad Q_b = \frac{T_j - T_b}{R_{jb}}, \qquad Q_c + Q_b = P_{\text{diss}}.$$
//! * **DELPHI (Star + Shunt, JEDEC JEP126)**:
//!   7-node network (`junction`, `top_inner`, `top_outer`, `bot_inner`, `bot_outer`, `sides`, `leads`)
//!   comprising six star conductances $G_{j,k} = 1/R_{j,k}$ from junction to each surface plus
//!   optional surface-to-surface shunt conductances $G_{ti,to}, G_{bi,bo}, G_{to,s}, G_{bo,l}, G_{s,l}$.
//!   [`stamp_delphi_into_thermal_net`] expands `th_delphi` directly into standard thermal-network
//!   nodes, linear conductances, and power source so OMP's implicit Newton/backward-Euler solver
//!   and discrete adjoints operate on it with zero code duplication.
//!
//! ## 2. Data-Center Thermal Macros (`App 4`)
//! * **IT Server Rack ([`dc_rack_macro`])**:
//!   Total IT load $P_{\text{IT}}(t)$ [W] splits between liquid cold-plate capture
//!   $Q_{\text{liq}} = \alpha_{\text{liq}} P_{\text{IT}}$ and air rejection
//!   $Q_{\text{air}} = (1 - \alpha_{\text{liq}}) P_{\text{IT}}$. With air capacity rate
//!   $C_a = \rho_{\text{air}} c_{p,\text{air}} \dot{V}$ [W/K], steady air temperature rise is
//!   $\Delta T_{\text{rack}} = Q_{\text{air}} / C_a$.
//! * **CRAC / CRAH Air Handler ([`dc_crac_macro`])**:
//!   Return air enters at $T_{\text{ret}}$, fan adds heat $P_{\text{fan}}$ [W] giving
//!   $T_{\text{pre}} = T_{\text{ret}} + P_{\text{fan}} / C_a$, and the chilled-water coil of
//!   effectiveness $\varepsilon \in (0, 1)$ cools the stream toward $T_{\text{chw}}$:
//!   $$Q_{\text{coil}} = \varepsilon\, C_a (T_{\text{pre}} - T_{\text{chw}}), \qquad
//!     T_{\text{sup}} = T_{\text{pre}} - \varepsilon (T_{\text{pre}} - T_{\text{chw}}).$$
//!   In a lumped well-mixed supply plenum node with advective flow $C_a$ and coil conductance
//!   $G_{\text{coil}}$ to $T_{\text{chw}}$, the nodal energy balance yields the exact effectiveness
//!   when $G_{\text{coil}} = C_a \frac{\varepsilon}{1 - \varepsilon}$.
//!   PUE telemetry is $\text{PUE} = (P_{\text{IT}} + P_{\text{fan}} + Q_{\text{coil}}/\text{COP}_{\text{chiller}}) / P_{\text{IT}}$.
//! * **Raised-Floor Perforated Tile ([`dc_perforated_tile_macro`])**:
//!   Open-area ratio $\beta = A_{\text{open}} / A_{\text{tile}} \in (0, 1]$ sets the hydraulic loss
//!   coefficient (ASHRAE TC 9.9 / Idelchik perforated-plate correlation):
//!   $$K(\beta) = \frac{1}{\beta^2}\left(0.5\,(1 - \beta)^{0.75} + (1 - \beta)^{1.375}\right) + \left(\frac{1 - \beta}{\beta}\right)^2,$$
//!   with pressure drop $\Delta p = K(\beta) \frac{1}{2} \rho v^2$ ($v = \dot{V} / A_{\text{tile}}$).
//!   Parallel tiles fed from a common plenum distribute flow in proportion to $A_i / \sqrt{K_i}$.

use crate::assemble::P;
use crate::library::{choice, func, interface, num, Cat, CompDef, Dim, Domain, InterfaceDef, Side};
use crate::model::{Component, Connection, FnSpec, InterfaceRef, Project, Value};
use crate::subassembly::{SubDef, SubParam, SubPort, SubTarget};
use crate::validate::Issue;
use std::collections::BTreeMap;

/// Standard air density at 20–25 °C [kg/m³].
pub const AIR_RHO_STD: f64 = 1.18;
/// Standard air specific heat capacity [J/(kg·K)].
pub const AIR_CP_STD: f64 = 1005.0;
/// Standard water density [kg/m³].
pub const WATER_RHO_STD: f64 = 997.0;
/// Standard water specific heat capacity [J/(kg·K)].
pub const WATER_CP_STD: f64 = 4182.0;

/// Supported compact thermal network topologies for `th_delphi`.
pub const DELPHI_MODES: &[&str] = &["2-Resistor (JEDEC)", "DELPHI (Star + Shunt)"];

/// Whether `kind` is the `th_delphi` compact thermal model component.
pub fn is_delphi(kind: &str) -> bool {
    kind == "th_delphi"
}

fn hp(name: &str, side: Side) -> InterfaceDef {
    interface(name, Domain::Heat, false, side)
}

/// Mode-aware interfaces for a placed `th_delphi` component (for `library::interfaces_of`).
pub fn delphi_interfaces(c: &Component) -> Vec<InterfaceDef> {
    let mode = match c.params.get("mode") {
        Some(Value::Choice(s)) | Some(Value::Text(s)) => s.as_str(),
        _ => DELPHI_MODES[0],
    };
    if mode == DELPHI_MODES[1] {
        vec![
            hp("junction", Side::Left),
            hp("top_inner", Side::Top),
            hp("top_outer", Side::Top),
            hp("bot_inner", Side::Bottom),
            hp("bot_outer", Side::Bottom),
            hp("sides", Side::Right),
            hp("leads", Side::Right),
        ]
    } else {
        vec![
            hp("junction", Side::Left),
            hp("case", Side::Top),
            hp("board", Side::Bottom),
        ]
    }
}

/// Component library definitions for electronics compact thermal modeling (`th_delphi`).
pub fn delphi_defs() -> Vec<CompDef> {
    vec![CompDef {
        kind: "th_delphi",
        name: "IC Compact Thermal (2R / DELPHI)",
        dim: Dim::D0,
        cat: Cat::Thermal,
        also: &[Dim::D3],
        icon: "IC",
        chrono: "Thermal network: JEDEC JESD51-14 2-Resistor or 7-port DELPHI star+shunt compact thermal model",
        description: "Boundary-condition-independent compact thermal model for IC packages and power modules. In '2-Resistor (JEDEC)' mode it models junction-to-case R_jc and junction-to-board R_jb paths with junction heat capacity C_j and internal power dissipation P_diss(t). In 'DELPHI (Star + Shunt)' mode it expands into the full 7-port JEDEC/DELPHI network (junction, top_inner, top_outer, bot_inner, bot_outer, sides, leads) with star resistances and optional surface-to-surface shunts. Expands directly into the lumped thermal network solver and preserves exact discrete adjoints.",
        // Static superset of all ports (mode-specific subset returned by delphi_interfaces).
        interfaces: vec![
            hp("junction", Side::Left),
            hp("case", Side::Top),
            hp("board", Side::Bottom),
            hp("top_inner", Side::Top),
            hp("top_outer", Side::Top),
            hp("bot_inner", Side::Bottom),
            hp("bot_outer", Side::Bottom),
            hp("sides", Side::Right),
            hp("leads", Side::Right),
        ],
        params: vec![
            choice("mode", "Model topology", "Main", DELPHI_MODES, DELPHI_MODES[0])
                .help("Compact thermal network topology: 2-Resistor (JEDEC JESD51-14 junction-to-case/board) or 7-port DELPHI (JEDEC JEP126 star + surface shunts)."),
            func("p_diss", "Junction power dissipation P_diss", "Main", "t [s]", "W", FnSpec::Const { v: 10.0 })
                .help("Internal die power injected into the junction node (adds to any circuit heat interface wired to 'junction')."),
            num("c_j", "Junction heat capacity C_j", "Main", "J/K", 0.5)
                .help("Lumped thermal capacitance of the die / active silicon volume."),
            num("T0", "Initial junction temperature T0", "Initial state", "K", 298.15),
            // 2-Resistor JEDEC parameters
            num("r_jc", "Junction-to-case resistance R_jc", "2-Resistor (JEDEC)", "K/W", 1.5)
                .when("mode", &["2-Resistor (JEDEC)"])
                .help("Thermal resistance R_jc [K/W] from the die junction to the top package case port (must be positive)."),
            num("r_jb", "Junction-to-board resistance R_jb", "2-Resistor (JEDEC)", "K/W", 6.0)
                .when("mode", &["2-Resistor (JEDEC)"])
                .help("Thermal resistance R_jb [K/W] from the die junction to the printed-circuit board port (must be positive)."),
            // Full DELPHI star resistances (0 or >= 1e12 = open branch)
            num("r_j_ti", "R_j,top_inner", "DELPHI Star", "K/W", 2.0)
                .when("mode", &["DELPHI (Star + Shunt)"])
                .help("Star thermal resistance [K/W] from junction to the inner top package surface (0 or >= 1e12 leaves the branch open)."),
            num("r_j_to", "R_j,top_outer", "DELPHI Star", "K/W", 8.0)
                .when("mode", &["DELPHI (Star + Shunt)"])
                .help("Star thermal resistance [K/W] from junction to the outer top package surface (0 or >= 1e12 leaves the branch open)."),
            num("r_j_bi", "R_j,bot_inner", "DELPHI Star", "K/W", 4.0)
                .when("mode", &["DELPHI (Star + Shunt)"])
                .help("Star thermal resistance [K/W] from junction to the inner bottom package surface (0 or >= 1e12 leaves the branch open)."),
            num("r_j_bo", "R_j,bot_outer", "DELPHI Star", "K/W", 10.0)
                .when("mode", &["DELPHI (Star + Shunt)"])
                .help("Star thermal resistance [K/W] from junction to the outer bottom package surface (0 or >= 1e12 leaves the branch open)."),
            num("r_j_s", "R_j,sides", "DELPHI Star", "K/W", 18.0)
                .when("mode", &["DELPHI (Star + Shunt)"])
                .help("Star thermal resistance [K/W] from junction to the package side walls (0 or >= 1e12 leaves the branch open)."),
            num("r_j_l", "R_j,leads", "DELPHI Star", "K/W", 12.0)
                .when("mode", &["DELPHI (Star + Shunt)"])
                .help("Star thermal resistance [K/W] from junction to the package leads / solder balls (0 or >= 1e12 leaves the branch open)."),
            // Optional surface-to-surface shunts (0 = omitted / open)
            num("r_ti_to", "Shunt R_top_inner,top_outer (0: open)", "DELPHI Shunts", "K/W", 0.0)
                .when("mode", &["DELPHI (Star + Shunt)"])
                .help("Optional surface-to-surface thermal shunt resistance [K/W] between top_inner and top_outer (0 omits the shunt)."),
            num("r_bi_bo", "Shunt R_bot_inner,bot_outer (0: open)", "DELPHI Shunts", "K/W", 0.0)
                .when("mode", &["DELPHI (Star + Shunt)"])
                .help("Optional surface-to-surface thermal shunt resistance [K/W] between bot_inner and bot_outer (0 omits the shunt)."),
            num("r_to_s", "Shunt R_top_outer,sides (0: open)", "DELPHI Shunts", "K/W", 0.0)
                .when("mode", &["DELPHI (Star + Shunt)"])
                .help("Optional surface-to-surface thermal shunt resistance [K/W] between top_outer and sides (0 omits the shunt)."),
            num("r_bo_l", "Shunt R_bot_outer,leads (0: open)", "DELPHI Shunts", "K/W", 0.0)
                .when("mode", &["DELPHI (Star + Shunt)"])
                .help("Optional surface-to-surface thermal shunt resistance [K/W] between bot_outer and leads (0 omits the shunt)."),
            num("r_s_l", "Shunt R_sides,leads (0: open)", "DELPHI Shunts", "K/W", 0.0)
                .when("mode", &["DELPHI (Star + Shunt)"])
                .help("Optional surface-to-surface thermal shunt resistance [K/W] between sides and leads (0 omits the shunt)."),
        ],
    }]
}

/// Active compact thermal topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DelphiMode {
    TwoResistor,
    Delphi,
}

/// One conductive thermal branch produced by expanding a `th_delphi` component.
#[derive(Clone, Debug, PartialEq)]
pub struct DelphiBranch {
    /// Short branch tag (e.g. `"jc"`, `"jb"`, `"j-ti"`, `"ti-to"`).
    pub label: String,
    /// Port name at end A.
    pub port_a: &'static str,
    /// Port name at end B.
    pub port_b: &'static str,
    /// Conductance $G = 1/R$ [W/K].
    pub g: f64,
}

/// Thermal-network expansion of a single `th_delphi` component.
#[derive(Clone, Debug, PartialEq)]
pub struct DelphiExpansion {
    pub comp_name: String,
    pub mode: DelphiMode,
    /// Junction thermal capacitance $C_j$ [J/K].
    pub c_j: f64,
    /// Initial temperature $T_0$ [K].
    pub t0: f64,
    /// Internal junction power dissipation $P_{\text{diss}}(t)$ [W].
    pub p_diss: FnSpec,
    /// Active port names for this mode.
    pub ports: Vec<&'static str>,
    /// Conductive branches $G = 1/R$ [W/K] between port pairs.
    pub branches: Vec<DelphiBranch>,
}

fn d_num(p: &P<'_>, key: &str) -> Result<f64, String> {
    if p.comp.params.contains_key(key) {
        return p.num(key);
    }
    let def = delphi_defs().into_iter().next().unwrap();
    match def.param(key).map(|pd| &pd.default) {
        Some(Value::Num(v)) => Ok(*v),
        _ => Ok(0.0),
    }
}

fn d_choice(p: &P<'_>, key: &str) -> String {
    if p.comp.params.contains_key(key) {
        return p.choice(key);
    }
    let def = delphi_defs().into_iter().next().unwrap();
    def.param(key).map(|pd| pd.default.display()).unwrap_or_default()
}

fn d_func(p: &P<'_>, key: &str) -> FnSpec {
    if p.comp.params.contains_key(key) {
        return p.func(key);
    }
    let def = delphi_defs().into_iter().next().unwrap();
    match def.param(key).map(|pd| &pd.default) {
        Some(Value::Func(f)) => f.clone(),
        _ => FnSpec::Const { v: 0.0 },
    }
}

/// Expands a `th_delphi` component into its thermal-network primitive specification (ports,
/// conductances $G = 1/R$, junction capacitance $C_j$, and power source $P_{\text{diss}}$).
pub fn expand_delphi(p: &P<'_>) -> Result<DelphiExpansion, String> {
    let ctx = |e: String| format!("{}: {e}", p.comp.name);
    let mode_str = d_choice(p, "mode");
    let mode = if mode_str == DELPHI_MODES[1] {
        DelphiMode::Delphi
    } else {
        DelphiMode::TwoResistor
    };
    let c_j = d_num(p, "c_j").map_err(ctx)?;
    if c_j < 0.0 {
        return Err(ctx("junction heat capacity C_j must not be negative".into()));
    }
    let t0 = d_num(p, "T0").map_err(ctx)?;
    if t0 <= 0.0 {
        return Err(ctx("initial temperature T0 must be positive [K]".into()));
    }
    let p_diss = d_func(p, "p_diss");

    let mut branches = Vec::new();
    let mut push_r = |label: &str, pa: &'static str, pb: &'static str, r: f64, required: bool| -> Result<(), String> {
        if r < 0.0 || !r.is_finite() {
            return Err(ctx(format!("thermal resistance for '{label}' must be finite and non-negative")));
        }
        if required && r <= 0.0 {
            return Err(ctx(format!("thermal resistance for '{label}' must be positive")));
        }
        if r > 0.0 && r < 1e12 {
            branches.push(DelphiBranch { label: label.to_string(), port_a: pa, port_b: pb, g: 1.0 / r });
        }
        Ok(())
    };

    let ports = match mode {
        DelphiMode::TwoResistor => {
            push_r("jc", "junction", "case", d_num(p, "r_jc").map_err(ctx)?, true)?;
            push_r("jb", "junction", "board", d_num(p, "r_jb").map_err(ctx)?, true)?;
            vec!["junction", "case", "board"]
        }
        DelphiMode::Delphi => {
            // Star branches (positive finite resistance; 0 disables an unused surface branch)
            push_r("j-ti", "junction", "top_inner", d_num(p, "r_j_ti").map_err(ctx)?, false)?;
            push_r("j-to", "junction", "top_outer", d_num(p, "r_j_to").map_err(ctx)?, false)?;
            push_r("j-bi", "junction", "bot_inner", d_num(p, "r_j_bi").map_err(ctx)?, false)?;
            push_r("j-bo", "junction", "bot_outer", d_num(p, "r_j_bo").map_err(ctx)?, false)?;
            push_r("j-s", "junction", "sides", d_num(p, "r_j_s").map_err(ctx)?, false)?;
            push_r("j-l", "junction", "leads", d_num(p, "r_j_l").map_err(ctx)?, false)?;
            // Optional surface-to-surface shunts
            push_r("ti-to", "top_inner", "top_outer", d_num(p, "r_ti_to").map_err(ctx)?, false)?;
            push_r("bi-bo", "bot_inner", "bot_outer", d_num(p, "r_bi_bo").map_err(ctx)?, false)?;
            push_r("to-s", "top_outer", "sides", d_num(p, "r_to_s").map_err(ctx)?, false)?;
            push_r("bo-l", "bot_outer", "leads", d_num(p, "r_bo_l").map_err(ctx)?, false)?;
            push_r("s-l", "sides", "leads", d_num(p, "r_s_l").map_err(ctx)?, false)?;
            if branches.is_empty() {
                return Err(ctx("DELPHI model requires at least one positive thermal resistance".into()));
            }
            vec!["junction", "top_inner", "top_outer", "bot_inner", "bot_outer", "sides", "leads"]
        }
    };

    Ok(DelphiExpansion {
        comp_name: p.comp.name.clone(),
        mode,
        c_j,
        t0,
        p_diss,
        ports,
        branches,
    })
}

/// Stamps a `th_delphi` component into OMP's lumped thermal network (`thermal_net.rs`) using
/// three caller-supplied callbacks:
/// * `ensure_port_node(port_name, add_cap, t0) -> Result<TNode, String>`: resolves a port to its
///   existing wired thermal node (or creates an internal floating node when the port is open),
///   adding `add_cap` [J/K] and initializing temperature `t0` [K].
/// * `add_conductance(link_label, node_a, node_b, g_w_per_k) -> Result<(), String>`: appends a
///   linear thermal conductance link $G = 1/R$ [W/K] between `node_a` and `node_b`.
/// * `add_junction_source(comp_name, junction_node, p_diss) -> Result<(), String>`: attaches the
///   junction heat source $P_{\text{diss}}(t)$ [W] and junction temperature telemetry channel.
pub fn stamp_delphi_into_thermal_net<TNode, FNode, FLink, FSource>(
    p: &P<'_>,
    mut ensure_port_node: FNode,
    mut add_conductance: FLink,
    mut add_junction_source: FSource,
) -> Result<DelphiExpansion, String>
where
    TNode: Copy,
    FNode: FnMut(&'static str, f64, f64) -> Result<TNode, String>,
    FLink: FnMut(String, TNode, TNode, f64) -> Result<(), String>,
    FSource: FnMut(String, TNode, FnSpec) -> Result<(), String>,
{
    let exp = expand_delphi(p)?;
    let mut node_map: BTreeMap<&'static str, TNode> = BTreeMap::new();
    for &port in &exp.ports {
        let cap = if port == "junction" { exp.c_j } else { 0.0 };
        let node = ensure_port_node(port, cap, exp.t0)?;
        node_map.insert(port, node);
    }
    let j_node = node_map["junction"];
    add_junction_source(exp.comp_name.clone(), j_node, exp.p_diss.clone())?;
    for br in &exp.branches {
        let na = node_map[br.port_a];
        let nb = node_map[br.port_b];
        add_conductance(format!("{} [{}]", exp.comp_name, br.label), na, nb, br.g)?;
    }
    Ok(exp)
}

/// Exact analytic steady-state JEDEC JESD51-14 2-Resistor solution for scorecard & test validation.
///
/// Given junction power dissipation $P_{\text{diss}}$ [W], resistances $R_{jc}, R_{jb}$ [K/W],
/// and fixed boundary temperatures $T_{\text{case}}, T_{\text{board}}$ [K], returns
/// `(T_junction [K], Q_case [W], Q_board [W])` with $Q_{\text{case}} + Q_{\text{board}} = P_{\text{diss}}$.
pub fn verify_jedec_2r_analytic(
    p_diss: f64,
    r_jc: f64,
    r_jb: f64,
    t_case: f64,
    t_board: f64,
) -> (f64, f64, f64) {
    let g_jc = 1.0 / r_jc;
    let g_jb = 1.0 / r_jb;
    let t_j = (p_diss + g_jc * t_case + g_jb * t_board) / (g_jc + g_jb);
    let q_case = (t_j - t_case) * g_jc;
    let q_board = (t_j - t_board) * g_jb;
    (t_j, q_case, q_board)
}

/// Nodal steady-state solution of a `th_delphi` compact thermal network.
#[derive(Clone, Debug, PartialEq)]
pub struct DelphiSolution {
    /// Port temperatures [K].
    pub temps: BTreeMap<String, f64>,
    /// Branch heat flows $Q_{a \to b} = G(T_a - T_b)$ [W].
    pub branch_flows: BTreeMap<String, f64>,
    /// Net heat leaving each fixed-temperature boundary port [W] (sums to $P_{\text{diss}}$).
    pub boundary_flows: BTreeMap<String, f64>,
}

/// Solves the exact steady-state nodal conductance system $G \cdot T = P$ of an expanded
/// `th_delphi` network with fixed boundary temperatures on the ports specified in `fixed_temps`.
pub fn solve_delphi_steady(
    exp: &DelphiExpansion,
    fixed_temps: &BTreeMap<&str, f64>,
    t: f64,
) -> Result<DelphiSolution, String> {
    if fixed_temps.is_empty() {
        return Err("at least one boundary port must have a fixed temperature".into());
    }
    let n = exp.ports.len();
    let idx: BTreeMap<&str, usize> = exp.ports.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    let mut a = vec![vec![0.0; n]; n];
    let mut rhs = vec![0.0; n];

    // Assemble nodal conductance matrix G
    for br in &exp.branches {
        let ia = idx[br.port_a];
        let ib = idx[br.port_b];
        a[ia][ia] += br.g;
        a[ib][ib] += br.g;
        a[ia][ib] -= br.g;
        a[ib][ia] -= br.g;
    }
    let j_idx = idx["junction"];
    let p_val = exp.p_diss.eval(t);
    rhs[j_idx] += p_val;

    // Enforce Dirichlet boundary temperatures cleanly on fixed ports
    let mut is_fixed = vec![false; n];
    for (&port, &t_fix) in fixed_temps {
        let Some(&i) = idx.get(port) else {
            return Err(format!("unknown DELPHI port '{port}'"));
        };
        is_fixed[i] = true;
        for row_val in &mut a[i] {
            *row_val = 0.0;
        }
        a[i][i] = 1.0;
        rhs[i] = t_fix;
    }

    let sol = solve_linear_dense(a, rhs).ok_or_else(|| "singular DELPHI thermal conductance matrix (check disconnected nodes)".to_string())?;

    let mut temps = BTreeMap::new();
    for (i, &port) in exp.ports.iter().enumerate() {
        temps.insert(port.to_string(), sol[i]);
    }
    let mut branch_flows = BTreeMap::new();
    let mut net_into = vec![0.0; n];
    for br in &exp.branches {
        let ia = idx[br.port_a];
        let ib = idx[br.port_b];
        let q = br.g * (sol[ia] - sol[ib]);
        branch_flows.insert(br.label.clone(), q);
        net_into[ia] -= q;
        net_into[ib] += q;
    }
    let mut boundary_flows = BTreeMap::new();
    for (i, &port) in exp.ports.iter().enumerate() {
        if is_fixed[i] {
            // Heat leaving the network into the Dirichlet boundary = net heat flowing into node i + any direct P_diss at i
            let extra = if i == j_idx { p_val } else { 0.0 };
            boundary_flows.insert(port.to_string(), net_into[i] + extra);
        }
    }

    Ok(DelphiSolution { temps, branch_flows, boundary_flows })
}

fn solve_linear_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for k in 0..n {
        let mut piv = k;
        let mut best = a[k][k].abs();
        for i in (k + 1)..n {
            let v = a[i][k].abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if best < 1e-15 {
            return None;
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        let d = a[k][k];
        for i in (k + 1)..n {
            let f = a[i][k] / d;
            a[i][k] = 0.0;
            for j in (k + 1)..n {
                a[i][j] -= f * a[k][j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

/// Validation checks for `th_delphi` components in `project`.
pub fn validate_delphi(project: &Project, out: &mut Vec<Issue>) {
    for c in project.components.iter().filter(|c| is_delphi(&c.kind)) {
        let p = P { comp: c, project, case: 0 };
        if let Err(msg) = expand_delphi(&p) {
            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
            continue;
        }
        // Warn if none of the external boundary ports are wired
        let ports = delphi_interfaces(c);
        let any_boundary_wired = ports.iter().filter(|i| i.name != "junction").any(|iface| {
            project.connections.iter().any(|cn| {
                (cn.a.comp == c.id && cn.a.interface == iface.name)
                    || (cn.b.comp == c.id && cn.b.interface == iface.name)
            })
        });
        if !any_boundary_wired {
            out.push(Issue {
                error: false,
                comp: Some(c.id),
                conn: None,
                msg: "no external thermal surface port is connected (package is completely insulated)".into(),
            });
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Data-Center Thermal Macros (App 4): Rack, CRAC/CRAH, Perforated Tile
// ------------------------------------------------------------------------------------------------

fn make_comp(id: u32, kind: &str, name: &str, pos: [f32; 2], params: Vec<(&str, Value)>) -> Component {
    Component {
        id,
        kind: kind.into(),
        name: name.into(),
        pos,
        params: params.into_iter().map(|(k, v)| (k.into(), v)).collect(),
        note: String::new(),
        legacy_fe: None,
        interface_places: BTreeMap::new(),
        size: None,
        image: None,
        units: BTreeMap::new(),
        fn_exprs: BTreeMap::new(),
        sub: None,
        geom: None,
        mag_regions: None,
        material: None,
        table_links: Default::default(),
        cad_link: None,
    }
}

fn wire(a: u32, ai: &str, b: u32, bi: &str) -> Connection {
    Connection {
        a: InterfaceRef { comp: a, interface: ai.into() },
        b: InterfaceRef { comp: b, interface: bi.into() },
        pts: vec![],
        ends: None,
        auto_sides: true,
        free_segs: vec![],
    }
}

/// Configuration for a data-center IT server rack macro ([`dc_rack_macro`]).
#[derive(Clone, Debug)]
pub struct DcRackSpec {
    pub name: String,
    /// Time-dependent IT electrical power load $P_{\text{IT}}(t)$ [W].
    pub p_it: FnSpec,
    /// Design IT power [W] used to size airflow when `airflow_m3s` is `None`.
    pub p_it_design: f64,
    /// Explicit rack volumetric airflow $\dot{V}$ [m³/s]; if `None`, sized from `delta_t_design`.
    pub airflow_m3s: Option<f64>,
    /// Design air temperature rise $\Delta T_{\text{rack}}$ [K] (used when `airflow_m3s` is `None`).
    pub delta_t_design: f64,
    /// Fraction of IT heat captured by direct-to-chip liquid cold plates $\alpha_{\text{liq}} \in [0, 1]$.
    pub alpha_liq: f64,
    /// Lumped server + rack chassis thermal mass $C_{\text{rack}}$ [J/K].
    pub c_rack: f64,
    /// Effective server-to-exhaust-air thermal resistance [K/W].
    pub r_server_air: f64,
    /// Effective cold-plate-to-liquid thermal resistance [K/W].
    pub r_cold_plate: f64,
    /// Air density [kg/m³].
    pub rho_air: f64,
    /// Air specific heat [J/(kg·K)].
    pub cp_air: f64,
    /// Initial temperature [K].
    pub t0: f64,
}

impl Default for DcRackSpec {
    fn default() -> Self {
        DcRackSpec {
            name: "DC_Rack".into(),
            p_it: FnSpec::Const { v: 10_000.0 },
            p_it_design: 10_000.0,
            airflow_m3s: None,
            delta_t_design: 15.0,
            alpha_liq: 0.0,
            c_rack: 2.5e5,
            r_server_air: 0.002,
            r_cold_plate: 0.001,
            rho_air: AIR_RHO_STD,
            cp_air: AIR_CP_STD,
            t0: 295.15,
        }
    }
}

/// Computes the rack volumetric airflow $\dot{V}$ [m³/s] from `airflow_m3s` or design $\Delta T_{\text{rack}}$.
pub fn dc_rack_airflow_m3s(spec: &DcRackSpec) -> f64 {
    if let Some(v) = spec.airflow_m3s {
        return v.max(0.0);
    }
    let alpha = spec.alpha_liq.clamp(0.0, 1.0);
    let q_air_design = (1.0 - alpha) * spec.p_it_design.max(0.0);
    let denom = (spec.rho_air * spec.cp_air * spec.delta_t_design).max(1e-9);
    q_air_design / denom
}

/// Steady-state analytic temperatures and heat split of a data-center IT rack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcRackSteady {
    pub t_air_out: f64,
    pub t_server: f64,
    pub t_cold_plate: f64,
    pub q_air: f64,
    pub q_liq: f64,
    pub delta_t_air: f64,
    pub airflow_m3s: f64,
}

/// Analytic steady-state energy balance of `spec` at intake air temperature `t_air_in` [K] and
/// liquid cold-plate manifold temperature `t_liq` [K].
pub fn dc_rack_steady(spec: &DcRackSpec, t_air_in: f64, t_liq: f64, t: f64) -> DcRackSteady {
    let p_it = spec.p_it.eval(t).max(0.0);
    let alpha = spec.alpha_liq.clamp(0.0, 1.0);
    let q_liq = alpha * p_it;
    let q_air = (1.0 - alpha) * p_it;
    let vdot = dc_rack_airflow_m3s(spec);
    let c_air = spec.rho_air * spec.cp_air * vdot;
    let delta_t_air = if c_air > 1e-12 { q_air / c_air } else { 0.0 };
    let t_air_out = t_air_in + delta_t_air;
    let t_server = t_air_out + q_air * spec.r_server_air.max(0.0);
    let t_cold_plate = t_liq + q_liq * spec.r_cold_plate.max(0.0);
    DcRackSteady { t_air_out, t_server, t_cold_plate, q_air, q_liq, delta_t_air, airflow_m3s: vdot }
}

/// Builds a ready-to-use [`SubDef`] macro for a hybrid air / liquid-cooled data-center IT rack.
///
/// Exposed ports:
/// * `air_in` (Left, `Domain::Heat`) — cold-aisle intake air
/// * `air_out` (Right, `Domain::Heat`) — hot-aisle exhaust air
/// * `liquid` (Bottom, `Domain::Heat`) — direct-to-chip cold-plate liquid manifold
/// * `chassis` (Top, `Domain::Heat`) — server thermal mass node (temperature sensor / extra loads)
pub fn dc_rack_macro(spec: &DcRackSpec) -> SubDef {
    let alpha = spec.alpha_liq.clamp(0.0, 1.0);
    let p0 = spec.p_it.eval(0.0).max(0.0);
    let q_air_fn = scale_fnspec(&spec.p_it, 1.0 - alpha);
    let q_liq_fn = scale_fnspec(&spec.p_it, alpha);
    let airflow_lpm = dc_rack_airflow_m3s(spec) * 60_000.0;

    let components = vec![
        // 1: intake air plenum (small air thermal mass)
        make_comp(1, "th_mass", "intake_air", [-180.0, 0.0], vec![
            ("c", Value::Num(100.0)),
            ("T0", Value::Num(spec.t0)),
        ]),
        // 2: exhaust air plenum
        make_comp(2, "th_mass", "exhaust_air", [180.0, 0.0], vec![
            ("c", Value::Num(100.0)),
            ("T0", Value::Num(spec.t0)),
        ]),
        // 3: advective airflow through rack
        make_comp(3, "th_flow", "rack_airflow", [0.0, 0.0], vec![
            ("q", Value::Num(airflow_lpm)),
            ("rho", Value::Num(spec.rho_air)),
            ("cp", Value::Num(spec.cp_air)),
            ("p_heat", Value::Num(0.0)),
        ]),
        // 4: server chassis thermal mass
        make_comp(4, "th_mass", "server_mass", [0.0, -110.0], vec![
            ("c", Value::Num(spec.c_rack.max(1.0))),
            ("T0", Value::Num(spec.t0)),
        ]),
        // 5: IT air-side heat dissipation (1 - alpha_liq) * P_IT(t)
        make_comp(5, "th_heat_source", "it_air_heat", [-120.0, -110.0], vec![
            ("P", Value::Func(q_air_fn)),
        ]),
        // 6: heatsink / chassis-to-exhaust-air thermal path
        make_comp(6, "th_conduction", "server_to_air", [120.0, -70.0], vec![
            ("mode", Value::Choice("Thermal resistance".into())),
            ("r", Value::Num(spec.r_server_air.max(1e-6))),
        ]),
        // 7: cold-plate thermal node
        make_comp(7, "th_mass", "cold_plate", [0.0, 110.0], vec![
            ("c", Value::Num((0.05 * spec.c_rack).max(100.0))),
            ("T0", Value::Num(spec.t0)),
        ]),
        // 8: IT liquid-side heat dissipation alpha_liq * P_IT(t)
        make_comp(8, "th_heat_source", "it_liq_heat", [-120.0, 110.0], vec![
            ("P", Value::Func(q_liq_fn)),
        ]),
        // 9: cold-plate-to-coolant manifold thermal resistance
        make_comp(9, "th_conduction", "cold_plate_r", [120.0, 110.0], vec![
            ("mode", Value::Choice("Thermal resistance".into())),
            ("r", Value::Num(spec.r_cold_plate.max(1e-6))),
        ]),
        // 10: liquid interface node
        make_comp(10, "th_mass", "liquid_port", [220.0, 110.0], vec![
            ("c", Value::Num(50.0)),
            ("T0", Value::Num(spec.t0)),
        ]),
    ];

    let connections = vec![
        wire(1, "node", 3, "in"),
        wire(3, "out", 2, "node"),
        wire(5, "node", 4, "node"),
        wire(4, "node", 6, "a"),
        wire(6, "b", 2, "node"),
        wire(8, "node", 7, "node"),
        wire(7, "node", 9, "a"),
        wire(9, "b", 10, "node"),
    ];

    let ports = vec![
        SubPort { name: "air_in".into(), comp: 1, interface: "node".into(), side: Some(Side::Left) },
        SubPort { name: "air_out".into(), comp: 2, interface: "node".into(), side: Some(Side::Right) },
        SubPort { name: "liquid".into(), comp: 10, interface: "node".into(), side: Some(Side::Bottom) },
        SubPort { name: "chassis".into(), comp: 4, interface: "node".into(), side: Some(Side::Top) },
    ];

    let params = vec![
        SubParam {
            name: "p_air".into(),
            label: "Air-cooled IT heat [W]".into(),
            help: "Heat rejected to the rack airflow (1 - alpha_liq) * P_IT.".into(),
            default: Value::Func(FnSpec::Const { v: (1.0 - alpha) * p0 }),
            targets: vec![SubTarget { comp: 5, key: "P".into() }],
        },
        SubParam {
            name: "p_liq".into(),
            label: "Liquid-cooled IT heat [W]".into(),
            help: "Heat captured by the liquid cold plate alpha_liq * P_IT.".into(),
            default: Value::Func(FnSpec::Const { v: alpha * p0 }),
            targets: vec![SubTarget { comp: 8, key: "P".into() }],
        },
        SubParam {
            name: "airflow_lpm".into(),
            label: "Rack airflow [L/min]".into(),
            help: "Volumetric airflow through the server rack.".into(),
            default: Value::Num(airflow_lpm),
            targets: vec![SubTarget { comp: 3, key: "q".into() }],
        },
        SubParam {
            name: "c_rack".into(),
            label: "Server thermal mass [J/K]".into(),
            help: "Lumped heat capacity of the IT equipment and rack chassis.".into(),
            default: Value::Num(spec.c_rack),
            targets: vec![SubTarget { comp: 4, key: "c".into() }],
        },
    ];

    SubDef {
        name: spec.name.clone(),
        description: format!(
            "Data-center IT server rack macro: P_IT = {:.0} W, alpha_liq = {:.0}%, airflow = {:.3} m³/s.",
            p0,
            alpha * 100.0,
            dc_rack_airflow_m3s(spec)
        ),
        components,
        connections,
        notes: vec![],
        next_id: 11,
        ports,
        params,
        default_fidelity: String::new(),
        variants: BTreeMap::new(),
    }
}

fn scale_fnspec(f: &FnSpec, s: f64) -> FnSpec {
    match f {
        FnSpec::Const { v } => FnSpec::Const { v: v * s },
        FnSpec::Ramp { y0, slope } => FnSpec::Ramp { y0: y0 * s, slope: slope * s },
        FnSpec::Sine { amp, freq, phase, offset } => FnSpec::Sine { amp: amp * s, freq: *freq, phase: *phase, offset: offset * s },
        FnSpec::Step { t0, y0, t1, y1 } => FnSpec::Step { t0: *t0, y0: y0 * s, t1: *t1, y1: y1 * s },
        FnSpec::Pulse { t_on, t_off, value } => FnSpec::Pulse { t_on: *t_on, t_off: *t_off, value: value * s },
        FnSpec::Table { pts } => FnSpec::Table { pts: pts.iter().map(|p| [p[0], p[1] * s]).collect() },
        FnSpec::Poly { c } => FnSpec::Poly { c: c.iter().map(|ci| ci * s).collect() },
        FnSpec::File { path, x_col, y_col, scale, pts } => FnSpec::File {
            path: path.clone(),
            x_col: *x_col,
            y_col: *y_col,
            scale: scale * s,
            pts: pts.iter().map(|p| [p[0], p[1] * s]).collect(),
        },
    }
}

/// Configuration for a data-center CRAC/CRAH air-handler macro ([`dc_crac_macro`]).
#[derive(Clone, Debug)]
pub struct DcCracSpec {
    pub name: String,
    /// Target supply air temperature setpoint $T_{\text{sup}}$ [K].
    pub t_sup_set: f64,
    /// Chilled-water supply temperature $T_{\text{chw}}$ [K].
    pub t_chw: f64,
    /// Chilled-water cooling coil effectiveness $\varepsilon \in (0, 1)$.
    pub coil_eff: f64,
    /// CRAC supply fan volumetric airflow [m³/s].
    pub airflow_m3s: f64,
    /// CRAC supply fan electrical power $P_{\text{fan}}$ [W] (added to airstream as heat).
    pub p_fan: f64,
    /// Chiller plant coefficient of performance $\text{COP}_{\text{chiller}}$ [-].
    pub cop_chiller: f64,
    /// Air density [kg/m³].
    pub rho_air: f64,
    /// Air specific heat [J/(kg·K)].
    pub cp_air: f64,
    /// When true, holds the supply plenum at `t_sup_set` via a Fixed Temperature boundary.
    /// When false, models the physical coil conductance $G_{\text{coil}} = C_a \frac{\varepsilon}{1 - \varepsilon}$ to `chw`.
    pub use_fixed_setpoint: bool,
}

impl Default for DcCracSpec {
    fn default() -> Self {
        DcCracSpec {
            name: "DC_CRAC".into(),
            t_sup_set: 291.15, // 18 °C
            t_chw: 280.15,     // 7 °C
            coil_eff: 0.80,
            airflow_m3s: 4.0,
            p_fan: 1500.0,
            cop_chiller: 4.5,
            rho_air: AIR_RHO_STD,
            cp_air: AIR_CP_STD,
            use_fixed_setpoint: false,
        }
    }
}

/// Steady-state CRAC/CRAH cooling performance & data-center PUE telemetry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcPueTelemetry {
    pub t_pre_coil: f64,
    pub t_supply: f64,
    pub q_coil: f64,
    pub p_fan: f64,
    pub p_chiller: f64,
    pub p_it: f64,
    pub pue: f64,
}

/// Computes CRAC supply temperature, cooling coil heat rejection, chiller electrical power, and
/// facility Power Usage Effectiveness (PUE) at return air temperature `t_return` [K] and total
/// IT load `p_it` [W].
pub fn dc_crac_telemetry(spec: &DcCracSpec, t_return: f64, p_it: f64) -> DcPueTelemetry {
    let c_air = (spec.rho_air * spec.cp_air * spec.airflow_m3s).max(1e-9);
    let p_fan = spec.p_fan.max(0.0);
    let t_pre_coil = t_return + p_fan / c_air;
    let eps = spec.coil_eff.clamp(0.0, 0.9999);
    let q_max = (eps * c_air * (t_pre_coil - spec.t_chw)).max(0.0);
    let (t_supply, q_coil) = if spec.use_fixed_setpoint {
        let q_req = (c_air * (t_pre_coil - spec.t_sup_set)).max(0.0);
        let q_act = q_req.min(q_max);
        (t_pre_coil - q_act / c_air, q_act)
    } else {
        let t_sup = t_pre_coil - eps * (t_pre_coil - spec.t_chw).max(0.0);
        (t_sup, q_max)
    };
    let p_chiller = if spec.cop_chiller > 1e-9 { q_coil / spec.cop_chiller } else { 0.0 };
    let pue = if p_it > 1e-9 { (p_it + p_fan + p_chiller) / p_it } else { 1.0 };
    DcPueTelemetry { t_pre_coil, t_supply, q_coil, p_fan, p_chiller, p_it, pue }
}

/// Builds a ready-to-use [`SubDef`] macro for a data-center CRAC/CRAH air handler.
///
/// Exposed ports:
/// * `air_return` (Left, `Domain::Heat`) — hot-aisle return air inlet
/// * `air_supply` (Right, `Domain::Heat`) — cold-aisle / raised-floor supply air outlet
/// * `chw` (Bottom, `Domain::Heat`) — chilled-water coil interface
pub fn dc_crac_macro(spec: &DcCracSpec) -> SubDef {
    let airflow_lpm = spec.airflow_m3s.max(0.0) * 60_000.0;
    let c_air = (spec.rho_air * spec.cp_air * spec.airflow_m3s).max(1e-9);
    let eps = spec.coil_eff.clamp(1e-4, 0.999);
    // Exact lumped conductance achieving T_sup = T_pre - eps*(T_pre - T_chw) on a well-mixed plenum node.
    let g_coil = c_air * eps / (1.0 - eps);

    let mut components = vec![
        make_comp(1, "th_mass", "return_plenum", [-180.0, 0.0], vec![
            ("c", Value::Num(500.0)),
            ("T0", Value::Num(spec.t_sup_set + 12.0)),
        ]),
        make_comp(2, "th_mass", "supply_plenum", [180.0, 0.0], vec![
            ("c", Value::Num(500.0)),
            ("T0", Value::Num(spec.t_sup_set)),
        ]),
        make_comp(3, "th_flow", "crac_fan_flow", [0.0, 0.0], vec![
            ("q", Value::Num(airflow_lpm)),
            ("rho", Value::Num(spec.rho_air)),
            ("cp", Value::Num(spec.cp_air)),
            ("p_heat", Value::Num(spec.p_fan.max(0.0))),
        ]),
        make_comp(4, "th_conduction", "cooling_coil", [180.0, 90.0], vec![
            ("mode", Value::Choice("Thermal conductance".into())),
            ("g", Value::Num(g_coil)),
        ]),
        make_comp(5, "th_mass", "chw_manifold", [180.0, 180.0], vec![
            ("c", Value::Num(1000.0)),
            ("T0", Value::Num(spec.t_chw)),
        ]),
    ];

    let mut connections = vec![
        wire(1, "node", 3, "in"),
        wire(3, "out", 2, "node"),
        wire(2, "node", 4, "a"),
        wire(4, "b", 5, "node"),
    ];

    let mut next_id = 6;
    if spec.use_fixed_setpoint {
        components.push(make_comp(6, "th_temperature", "supply_setpoint", [280.0, 0.0], vec![
            ("T", Value::Func(FnSpec::Const { v: spec.t_sup_set })),
        ]));
        connections.push(wire(2, "node", 6, "node"));
        next_id = 7;
    }

    let ports = vec![
        SubPort { name: "air_return".into(), comp: 1, interface: "node".into(), side: Some(Side::Left) },
        SubPort { name: "air_supply".into(), comp: 2, interface: "node".into(), side: Some(Side::Right) },
        SubPort { name: "chw".into(), comp: 5, interface: "node".into(), side: Some(Side::Bottom) },
    ];

    let params = vec![
        SubParam {
            name: "airflow_lpm".into(),
            label: "CRAC airflow [L/min]".into(),
            help: "Volumetric air flow delivered by the CRAC supply fan.".into(),
            default: Value::Num(airflow_lpm),
            targets: vec![SubTarget { comp: 3, key: "q".into() }],
        },
        SubParam {
            name: "p_fan".into(),
            label: "Fan power [W]".into(),
            help: "Electrical fan power dissipated as heat into the supply air.".into(),
            default: Value::Num(spec.p_fan),
            targets: vec![SubTarget { comp: 3, key: "p_heat".into() }],
        },
        SubParam {
            name: "g_coil".into(),
            label: "Coil effective conductance [W/K]".into(),
            help: "Effective coil conductance C_a * eps / (1 - eps) linking supply air to chilled water.".into(),
            default: Value::Num(g_coil),
            targets: vec![SubTarget { comp: 4, key: "g".into() }],
        },
    ];

    SubDef {
        name: spec.name.clone(),
        description: format!(
            "Data-center CRAC/CRAH macro: airflow = {:.2} m³/s, coil eps = {:.2}, P_fan = {:.0} W, COP = {:.1}.",
            spec.airflow_m3s, spec.coil_eff, spec.p_fan, spec.cop_chiller
        ),
        components,
        connections,
        notes: vec![],
        next_id,
        ports,
        params,
        default_fidelity: String::new(),
        variants: BTreeMap::new(),
    }
}

/// Configuration for a raised-floor perforated tile macro ([`dc_perforated_tile_macro`]).
#[derive(Clone, Debug)]
pub struct DcPerforatedTileSpec {
    pub name: String,
    /// Gross floor tile area $A_{\text{tile}}$ [m²] (standard 0.6 m × 0.6 m = 0.36 m²).
    pub area: f64,
    /// Fractional open-area ratio $\beta = A_{\text{open}} / A_{\text{tile}} \in (0, 1]$.
    pub open_area_ratio: f64,
    /// Optional explicit manufacturer loss coefficient $K$ [-] (overrides correlation when `Some`).
    pub k_override: Option<f64>,
    /// Under-floor plenum-to-cold-aisle gauge pressure drop $\Delta p$ [Pa].
    pub delta_p: f64,
    /// Air density [kg/m³].
    pub rho_air: f64,
    /// Air specific heat [J/(kg·K)].
    pub cp_air: f64,
    /// Initial temperature [K].
    pub t0: f64,
}

impl Default for DcPerforatedTileSpec {
    fn default() -> Self {
        DcPerforatedTileSpec {
            name: "DC_Tile".into(),
            area: 0.36,
            open_area_ratio: 0.25,
            k_override: None,
            delta_p: 20.0,
            rho_air: AIR_RHO_STD,
            cp_air: AIR_CP_STD,
            t0: 291.15,
        }
    }
}

/// Hydraulic loss coefficient $K(\beta)$ for a raised-floor perforated tile of open-area ratio
/// $\beta \in (0, 1]$ (ASHRAE TC 9.9 / Idelchik perforated-plate correlation):
/// $$K(\beta) = \frac{1}{\beta^2}\left(0.5\,(1 - \beta)^{0.75} + (1 - \beta)^{1.375}\right) + \left(\frac{1 - \beta}{\beta}\right)^2.$$
pub fn tile_loss_coeff(open_area_ratio: f64) -> f64 {
    let b = open_area_ratio.clamp(1e-3, 1.0);
    let omb = 1.0 - b;
    (0.5 * omb.powf(0.75) + omb.powf(1.375)) / (b * b) + (omb / b).powi(2)
}

/// Effective loss coefficient $K$ of `spec` (using `k_override` if set, else [`tile_loss_coeff`]).
pub fn tile_k(spec: &DcPerforatedTileSpec) -> f64 {
    spec.k_override.unwrap_or_else(|| tile_loss_coeff(spec.open_area_ratio)).max(1e-6)
}

/// Pressure drop $\Delta p = K \frac{1}{2} \rho (\dot{V} / A_{\text{tile}})^2$ [Pa] across `spec`
/// at volumetric airflow `airflow_m3s` [m³/s].
pub fn tile_pressure_drop(spec: &DcPerforatedTileSpec, airflow_m3s: f64) -> f64 {
    let v = airflow_m3s / spec.area.max(1e-6);
    tile_k(spec) * 0.5 * spec.rho_air * v * v
}

/// Volumetric airflow $\dot{V} = A_{\text{tile}} \sqrt{\frac{2 \Delta p}{\rho K}}$ [m³/s] through
/// `spec` driven by plenum gauge pressure `delta_p` [Pa].
pub fn tile_airflow_from_dp(spec: &DcPerforatedTileSpec, delta_p: f64) -> f64 {
    if delta_p <= 0.0 {
        return 0.0;
    }
    spec.area.max(1e-6) * (2.0 * delta_p / (spec.rho_air.max(1e-6) * tile_k(spec))).sqrt()
}

/// Solved flow distribution result for one perforated tile in a parallel raised-floor plenum.
#[derive(Clone, Debug, PartialEq)]
pub struct DcTileFlowResult {
    pub name: String,
    pub airflow_m3s: f64,
    pub velocity_ms: f64,
    pub k_loss: f64,
    pub delta_p: f64,
    pub flow_fraction: f64,
}

/// Distributes `total_flow_m3s` [m³/s] across parallel raised-floor perforated tiles sharing a
/// uniform plenum pressure $\Delta p_{\text{plenum}}$, conserving total flow identically:
/// $$\dot{V}_i = \frac{A_i / \sqrt{K_i}}{\sum_j A_j / \sqrt{K_j}} \dot{V}_{\text{tot}}, \qquad
///   \Delta p_{\text{plenum}} = \frac{\rho}{2}\left(\frac{\dot{V}_{\text{tot}}}{\sum_j A_j / \sqrt{K_j}}\right)^2.$$
pub fn distribute_tile_flows(total_flow_m3s: f64, tiles: &[DcPerforatedTileSpec], rho_air: f64) -> Vec<DcTileFlowResult> {
    let q_tot = total_flow_m3s.max(0.0);
    let conductances: Vec<f64> = tiles.iter().map(|t| t.area.max(1e-6) / tile_k(t).sqrt()).collect();
    let sum_c: f64 = conductances.iter().sum();
    if sum_c <= 1e-15 {
        return vec![];
    }
    let dp = 0.5 * rho_air.max(1e-6) * (q_tot / sum_c).powi(2);
    tiles
        .iter()
        .zip(conductances)
        .map(|(t, c)| {
            let frac = c / sum_c;
            let q = frac * q_tot;
            let v = q / t.area.max(1e-6);
            DcTileFlowResult {
                name: t.name.clone(),
                airflow_m3s: q,
                velocity_ms: v,
                k_loss: tile_k(t),
                delta_p: dp,
                flow_fraction: frac,
            }
        })
        .collect()
}

/// Builds a ready-to-use [`SubDef`] macro for a raised-floor perforated tile supplying cold-aisle
/// air from the under-floor plenum.
///
/// Exposed ports:
/// * `plenum` (Bottom, `Domain::Heat`) — pressurized under-floor supply plenum
/// * `aisle` (Top, `Domain::Heat`) — cold-aisle supply air node
pub fn dc_perforated_tile_macro(spec: &DcPerforatedTileSpec) -> SubDef {
    let q_m3s = tile_airflow_from_dp(spec, spec.delta_p);
    let q_lpm = q_m3s * 60_000.0;
    let k = tile_k(spec);

    let components = vec![
        make_comp(1, "th_mass", "plenum_node", [0.0, 90.0], vec![
            ("c", Value::Num(20.0)),
            ("T0", Value::Num(spec.t0)),
        ]),
        make_comp(2, "th_flow", "tile_flow", [0.0, 0.0], vec![
            ("q", Value::Num(q_lpm)),
            ("rho", Value::Num(spec.rho_air)),
            ("cp", Value::Num(spec.cp_air)),
            ("p_heat", Value::Num(0.0)),
        ]),
        make_comp(3, "th_mass", "aisle_node", [0.0, -90.0], vec![
            ("c", Value::Num(20.0)),
            ("T0", Value::Num(spec.t0)),
        ]),
    ];

    let connections = vec![wire(1, "node", 2, "in"), wire(2, "out", 3, "node")];

    let ports = vec![
        SubPort { name: "plenum".into(), comp: 1, interface: "node".into(), side: Some(Side::Bottom) },
        SubPort { name: "aisle".into(), comp: 3, interface: "node".into(), side: Some(Side::Top) },
    ];

    let params = vec![
        SubParam {
            name: "airflow_lpm".into(),
            label: "Tile supply airflow [L/min]".into(),
            help: "Volumetric supply flow through the perforated tile.".into(),
            default: Value::Num(q_lpm),
            targets: vec![SubTarget { comp: 2, key: "q".into() }],
        },
        SubParam {
            name: "speed".into(),
            label: "Damper / flow multiplier [-]".into(),
            help: "Flow fraction scaling the tile supply rate (e.g. damper opening).".into(),
            default: Value::Func(FnSpec::Const { v: 1.0 }),
            targets: vec![SubTarget { comp: 2, key: "speed".into() }],
        },
    ];

    SubDef {
        name: spec.name.clone(),
        description: format!(
            "Raised-floor perforated tile macro: A = {:.2} m², beta = {:.0}%, K = {:.2}, Δp = {:.1} Pa -> {:.3} m³/s.",
            spec.area,
            spec.open_area_ratio * 100.0,
            k,
            spec.delta_p,
            q_m3s
        ),
        components,
        connections,
        notes: vec![],
        next_id: 4,
        ports,
        params,
        default_fidelity: String::new(),
        variants: BTreeMap::new(),
    }
}

// ------------------------------------------------------------------------------------------------
// Unit tests
// ------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jedec_2r_network_matches_analytic_to_machine_precision() {
        let p_diss = 45.0;
        let r_jc = 0.8;
        let r_jb = 3.2;
        let t_case = 330.0;
        let t_board = 345.0;

        let (tj_exact, qc_exact, qb_exact) = verify_jedec_2r_analytic(p_diss, r_jc, r_jb, t_case, t_board);
        assert!((qc_exact + qb_exact - p_diss).abs() < 1e-12);

        let mut proj = Project::default();
        let comp = make_comp(
            1,
            "th_delphi",
            "CPU_2R",
            [0.0, 0.0],
            vec![
                ("mode", Value::Choice(DELPHI_MODES[0].into())),
                ("p_diss", Value::Func(FnSpec::Const { v: p_diss })),
                ("r_jc", Value::Num(r_jc)),
                ("r_jb", Value::Num(r_jb)),
                ("c_j", Value::Num(1.2)),
            ],
        );
        proj.components.push(comp);
        let p = P { comp: &proj.components[0], project: &proj, case: 0 };
        let exp = expand_delphi(&p).unwrap();
        let fixed = BTreeMap::from([("case", t_case), ("board", t_board)]);
        let sol = solve_delphi_steady(&exp, &fixed, 0.0).unwrap();

        assert!((sol.temps["junction"] - tj_exact).abs() < 1e-12);
        assert!((sol.branch_flows["jc"] - qc_exact).abs() < 1e-12);
        assert!((sol.branch_flows["jb"] - qb_exact).abs() < 1e-12);
        assert!((sol.boundary_flows["case"] - qc_exact).abs() < 1e-12);
        assert!((sol.boundary_flows["board"] - qb_exact).abs() < 1e-12);
    }

    #[test]
    fn delphi_7port_star_plus_shunt_energy_balance_and_symmetry() {
        // Full 7-port DELPHI network with both star resistances and surface-to-surface shunts.
        // With all 6 boundary temperatures identical (T_bc = 310 K), shunts carry zero heat and
        // junction resistance equals exact parallel combination of all 6 star resistances!
        let p_diss = 25.0;
        let r_star = [2.0, 6.0, 4.0, 8.0, 12.0, 10.0];
        let mut proj = Project::default();
        proj.components.push(make_comp(
            1,
            "th_delphi",
            "BGA_DELPHI",
            [0.0, 0.0],
            vec![
                ("mode", Value::Choice(DELPHI_MODES[1].into())),
                ("p_diss", Value::Func(FnSpec::Const { v: p_diss })),
                ("r_j_ti", Value::Num(r_star[0])),
                ("r_j_to", Value::Num(r_star[1])),
                ("r_j_bi", Value::Num(r_star[2])),
                ("r_j_bo", Value::Num(r_star[3])),
                ("r_j_s", Value::Num(r_star[4])),
                ("r_j_l", Value::Num(r_star[5])),
                ("r_ti_to", Value::Num(5.0)),
                ("r_bi_bo", Value::Num(7.0)),
                ("r_to_s", Value::Num(9.0)),
                ("r_bo_l", Value::Num(11.0)),
            ],
        ));
        let p = P { comp: &proj.components[0], project: &proj, case: 0 };
        let exp = expand_delphi(&p).unwrap();
        assert_eq!(exp.ports.len(), 7);
        assert_eq!(exp.branches.len(), 10); // 6 star + 4 shunts

        // Uniform BC check
        let t_bc = 310.0;
        let fixed_uniform = BTreeMap::from([
            ("top_inner", t_bc),
            ("top_outer", t_bc),
            ("bot_inner", t_bc),
            ("bot_outer", t_bc),
            ("sides", t_bc),
            ("leads", t_bc),
        ]);
        let sol_u = solve_delphi_steady(&exp, &fixed_uniform, 0.0).unwrap();
        let g_par: f64 = r_star.iter().map(|r| 1.0 / r).sum();
        let tj_expected = t_bc + p_diss / g_par;
        assert!((sol_u.temps["junction"] - tj_expected).abs() < 1e-12);
        let q_tot_u: f64 = sol_u.boundary_flows.values().sum();
        assert!((q_tot_u - p_diss).abs() < 1e-11);

        // Non-uniform BC with floating adiabatic surfaces (top_outer, sides) exercising shunts
        let fixed_mixed = BTreeMap::from([
            ("top_inner", 305.0),
            ("bot_inner", 320.0),
            ("bot_outer", 325.0),
            ("leads", 318.0),
        ]);
        let sol_m = solve_delphi_steady(&exp, &fixed_mixed, 0.0).unwrap();
        let q_tot_m: f64 = sol_m.boundary_flows.values().sum();
        assert!((q_tot_m - p_diss).abs() < 1e-11, "energy conservation failed: {q_tot_m} vs {p_diss}");
        assert!(sol_m.temps["junction"] > sol_m.temps["top_inner"]);
        // Verify shunt ti-to carries heat from floating top_outer into cooled top_inner
        assert!(sol_m.branch_flows["ti-to"].abs() > 0.1);
    }

    #[test]
    fn stamp_delphi_callback_emits_exact_nodes_and_branches() {
        let mut proj = Project::default();
        proj.components.push(make_comp(
            1,
            "th_delphi",
            "IGBT",
            [0.0, 0.0],
            vec![
                ("mode", Value::Choice(DELPHI_MODES[0].into())),
                ("r_jc", Value::Num(0.5)),
                ("r_jb", Value::Num(2.0)),
                ("c_j", Value::Num(0.25)),
            ],
        ));
        let p = P { comp: &proj.components[0], project: &proj, case: 0 };
        let mut next = 0usize;
        let mut nodes = Vec::new();
        let mut links = Vec::new();
        let mut srcs = Vec::new();
        stamp_delphi_into_thermal_net(
            &p,
            |port, cap, t0| {
                let id = next;
                next += 1;
                nodes.push((port, cap, t0));
                Ok(id)
            },
            |label, na, nb, g| {
                links.push((label, na, nb, g));
                Ok(())
            },
            |name, jn, _fn_p| {
                srcs.push((name, jn));
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(nodes.len(), 3);
        assert_eq!(nodes[0].0, "junction");
        assert!((nodes[0].1 - 0.25).abs() < 1e-12);
        assert_eq!(links.len(), 2);
        assert!((links[0].3 - 2.0).abs() < 1e-12); // 1 / 0.5
        assert!((links[1].3 - 0.5).abs() < 1e-12); // 1 / 2.0
        assert_eq!(srcs.len(), 1);
    }

    #[test]
    fn dc_rack_crac_and_perforated_tile_physics_and_macros() {
        // Hybrid air + liquid rack
        let rack_spec = DcRackSpec {
            name: "Rack_A1".into(),
            p_it: FnSpec::Const { v: 20_000.0 },
            p_it_design: 20_000.0,
            airflow_m3s: None,
            delta_t_design: 15.0,
            alpha_liq: 0.60, // 60% liquid cold-plate, 40% air
            ..DcRackSpec::default()
        };
        let st = dc_rack_steady(&rack_spec, 293.15, 303.15, 0.0);
        assert!((st.q_liq - 12_000.0).abs() < 1e-9);
        assert!((st.q_air - 8_000.0).abs() < 1e-9);
        assert!((st.delta_t_air - 15.0).abs() < 1e-9);
        assert!((st.t_air_out - 308.15).abs() < 1e-9);
        let rack_sub = dc_rack_macro(&rack_spec);
        assert_eq!(rack_sub.ports.len(), 4);

        // CRAC effectiveness & PUE telemetry
        let crac_spec = DcCracSpec {
            name: "CRAC_1".into(),
            t_chw: 280.15,
            coil_eff: 0.75,
            airflow_m3s: 3.0,
            p_fan: 1200.0,
            cop_chiller: 4.0,
            use_fixed_setpoint: false,
            ..DcCracSpec::default()
        };
        let tel = dc_crac_telemetry(&crac_spec, 305.15, 50_000.0);
        assert!(tel.t_supply < 305.15 && tel.t_supply > crac_spec.t_chw);
        let expected_pue = (50_000.0 + 1200.0 + tel.q_coil / 4.0) / 50_000.0;
        assert!((tel.pue - expected_pue).abs() < 1e-12);
        let crac_sub = dc_crac_macro(&crac_spec);
        assert_eq!(crac_sub.ports.len(), 3);

        // Perforated tile pressure-drop roundtrip & parallel flow distribution
        let tile_25 = DcPerforatedTileSpec { name: "Tile25".into(), open_area_ratio: 0.25, delta_p: 20.0, ..DcPerforatedTileSpec::default() };
        let tile_50 = DcPerforatedTileSpec { name: "Tile50".into(), open_area_ratio: 0.50, delta_p: 20.0, ..DcPerforatedTileSpec::default() };
        let q25 = tile_airflow_from_dp(&tile_25, 20.0);
        assert!((tile_pressure_drop(&tile_25, q25) - 20.0).abs() < 1e-12);
        assert!(tile_loss_coeff(0.25) > tile_loss_coeff(0.50));

        let dist = distribute_tile_flows(1.5, &[tile_25.clone(), tile_50.clone()], AIR_RHO_STD);
        assert_eq!(dist.len(), 2);
        assert!((dist[0].airflow_m3s + dist[1].airflow_m3s - 1.5).abs() < 1e-12);
        assert!((dist[0].delta_p - dist[1].delta_p).abs() < 1e-12);
        assert!(dist[1].airflow_m3s > dist[0].airflow_m3s); // 50% open tile passes more flow than 25% tile
        let tile_sub = dc_perforated_tile_macro(&tile_25);
        assert_eq!(tile_sub.ports.len(), 2);
    }
}
