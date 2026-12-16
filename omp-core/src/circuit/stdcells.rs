//! Built-in CMOS standard-cell subassembly templates (`SubDef` generators).
//!
//! Each template returns a self-contained [`SubDef`] ready to insert into [`Project::subs`],
//! using non-overlapping internal canvas coordinates, clean external ports, and exposed sizing /
//! threshold / timing parameters:
//! - Transistor-level (`el_nmos`, `el_pmos`): `cmos_inv`, `cmos_nand2`, `cmos_nor2`, `cmos_tg`, `cmos_sram6t`
//! - Gate / sequential (`el_gate`, `el_dff`): `cmos_dff`, `cmos_ha`, `cmos_fa`
//!
//! Note on `heat` ports: internal `heat` interfaces are NOT shorted to one another inside a
//! standard cell, because an internal heat-to-heat wire with the external `heat` port left
//! unwired creates a floating zero-capacitance thermal node in `thermal_net`. Instead, each cell
//! exposes a representative device's `heat` interface on its `heat` port so pure electrical runs
//! remain completely decoupled while electro-thermal runs can bind the port cleanly.

use crate::comp_def::Side;
use crate::model::{Component, Connection, InterfaceRef, Project, Value};
use crate::subassembly::{SubDef, SubParam, SubPort, SubTarget};
use std::collections::BTreeMap;

/// Ordered list of built-in CMOS standard-cell subassembly names.
pub const STDCELL_NAMES: &[&str] =
    &["cmos_inv", "cmos_nand2", "cmos_nor2", "cmos_tg", "cmos_sram6t", "cmos_dff", "cmos_ha", "cmos_fa"];

/// Returns a self-contained built-in CMOS standard-cell [`SubDef`] for `name`, or `None` if unknown.
pub fn builtin_stdcell(name: &str) -> Option<SubDef> {
    match name {
        "cmos_inv" => Some(cmos_inv()),
        "cmos_nand2" => Some(cmos_nand2()),
        "cmos_nor2" => Some(cmos_nor2()),
        "cmos_tg" => Some(cmos_tg()),
        "cmos_sram6t" => Some(cmos_sram6t()),
        "cmos_dff" => Some(cmos_dff()),
        "cmos_ha" => Some(cmos_ha()),
        "cmos_fa" => Some(cmos_fa()),
        _ => None,
    }
}

/// Ensures built-in standard-cell `name` is present in `project.subs`, returning its definition name.
pub fn ensure_stdcell(project: &mut Project, name: &str) -> Result<String, String> {
    if project.subs.iter().any(|d| d.name == name) {
        return Ok(name.to_string());
    }
    let def = builtin_stdcell(name).ok_or_else(|| format!("unknown built-in standard cell '{name}'"))?;
    project.subs.push(def);
    crate::subassembly::sync_instances(project);
    Ok(name.to_string())
}

fn comp(id: u32, kind: &str, name: &str, pos: [f32; 2], params: &[(&str, Value)]) -> Component {
    let mut map = BTreeMap::new();
    for (k, v) in params {
        map.insert((*k).to_string(), v.clone());
    }
    Component {
        id,
        kind: kind.to_string(),
        name: name.to_string(),
        pos,
        params: map,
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

fn nmos(id: u32, name: &str, pos: [f32; 2]) -> Component {
    comp(
        id,
        "el_nmos",
        name,
        pos,
        &[
            ("preset", Value::Choice("Generic 180 nm NMOS".into())),
            ("w", Value::Num(1e-6)),
            ("l", Value::Num(180e-9)),
            ("vth0", Value::Num(0.45)),
        ],
    )
}

fn pmos(id: u32, name: &str, pos: [f32; 2]) -> Component {
    comp(
        id,
        "el_pmos",
        name,
        pos,
        &[
            ("preset", Value::Choice("Generic 180 nm PMOS".into())),
            ("w", Value::Num(2e-6)),
            ("l", Value::Num(180e-9)),
            ("vth0", Value::Num(-0.45)),
        ],
    )
}

fn gate(id: u32, name: &str, func: &str, pos: [f32; 2]) -> Component {
    comp(
        id,
        "el_gate",
        name,
        pos,
        &[
            ("func", Value::Choice(func.into())),
            ("n_in", Value::Int(2)),
            ("tp_lh", Value::Num(100e-12)),
            ("tp_hl", Value::Num(100e-12)),
            ("rout_p", Value::Num(100.0)),
            ("rout_n", Value::Num(100.0)),
        ],
    )
}

fn con(ca: u32, ia: &str, cb: u32, ib: &str) -> Connection {
    Connection {
        a: InterfaceRef { comp: ca, interface: ia.to_string() },
        b: InterfaceRef { comp: cb, interface: ib.to_string() },
        pts: Vec::new(),
        ends: None,
        auto_sides: false,
        free_segs: Vec::new(),
    }
}

fn port(name: &str, comp: u32, interface: &str, side: Side) -> SubPort {
    SubPort { name: name.to_string(), comp, interface: interface.to_string(), side: Some(side) }
}

fn param(name: &str, label: &str, help: &str, default: Value, targets: Vec<SubTarget>) -> SubParam {
    SubParam { name: name.to_string(), label: label.to_string(), help: help.to_string(), default, targets }
}

fn targets(ids: &[u32], key: &str) -> Vec<SubTarget> {
    ids.iter().map(|&comp| SubTarget { comp, key: key.to_string() }).collect()
}

fn mos_params(nmos_ids: &[u32], pmos_ids: &[u32]) -> Vec<SubParam> {
    let mut all = Vec::with_capacity(nmos_ids.len() + pmos_ids.len());
    all.extend_from_slice(nmos_ids);
    all.extend_from_slice(pmos_ids);
    vec![
        param(
            "wn",
            "NMOS width W_n",
            "Channel width of NMOS transistors [m].",
            Value::Num(1e-6),
            targets(nmos_ids, "w"),
        ),
        param(
            "wp",
            "PMOS width W_p",
            "Channel width of PMOS transistors [m].",
            Value::Num(2e-6),
            targets(pmos_ids, "w"),
        ),
        param(
            "l",
            "Channel length L",
            "Gate length of NMOS and PMOS transistors [m].",
            Value::Num(180e-9),
            targets(&all, "l"),
        ),
        param(
            "vth_n",
            "NMOS threshold V_th,n",
            "Zero-bias NMOS threshold voltage [V].",
            Value::Num(0.45),
            targets(nmos_ids, "vth0"),
        ),
        param(
            "vth_p",
            "PMOS threshold V_th,p",
            "Zero-bias PMOS threshold voltage [V].",
            Value::Num(-0.45),
            targets(pmos_ids, "vth0"),
        ),
    ]
}

fn gate_params(gate_ids: &[u32]) -> Vec<SubParam> {
    vec![
        param(
            "tp_lh",
            "Low-to-high propagation delay t_pLH",
            "Rising output propagation delay [s].",
            Value::Num(100e-12),
            targets(gate_ids, "tp_lh"),
        ),
        param(
            "tp_hl",
            "High-to-low propagation delay t_pHL",
            "Falling output propagation delay [s].",
            Value::Num(100e-12),
            targets(gate_ids, "tp_hl"),
        ),
        param(
            "rout_p",
            "Pull-up output resistance R_out,p",
            "PMOS driver on-resistance [Ω].",
            Value::Num(100.0),
            targets(gate_ids, "rout_p"),
        ),
        param(
            "rout_n",
            "Pull-down output resistance R_out,n",
            "NMOS driver on-resistance [Ω].",
            Value::Num(100.0),
            targets(gate_ids, "rout_n"),
        ),
    ]
}

fn cmos_inv() -> SubDef {
    // 1: MP (PMOS), 2: MN (NMOS)
    let components = vec![pmos(1, "MP", [200.0, 120.0]), nmos(2, "MN", [200.0, 240.0])];
    let connections = vec![
        con(1, "g", 2, "g"), // in
        con(1, "d", 2, "d"), // out
        con(1, "s", 1, "b"), // vdd bulk tie
        con(2, "s", 2, "b"), // vss bulk tie
    ];
    let ports = vec![
        port("in", 1, "g", Side::Left),
        port("out", 1, "d", Side::Right),
        port("vdd", 1, "s", Side::Top),
        port("vss", 2, "s", Side::Bottom),
        port("heat", 2, "heat", Side::Bottom),
    ];
    SubDef {
        name: "cmos_inv".into(),
        description: "Complementary CMOS inverter (1 PMOS pull-up, 1 NMOS pull-down).".into(),
        components,
        connections,
        notes: Vec::new(),
        next_id: 3,
        ports,
        params: mos_params(&[2], &[1]),
        default_fidelity: String::new(),
        variants: std::collections::BTreeMap::new(),
    }
}

fn cmos_nand2() -> SubDef {
    // 1: MP1 (a), 2: MP2 (b), 3: MN1 (a, top), 4: MN2 (b, bottom)
    let components = vec![
        pmos(1, "MP1", [160.0, 120.0]),
        pmos(2, "MP2", [300.0, 120.0]),
        nmos(3, "MN1", [230.0, 240.0]),
        nmos(4, "MN2", [230.0, 360.0]),
    ];
    let connections = vec![
        // input a
        con(1, "g", 3, "g"),
        // input b
        con(2, "g", 4, "g"),
        // out: parallel PMOS drains + top NMOS drain
        con(1, "d", 2, "d"),
        con(1, "d", 3, "d"),
        // series NMOS stack
        con(3, "s", 4, "d"),
        // vdd rail + bulks
        con(1, "s", 1, "b"),
        con(1, "s", 2, "s"),
        con(2, "s", 2, "b"),
        // vss rail + bulks
        con(4, "s", 4, "b"),
        con(4, "s", 3, "b"),
    ];
    let ports = vec![
        port("a", 1, "g", Side::Left),
        port("b", 2, "g", Side::Left),
        port("out", 3, "d", Side::Right),
        port("vdd", 1, "s", Side::Top),
        port("vss", 4, "s", Side::Bottom),
        port("heat", 3, "heat", Side::Bottom),
    ];
    SubDef {
        name: "cmos_nand2".into(),
        description: "2-input static CMOS NAND gate (parallel PMOS pull-up, series NMOS pull-down).".into(),
        components,
        connections,
        notes: Vec::new(),
        next_id: 5,
        ports,
        params: mos_params(&[3, 4], &[1, 2]),
        default_fidelity: String::new(),
        variants: std::collections::BTreeMap::new(),
    }
}

fn cmos_nor2() -> SubDef {
    // 1: MP1 (a, top), 2: MP2 (b, bottom), 3: MN1 (a), 4: MN2 (b)
    let components = vec![
        pmos(1, "MP1", [230.0, 120.0]),
        pmos(2, "MP2", [230.0, 240.0]),
        nmos(3, "MN1", [160.0, 360.0]),
        nmos(4, "MN2", [300.0, 360.0]),
    ];
    let connections = vec![
        // input a
        con(1, "g", 3, "g"),
        // input b
        con(2, "g", 4, "g"),
        // series PMOS stack
        con(1, "d", 2, "s"),
        // out: bottom PMOS drain + parallel NMOS drains
        con(2, "d", 3, "d"),
        con(3, "d", 4, "d"),
        // vdd rail + bulks
        con(1, "s", 1, "b"),
        con(1, "s", 2, "b"),
        // vss rail + bulks
        con(3, "s", 3, "b"),
        con(3, "s", 4, "s"),
        con(4, "s", 4, "b"),
    ];
    let ports = vec![
        port("a", 1, "g", Side::Left),
        port("b", 2, "g", Side::Left),
        port("out", 2, "d", Side::Right),
        port("vdd", 1, "s", Side::Top),
        port("vss", 3, "s", Side::Bottom),
        port("heat", 3, "heat", Side::Bottom),
    ];
    SubDef {
        name: "cmos_nor2".into(),
        description: "2-input static CMOS NOR gate (series PMOS pull-up, parallel NMOS pull-down).".into(),
        components,
        connections,
        notes: Vec::new(),
        next_id: 5,
        ports,
        params: mos_params(&[3, 4], &[1, 2]),
        default_fidelity: String::new(),
        variants: std::collections::BTreeMap::new(),
    }
}

fn cmos_tg() -> SubDef {
    // 1: MP (active-low gate en_n), 2: MN (active-high gate en)
    let components = vec![pmos(1, "MP", [200.0, 120.0]), nmos(2, "MN", [200.0, 240.0])];
    let connections = vec![
        con(1, "s", 2, "s"), // in
        con(1, "d", 2, "d"), // out
    ];
    let ports = vec![
        port("in", 2, "s", Side::Left),
        port("out", 2, "d", Side::Right),
        port("en", 2, "g", Side::Top),
        port("en_n", 1, "g", Side::Bottom),
        port("vdd", 1, "b", Side::Top),
        port("vss", 2, "b", Side::Bottom),
        port("heat", 2, "heat", Side::Bottom),
    ];
    SubDef {
        name: "cmos_tg".into(),
        description: "Complementary CMOS transmission gate (parallel NMOS + PMOS pass switch).".into(),
        components,
        connections,
        notes: Vec::new(),
        next_id: 3,
        ports,
        params: mos_params(&[2], &[1]),
        default_fidelity: String::new(),
        variants: std::collections::BTreeMap::new(),
    }
}

fn cmos_sram6t() -> SubDef {
    // 1: MP1 (left PU), 2: MN1 (left PD), 3: MP2 (right PU), 4: MN2 (right PD), 5: MNA1 (left access), 6: MNA2 (right access)
    let components = vec![
        pmos(1, "MP1", [260.0, 120.0]),
        nmos(2, "MN1", [260.0, 240.0]),
        pmos(3, "MP2", [400.0, 120.0]),
        nmos(4, "MN2", [400.0, 240.0]),
        nmos(5, "MNA1", [120.0, 240.0]),
        nmos(6, "MNA2", [540.0, 240.0]),
    ];
    let connections = vec![
        // storage node q: MP1.d, MN1.d, MNA1.s, MP2.g, MN2.g
        con(1, "d", 2, "d"),
        con(2, "d", 5, "s"),
        con(2, "d", 3, "g"),
        con(3, "g", 4, "g"),
        // storage node qn: MP2.d, MN2.d, MNA2.s, MP1.g, MN1.g
        con(3, "d", 4, "d"),
        con(4, "d", 6, "s"),
        con(4, "d", 1, "g"),
        con(1, "g", 2, "g"),
        // wordline wl
        con(5, "g", 6, "g"),
        // vdd rail + PMOS bulks
        con(1, "s", 1, "b"),
        con(1, "s", 3, "s"),
        con(3, "s", 3, "b"),
        // vss rail + NMOS bulks
        con(2, "s", 2, "b"),
        con(2, "s", 4, "s"),
        con(4, "s", 4, "b"),
        con(2, "s", 5, "b"),
        con(4, "s", 6, "b"),
    ];
    let ports = vec![
        port("bl", 5, "d", Side::Left),
        port("q", 2, "d", Side::Left),
        port("blb", 6, "d", Side::Right),
        port("qn", 4, "d", Side::Right),
        port("wl", 5, "g", Side::Top),
        port("vdd", 1, "s", Side::Top),
        port("vss", 2, "s", Side::Bottom),
        port("heat", 2, "heat", Side::Bottom),
    ];
    SubDef {
        name: "cmos_sram6t".into(),
        description: "6-transistor CMOS SRAM bitcell (cross-coupled inverter pair and dual NMOS access transistors)."
            .into(),
        components,
        connections,
        notes: Vec::new(),
        next_id: 7,
        ports,
        params: mos_params(&[2, 4, 5, 6], &[1, 3]),
        default_fidelity: String::new(),
        variants: std::collections::BTreeMap::new(),
    }
}

fn cmos_dff() -> SubDef {
    let components = vec![comp(
        1,
        "el_dff",
        "DFF",
        [200.0, 180.0],
        &[
            ("edge", Value::Choice("Rising".into())),
            ("reset_mode", Value::Choice("None".into())),
            ("tp_cq", Value::Num(150e-12)),
            ("t_setup", Value::Num(50e-12)),
            ("t_hold", Value::Num(30e-12)),
            ("rout", Value::Num(100.0)),
        ],
    )];
    let ports = vec![
        port("d", 1, "d", Side::Left),
        port("clk", 1, "clk", Side::Left),
        port("rst", 1, "rst", Side::Left),
        port("set", 1, "set", Side::Left),
        port("q", 1, "q", Side::Right),
        port("qn", 1, "qn", Side::Right),
        port("vdd", 1, "vdd", Side::Top),
        port("vss", 1, "vss", Side::Bottom),
        port("heat", 1, "heat", Side::Bottom),
    ];
    let params = vec![
        param(
            "tp_cq",
            "Clock-to-Q delay t_pCQ",
            "Clock edge to output propagation delay [s].",
            Value::Num(150e-12),
            targets(&[1], "tp_cq"),
        ),
        param(
            "t_setup",
            "Setup time t_setup",
            "Minimum data-before-clock setup window [s].",
            Value::Num(50e-12),
            targets(&[1], "t_setup"),
        ),
        param(
            "t_hold",
            "Hold time t_hold",
            "Minimum data-after-clock hold window [s].",
            Value::Num(30e-12),
            targets(&[1], "t_hold"),
        ),
        param(
            "rout",
            "Output resistance R_out",
            "Driver output resistance [Ω].",
            Value::Num(100.0),
            targets(&[1], "rout"),
        ),
    ];
    SubDef {
        name: "cmos_dff".into(),
        description: "Positive-edge-triggered CMOS D flip-flop with complementary outputs and setup/hold monitor."
            .into(),
        components,
        connections: Vec::new(),
        notes: Vec::new(),
        next_id: 2,
        ports,
        params,
        default_fidelity: String::new(),
        variants: std::collections::BTreeMap::new(),
    }
}

fn cmos_ha() -> SubDef {
    // 1: XOR1 (sum = a ^ b), 2: AND1 (cout = a & b)
    let components = vec![gate(1, "XOR1", "XOR", [200.0, 120.0]), gate(2, "AND1", "AND", [200.0, 240.0])];
    let connections = vec![con(1, "a", 2, "a"), con(1, "b", 2, "b"), con(1, "vdd", 2, "vdd"), con(1, "vss", 2, "vss")];
    let ports = vec![
        port("a", 1, "a", Side::Left),
        port("b", 1, "b", Side::Left),
        port("sum", 1, "out", Side::Right),
        port("cout", 2, "out", Side::Right),
        port("vdd", 1, "vdd", Side::Top),
        port("vss", 1, "vss", Side::Bottom),
        port("heat", 1, "heat", Side::Bottom),
    ];
    SubDef {
        name: "cmos_ha".into(),
        description: "1-bit CMOS half adder (XOR sum + AND carry-out).".into(),
        components,
        connections,
        notes: Vec::new(),
        next_id: 3,
        ports,
        params: gate_params(&[1, 2]),
        default_fidelity: String::new(),
        variants: std::collections::BTreeMap::new(),
    }
}

fn cmos_fa() -> SubDef {
    // 1: XOR1 (s1 = a ^ b), 2: AND1 (c1 = a & b), 3: XOR2 (sum = s1 ^ cin), 4: AND2 (c2 = s1 & cin), 5: OR1 (cout = c1 | c2)
    let components = vec![
        gate(1, "XOR1", "XOR", [140.0, 120.0]),
        gate(2, "AND1", "AND", [140.0, 240.0]),
        gate(3, "XOR2", "XOR", [300.0, 120.0]),
        gate(4, "AND2", "AND", [300.0, 240.0]),
        gate(5, "OR1", "OR", [460.0, 240.0]),
    ];
    let connections = vec![
        // primary inputs a, b, cin
        con(1, "a", 2, "a"),
        con(1, "b", 2, "b"),
        con(3, "b", 4, "b"),
        // intermediate sum s1 = a ^ b -> XOR2.a, AND2.a
        con(1, "out", 3, "a"),
        con(1, "out", 4, "a"),
        // carries c1, c2 -> OR1
        con(2, "out", 5, "a"),
        con(4, "out", 5, "b"),
        // supply rails
        con(1, "vdd", 2, "vdd"),
        con(1, "vdd", 3, "vdd"),
        con(3, "vdd", 4, "vdd"),
        con(4, "vdd", 5, "vdd"),
        con(1, "vss", 2, "vss"),
        con(1, "vss", 3, "vss"),
        con(3, "vss", 4, "vss"),
        con(4, "vss", 5, "vss"),
    ];
    let ports = vec![
        port("a", 1, "a", Side::Left),
        port("b", 1, "b", Side::Left),
        port("cin", 3, "b", Side::Left),
        port("sum", 3, "out", Side::Right),
        port("cout", 5, "out", Side::Right),
        port("vdd", 1, "vdd", Side::Top),
        port("vss", 1, "vss", Side::Bottom),
        port("heat", 3, "heat", Side::Bottom),
    ];
    SubDef {
        name: "cmos_fa".into(),
        description: "1-bit CMOS full adder (two XOR, two AND, one OR gate; ripple-carry ready).".into(),
        components,
        connections,
        notes: Vec::new(),
        next_id: 6,
        ports,
        params: gate_params(&[1, 2, 3, 4, 5]),
        default_fidelity: String::new(),
        variants: std::collections::BTreeMap::new(),
    }
}
