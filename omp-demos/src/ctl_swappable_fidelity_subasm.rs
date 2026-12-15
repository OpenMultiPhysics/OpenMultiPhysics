#![allow(unused_imports)]
use super::*;
use omp_core::library::Side;
use omp_core::materials::{TableAsset, TableExtrap, TableInterp};
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};
use omp_core::subassembly::{self as sub, SubPort, SubVariant};

/// Swappable-fidelity thermal subassembly (`SubDef::variants`) driven by a project-level E1 1D
/// `TableAsset` (`HeaterPower`) evaluated through `ctl_lut1d`:
/// - Case 1 (`Detailed (2-node)`, `fidelity = "default"`): 2-node thermal RC network inside
///   `HeatsinkSub`: TIM (0.15 K/W) -> Base (80 J/K) -> Spread (0.10 K/W) -> Fins (120 J/K) ->
///   Conv (h = 40 W/(m^2·K), A = 0.10 m^2, R_conv = 0.25 K/W). Total R_th = 0.50 K/W.
/// - Case 2 (`Lumped (1-node)`, `fidelity = "lumped"`): reduced single-node model inside
///   `HeatsinkSub`: R_eq (0.25 K/W) -> Body (200 J/K) -> Conv_eq (R_conv = 0.25 K/W). Total R_th = 0.50 K/W.
///
/// Analytic check (power schedule ramps 20 -> 100 W over t = 0..20 s then holds P = 100 W; T_amb = 300 K):
/// - Both fidelities converge to the identical steady-state die temperature:
///   T_ss = T_amb + P * R_th,tot = 300.0 + 100.0 * 0.50 = 350.0 K (76.85 °C), agreeing within < 0.5%
///   (residual transient at t = 500 s is < 0.05 K) while showing distinct early transient dynamics.
pub fn build() -> Project {
    let mut b = B::new(
        "Swappable-fidelity heatsink subassembly with lookup-table power schedule",
        "Demonstrates project-level E1 lookup tables (TableAsset) paired with E2 swappable-fidelity subassemblies (SubDef::variants) switched through Case Setup. \
         A power-dissipating die (Die, 20 J/K, initial temperature 300 K) is heated by a Heat Flow Source (Heater) driven via a Signal Actuator (HeaterAct) from a 1D Lookup Table block (PowerLut) reading the project TableAsset 'HeaterPower' (ramps from 20 W at t = 0 s through 60 W at t = 5 s to 100 W at t = 20 s and holds 100 W thereafter). \
         The die rejects heat through the port-compatible subassembly 'HeatsinkSub' (ports 'in' and 'amb') to 300 K ambient air (Ambient). \
         The Case Setup choice parameter [fidelity] swaps between two port-compatible implementations of HeatsinkSub without rewiring the top-level model: \
         Case 1 ('default') uses the detailed 2-node thermal RC network (TIM 0.15 K/W -> Base 80 J/K -> Spread 0.10 K/W -> Fins 120 J/K -> Convection 40 W/(m^2·K) over 0.10 m^2 = 0.25 K/W), while Case 2 ('lumped') swaps in the single-node reduced model (R_eq 0.25 K/W -> Body 200 J/K -> Convection 0.25 K/W). \
         Analytic check: both variants share the exact total thermal resistance R_th,tot = 0.50 K/W and total heatsink heat capacity 200 J/K, so at steady P = 100 W both cases converge to the same steady-state die temperature T_ss = T_amb + P·R_th,tot = 300.0 + 100.0 × 0.50 = 350.0 K (76.85 °C) within < 0.5% (at t = 500 s, > 7 dominant time constants after the ramp, both cases sit within 0.05 K of 350.0 K; in Case 1 the internal nodes settle to Heatsink/Base = 335.0 K and Heatsink/Fins = 325.0 K).",
    );
    b.note(
        60.0,
        20.0,
        "PowerLut reads the project TableAsset 'HeaterPower' to drive Heater | P. Case Setup choice [fidelity] switches Heatsink between 'default' (2-node detailed RC) and 'lumped' (1-node reduced) with identical boundary ports.",
    );

    // ------------------------------------------------------------------ project-level E1 TableAsset
    let mut power_tbl = TableAsset::new_1d(
        "HeaterPower",
        "time",
        "s",
        vec![0.0, 5.0, 20.0, 100.0],
        vec![20.0, 60.0, 100.0, 100.0],
        "W",
        TableInterp::Linear,
        TableExtrap::Clamp,
    )
    .expect("valid HeaterPower 1D table");
    power_tbl.description = "Piecewise-linear die heat-dissipation ramp from 20 W to 100 W.".into();
    b.p.tables.push(power_tbl);

    // ------------------------------------------------------------------ control lane (E1 TableAsset -> ctl_lut1d -> actuator)
    let clock = b.add(
        "ctl_math",
        "Clock",
        100.0,
        100.0,
        &[("op", ch("CustomExpr")), ("expr", txt("t"))],
    );
    let lut = b.add(
        "ctl_lut1d",
        "PowerLut",
        300.0,
        100.0,
        &[("table", txt("HeaterPower")), ("extrap", ch("Clamp"))],
    );
    let act = b.add(
        "ctl_actuator",
        "HeaterAct",
        500.0,
        100.0,
        &[
            ("target", txt("Heater | P")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(500.0)),
        ],
    );
    b.con(clock, "out", lut, "in1");
    b.con(lut, "out", act, "in");

    // ------------------------------------------------------------------ heat lane + swappable-fidelity subassembly
    let t_amb = 300.0;
    let heater = b.add("th_heat_source", "Heater", 100.0, 280.0, &[("P", f(FnSpec::Const { v: 20.0 }))]);
    let die = b.add(
        "th_mass",
        "Die",
        280.0,
        280.0,
        &[("mode", ch("Heat capacity")), ("c", n(20.0)), ("T0", n(t_amb))],
    );
    let ambient = b.add("th_temperature", "Ambient", 700.0, 280.0, &[("T", f(FnSpec::Const { v: t_amb }))]);

    // Build detailed 2-node heatsink on the map, then group into SubDef "HeatsinkSub"
    let tim = b.add(
        "th_conduction",
        "TIM",
        380.0,
        420.0,
        &[("mode", ch("Thermal resistance")), ("r", n(0.15))],
    );
    let base = b.add(
        "th_mass",
        "Base",
        500.0,
        420.0,
        &[("mode", ch("Heat capacity")), ("c", n(80.0)), ("T0", n(t_amb))],
    );
    let spread = b.add(
        "th_conduction",
        "Spread",
        620.0,
        420.0,
        &[("mode", ch("Thermal resistance")), ("r", n(0.10))],
    );
    let fins = b.add(
        "th_mass",
        "Fins",
        740.0,
        420.0,
        &[("mode", ch("Heat capacity")), ("c", n(120.0)), ("T0", n(t_amb))],
    );
    let conv = b.add(
        "th_convection",
        "Conv",
        860.0,
        420.0,
        &[("h", n(40.0)), ("area", n(0.10)), ("Tf", f(FnSpec::Const { v: t_amb }))],
    );
    b.con(tim, "b", base, "node");
    b.con(base, "node", spread, "a");
    b.con(spread, "b", fins, "node");
    b.con(fins, "node", conv, "surface");

    let grouped = sub::group(&mut b.p, &[tim, base, spread, fins, conv], Some("HeatsinkSub")).expect("group HeatsinkSub");
    let hs_inst = grouped.instance;

    // Expose boundary ports "in" (Left) and "amb" (Right) on base ("default") definition
    sub::enter(&mut b.p, hs_inst).expect("enter HeatsinkSub");
    let id_of = |p: &Project, name: &str| p.components.iter().find(|x| x.name == name).map(|x| x.id).expect("inner component");
    let (tim_id, conv_id) = (id_of(&b.p, "TIM"), id_of(&b.p, "Conv"));
    sub::expose_port(&mut b.p, tim_id, "a", Some("in")).expect("port in");
    sub::expose_port(&mut b.p, conv_id, "fluid", Some("amb")).expect("port amb");
    sub::exit(&mut b.p);
    sub::set_port_side(&mut b.p, "HeatsinkSub", "in", Some(Side::Left)).expect("port in side");
    sub::set_port_side(&mut b.p, "HeatsinkSub", "amb", Some(Side::Right)).expect("port amb side");

    // Build port-compatible reduced 1-node variant "lumped" (same R_th,tot = 0.50 K/W, C_tot = 200 J/K)
    let mut vb = B::new("", "");
    let r_eq = vb.add(
        "th_conduction",
        "R_eq",
        140.0,
        160.0,
        &[("mode", ch("Thermal resistance")), ("r", n(0.25))],
    );
    let body = vb.add(
        "th_mass",
        "Body",
        320.0,
        160.0,
        &[("mode", ch("Heat capacity")), ("c", n(200.0)), ("T0", n(t_amb))],
    );
    let conv_eq = vb.add(
        "th_convection",
        "Conv_eq",
        500.0,
        160.0,
        &[("h", n(40.0)), ("area", n(0.10)), ("Tf", f(FnSpec::Const { v: t_amb }))],
    );
    vb.con(r_eq, "b", body, "node");
    vb.con(body, "node", conv_eq, "surface");

    let lumped_var = SubVariant {
        description: "Reduced 1-node lumped heatsink (R_eq = 0.25 K/W, C = 200 J/K, R_conv = 0.25 K/W).".into(),
        components: vb.p.components,
        connections: vb.p.connections,
        notes: vec![],
        next_id: vb.p.next_id,
        ports: vec![
            SubPort { name: "in".into(), comp: r_eq, interface: "a".into(), side: Some(Side::Left) },
            SubPort { name: "amb".into(), comp: conv_eq, interface: "fluid".into(), side: Some(Side::Right) },
        ],
        params: vec![],
    };
    if let Some(def) = b.p.subs.iter_mut().find(|d| d.name == "HeatsinkSub") {
        def.description = "Detailed 2-node thermal RC heatsink (TIM + Base + Spread + Fins + Convection) with swappable 1-node lumped variant.".into();
        def.variants.insert("lumped".into(), lumped_var);
    }

    // Place and wire the instance on the top-level heat lane, selecting fidelity via Case Setup [fidelity]
    b.p.rename(hs_inst, "Heatsink");
    if let Some(inst) = b.p.comp_mut(hs_inst) {
        inst.pos = [490.0, 280.0];
        inst.params.insert("fidelity".into(), Value::Param("fidelity".into()));
    }
    b.con(heater, "node", die, "node");
    b.con(die, "node", hs_inst, "in");
    b.con(hs_inst, "amb", ambient, "node");

    // ------------------------------------------------------------------ Case Setup: switch fidelity between cases
    b.p.cases.cases = vec![
        Case { name: "Detailed (2-node)".into(), active: true },
        Case { name: "Lumped (1-node)".into(), active: true },
    ];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "fidelity".into(),
        description: "HeatsinkSub fidelity variant ('default': 2-node detailed RC, 'lumped': 1-node reduced)".into(),
        options: vec!["default".into(), "lumped".into()],
        values: vec!["default".into(), "lumped".into()],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 500.0;
    s.dt = 0.5;
    s.out_dt = 2.0;
    s.gravity = [0.0; 3];
    b.p
}
