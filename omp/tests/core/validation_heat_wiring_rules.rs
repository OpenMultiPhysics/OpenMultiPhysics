//! Wrong heat and liquid wiring must be reported by the model check, with the fix in the message: a thermal mass
//! on the surface of an FE part (the part has its own heat capacity), one heat node on several FE surfaces, a heat
//! interface on an FE part that solves no temperature, two fixed temperatures on one node, a coolant stream that does
//! not close, a heat interface on an adiabatic CFD body, the sensor and cut-out rules of a thermostat-driven
//! refrigerant compressor, and the pressure-reference, liquid and drive rules of a liquid line. Each bad model must
//! produce an issue (error or warning, as stated) containing the quoted fragment. Structural check of
//! `omp::validate::validate`, no numerical reference. The fragments are the messages of `thermal_net.rs`,
//! `cfd/link.rs`, `refrig/mod.rs` and `hyd/mod.rs`.
//!
//! The FE parts have no geometry here, so their connection areas are not in the library: the heat node still joins
//! them by name, which is what the heat-network rules read.

use crate::common::*;
use omp::demos::fc;
use omp::validate::validate;

fn listing(p: &Project) -> Vec<String> {
    validate(p).iter().map(|i| format!("{}{}", if i.error { "[error] " } else { "[warning] " }, i.msg)).collect()
}

/// Fails unless the check of `p` has an issue (an error when `error`, else a warning) containing `needle`.
fn expect(what: &str, p: &Project, error: bool, needle: &str) {
    let issues = validate(p);
    assert!(
        issues.iter().any(|i| i.error == error && i.msg.contains(needle)),
        "{what}: expected {} containing '{needle}', got {:#?}",
        if error { "an error" } else { "a warning" },
        listing(p)
    );
}

/// Fails when any issue of the check of `p` contains `needle`.
fn expect_absent(what: &str, p: &Project, needle: &str) {
    assert!(!validate(p).iter().any(|i| i.msg.contains(needle)), "{what}: unexpected '{needle}' in {:#?}", listing(p));
}

fn transient(mut b: B) -> Project {
    b.p.study.kind = StudyKind::Transient;
    b.p
}

fn thermal_fe_part(b: &mut B, name: &str, x: f32) -> u32 {
    b.add("fe_solid", name, x, 0.0, &[("physics", ch("Thermal (multiphysics)"))])
}

#[test]
fn heat_nodes_and_fe_surfaces() {
    // a Thermal Mass directly on an FE surface: the part carries its own heat capacity
    let mut b = B::new("mass on an FE surface", "");
    let fe = thermal_fe_part(&mut b, "Die", 0.0);
    let m = b.add("th_mass", "Mass", 200.0, 0.0, &[]);
    b.con(m, "node", fe, "top");
    let p = transient(b);
    expect("thermal mass on an FE surface", &p, true, "a Thermal Mass cannot sit on an FE surface");
    expect("thermal mass on an FE surface", &p, true, "wire it through a Conduction component");

    // one heat node on two FE surfaces: they must be joined through a Conduction, Convection or Radiation component
    let mut b = B::new("two FE surfaces on one node", "");
    let d1 = thermal_fe_part(&mut b, "Die1", 0.0);
    let d2 = thermal_fe_part(&mut b, "Die2", 0.0);
    let path = b.add("th_conduction", "Path", 200.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(1.0))]);
    let sink = b.add("th_temperature", "Sink", 400.0, 0.0, &[("T", fc(300.0))]);
    b.con(path, "a", d1, "top");
    b.con(path, "a", d2, "top");
    b.con(path, "b", sink, "node");
    expect(
        "one heat interface on two FE surfaces",
        &transient(b),
        true,
        "wired to several FE surfaces: connect FE surfaces through a Conduction",
    );

    // an FE part that solves no temperature (default physics is elastic) cannot take a heat interface
    let mut b = B::new("heat interface on an elastic part", "");
    let fe = b.add("fe_solid", "Block", 0.0, 0.0, &[]);
    let path = b.add("th_conduction", "Path", 200.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(1.0))]);
    let sink = b.add("th_temperature", "Sink", 400.0, 0.0, &[("T", fc(300.0))]);
    b.con(path, "a", fe, "top");
    b.con(path, "b", sink, "node");
    expect(
        "heat interface on an elastic part",
        &transient(b),
        true,
        "heat interfaces need a multiphysics thermal or thermo-elastic FE part",
    );

    // a coolant stream cannot end on an FE surface (it is a flow of enthalpy into a lumped node)
    let mut b = B::new("coolant on an FE surface", "");
    let fe = thermal_fe_part(&mut b, "Plate", 0.0);
    let flow = b.add("th_flow", "Coolant", 200.0, 0.0, &[]);
    let m = b.add("th_mass", "Reservoir", 400.0, 0.0, &[]);
    b.con(flow, "in", fe, "top");
    b.con(flow, "out", m, "node");
    expect("coolant stream on an FE surface", &transient(b), true, "a coolant stream cannot end on an FE surface");
}

#[test]
fn lumped_network_wiring() {
    let mut b = B::new("two fixed temperatures", "");
    let s1 = b.add("th_temperature", "Sink1", 0.0, 0.0, &[("T", fc(300.0))]);
    let s2 = b.add("th_temperature", "Sink2", 0.0, 200.0, &[("T", fc(310.0))]);
    let m = b.add("th_mass", "Mass", 200.0, 100.0, &[]);
    b.con(s1, "node", m, "node");
    b.con(s2, "node", m, "node");
    expect("two fixed temperatures on one node", &transient(b), true, "two Fixed Temperatures on the same node");

    let mut b = B::new("open conduction", "");
    b.add("th_conduction", "Path", 0.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(1.0))]);
    expect("conduction with no connections", &transient(b), true, "conduction needs both interfaces a and b connected");

    // a stream that enters a node and does not leave it creates or destroys heat
    let mut b = B::new("open coolant stream", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[]);
    let flow = b.add("th_flow", "Coolant", 200.0, 0.0, &[]);
    b.con(m, "node", flow, "in");
    let p = transient(b);
    expect(
        "coolant flow with an open outlet",
        &p,
        true,
        "coolant mass balance: 0 stream(s) enter this node and 1 leave it",
    );
    expect(
        "coolant flow with an open outlet",
        &p,
        true,
        "a coolant flow needs both interfaces in and out wired to heat nodes",
    );
}

#[test]
fn heat_interface_on_an_adiabatic_cfd_body() {
    // heat transfer 'Adiabatic' (the default) exchanges no heat with the fluid: a wired heat interface is dead
    let model = |heat: &str| {
        let mut b = B::new("cfd body heat", "");
        let dom = b.add("cfd_domain", "Air", 0.0, 0.0, &[]);
        let body = b.add("cfd_body", "Body", 200.0, 0.0, &[("heat", ch(heat))]);
        let node = b.add("th_mass", "Node", 400.0, 0.0, &[]);
        b.con(body, "domain", dom, "objects");
        b.con(body, "heat", node, "node");
        transient(b)
    };
    expect(
        "cfd body, adiabatic with a heat interface",
        &model("Adiabatic"),
        false,
        "the heat interface is wired but heat transfer is 'Adiabatic'",
    );
    expect_absent(
        "cfd body, forced convection with a heat interface",
        &model("Forced convection correlation (local flow speed)"),
        "heat transfer is 'Adiabatic'",
    );
}

/// Compressor -> condenser -> expansion valve -> evaporator -> compressor, the compressor with the given attributes
/// and optionally a thermal node on its 'sensor' interface.
fn refrigerant_loop(params: &[(&str, Value)], sensor: bool) -> Project {
    let mut b = B::new("refrigerant loop", "");
    let comp = b.add("ref_compressor", "Comp", 0.0, 0.0, params);
    let cond = b.add("ref_condenser", "Cond", 200.0, 0.0, &[]);
    let valve = b.add("ref_valve", "Valve", 400.0, 0.0, &[]);
    let evap = b.add("ref_evaporator", "Evap", 600.0, 0.0, &[]);
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    if sensor {
        let room = b.add("th_mass", "Room", 0.0, 200.0, &[]);
        b.con(comp, "sensor", room, "node");
    }
    transient(b)
}

#[test]
fn thermostat_sensor_rules() {
    let thermostat = ch("Thermostat on / off (sensor interface)");
    // the thermostat drive reads the node on 'sensor': unwired, nothing switches the compressor
    expect(
        "thermostat drive without a sensor",
        &refrigerant_loop(&[("drive", thermostat.clone())], false),
        true,
        "reads the temperature of the thermal node wired to the 'sensor' interface: wire it",
    );
    // cut-out above cut-in: the compressor would start and stop at the same time
    let p = refrigerant_loop(&[("drive", thermostat.clone()), ("T_cut_in", n(280.0)), ("T_cut_out", n(285.0))], true);
    expect(
        "cut-out above cut-in",
        &p,
        true,
        "the cut-out temperature (285 K) must lie below the cut-in temperature (280 K)",
    );
    // a sensor wired to a compressor that is not thermostat-driven is ignored: warn and name the drive to switch to
    expect(
        "sensor wired, drive is speed over time",
        &refrigerant_loop(&[], true),
        false,
        "the thermal sensor connection is ignored (switch 'Drive' to 'Thermostat on / off (sensor interface)' to use it)",
    );
    // a wired thermostat with a valid band is clean
    let ok = refrigerant_loop(&[("drive", thermostat), ("T_cut_in", n(285.0)), ("T_cut_out", n(280.0))], true);
    expect_absent("thermostat with a valid band", &ok, "the cut-out temperature");
    expect_absent("thermostat with a valid band", &ok, "'sensor' interface");
}

#[test]
fn shaft_drive_without_shaft() {
    expect(
        "compressor with shaft drive and no shaft",
        &refrigerant_loop(&[("drive", ch("Shaft (shaft interface)"))], false),
        true,
        "the shaft drive needs a shaft wired to the 'shaft' interface",
    );
}

#[test]
fn liquid_line_wiring_rules() {
    // two pipes closed on themselves: no node is held at a pressure
    let mut b = B::new("liquid loop without reservoir", "");
    let p1 = b.add("hyd_pipe", "Pipe1", 0.0, 0.0, &[]);
    let p2 = b.add("hyd_pipe", "Pipe2", 200.0, 0.0, &[]);
    b.con(p1, "out", p2, "in");
    b.con(p2, "out", p1, "in");
    expect(
        "liquid loop without a reservoir",
        &transient(b),
        true,
        "this liquid line has no pressure reference: add a Tank or an Ambient (reservoir) to it",
    );

    // water at one end and oil at the other: a line carries one liquid
    let mut b = B::new("two liquids in one line", "");
    let tank = b.add("hyd_tank", "Tank", 0.0, 0.0, &[("fluid", ch("Water"))]);
    let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, &[]);
    let out = b.add("hyd_ambient", "Outlet", 400.0, 0.0, &[("fluid", ch("Dielectric oil"))]);
    b.con(tank, "node", pipe, "in");
    b.con(pipe, "out", out, "node");
    expect(
        "two liquids in one line",
        &transient(b),
        true,
        "the line has two different liquids (Water and Dielectric oil)",
    );

    // a vented tank and an ambient on the same node both fix its pressure
    let mut b = B::new("two pressure references", "");
    let tank = b.add("hyd_tank", "Tank", 0.0, 0.0, &[]);
    let amb = b.add("hyd_ambient", "Ambient", 0.0, 200.0, &[]);
    let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, &[]);
    let out = b.add("hyd_ambient", "Outlet", 400.0, 0.0, &[]);
    b.con(tank, "node", amb, "node");
    b.con(amb, "node", pipe, "in");
    b.con(pipe, "out", out, "node");
    expect(
        "tank and ambient on one node",
        &transient(b),
        true,
        "two pressure references ('Tank' and this one) are wired to the same node: keep one",
    );

    let mut b = B::new("two hydraulic settings", "");
    b.add("hyd_setup", "Settings1", 0.0, 0.0, &[]);
    b.add("hyd_setup", "Settings2", 200.0, 0.0, &[]);
    expect("two hydraulic settings", &transient(b), true, "the model has more than one Hydraulic Settings component");

    // a branch with an open end
    let mut b = B::new("pipe with an open end", "");
    let src = b.add("hyd_ambient", "Source", 0.0, 0.0, &[]);
    let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, &[]);
    b.con(src, "node", pipe, "in");
    expect(
        "pipe with an unwired outlet",
        &transient(b),
        true,
        "the liquid interface 'out' is not wired: connect it to the line",
    );

    // a pump set to the shaft drive with no shaft wired
    let mut b = B::new("shaft pump without shaft", "");
    let src = b.add("hyd_ambient", "Source", 0.0, 0.0, &[]);
    let pump = b.add("hyd_pump", "Pump", 200.0, 0.0, &[("drive", ch("Shaft (shaft interface)"))]);
    let out = b.add("hyd_ambient", "Outlet", 400.0, 0.0, &[]);
    b.con(src, "node", pump, "in");
    b.con(pump, "out", out, "node");
    expect(
        "pump with shaft drive and no shaft",
        &transient(b),
        true,
        "the shaft drive needs a shaft wired to the 'shaft' interface",
    );

    // a pipe with a non-positive length
    let mut b = B::new("pipe of negative length", "");
    let src = b.add("hyd_ambient", "Source", 0.0, 0.0, &[]);
    let pipe = b.add("hyd_pipe", "Pipe", 200.0, 0.0, &[("len", n(-1.0))]);
    let out = b.add("hyd_ambient", "Outlet", 400.0, 0.0, &[]);
    b.con(src, "node", pipe, "in");
    b.con(pipe, "out", out, "node");
    expect("pipe of negative length", &transient(b), true, "the pipe length must be positive");
}
