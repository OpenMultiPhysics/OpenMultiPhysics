use crate::prelude::*;

/// Liquid-cooled DC fast-charging cable (mineral oil loop with pump and radiator), lumped model.
pub fn build() -> Project {
    let mut b = B::new(
        "Liquid-cooled EV charging cable - oil loop, pump and radiator",
        "Can oil cooling keep a thin 500 A charging cable and its contacts below a contact temperature limit of 90 °C, and what do worn contacts or a weak pump do? Run: the healthy case peaks at 66 °C on the pins (meets the limit), worn contacts reach 111 °C (exceed it) and the weak pump leaves the pins at 83 °C but the return conductor near 98 °C. Lumped model of a liquid-cooled DC charging cable. A 500 A charging session (ramp 20–50 s, hold, taper to 150 A at 1200–1260 s) flows through two 35 mm² × 4.5 m copper conductors and the two connector pins (contact resistance 50 µΩ each, α = +0.0039 /K); the I²R losses heat the conductors and pins. Mineral oil (ρ = 850 kg/m³, c_p = 1900 J/kg·K) circulates in a ring of well-mixed volumes: tank → pump → radiator → supply hose (conductor +) → connector (pins) → return hose (conductor −) → tank. Each Coolant Flow carries ṁ·c_p·T downstream; the pump (8 L/min at full speed, 40 W of losses, idling at 30 % until the session starts) sets the flow of all sections. The radiator is an oil → aluminium core conductance (300 W/K) and a fan-cooled core → 25 °C air conductance (60 W/K); the conductors couple to the oil by laminar forced convection (Nu ≈ 4.4 → h ≈ 190 W/m²K over a wetted strand area of 0.32 m²), the pins to the connector oil and, through the pin shank and the contact, to the conductor and to the 35 °C vehicle inlet. Read the pin and conductor temperatures (resistor channels), the oil temperatures of the loop and the heat the radiator rejects (FanAir heat flow). Three cases (case parameters [r_pin] and [q_pump]): healthy contacts at full pump flow (pins ≈ 14.5 W each at 500 A, peaking near 64–66 °C; conductors ≈ 650 W each, peaking at 65–68 °C; oil peaking near 57 °C while the radiator rejects ≈ 1.3 kW), worn contacts (200 µΩ: ≈ 64 W per pin, the pins peak at ≈ 109–111 °C while the oil barely changes: a local hot spot the loop cannot remove) and a degraded pump (1.5 L/min: the oil rises ≈ 35 K across the loop and peaks at ≈ 86 °C, the return conductor at ≈ 98 °C). Simplifications: constant fluid properties (no viscosity–temperature dependence), a fixed-speed fan, no air-side temperature rise in the radiator.",
    );
    // mineral oil
    let (cp_oil, rho_oil) = (1900.0, 850.0);
    let oil_kg = |litres: f64| litres * 1e-3 * rho_oil;
    let t_amb = 298.15; // 25 °C
    let oil = |b: &mut B, name: &str, litres: f64, x: f32, y: f32| b.add("th_mass", name, x, y, &[("mode", ch("Mass × specific heat")), ("m", n(oil_kg(litres))), ("cp", n(cp_oil)), ("T0", n(t_amb))]);

    // ------------------------------------------------------------------ electrical: charging current through cable and pins
    // 35 mm² copper, 4.5 m: R = ρ·L/A = 1.72e-8 · 4.5 / 35e-6 = 2.21 mΩ at 20 °C; 4.5 m · 35 mm² · 8960 kg/m³ · 385 J/kg·K = 543 J/K
    let (r_cond, c_cond) = (1.72e-8 * 4.5 / 35e-6, 4.5 * 35e-6 * 8960.0 * 385.0);
    let session = FnSpec::Table { pts: vec![[0.0, 0.0], [20.0, 0.0], [50.0, 500.0], [1200.0, 500.0], [1260.0, 150.0], [1800.0, 150.0]] };
    let isrc = b.add("el_isource", "ChargerCurrent", 450.0, 600.0, &[("wave", ch("Function")), ("fn", f(session))]);
    let cond_p = b.add("el_resistor", "ConductorPlus", 600.0, 240.0, &[("r", n(r_cond)), ("thermal", Value::Bool(true)), ("c_th", n(c_cond)), ("alpha_r", n(0.0039)), ("T_ref", n(20.0))]);
    let pin_p = b.add("el_resistor", "PinPlus", 900.0, 240.0, &[("r", Value::Param("r_pin".into())), ("thermal", Value::Bool(true)), ("c_th", n(15.0)), ("alpha_r", n(0.0039)), ("T_ref", n(20.0))]);
    let batt = b.add("el_vsource", "VehicleBattery", 1350.0, 600.0, &[("dc", n(800.0))]);
    let pin_n = b.add("el_resistor", "PinMinus", 1050.0, 960.0, &[("r", Value::Param("r_pin".into())), ("thermal", Value::Bool(true)), ("c_th", n(15.0)), ("alpha_r", n(0.0039)), ("T_ref", n(20.0))]);
    let cond_n = b.add("el_resistor", "ConductorMinus", 750.0, 960.0, &[("r", n(r_cond)), ("thermal", Value::Bool(true)), ("c_th", n(c_cond)), ("alpha_r", n(0.0039)), ("T_ref", n(20.0))]);
    let gnd = b.add("el_ground", "GND", 450.0, 840.0, &[]);
    b.con(isrc, "p", cond_p, "p");
    b.con(cond_p, "n", pin_p, "p");
    b.con(pin_p, "n", batt, "p");
    b.con(batt, "n", pin_n, "p");
    b.con(pin_n, "n", cond_n, "p");
    b.con(cond_n, "n", isrc, "n");
    b.con(isrc, "n", gnd, "p");

    // ------------------------------------------------------------------ coolant volumes of the loop (1 L tank, 0.5 L radiator, 0.4 L per hose, 0.1 L connector)
    let tank = oil(&mut b, "Tank", 1.0, 0.0, 480.0);
    let rad_oil = oil(&mut b, "RadiatorOil", 0.5, 300.0, 480.0);
    let hose_p = oil(&mut b, "SupplyHoseOil", 0.4, 600.0, 480.0);
    let conn_oil = oil(&mut b, "ConnectorOil", 0.1, 900.0, 480.0);
    let hose_n = oil(&mut b, "ReturnHoseOil", 0.4, 750.0, 720.0);
    // aluminium radiator core: 3 kg · 900 J/kg·K
    let core = b.add("th_mass", "RadiatorCore", 300.0, 720.0, &[("mode", ch("Mass × specific heat")), ("m", n(3.0)), ("cp", n(900.0)), ("T0", n(t_amb))]);

    // ------------------------------------------------------------------ pump and the flow sections of the ring (all follow the pump)
    let speed = FnSpec::Table { pts: vec![[0.0, 0.3], [20.0, 0.3], [50.0, 1.0], [1800.0, 1.0]] };
    let pump = b.add("th_flow", "Pump", 150.0, 480.0, &[("q", Value::Param("q_pump".into())), ("speed", f(speed)), ("p_heat", n(40.0)), ("rho", n(rho_oil)), ("cp", n(cp_oil))]);
    let follow = |b: &mut B, name: &str, x: f32, y: f32| b.add("th_flow", name, x, y, &[("same_as", Value::Text("Pump".into()))]);
    let f_rad = follow(&mut b, "FlowRadiatorToSupply", 450.0, 480.0);
    let f_sup = follow(&mut b, "FlowSupplyToConnector", 750.0, 480.0);
    let f_con = follow(&mut b, "FlowConnectorToReturn", 900.0, 720.0);
    let f_ret = follow(&mut b, "FlowReturnToTank", 600.0, 720.0);
    b.con(pump, "in", tank, "node");
    b.con(pump, "out", rad_oil, "node");
    b.con(f_rad, "in", rad_oil, "node");
    b.con(f_rad, "out", hose_p, "node");
    b.con(f_sup, "in", hose_p, "node");
    b.con(f_sup, "out", conn_oil, "node");
    b.con(f_con, "in", conn_oil, "node");
    b.con(f_con, "out", hose_n, "node");
    b.con(f_ret, "in", hose_n, "node");
    b.con(f_ret, "out", tank, "node");

    // ------------------------------------------------------------------ radiator: oil → core → fan-cooled air
    let oil_core = b.add("th_conduction", "OilToCore", 300.0, 600.0, &[("mode", ch("Thermal conductance")), ("g", n(300.0))]);
    let fan = b.add("th_convection", "FanAir", 300.0, 840.0, &[("h", n(75.0)), ("area", n(0.8)), ("Tf", f(FnSpec::Const { v: t_amb }))]);
    let tank_loss = b.add("th_convection", "TankLoss", 0.0, 600.0, &[("h", n(8.0)), ("area", n(0.2)), ("Tf", f(FnSpec::Const { v: t_amb }))]);
    b.con(oil_core, "a", rad_oil, "node");
    b.con(oil_core, "b", core, "node");
    b.con(fan, "surface", core, "node");
    b.con(tank_loss, "surface", tank, "node");

    // ------------------------------------------------------------------ conductors and pins to the oil
    // conductor → oil: laminar Nu ≈ 4.4, h = Nu·k/D_h = 4.4 · 0.13 W/m·K / 3 mm ≈ 190 W/m²K over 0.32 m² of wetted strand surface
    let h_lam = 190.0;
    let cond_p_oil = b.add("th_convection", "ConductorPlusToOil", 600.0, 360.0, &[("h", n(h_lam)), ("area", n(0.32))]);
    let cond_n_oil = b.add("th_convection", "ConductorMinusToOil", 750.0, 840.0, &[("h", n(h_lam)), ("area", n(0.32))]);
    b.con(cond_p_oil, "surface", cond_p, "heat");
    b.con(cond_p_oil, "fluid", hose_p, "node");
    b.con(cond_n_oil, "surface", cond_n, "heat");
    b.con(cond_n_oil, "fluid", hose_n, "node");
    // pins: wetted surface 2.5 cm², shank conduction into the cable conductor (copper, 50 mm² × 30 mm), contact path to the vehicle inlet (2 K/W)
    let vehicle = b.add("th_temperature", "VehicleInlet", 1200.0, 480.0, &[("T", f(FnSpec::Const { v: 308.15 }))]);
    for (sign, pin, cond, to_oil_at, shank_at, contact_at) in [("Plus", pin_p, cond_p, (6, 3), (5, 2), (8, 2)), ("Minus", pin_n, cond_n, (7, 5), (6, 8), (8, 6))] {
        let at = |(c, r): (i32, i32)| (c as f32 * 150.0, r as f32 * 120.0);
        let ((ox, oy), (sx, sy), (kx, ky)) = (at(to_oil_at), at(shank_at), at(contact_at));
        let to_oil = b.add("th_convection", &format!("Pin{sign}ToOil"), ox, oy, &[("h", n(h_lam)), ("area", n(2.5e-4))]);
        let shank = b.add("th_conduction", &format!("Pin{sign}ToConductor"), sx, sy, &[("mode", ch("Geometry (k·A / L)")), ("k", n(390.0)), ("area", n(5e-5)), ("length", n(0.03))]);
        let contact = b.add("th_conduction", &format!("Pin{sign}ToVehicle"), kx, ky, &[("mode", ch("Thermal resistance")), ("r", n(2.0))]);
        b.con(to_oil, "surface", pin, "heat");
        b.con(to_oil, "fluid", conn_oil, "node");
        b.con(shank, "a", pin, "heat");
        b.con(shank, "b", cond, "heat");
        b.con(contact, "a", pin, "heat");
        b.con(contact, "b", vehicle, "node");
    }

    // ------------------------------------------------------------------ cases
    b.p.cases.cases = vec![
        omp_core::model::Case::new("healthy contacts, full pump"),
        omp_core::model::Case::new("worn contacts"),
        omp_core::model::Case::new("degraded pump"),
    ];
    b.p.cases.params = vec![
        omp_core::model::CaseParam { name: "r_pin".into(), unit: "Ω".into(), description: "contact resistance of each connector pin".into(), values: vec![50e-6, 200e-6, 50e-6] },
        omp_core::model::CaseParam { name: "q_pump".into(), unit: "L/min".into(), description: "pump flow rate at full speed".into(), values: vec![8.0, 8.0, 1.5] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 0.5;
    s.out_dt = 2.0;
    s.gravity = [0.0; 3];
    b.p
}
