#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Household refrigerator (R-134a): capillary tube, thermostat cycling, pull-down and door openings.
pub fn build() -> Project {
    let mut b = B::new(
        "Household refrigerator (R-134a) - thermostat cycling",
        "Single-door refrigerator with an R-134a vapor-compression cycle. A 5 cm³ reciprocating hermetic compressor at 2900 rpm (clearance model, η_is = 0.65, motor efficiency 0.85: a compressor rating COP of ≈ 1.5 at the ASHRAE −23.3 / 54.4 °C point) is switched by a thermostat on the cabinet air (cut-in 5 °C, cut-out 2 °C). It discharges into a wire-and-tube condenser cooled by natural convection to the 25 °C kitchen (UA = 15 W/K); a capillary tube (equivalent orifice C_d·A = 0.025 mm²) expands the liquid into a fan-coil evaporator in the cabinet (UA = 10 W/K, 0.02 kg/s of cabinet air). Without a receiver the condensing pressure follows from the refrigerant charge in the heat exchangers (120 g, Refrigerant charge closure with the Zivi void fraction). The cabinet air (15 kJ/K with liners, shelves and the inner wall layers) loses 1.3 W/K through the insulated walls to the kitchen (≈ 28 W at 4 °C) and exchanges heat with 12 kg of food (water-like, 4 W/K). The door is opened for 30 s every 40 min after the first hour (warm, moist air: 300 W while open). The run starts warm (everything at kitchen temperature) and covers the pull-down and four hours of on/off cycling. The refrigerant loop is dynamic: it stores refrigerant mass and energy in both exchangers, has pressure drops (6 kPa condenser, 4 kPa evaporator at the design flow) and conserves its charge. On a start the compressor pumps the evaporator down and moves the liquid into the condenser; after a stop the pressures equalize through the capillary within minutes while warm liquid flows back into the evaporator, a loss the next on-period has to make up. The cabinet air is below 5 °C after ≈ 45 min and the thermostat first stops the compressor after ≈ 57 min; then it runs 9–13 min and stands 6–14 min (about three cycles an hour). In the second half of an on-period the cycle evaporates at ≈ −19 °C (1.37 bar) and condenses at ≈ 44.5 °C (11.4 bar) with ≈ 7 K superheat, ≈ 2 K subcooling and a discharge at ≈ 63 °C, removing ≈ 155–165 W for ≈ 100 W of electricity (COP ≈ 1.6, the ideal cycle at these temperatures with the same efficiencies; Carnot 4.0). Right after a start the evaporator is starved for a minute or two (suction briefly below 0.5 bar). Over the five hours the cycle delivers ≈ 0.46 kWh of cooling for ≈ 0.29 kWh of electricity (mean COP ≈ 1.55 including the cycling losses; the quasi-steady cycle without them gives ≈ 1.67). The cabinet cycles between 2 and 5 °C after the pull-down (≈ 5.3 °C at door openings), while the food is still cooling down (≈ 8.9 °C after 5 h, which keeps the duty cycle over the run at ≈ 62 %). Switch the compressor's Transient model to Quasi-steady to compare with a cycle without these effects. Read the compressor channels (running, suction / discharge pressure, evaporating / condensing temperature, COP, electrical power), the refrigerant mass in each exchanger, the evaporator superheat and the cabinet and food temperatures; the metrics give the duty cycle, the energy and the mean COP. The Curves tab shows the last running cycle in the p–h and T–s diagrams with the saturation dome.",
    );
    let t_kitchen = 298.15;
    // ------------------------------------------------------------------ cabinet (thermal network)
    let kitchen = b.add("th_temperature", "Kitchen", 0.0, 120.0, &[("T", f(FnSpec::Const { v: t_kitchen }))]);
    // air (≈ 0.25 kJ/K for 200 L), plastic liner and shelves (≈ 6 kg) and the inner layers of the foam: ≈ 15 kJ/K;
    // with the 3 K thermostat band this gives on / off periods of about 10 min, as in real cabinets
    let air = b.add("th_mass", "CabinetAir", 600.0, 120.0, &[("c", n(15000.0)), ("T0", n(t_kitchen))]);
    let food = b.add("th_mass", "Food", 900.0, 120.0, &[("mode", ch("Mass × specific heat")), ("m", n(12.0)), ("cp", n(4000.0)), ("T0", n(t_kitchen))]);
    // ≈ 3 m² of 50 mm polyurethane foam (λ ≈ 0.022 W/(m·K)) plus gasket and thermal bridges: ≈ 1.3 W/K, a heat gain
    // of ≈ 28 W at 4 °C in a 25 °C kitchen (30–60 W are typical for 150–250 L cabinets with door openings)
    let walls = b.add("th_conduction", "CabinetWalls", 300.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(1.3))]);
    let food_air = b.add("th_convection", "FoodToAir", 750.0, 0.0, &[("h", n(5.0)), ("area", n(0.8))]);
    // door openings: 30 s every 40 min after the first hour
    let mut door = vec![[0.0, 0.0]];
    let mut t = 3600.0;
    while t < 5.0 * 3600.0 {
        door.extend([[t, 0.0], [t + 1.0, 300.0], [t + 30.0, 300.0], [t + 31.0, 0.0]]);
        t += 2400.0;
    }
    door.push([5.0 * 3600.0, 0.0]);
    let door = b.add("th_heat_source", "DoorOpenings", 900.0, 0.0, &[("P", f(FnSpec::Table { pts: door }))]);
    b.con(walls, "a", kitchen, "node");
    b.con(walls, "b", air, "node");
    b.con(food_air, "surface", food, "node");
    b.con(food_air, "fluid", air, "node");
    b.con(door, "node", air, "node");

    // ------------------------------------------------------------------ refrigerant loop
    // Small hermetic LBP compressor: 4–7 cm³ for 150–250 L cabinets, η_is ≈ 0.6–0.7 on the shaft and a single-phase
    // motor of η ≈ 0.8–0.85 (overall 0.55: ≈ 1.5 W/W at the ASHRAE rating point, typical catalog values 1.3–1.8).
    // Charge: 120 g, within the 60–150 g of domestic R-134a appliances; it leaves ≈ 2 K of subcooling at the
    // capillary inlet in the steady part of an on-period.
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        150.0,
        480.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("closure", ch("Refrigerant charge")),
            ("charge", n(0.12)),
            ("disp", n(5.0)),
            ("eta_is", n(0.65)),
            ("eta_motor", n(0.85)),
            ("f_loss", n(0.3)),
            ("drive", ch("Thermostat on / off (sensor interface)")),
            ("rpm_on", n(2900.0)),
            ("T_cut_in", n(278.15)),
            ("T_cut_out", n(275.15)),
            ("tau", n(20.0)),
        ],
    );
    // wire-and-tube condenser on the back: ≈ 1.2 m² at ≈ 12 W/(m²·K) (natural convection and radiation) ≈ 15 W/K,
    // condensing ≈ 20 K above the kitchen
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        450.0,
        360.0,
        &[("ua", n(15.0)), ("ua1", n(0.5)), ("vol", n(0.35)), ("flow", n(0.03)), ("cp", n(1006.0)), ("dp", n(6e3))],
    );
    // sized for a few kelvin of superheat in the steady part of an on-period
    let cap = b.add("ref_valve", "CapillaryTube", 750.0, 480.0, &[("mode", ch("Fixed orifice / capillary tube")), ("cda", n(0.025))]);
    // small fan-coil evaporator (frost-free cabinet): UA ≈ 10 W/K, evaporating ≈ 23 K below the cabinet air
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        450.0,
        600.0,
        &[("ua", n(10.0)), ("ua1", n(0.4)), ("vol", n(0.45)), ("flow", n(0.02)), ("cp", n(1006.0)), ("dp", n(4e3))],
    );
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", cap, "in");
    b.con(cap, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    b.con(cond, "heat", kitchen, "node");
    b.con(evap, "heat", air, "node");
    b.con(comp, "sensor", air, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 5.0 * 3600.0;
    s.dt = 2.0;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}
