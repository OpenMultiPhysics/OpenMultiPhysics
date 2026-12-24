use crate::prelude::*;

/// CO2 / R-134a cascade freezer: pull-down of a low-temperature cold store.
pub fn build() -> Project {
    let mut b = B::new(
        "CO2 and R-134a cascade freezer - cold store pull-down",
        "Two-stage cascade refrigeration for a −25 °C cold store, as used in supermarkets and food freezing: a low-temperature stage with R-744 (CO2, subcritical) and a high-temperature stage with R-134a, coupled by a cascade heat exchanger. The CO2 stage (4 cm³ compressor at 3000 rpm, thermostatic valve at 6 K superheat, liquid receiver) evaporates in a fan coil in the store (0.6 kg/s of air, UA = 160 W/K) and condenses on the cascade exchanger wall (UA = 300 W/K). The R-134a stage (45 cm³, receiver, thermostatic valve at 5 K) evaporates on the other side of that wall (UA = 300 W/K) and condenses against 30 °C outdoor air. The cascade exchanger (plates and the refrigerant hold-up) is a Thermal Mass (15 kJ/K) that both stages exchange heat with ('Wall' secondary sides): the CO2 stage dumps its heat plus its compressor work into it and the R-134a stage pumps it out to the ambient. The store (air, racks and goods: 300 kJ/K) leaks 12 W/K through its insulated walls. Starting from 10 °C, the store pulls down over three hours; the low stage is switched by a thermostat on the store air (cut-out −26 °C, cut-in −23 °C) and the high stage by a thermostat on the cascade wall (cut-out −22 °C, cut-in −14 °C), so once the store is cold both stages cycle. Both loops are dynamic: while a stage is off its pressures converge through the valve and refrigerant migrates into its evaporator, so every restart begins with a pull-down transient (the CO2 suction pressure can dip briefly to the 6 bar floor of the property table, which the run log reports). The store reaches −25 °C after about 2 h 20 min. Cold and running, the CO2 stage evaporates near −37 °C (11 bar) and condenses near −6 °C (30 bar) with COP ≈ 3.4 for ≈ 1.3 kW; the R-134a stage evaporates near −19 °C (1.4 bar) and condenses near 41 °C (10.5 bar) with COP ≈ 1.9 for ≈ 1.6 kW (the CO2 heat plus its compressor work). The ≈ 13 K between the CO2 condensing and the R-134a evaporating temperatures is the cascade approach of the two wall conductances. Read these channels, the capacities and the thermostat states, compute the overall COP (store cooling over both electrical inputs, ≈ 1.1) from the energy metrics, and compare the two cycles in the p–h diagram: the CO2 pressures lie an order of magnitude above the R-134a ones. R-134a is kept as a well-documented high-stage fluid; new plants use low-GWP refrigerants.",
    );
    let t_amb = 303.15;
    // ------------------------------------------------------------------ thermal network
    let ambient = b.add("th_temperature", "Outdoor", 0.0, 0.0, &[("T", f(FnSpec::Const { v: t_amb }))]);
    let store = b.add("th_mass", "ColdStore", 450.0, 0.0, &[("c", n(300e3)), ("T0", n(283.15))]);
    let walls = b.add("th_conduction", "StoreWalls", 225.0, 0.0, &[("mode", ch("Thermal conductance")), ("g", n(12.0))]);
    let wall = b.add("th_mass", "CascadeWall", 600.0, 420.0, &[("c", n(15000.0)), ("T0", n(283.15))]);
    b.con(walls, "a", ambient, "node");
    b.con(walls, "b", store, "node");

    // ------------------------------------------------------------------ low-temperature stage: CO2
    let lt = b.add(
        "ref_compressor",
        "CO2Compressor",
        150.0,
        300.0,
        &[
            ("fluid", ch("R-744 (carbon dioxide)")),
            ("disp", n(4.0)),
            ("eta_is", n(0.65)),
            ("clearance", n(0.03)),
            ("n_poly", n(1.2)),
            ("eta_motor", n(0.88)),
            ("drive", ch("Thermostat on / off (sensor interface)")),
            ("rpm_on", n(3000.0)),
            ("T_cut_in", n(250.15)),
            ("T_cut_out", n(247.15)),
        ],
    );
    let lt_cond = b.add("ref_condenser", "CO2Condenser", 450.0, 300.0, &[("ua", n(300.0)), ("ua1", n(0.5)), ("vol", n(0.3)), ("secondary", ch("Wall at the heat interface temperature"))]);
    let lt_rec = b.add("ref_receiver", "CO2Receiver", 750.0, 300.0, &[]);
    let lt_valve = b.add("ref_valve", "CO2Valve", 750.0, 180.0, &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(6.0))]);
    let lt_evap = b.add("ref_evaporator", "StoreCoil", 450.0, 120.0, &[("ua", n(160.0)), ("ua1", n(0.4)), ("vol", n(1.0)), ("flow", n(0.6)), ("cp", n(1006.0))]);
    b.con(lt, "out", lt_cond, "in");
    b.con(lt_cond, "out", lt_rec, "in");
    b.con(lt_rec, "out", lt_valve, "in");
    b.con(lt_valve, "out", lt_evap, "in");
    b.con(lt_evap, "out", lt, "in");
    b.con(lt_evap, "heat", store, "node");
    b.con(lt_cond, "heat", wall, "node");
    b.con(lt, "sensor", store, "node");

    // ------------------------------------------------------------------ high-temperature stage: R-134a
    let ht = b.add(
        "ref_compressor",
        "R134aCompressor",
        150.0,
        660.0,
        &[
            ("fluid", ch("R-134a (HFC-134a)")),
            ("disp", n(45.0)),
            ("eta_is", n(0.68)),
            ("eta_motor", n(0.88)),
            ("drive", ch("Thermostat on / off (sensor interface)")),
            ("rpm_on", n(3000.0)),
            ("T_cut_in", n(259.15)),
            ("T_cut_out", n(251.15)),
        ],
    );
    let ht_evap = b.add("ref_evaporator", "CascadeEvaporator", 450.0, 540.0, &[("ua", n(300.0)), ("ua1", n(0.4)), ("vol", n(0.8)), ("secondary", ch("Wall at the heat interface temperature"))]);
    let ht_cond = b.add("ref_condenser", "AirCondenser", 450.0, 780.0, &[("ua", n(260.0)), ("ua1", n(0.4)), ("vol", n(1.5)), ("flow", n(0.9)), ("cp", n(1006.0))]);
    let ht_rec = b.add("ref_receiver", "R134aReceiver", 750.0, 780.0, &[]);
    let ht_valve = b.add("ref_valve", "R134aValve", 750.0, 660.0, &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))]);
    b.con(ht, "out", ht_cond, "in");
    b.con(ht_cond, "out", ht_rec, "in");
    b.con(ht_rec, "out", ht_valve, "in");
    b.con(ht_valve, "out", ht_evap, "in");
    b.con(ht_evap, "out", ht, "in");
    b.con(ht_evap, "heat", wall, "node");
    // condenser air enters at the outdoor temperature node (single source for the 30 C ambient)
    b.con(ht_cond, "heat", ambient, "node");
    b.con(ht, "sensor", wall, "node");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 4.0 * 3600.0;
    s.dt = 2.0;
    s.out_dt = 10.0;
    s.gravity = [0.0; 3];
    b.p
}
