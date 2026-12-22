use crate::prelude::*;

/// Green-hydrogen electrochemistry study: a Doyle–Fuller–Newman P2D NMC Li-ion buffer cell
/// (`echem_p2d_cell`), a PEM water electrolyzer stack (`echem_fuel_cell`, PEMWE) and a PEM fuel-cell
/// stack (`echem_fuel_cell`, PEMFC), unified on a shared 48 V DC microgrid bus. The P2D Li-ion
/// buffer cell couples bidirectionally to the 48 V bus through an averaged synchronous half-bridge
/// DC/DC stage (`el_half_bridge`, `el_inductor`, `AuxFilter`) so it buffers cloud irradiance sag
/// alongside the fuel cell and electrolyzer. The electrolyzer and the fuel cell exchange hydrogen
/// through one shared tank (`gas_volume`) on their `gas` interfaces, and every stack rejects its
/// heat to a coolant node on `thermal`.
///
/// Analytic checks:
/// - Faraday: the H2 mass flow of a stack is $\dot{m}_{\text{H}_2} = N_{\text{cells}} I M_{\text{H}_2}/(2F)$
///   with $M_{\text{H}_2}/(2F) = 1.0447\times 10^{-8}\,\text{kg/(A}\cdot\text{s)}$ per cell; the tank mass
///   change equals the time integral of (electrolyzer flow minus fuel-cell flow).
/// - The reversible (Nernst) cell voltage sits near 1.2–1.3 V at 343–353 K and rises with the H2 pressure
///   of the shared tank.
/// - PEMWE specific energy exceeds the 39.4 kWh/kg HHV thermoneutral floor (activation and ohmic losses).
/// - Bidirectional DC/DC bus voltage transfer: `V_low = D * V_bus` (`D = 0.078`: 3.82 V at 49 V bus,
///   falling to 3.43 V during the 44 V cloud sag, causing `BufferLiIonP2D` to discharge into the bus).
pub fn build() -> Project {
    let mut b = B::new(
        "Green H2 PEM electrolyzer and fuel cell BoP with Li-ion buffer battery",
        "Unified 48 V DC microgrid electrochemistry study coupling three live electrochemical stacks with coolant nodes on 'thermal': \
         (1) A 24-cell PEM water electrolyzer stack (PEMWE at 343 K, 0.12 m² per cell, ~48 V nominal) fed by a 54 V renewable supply \
         through a 50 mΩ feeder; a cloud-transient sag to 44 V from 600 s to 1200 s reduces bus voltage and electrolyzer current. \
         (2) A 72-cell PEM fuel-cell stack (PEMFC at 353 K, 0.05 m² per cell, ~48 V nominal) tied to the same 48 V DC microgrid bus \
         feeding a 0.8 Ω BoP load (Load48V) buffered by a 10 mF DC-link capacitor (BusCap). \
         (3) A Doyle–Fuller–Newman Pseudo-2D (P2D) Graphite/NMC Li-ion buffer cell (0.10 m², 8 axial cells per electrode, 8 radial \
         particle shells, ~3.7 V nominal) coupled bidirectionally to the 48 V DC bus through an averaged synchronous half-bridge DC/DC \
         converter stage (BufferDCDC, D = 0.078, switching frequency 20 kHz, 1 mH filter inductor BattInductor, and series filter \
         resistance AuxFilter = [r_filt]: 0.25 Ω nominal vs 0.50 Ω damped). At D = 0.078, the low-side voltage tracks V_low = D·V_bus \
         (~3.82 V at nominal 49 V bus, dropping to ~3.43 V during the cloud sag so the P2D cell discharges through the converter into \
         the 48 V bus). \
         Gas network: the electrolyzer produces H2 into, and the fuel cell draws H2 from, one shared 0.5 m³ tank (initially 20 bar, H2) \
         while the electrolyzer vents O2 to ambient and the fuel cell breathes 2 bar air. \
         Analytic checks: Faraday stoichiometry ṁ_H2 = N_cells·I·M_H2/(2F) (1.0447e-8 kg/(A·s) per cell); Nernst potential 1.2–1.3 V \
         per cell; PEMWE specific energy exceeds the 39.4 kWh/kg HHV floor; stack heat equals I·(N·1.48 V − V_stack) into the coolant \
         nodes; bidirectional power balance through the ideal averaged leg satisfies V_low = D·V_bus and I_bus = −D·I_batt.",
    );

    b.note(
        60.0,
        35.0,
        "Unified 48 V DC microgrid: Supply + FeederR + BusCap + Load48V + PEMElectrolyzer + PEMFuelCell + bidirectional BufferDCDC (el_half_bridge) -> BufferLiIonP2D; shared H2Tank on gas.",
    );

    // Add P2D cell first so its multi-step time axis sets the CaseResult time vector cleanly
    let batt = b.add(
        "echem_p2d_cell",
        "BufferLiIonP2D",
        100.0,
        240.0,
        &[
            ("model", ch("P2D (Doyle–Fuller–Newman)")),
            ("chemistry", ch("Graphite / NMC")),
            ("temp", n(298.15)),
            ("area", n(0.10)),
            ("h_cool", n(15.0)),
            ("r_film", n(0.001)),
            ("n_cells_x", i(8)),
            ("n_radial", i(8)),
        ],
    );

    let pemwe = b.add(
        "echem_fuel_cell",
        "PEMElectrolyzer",
        560.0,
        240.0,
        &[
            ("tech", ch("PEMWE")),
            ("n_cells", i(24)),
            ("active_area", n(0.12)),
            ("temp", n(343.15)),
            ("p_anode", n(101_325.0)),
            ("p_cathode", n(2_000_000.0)),
            ("water_activity", n(1.0)),
            ("j_min", n(500.0)),
            ("j_max", n(18_000.0)),
            ("j_lim", n(25_000.0)),
            ("n_points", i(31)),
            ("bop_parasitic", n(0.08)),
            ("run_1d_channel", yes()),
        ],
    );

    let pemfc = b.add(
        "echem_fuel_cell",
        "PEMFuelCell",
        820.0,
        240.0,
        &[
            ("tech", ch("PEMFC")),
            ("n_cells", i(72)),
            ("active_area", n(0.05)),
            ("temp", n(353.15)),
            ("p_anode", n(2_000_000.0)),
            ("p_cathode", n(200_000.0)),
            ("water_activity", n(0.95)),
            ("j_min", n(100.0)),
            ("j_max", n(15_000.0)),
            ("j_lim", n(22_000.0)),
            ("n_points", i(31)),
            ("bop_parasitic", n(0.08)),
            ("run_1d_channel", yes()),
        ],
    );
    for id in [batt, pemwe, pemfc] {
        if let Some(c) = b.p.comp_mut(id) {
            c.size = Some([160.0, 90.0]);
        }
    }

    // Unified 48 V DC microgrid bus + bidirectional averaged DC/DC stage coupling BufferLiIonP2D
    let gnd = b.add("el_ground", "GND", 520.0, 440.0, &[]);
    let sup = b.add(
        "el_vsource",
        "Supply",
        380.0,
        120.0,
        &[
            ("wave", ch("Function")),
            ("fn", f(FnSpec::Table { pts: vec![[0.0, 54.0], [600.0, 54.0], [700.0, 44.0], [1100.0, 44.0], [1200.0, 54.0], [1800.0, 54.0]] })),
        ],
    );
    let feed = b.add("el_resistor", "FeederR", 470.0, 120.0, &[("r", n(0.05))]);
    let c_bus = b.add("el_capacitor", "BusCap", 560.0, 360.0, &[("c", n(10e-3)), ("ic", n(48.0))]);
    let load = b.add("el_resistor", "Load48V", 980.0, 240.0, &[("r", n(0.8))]);

    let dcdc = b.add(
        "el_half_bridge",
        "BufferDCDC",
        360.0,
        240.0,
        &[
            ("model", ch("Averaged (ideal duty)")),
            ("fsw", n(20_000.0)),
            ("duty", f(FnSpec::Const { v: 0.078 })),
        ],
    );
    let l_batt = b.add("el_inductor", "BattInductor", 240.0, 240.0, &[("l", n(1e-3)), ("r", n(5e-3)), ("ic", n(0.0))]);
    let r_filt = b.add("el_resistor", "AuxFilter", 180.0, 320.0, &[("r", Value::Param("r_filt".into()))]);

    // 48 V DC bus node: FeederR.n <-> PEMElectrolyzer.elec <-> PEMFuelCell.elec <-> BufferDCDC.dcp <-> BusCap.p <-> Load48V.p
    b.con(sup, "p", feed, "p");
    b.con(sup, "n", gnd, "p");
    b.con(feed, "n", pemwe, "elec");
    b.con(feed, "n", pemfc, "elec");
    b.con(feed, "n", dcdc, "dcp");
    b.con(feed, "n", c_bus, "p");
    b.con(feed, "n", load, "p");

    // Low-voltage bidirectional battery branch: BufferDCDC.out <-> BattInductor <-> AuxFilter <-> BufferLiIonP2D.elec
    b.con(dcdc, "out", l_batt, "p");
    b.con(l_batt, "n", r_filt, "p");
    b.con(r_filt, "n", batt, "elec");

    // Common negative return / ground
    b.con(dcdc, "dcn", gnd, "p");
    b.con(batt, "n", gnd, "p");
    b.con(pemwe, "n", gnd, "p");
    b.con(pemfc, "n", gnd, "p");
    b.con(c_bus, "n", gnd, "p");
    b.con(load, "n", gnd, "p");

    // Gas network: shared H2 tank between the two stacks, O2 vent of the electrolyzer, air for the fuel cell
    b.add(
        "gas_setup",
        "GasSetup",
        680.0,
        20.0,
        &[("mech", ch("h2o2.yaml (hydrogen–oxygen: 10 species)")), ("species_out", txt("H2, O2, H2O"))],
    );
    let tank = b.add(
        "gas_volume",
        "H2Tank",
        680.0,
        95.0,
        &[("v", n(0.5)), ("p0", n(2_000_000.0)), ("T0", n(330.0)), ("comp", ch("Mole fractions")), ("x", txt("H2:1"))],
    );
    let o2_vent = b.add(
        "gas_ambient",
        "O2Vent",
        560.0,
        95.0,
        &[("p", fc(101_325.0)), ("T", fc(343.15)), ("comp", ch("Mole fractions")), ("x", txt("O2:1"))],
    );
    let air = b.add("gas_ambient", "AirSupply", 880.0, 95.0, &[("p", fc(200_000.0)), ("T", fc(353.15))]);
    b.con(tank, "a", pemwe, "gas");
    b.con(tank, "b", pemfc, "gas");
    b.con(o2_vent, "node", pemwe, "cathode");
    b.con(air, "node", pemfc, "cathode");

    // Coolant nodes: fixed-temperature heat sinks that take the stack waste heat
    let t_batt = b.add("th_temperature", "BatteryCoolant", 100.0, 440.0, &[("T", fc(298.15))]);
    let t_pemwe = b.add("th_temperature", "ElectrolyzerCoolant", 440.0, 440.0, &[("T", fc(343.15))]);
    let t_pemfc = b.add("th_temperature", "FuelCellCoolant", 820.0, 440.0, &[("T", fc(353.15))]);
    b.con(t_batt, "node", batt, "thermal");
    b.con(t_pemwe, "node", pemwe, "thermal");
    b.con(t_pemfc, "node", pemfc, "thermal");

    b.p.cases.cases = vec![
        Case { name: "Nominal low-Z buffer (0.25 Ω)".into(), active: true },
        Case { name: "Damped buffer (0.50 Ω)".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "r_filt".into(),
        unit: "Ω".into(),
        description: "Series damping/filter resistance on the low-voltage Li-ion DC/DC leg".into(),
        values: vec![0.25, 0.50],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 30.0;
    s.out_dt = 30.0;
    s.gravity = [0.0; 3];
    b.p
}
