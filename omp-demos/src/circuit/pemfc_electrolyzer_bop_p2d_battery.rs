use crate::prelude::*;

/// Green-hydrogen DC microgrid: a PEM water electrolyzer stack and a PEM fuel-cell stack (`echem_fuel_cell`) on one
/// 48 V bus with a renewable supply, a load and a Doyle-Fuller-Newman P2D NMC Li-ion buffer cell (`echem_p2d_cell`)
/// behind an averaged synchronous half-bridge (`el_half_bridge`). Both stacks exchange hydrogen with one tank
/// (`gas_volume`) and reject heat to a coolant node on `thermal`. No controller: the stack cell counts set the bus
/// voltages at which each device takes over.
///
/// Analytic checks:
/// - Faraday: the H2 mass flow of a stack is $\dot{m}_{\text{H}_2} = N_{\text{cells}} I M_{\text{H}_2}/(2F)$ with
///   $M_{\text{H}_2}/(2F) = 1.0447\times 10^{-8}\,\text{kg/(A}\cdot\text{s)}$ per cell (fuel cell 3.5 A, 50 cells:
///   1.81e-6 kg/s; electrolyzer 184 A, 27 cells: 5.20e-5 kg/s at 100 % Faraday efficiency, 5.15e-5 in the run).
/// - Averaged leg: V_low = D * V_bus with D = 0.078: 3.80 V at 48.7 V (sun), 3.11 V at 39.8 V (cloud), so the buffer
///   cell (open circuit about 3.8 V) discharges in the sag and recharges afterwards; I_bus = -D * I_batt.
///
/// Idealization: the fuel-cell anode sees the tank pressure (20 bar against 2 bar air); a real plant has a pressure
/// regulator.
pub fn build() -> Project {
    let mut b = B::new(
        "Green H2 PEM electrolyzer and fuel cell BoP with Li-ion buffer battery",
        "Can a small hydrogen plant store a renewable surplus and give it back when a cloud passes? A 48 V DC bus joins a renewable supply, a load, a PEM electrolyzer, a PEM fuel cell, one shared hydrogen tank and a Li-ion buffer cell. The plots show which device carries the bus at each moment and whether the tank gains.\n\n\
Model: supply 56 V, sagging to 40 V from 600 to 1200 s, behind a 30 mΩ feeder; 27-cell electrolyzer (343 K, 0.12 m² per cell); 50-cell fuel cell (353 K, 0.05 m² per cell); 0.8 Ω load with a 10 mF DC-link capacitor; Doyle–Fuller–Newman Graphite/NMC cell (4 m² electrode area) behind an averaged half-bridge (duty 0.078, 1 mH inductor, series resistance [r_filt]); 0.5 m³ tank starting at 20 bar. The electrolyzer vents O2, the fuel cell breathes 2 bar air. The cases compare r_filt = 3 and 6 mΩ. No controller: the cell counts set the voltages at which each device takes over.\n\n\
Results (3 mΩ): sun — bus 48.7 V, electrolyzer 184 A, fuel cell 3.5 A (hot standby), load 3.0 kW; cloud — bus 39.8 V, electrolyzer 3 A, fuel cell 37 A, buffer cell discharging up to 150 A (540 W), recharging at 15 to 20 A afterwards. The tank ends at 22.2 bar (from 20). With 6 mΩ the buffer gives up to 90 A.\n\n\
Checks: Faraday's law ṁ_H2 = N·I·M_H2/(2F) per stack; V_low = D·V_bus = 3.80 V in the sun and 3.11 V under the cloud. Idealization: the fuel-cell anode is at tank pressure (no pressure regulator).",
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
            ("area", n(4.0)),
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
            ("n_cells", i(27)),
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
            ("n_cells", i(50)),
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
            ("fn", f(FnSpec::Table { pts: vec![[0.0, 56.0], [600.0, 56.0], [700.0, 40.0], [1100.0, 40.0], [1200.0, 56.0], [1800.0, 56.0]] })),
        ],
    );
    let feed = b.add("el_resistor", "FeederR", 470.0, 120.0, &[("r", n(0.03))]);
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
    let l_batt = b.add("el_inductor", "BattInductor", 240.0, 240.0, &[("l", n(1e-3)), ("r", n(5e-4)), ("ic", n(0.0))]);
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
        Case::new("Low-impedance buffer (3 mΩ)"),
        Case::new("Damped buffer (6 mΩ)"),
    ];
    b.p.cases.params = vec![CaseParam {
        name: "r_filt".into(),
        unit: "Ω".into(),
        description: "Series damping/filter resistance on the low-voltage Li-ion DC/DC leg".into(),
        values: vec![0.003, 0.006],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 30.0;
    s.out_dt = 30.0;
    s.gravity = [0.0; 3];
    b.p
}
