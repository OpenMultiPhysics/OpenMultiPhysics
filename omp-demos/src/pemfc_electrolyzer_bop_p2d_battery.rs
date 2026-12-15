#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// Unified green-hydrogen electrochemistry study combining a Doyle–Fuller–Newman P2D NMC Li-ion
/// buffer cell (`echem_p2d_cell`), a PEM water electrolyzer stack (`echem_fuel_cell`, PEMWE),
/// and a PEM fuel-cell stack (`echem_fuel_cell`, PEMFC) with 1D along-channel depletion and BoP KPIs.
///
/// Analytic checks:
/// - PEMFC / PEMWE reversible Nernst potential at 343–353 K and 2 bar sits near $E_{\text{rev}} \approx 1.18\text{–}1.21\,\text{V}$;
///   Faraday hydrogen production/consumption follows $\dot{m}_{\text{H}_2} = N_{\text{cells}} I M_{\text{H}_2}/(2F)$
///   with $M_{\text{H}_2}/(2F) = 1.0447\times 10^{-8}\,\text{kg/(A}\cdot\text{s)}$ per cell.
/// - PEMWE specific energy sits near $48\text{–}56\,\text{kWh/kg H}_2$ (above the HHV thermoneutral floor
///   $39.4\,\text{kWh/kg H}_2$ due to activation + Nafion ohmic overpotential).
/// - P2D Graphite/NMC buffer cell starts near $4.1\text{ V}$ OCV, exhibits higher overpotential and
///   heat generation at $2\text{C}$ versus $1\text{C}$, and conserves solid lithium to $< 10^{-4}$ relative error.
pub fn build() -> Project {
    let mut b = B::new(
        "Green H2 PEM electrolyzer and fuel cell BoP with Li-ion buffer battery",
        "Unified electrochemistry study combining three first-class electrochemical solvers: \
         (1) a Doyle–Fuller–Newman Pseudo-2D (P2D) Graphite/NMC Li-ion buffer battery cell \
         (`echem_p2d_cell`, 8 axial cells/electrode, 8 radial particle shells, 1800 s discharge at \
         [c_rate] = 1C or 2C, lumped convective cooling h = 15 W/(m²·K)), \
         (2) an 80-cell PEM water electrolyzer stack (`echem_fuel_cell`, PEMWE at 343.15 K, 30 bar \
         cathode H2, 0.04 m² active area, 8% BoP parasitic load, 1D along-channel profile enabled), and \
         (3) a 100-cell PEM fuel-cell backup stack (`echem_fuel_cell`, PEMFC at 353.15 K, 2 bar, \
         0.03 m² active area, 8% BoP parasitic load, 1D along-channel profile enabled). \
         Analytic checks: Nernst reversible voltage is ~1.18–1.21 V, Faraday H2 stoichiometry satisfies \
         ṁ_H2 = N_cells·I·M_H2/(2F), PEMWE specific energy exceeds the 39.4 kWh/kg HHV thermoneutral \
         floor, and the P2D NMC buffer cell shows steeper voltage sag and higher heat generation at 2C \
         than at 1C while conserving solid lithium to < 1e-4 relative error.",
    );

    b.note(
        60.0,
        35.0,
        "Green H2 + Li-ion buffer suite: BufferLiIonP2D, PEMElectrolyzer, and PEMFuelCell tied to DCBusResistor/DCBusGnd, H2/Air gas reservoirs, and thermal loops.",
    );

    // Add P2D cell first so its multi-step time axis sets the CaseResult time vector cleanly
    let batt = b.add(
        "echem_p2d_cell",
        "BufferLiIonP2D",
        180.0,
        220.0,
        &[
            ("model", ch("P2D (Doyle–Fuller–Newman)")),
            ("chemistry", ch("Graphite / NMC")),
            ("c_rate", Value::Param("c_rate".into())),
            ("temp", n(298.15)),
            ("duration", n(1800.0)),
            ("dt", n(30.0)),
            ("v_cutoff", n(2.5)),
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
        460.0,
        220.0,
        &[
            ("tech", ch("PEMWE")),
            ("n_cells", i(80)),
            ("active_area", n(0.04)),
            ("temp", n(343.15)),
            ("p_anode", n(101_325.0)),
            ("p_cathode", n(3_000_000.0)),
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
        740.0,
        220.0,
        &[
            ("tech", ch("PEMFC")),
            ("n_cells", i(100)),
            ("active_area", n(0.03)),
            ("temp", n(353.15)),
            ("p_anode", n(200_000.0)),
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
            c.size = Some([138.0, 76.0]);
        }
    }

    // Shared DC electrical bus load and ground reference
    let dc_bus = b.add("el_resistor", "DCBusResistor", 460.0, 360.0, &[("r", n(0.05))]);
    let dc_gnd = b.add("el_ground", "DCBusGnd", 600.0, 360.0, &[]);
    b.con(batt, "elec", dc_bus, "p");
    b.con(pemwe, "elec", dc_bus, "p");
    b.con(pemfc, "elec", dc_bus, "p");
    b.con(dc_bus, "n", dc_gnd, "p");

    // Matched anode/cathode gas reservoirs for PEMWE (1 bar O2 anode, 30 bar H2 cathode) & PEMFC (2 bar H2/Air)
    let we_anode = b.add(
        "gas_ambient",
        "WaterAnodeFeed",
        380.0,
        95.0,
        &[("p", fc(101_325.0)), ("T", fc(343.15))],
    );
    let we_cathode = b.add(
        "gas_ambient",
        "H2CathodeHeader",
        540.0,
        95.0,
        &[("p", fc(3_000_000.0)), ("T", fc(343.15))],
    );
    let fc_anode = b.add(
        "gas_ambient",
        "H2AnodeTank",
        660.0,
        95.0,
        &[("p", fc(200_000.0)), ("T", fc(353.15))],
    );
    let fc_cathode = b.add(
        "gas_ambient",
        "AirCathode",
        820.0,
        95.0,
        &[("p", fc(200_000.0)), ("T", fc(353.15))],
    );
    b.con(we_anode, "node", pemwe, "gas");
    b.con(we_cathode, "node", pemwe, "gas");
    b.con(fc_anode, "node", pemfc, "gas");
    b.con(fc_cathode, "node", pemfc, "gas");

    // Matched thermal-management coolant loops (298.15 K battery, 343.15 K PEMWE, 353.15 K PEMFC)
    let t_batt = b.add("th_temperature", "BatteryCoolantLoop", 180.0, 360.0, &[("T", fc(298.15))]);
    let t_pemwe = b.add("th_temperature", "ElectrolyzerThermalLoop", 340.0, 360.0, &[("T", fc(343.15))]);
    let t_pemfc = b.add("th_temperature", "FuelCellThermalLoop", 740.0, 360.0, &[("T", fc(353.15))]);
    b.con(t_batt, "node", batt, "thermal");
    b.con(t_pemwe, "node", pemwe, "thermal");
    b.con(t_pemfc, "node", pemfc, "thermal");

    b.p.cases.cases = vec![
        Case { name: "Nominal 1C buffer discharge".into(), active: true },
        Case { name: "Peak 2C cloud-transient discharge".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "c_rate".into(),
        unit: "C".into(),
        description: "Li-ion P2D buffer battery discharge C-rate".into(),
        values: vec![1.0, 2.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1800.0;
    s.dt = 30.0;
    s.out_dt = 30.0;
    s.gravity = [0.0; 3];
    b.p
}
