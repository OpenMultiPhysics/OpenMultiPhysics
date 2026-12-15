#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Thermal runaway of a Li-ion cell after an internal short and its propagation along a row of cells:
/// touching cells (propagation) versus cells separated by an insulating spacer (no propagation).
pub fn build() -> Project {
    let mut b = B::new("Battery thermal runaway - internal short and cell-to-cell propagation",
        "Thermal-runaway propagation in a row of four 18650-size Li-ion cells (3 A·h, 45 g, c_p = 900 J/(kg·K)) standing on a cold plate (h·A = 0.25 W/K per cell, 25 °C). Every cell carries its decomposition chemistry as an Exothermic Reaction: 20 kJ in total (about half the cell's 40 kJ of stored electrical energy; SEI, anode and cathode–electrolyte reactions lumped), first order, E_a = 150 kJ/mol, A = 6.3·10¹² 1/s (adiabatic self-heating of 0.02 K/min at ≈ 140 °C, the onset temperature of accelerating-rate calorimetry). Cell 1 gets an internal short: a 50 mΩ path across its terminals (≈ 52 A, 137 W into the cell) that breaks down at 300 °C (a latching Thermostat stands for the separator melt-down). Neighbouring cells exchange heat through a contact resistance R_cc (case parameter): touching cells, R_cc = 1 K/W: the short drives cell 1 into runaway, it peaks near 710 °C and its heat pushes cells 2, 3 and 4 past their onset one after the other (all four react completely, peaks 680–750 °C). With an insulating spacer, R_cc = 40 K/W: cell 1 runs away (≈ 740 °C) but cell 2 only warms to ≈ 49 °C and cells 3 and 4 stay at 25–27 °C: the heat a neighbour receives stays below what its cooling removes at its onset temperature (Semenov criterion). Thermal masses take T0 and report temperatures in kelvin (25 °C = 298.15 K, 140 °C = 413 K, 300 °C = 573 K); the °C values above are for reading. Look at the CellNMass temperatures (K), the CellNDecomposition conversion and heat flow, and the InternalShort current.",);
    let t0 = 298.15;
    let n_cells = 4;
    let mut masses = vec![];
    let gnd = b.add("el_ground", "GND", 75.0, 480.0, &[]);
    for k in 0..n_cells {
        let x = 150.0 * k as f32;
        let cell = b.add("el_battery", &format!("Cell{}", k + 1), x, 0.0, &[("capacity", n(3.0)), ("r0", n(0.02)), ("n_rc", ch("0 (R_int only)")), ("soc0", n(100.0))]);
        let m = b.add("th_mass", &format!("Cell{}Mass", k + 1), x, 120.0, &[("mode", ch("Mass × specific heat")), ("m", n(0.045)), ("cp", n(900.0)), ("T0", n(t0))]);
        // decomposition chemistry of every cell (lumped SEI / cathode–electrolyte reactions): 20 kJ, onset ≈ 140 °C
        let rx = b.add("th_reaction", &format!("Cell{}Decomposition", k + 1), x, 240.0, &[("q_total", n(20000.0)), ("a", n(6.3e12)), ("ea", n(150.0)), ("order", n(1.0))]);
        // cold plate under each cell
        let cool = b.add("th_convection", &format!("Cell{}Cooling", k + 1), x, 360.0, &[("h", n(60.0)), ("area", n(0.0042)), ("Tf", f(FnSpec::Const { v: t0 }))]);
        b.con(cell, "heat", m, "node");
        b.con(rx, "node", m, "node");
        b.con(cool, "surface", m, "node");
        b.con(cell, "n", gnd, "p");
        if k == 0 {
            // internal short: a 50 mΩ path across the cell, inside it (its heat goes to the cell); its resistance is held constant (α = 0)
            // the short path breaks down once the cell is destroyed (separator melt-down, current collapse at 300 °C): a latching cut-out
            let short = b.add("el_resistor", "InternalShort", -150.0, 0.0, &[("r", n(0.05)), ("alpha_r", n(0.0))]);
            let melt = b.add("el_thermostat", "ShortBreakdown", -150.0, 120.0, &[("T_hi", n(573.15)), ("T_lo", n(298.15)), ("latch", Value::Bool(true))]);
            b.con(short, "p", cell, "p");
            b.con(short, "n", melt, "p");
            b.con(melt, "n", gnd, "p");
            b.con(short, "heat", m, "node");
            b.con(melt, "heat", m, "node");
        } else {
            // idle cells: open circuit (a 1 MΩ balancing resistor)
            let bal = b.add("el_resistor", &format!("Cell{}Balancer", k + 1), x, -120.0, &[("r", n(1e6))]);
            b.con(bal, "p", cell, "p");
            b.con(bal, "n", gnd, "p");
        }
        masses.push(m);
    }
    for k in 1..n_cells {
        let x = 150.0 * k as f32 - 75.0;
        let c = b.add("th_conduction", &format!("Contact{}{}", k, k + 1), x, 180.0, &[("r", Value::Param("r_cc".into()))]);
        b.con(c, "a", masses[k - 1], "node");
        b.con(c, "b", masses[k], "node");
    }
    b.p.cases.cases = vec![
        omp_core::model::Case { name: "touching cells (propagation)".into(), active: true },
        omp_core::model::Case { name: "insulating spacer (no propagation)".into(), active: true },
    ];
    b.p.cases.params = vec![omp_core::model::CaseParam { name: "r_cc".into(), unit: "K/W".into(), description: "cell-to-cell thermal resistance".into(), values: vec![1.0, 40.0] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1200.0;
    s.dt = 0.02;
    s.out_dt = 1.0;
    s.gravity = [0.0; 3];
    b.p
}
