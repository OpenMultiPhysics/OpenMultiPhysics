//! Thermal runaway propagation in a row of cells (example el_battery_runaway_propagation): with touching cells
//! (small cell-to-cell resistance) the runaway of the shorted cell ignites every neighbour; with an insulating
//! spacer (large resistance) the neighbours' heat gain stays below their cooling at the onset temperature
//! (Semenov criterion) and only the shorted cell reacts.

use crate::common::*;

#[test]
fn runaway_propagates_only_through_small_contact_resistance() {
    let p = demo_id("el_battery_runaway_propagation");
    let touching = run(&p, 0);
    let spaced = run(&p, 1);
    for k in 1..=4 {
        let x = last(&touching, &format!("Cell{k}Decomposition"), "conversion");
        assert!(x > 0.99, "touching cells: cell {k} conversion {x}");
        let tmax = channel(&touching, &format!("Cell{k}Mass"), "temperature").iter().cloned().fold(0.0, f64::max);
        assert!(tmax > 773.15, "touching cells: cell {k} peaks at {tmax} K");
    }
    assert!(last(&spaced, "Cell1Decomposition", "conversion") > 0.99, "the shorted cell runs away");
    for k in 2..=4 {
        let x = last(&spaced, &format!("Cell{k}Decomposition"), "conversion");
        assert!(x < 1e-3, "spacer: cell {k} conversion {x}");
        let tmax = channel(&spaced, &format!("Cell{k}Mass"), "temperature").iter().cloned().fold(0.0, f64::max);
        assert!(tmax < 373.15, "spacer: cell {k} peaks at {tmax} K");
    }
    // energy of the reaction: the heat released equals the reaction enthalpy
    assert_rel_below(
        last(&spaced, "Cell1Decomposition", "heat released"),
        20000.0,
        1e-3,
        "heat released equals the reaction enthalpy",
    );
}
