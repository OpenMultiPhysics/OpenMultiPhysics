//! Heating of an FE plate by a resistor (example `th_fe_heatsink_plate`): the thermal pad carries the resistor losses
//! into the plate (energy balance: pad heat flow = resistor power to 5 %, the resistor node has little heat capacity),
//! the plate heats up and loses heat from its top face by convection and radiation (top face more than 15 K above the
//! 293.15 K ambient, both heat flows positive), and the temperature drops monotonically along the path: the resistor
//! side of the pad is hotter than the plate side, which is hotter than the top face mean.

use crate::common::*;

#[test]
fn thermal_fe_plate_resistor_heating() {
    // Run out to steady state (> 6 thermal time constants of the 273 J/K plate) so transient storage decays below 0.2 %
    let mut p = demo_id("th_fe_heatsink_plate");
    p.study.t_end = 3600.0;
    let r = run(&p, 0);
    // the pad carries the resistor losses into the plate (the resistor node has little heat capacity)
    let pad = last(&r, "ThermalPad", "heat flow");
    let pw = last(&r, "Resistor", "power");
    assert!(rel(pad, pw) < 0.02, "pad {pad} W vs {pw} W");
    // steady first-law balance on the FE plate: Q_conv + Q_rad == P_resistor within 2 %
    let q_conv = last(&r, "AirCooling", "heat flow");
    let q_rad = last(&r, "Radiation", "heat flow");
    assert!(q_conv > 0.0 && q_rad > 0.0, "conv {q_conv} W, rad {q_rad} W");
    assert!(
        rel(q_conv + q_rad, pw) < 0.02,
        "Q_conv ({q_conv}) + Q_rad ({q_rad}) = {} W vs P_resistor {pw} W",
        q_conv + q_rad
    );
    // the plate heats up and loses heat from its top face by convection and radiation
    let top = last(&r, "AirCooling", "surface temperature");
    assert!(top > 293.15 + 15.0, "top {top} K");
    // the resistor is hotter than the pad surface, which is hotter than the top face mean
    let t_pad = last(&r, "ThermalPad", "temperature b");
    assert!(last(&r, "ThermalPad", "temperature a") > t_pad && t_pad > top);
}
