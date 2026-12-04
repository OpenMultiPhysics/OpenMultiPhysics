//! Heating of an FE plate by a resistor (example `th_fe_heatsink_plate`): the thermal pad carries the resistor losses
//! into the plate (energy balance: pad heat flow = resistor power to 5 %, the resistor node has little heat capacity),
//! the plate heats up and loses heat from its top face by convection and radiation (top face more than 15 K above the
//! 293.15 K ambient, both heat flows positive), and the temperature drops monotonically along the path: the resistor
//! side of the pad is hotter than the plate side, which is hotter than the top face mean.

use crate::common::*;

#[test]
fn thermal_fe_plate_resistor_heating() {
    let r = run(&demo_id("th_fe_heatsink_plate"), 0);
    // the pad carries the resistor losses into the plate (the resistor node has little heat capacity)
    let pad = last(&r, "ThermalPad", "heat flow");
    let pw = last(&r, "Resistor", "power");
    assert!(rel(pad, pw) < 0.05, "pad {pad} W vs {pw} W");
    // the plate heats up and loses heat from its top face by convection and radiation
    let top = last(&r, "AirCooling", "surface temperature");
    assert!(top > 293.15 + 15.0, "top {top} K");
    assert!(last(&r, "AirCooling", "heat flow") > 0.0 && last(&r, "Radiation", "heat flow") > 0.0);
    // the resistor is hotter than the pad surface, which is hotter than the top face mean
    let t_pad = last(&r, "ThermalPad", "temperature b");
    assert!(last(&r, "ThermalPad", "temperature a") > t_pad && t_pad > top);
}
