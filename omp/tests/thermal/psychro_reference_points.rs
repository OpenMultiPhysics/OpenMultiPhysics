//! Moist-air psychrometrics against the ASHRAE Fundamentals (Hyland-Wexler) reference values.
//!
//! * saturation pressure of water at 20 °C: 2.3389 kPa; at 100 °C: 101.418 kPa (the boiling point at the standard
//!   atmosphere, within the table's rounding); of ice at -20 °C: 0.10326 kPa (ASHRAE 2017 table 3);
//! * humidity ratio of air at 25 °C, 50 % relative humidity, 101.325 kPa: W = 0.62198·p_w/(p − p_w) with
//!   p_w = 0.5·p_ws(25 °C) = 1.58495 kPa gives 0.009883 (the quoted ≈ 0.00988; no enhancement factor);
//! * its dew point 13.86 °C (p_ws(t_dp) = p_w), its wet bulb 17.9 °C (ASHRAE chart), and its enthalpy
//!   h = 1.006·t + W·(2501 + 1.86·t) kJ/kg = 50.33 kJ/kg;
//! * dry bulb, wet bulb and dew point of saturated air coincide.
//!
//! Tolerances: the p_ws correlations reproduce the table to the digits printed (0.05 % for the water table values, 0.3 %
//! for ice whose table entry has only four digits); the wet bulb is compared with the chart value to 0.3 K (the chart
//! includes the enhancement factor, 0.4 % of W_sat, worth 0.05 K).

use crate::common::assert_abs_below;
use omp::psychro as ps;

fn close(a: f64, b: f64, rel: f64, what: &str) {
    assert!((a - b).abs() <= rel * b.abs(), "{what}: {a} vs reference {b}");
}

#[test]
fn psychrometric_points_match_ashrae() {
    close(ps::p_ws(293.15), 2338.9, 5e-4, "p_ws(20 °C) [Pa]");
    close(ps::p_ws(373.15), 101_418.0, 5e-4, "p_ws(100 °C) [Pa]");
    close(ps::p_ws(253.15), 103.26, 3e-3, "p_ws over ice (-20 °C) [Pa]");
    // continuity of the water and ice branches at the triple point
    close(ps::p_ws_water(273.16), ps::p_ws_ice(273.16), 2e-3, "p_ws water vs ice at 0.01 °C");

    let (t, rh, p) = (298.15, 0.5, 101_325.0);
    let pw = rh * ps::p_ws(t);
    let w = ps::w_from_rh(t, rh, p);
    close(w, 0.62198 * pw / (p - pw), 2e-4, "W(25 °C, 50 %)");
    close(w, 0.00988, 2e-3, "W(25 °C, 50 %) against the quoted value");
    close(ps::rh_from_w(t, w, p), rh, 1e-6, "relative humidity round trip");
    let dp = ps::dew_point(w, p);
    assert_abs_below(dp - 273.15, 13.86, 0.1, "dew point vs 13.86 [°C]");
    assert!((ps::p_ws(dp) - pw).abs() < 1e-4 * pw, "p_ws(dew point) = p_w");
    let wb = ps::wet_bulb(t, w, p);
    assert_abs_below(wb - 273.15, 17.9, 0.3, "wet bulb vs 17.9 [°C]");
    close(ps::enthalpy(t, w), 50_330.0, 1e-3, "enthalpy [J/kg]");

    // saturated air: all three temperatures coincide
    let ws = ps::w_sat(t, p);
    assert!(
        (ps::dew_point(ws, p) - t).abs() < 1e-3 && (ps::wet_bulb(t, ws, p) - t).abs() < 1e-3,
        "saturated air: dew point {} K, wet bulb {} K",
        ps::dew_point(ws, p),
        ps::wet_bulb(t, ws, p)
    );
}
