//! Propulsion nozzle between two constant reservoirs, converging–diverging nozzle at its design area ratio: air supply
//! p0 = 5 bar, T0 = 300 K, ambient 1 bar, throat area 1e-3 m², discharge coefficient C_d = 0.98 (γ, R of the air of the
//! Gas Setup at T0). Isentropic ideal-gas relations: exit Mach number for full expansion to the back pressure
//! M_e = sqrt(2/(γ − 1)·((p0/p_b)^((γ − 1)/γ) − 1)), the area ratio that gives it
//! A_e/A_t = (1/M_e)·(2/(γ + 1)·(1 + (γ − 1)/2·M_e²))^((γ + 1)/(2(γ − 1))) (between 1.2 and 1.6), choked mass flow as
//! for the converging nozzle, and, perfectly expanded (p_e = p_b), thrust = ṁ·u_e with u_e = M_e·sqrt(γ·R·T_e),
//! T_e = T0/(1 + (γ − 1)/2·M_e²). The diverging section raises the thrust (by ≈ 2 % here) above the converging
//! nozzle's. Tolerances: 2 % on the mass flow and exit Mach number and 3 % on the thrust (the product of the mass flow
//! and exit velocity errors) at t = 20 ms; the thrust must exceed the converging nozzle's by 1 %, half of the expected rise.

use crate::common::assert_rel_below;
use crate::common::gas_nozzle::*;
use crate::common::*;

#[test]
fn converging_diverging_nozzle_at_design_area_ratio() {
    let (g, rg) = air();
    // exit Mach number for full expansion to the back pressure, and the area ratio that gives it
    let me = (2.0 / (g - 1.0) * ((P0 / PB).powf((g - 1.0) / g) - 1.0)).sqrt();
    let ar = (1.0 / me) * (2.0 / (g + 1.0) * (1.0 + 0.5 * (g - 1.0) * me * me)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    assert!(ar > 1.2 && ar < 1.6, "area ratio {ar}");
    let res = run(&model(AT * ar), 0);
    let md = last(&res, "Nozzle", "mass flow");
    let md_ideal = CD * AT * P0 * (g / (rg * T0)).sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    assert_rel_below(md, md_ideal, 0.02, "mass flow");
    assert_rel_below(last(&res, "Nozzle", "exit Mach number"), me, 0.02, "exit Mach number");
    // perfectly expanded: p_e = p_b, thrust = ṁ·u_e
    let te = T0 / (1.0 + 0.5 * (g - 1.0) * me * me);
    let ue = me * (g * rg * te).sqrt();
    let thrust = last(&res, "Nozzle", "thrust");
    assert_rel_below(thrust, md * ue, 0.03, "thrust");
    // the diverging section raises the thrust (by ≈ 2 % here) above the converging nozzle's
    let conv = last(&run(&model(AT), 0), "Nozzle", "thrust");
    assert!(thrust > 1.01 * conv, "con-di {thrust} N vs converging {conv} N");
}
