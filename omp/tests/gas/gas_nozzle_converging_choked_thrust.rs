//! Propulsion nozzle between two constant reservoirs, converging nozzle choked by the pressure ratio: air supply
//! p0 = 5 bar, T0 = 300 K, ambient 1 bar, throat area 1e-3 m², discharge coefficient C_d = 0.98 (γ, R of the air of the
//! Gas Setup at T0). Isentropic ideal-gas relations: choked mass flow
//! ṁ = C_d·A_t·p0·sqrt(γ/(R·T0))·(2/(γ + 1))^((γ + 1)/(2(γ − 1))); sonic exit u* = sqrt(γ·R·T*) with
//! T* = 2·T0/(γ + 1), p* = p0·(2/(γ + 1))^(γ/(γ − 1)); thrust F = ṁ·u* + (p* − p_b)·A_t; exit Mach number 1.
//! Tolerances: 2 % on the mass flow and exit velocity, 3 % on the thrust (it sums the momentum and pressure terms,
//! each with its own error) and 1 % on the exit Mach number, against the transient 1D nozzle model at t = 20 ms.

use crate::common::assert_rel_below;
use crate::common::gas_nozzle::*;
use crate::common::*;

#[test]
fn converging_nozzle_choked_flow_and_thrust() {
    let (g, rg) = air();
    let res = run(&model(AT), 0);
    let md = last(&res, "Nozzle", "mass flow");
    let md_ideal = CD * AT * P0 * (g / (rg * T0)).sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    assert_rel_below(md, md_ideal, 0.02, "choked mass flow");
    // sonic exit: u* = sqrt(γ R T*), p* = p0 (2/(γ+1))^(γ/(γ−1))
    let ts = T0 * 2.0 / (g + 1.0);
    let us = (g * rg * ts).sqrt();
    let ps = P0 * (2.0 / (g + 1.0)).powf(g / (g - 1.0));
    let thrust_ideal = md * us + (ps - PB) * AT;
    let thrust = last(&res, "Nozzle", "thrust");
    assert_rel_below(thrust, thrust_ideal, 0.03, "thrust");
    assert_rel_below(last(&res, "Nozzle", "exit velocity"), us, 0.02, "exit velocity [m/s]");
    assert_rel_below(last(&res, "Nozzle", "exit Mach number"), 1.0, 0.01, "exit Mach number");
}
