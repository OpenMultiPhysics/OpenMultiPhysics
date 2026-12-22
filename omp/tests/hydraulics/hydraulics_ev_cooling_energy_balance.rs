//! EV battery cooling loop (example hyd_ev_battery_cooling): energy balance and pump operating point at steady state.
//!
//! The pack cells (equivalent-circuit battery, charged at 90.7 A) dissipate about 3 kW into the cold plate; the pump heats the liquid by its shaft power (losses and
//! hydraulic power end up as heat). At steady state
//!   Q_radiator = Q_cells + P_shaft,
//!   m_dot c_p (T_out - T_in) of the plate = Q_cells + dissipation of the plate (dp Q),
//!   Q_pump = flow of the plate (mass conservation of the loop),
//! and the pump head equals the head the loop needs: the pump pressure rise is above the plate pressure drop.
//! c_p = 4180 J/(kg K) and rho = 994 kg/m3 at 35 C (tables).

use crate::common::*;

#[test]
fn ev_cooling_energy_balance() {
    let p = demo_id("hyd_ev_battery_cooling");
    let r = run(&p, 0);
    let t = &r.time;
    let pack = channel(&r, "ColdPlate", "wall temperature");
    let k = t.len() - 1;
    assert!(
        (pack[k] - pack[k - t.len() / 10]).abs() < 0.2,
        "the pack has not settled: {} vs {}",
        pack[k],
        pack[k - t.len() / 10]
    );
    let q_rad = last(&r, "Radiator", "heat from side 1 to side 2");
    let p_shaft = last(&r, "Pump", "shaft power");
    let q_cells = last(&r, "PackCells", "heat generation");
    assert!(rel(q_cells, 3000.0) < 0.05, "cell heat {q_cells} W, expected about 3 kW");
    assert!(rel(q_rad, q_cells + p_shaft) < 0.015, "radiator {q_rad} W vs {} W", q_cells + p_shaft);
    let q_pump = last(&r, "Pump", "flow");
    // volume flows at the densities of their branches: the plate liquid is 0.4 K warmer than the pump liquid (beta =
    // 3.5e-4 1/K) and 0.1 bar apart in pressure (1/B = 4.5e-10 1/Pa), which separates them by 2e-4; the mass flows are
    // equal to the solver residual
    assert!(
        rel(q_pump, last(&r, "ColdPlate", "flow")) < 1e-3,
        "flow of the plate {} vs {q_pump}",
        last(&r, "ColdPlate", "flow")
    );
    let q = q_pump / 60000.0;
    let dp = last(&r, "ColdPlate", "pressure drop");
    let d_t = last(&r, "ColdPlate", "outlet temperature") - last(&r, "ColdPlate", "inlet temperature");
    let heat = q * 994.0 * 4180.0 * d_t;
    assert!(rel(heat, q_cells + dp * q) < 0.02, "plate: {heat} W vs {} W", q_cells + dp * q);
    let rise = last(&r, "Pump", "pressure rise");
    assert!(rise > dp, "pump pressure rise {rise} Pa must exceed the plate drop {dp} Pa");
    let eta = last(&r, "Pump", "efficiency");
    let p_hyd = rise * q;
    assert!(
        rel(last(&r, "Pump", "hydraulic power"), p_hyd) < 0.01,
        "hydraulic power {} vs {p_hyd}",
        last(&r, "Pump", "hydraulic power")
    );
    assert!(rel(p_hyd / eta, p_shaft) < 0.01, "shaft power {p_shaft} W vs {} W", p_hyd / eta);
}
