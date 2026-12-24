//! EV battery cooling loop (example hyd_ev_battery_cooling): energy balance and pump operating point at the end of the
//! constant-current phase of the fast charge (900 s, design day).
//!
//! The pack cells (equivalent-circuit battery, 96s2p, charged at 144 A) dissipate into the cold plate the Joule heat
//! of R0 and of the two RC resistors, whose voltages rise as 1 - exp(-t/tau) (per cell R0 = 1.5, R1 = 0.8,
//! R2 = 0.7 mOhm, tau = 30 s and 320 s):
//!   Q_cells = I^2 (96/2) (R0 + R1 (1 - exp(-t/30))^2 + R2 (1 - exp(-t/320))^2) = 2904.8 W at 900 s.
//! The pump
//! heats the liquid by its shaft power (losses and hydraulic power end up as heat). With the pack still warming slowly
//!   Q_radiator = Q_cells + P_shaft - C_pack dT_pack/dt,
//!   m_dot c_p (T_out - T_in) of the plate = heat to the liquid + dissipation of the plate (dp Q),
//!   Q_pump = flow of the plate (mass conservation of the loop),
//! and the pump head equals the head the loop needs: the pump pressure rise is above the plate pressure drop.
//! c_p = 3350 J/(kg K) and rho = 1058 kg/m3 for 50 % ethylene glycol at 35 C (tables).

use crate::common::*;

#[test]
fn ev_cooling_energy_balance() {
    let p = demo_id("hyd_ev_battery_cooling");
    let r = run(&p, 0);
    let k = r.time.iter().position(|t| *t >= 900.0 - 1e-9).unwrap();
    let at = |comp: &str, name: &str| channel(&r, comp, name)[k];
    let wall = channel(&r, "ColdPlate", "wall temperature");
    let storage = 1.0e5 * (wall[k] - wall[k - 2]) / (r.time[k] - r.time[k - 2]);
    assert!(storage > 0.0 && storage < 150.0, "the pack has nearly settled: storage {storage} W");
    let q_rad = at("Radiator", "heat from side 1 to side 2");
    let p_shaft = at("Pump", "shaft power");
    let q_cells = at("PackCells", "heat generation");
    let rc = |r: f64, tau: f64| r * (1.0 - (-900.0_f64 / tau).exp()).powi(2);
    let q_exact = 144.0 * 144.0 * 48.0 * (1.5e-3 + rc(0.8e-3, 30.0) + rc(0.7e-3, 320.0));
    assert!(rel(q_cells, q_exact) < 2e-3, "cell heat {q_cells} W, expected {q_exact} W");
    assert!(rel(q_rad, q_cells + p_shaft - storage) < 0.015, "radiator {q_rad} W vs {} W", q_cells + p_shaft - storage);
    let q_pump = at("Pump", "flow");
    // volume flows at the densities of their branches: the plate liquid is warmer than the pump liquid and at another
    // pressure, which separates them by a few 1e-4; the mass flows are equal to the solver residual
    assert!(rel(q_pump, at("ColdPlate", "flow")) < 1e-3, "flow of the plate {} vs {q_pump}", at("ColdPlate", "flow"));
    let q = q_pump / 60000.0;
    let dp = at("ColdPlate", "pressure drop");
    let d_t = at("ColdPlate", "outlet temperature") - at("ColdPlate", "inlet temperature");
    let heat = q * 1058.0 * 3350.0 * d_t;
    let expected = at("ColdPlate", "heat to the liquid") + dp * q;
    assert!(rel(heat, expected) < 0.02, "plate: {heat} W vs {expected} W");
    let rise = at("Pump", "pressure rise");
    assert!(rise > dp, "pump pressure rise {rise} Pa must exceed the plate drop {dp} Pa");
    let p_hyd = rise * q;
    assert!(
        rel(at("Pump", "hydraulic power"), p_hyd) < 0.01,
        "hydraulic power {} vs {p_hyd}",
        at("Pump", "hydraulic power")
    );
    assert!(rel(p_hyd / at("Pump", "efficiency"), p_shaft) < 0.01, "shaft power {p_shaft} W");
}
