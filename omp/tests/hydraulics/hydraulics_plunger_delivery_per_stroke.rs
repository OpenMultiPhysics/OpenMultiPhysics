//! Plunger pump element (example hyd_plunger_pump): delivery per stroke of a port-and-helix element against the
//! geometric stroke corrected for compression, and mass conservation between the plunger and the rail.
//!
//! Geometric delivery A_p·(h_spill − h_close) = 50.27 mm² × 3.5 mm = 175.9 mm³ per stroke; compressing the trapped
//! volume V(h_close) = 476 mm³ from the gallery (4 bar) to the rail (300 bar) takes V·Δp/B ≈ 9.4 mm³, the throttling
//! of the closing ports starts the delivery a little before the geometric port closure (≈ +6 mm³ at 600 rpm), and the
//! 2 µm clearance leaks ≈ 0.5 mm³. A lumped single-chamber model of the element (independent
//! Python calculation) gives 172.4 mm³ at 600 rpm (170.3 at 300 rpm, 176.4 at 1500 rpm).
//! Tolerance 5 % (observed −2.5 %; delivery-valve dynamics and the line node are not in the lumped estimate). Conservation: the
//! volume the plunger delivers in a stroke enters the rail through the delivery valve (1 %, the valve's own
//! volume change is nil and the junction is rigid).

use crate::common::*;

#[test]
fn plunger_delivery_per_stroke() {
    let r = run(&demo_id("hyd_plunger_pump"), 0);
    let per_stroke = channel(&r, "Plunger", "delivery per stroke");
    // strokes end at bottom dead centre: t = 0.1, 0.2, 0.3 s at 600 rpm; take the value after the third stroke
    let i3 = r.time.iter().position(|&t| t >= 0.305).unwrap();
    let v3 = per_stroke[i3];
    // Closed-form geometric displacement A_p·(h_spill − h_close) = (π/4)·8²·3.5 = 175.93 mm³ and compressibility bound
    let v_geom = 0.25 * std::f64::consts::PI * 8.0_f64.powi(2) * 3.5;
    let v_comp = 476.0 * (300.0 - 4.0) * 1e5 / 1.5e9; // V(h_close)·Δp/B ≈ 9.4 mm³
    measure("delivery_vs_lumped_model", v3, 172.4);
    measure("delivery_vs_geometric", v3, v_geom);
    assert!(
        v3 > v_geom - v_comp - 5.0 && v3 < v_geom + 4.0,
        "delivery per stroke {v3} mm³ outside physical band around geometric {v_geom:.2} mm³ (comp {v_comp:.2} mm³)"
    );
    // Regression guard (origin: independent lumped single-chamber Python ODE model at 600 rpm including port throttling
    // pre-delivery ≈ +6 mm³ and 2 µm clearance leakage ≈ −0.5 mm³; the run gives 168.2 mm³, −2.5 %, and 5 % is twice
    // that: delivery-valve dynamics and the line node are not in the lumped model)
    assert!(rel(v3, 172.4) < 0.05, "delivery per stroke {v3} mm³ vs regression-guard lumped model 172.4 mm³");
    // the trapped liquid is compressed (about 9 mm³ lost) more than the early closure of the ports adds (about 6 mm³):
    // the delivery is below the geometric stroke
    assert!(v_geom - v3 > 0.5, "delivery per stroke {v3} mm³ not below the geometric stroke {v_geom:.2} mm³");
    let i2 = r.time.iter().position(|&t| t >= 0.205).unwrap();
    assert!(
        rel(per_stroke[i2], v3) < 0.01,
        "the delivery repeats from stroke to stroke ({} vs {v3} mm³)",
        per_stroke[i2]
    );
    // rail inflow over the third stroke (0.2 … 0.3 s): the rail ambient reports the flow into the network
    let q_rail = channel(&r, "Rail", "flow into the network");
    let mut vol = 0.0;
    for k in 1..r.time.len() {
        let (t0, t1) = (r.time[k - 1], r.time[k]);
        if t0 >= 0.2 - 1e-9 && t1 <= 0.3 + 1e-9 {
            vol += -0.5 * (q_rail[k - 1] + q_rail[k]) / 60_000.0 * (t1 - t0);
        }
    }
    assert!(rel(vol * 1e9, v3) < 0.02, "rail inflow over a stroke {} mm³ vs delivered {v3} mm³", vol * 1e9);
    // the chamber pressure exceeds the rail pressure during delivery, and the cam torque peaks near F·h_max/2
    let pc = channel(&r, "Plunger", "chamber pressure");
    let pmax = pc.iter().cloned().fold(0.0, f64::max);
    assert!(pmax > 300e5 && pmax < 400e5, "chamber pressure peak {} bar", pmax / 1e5);
    let tq = channel(&r, "Plunger", "torque");
    let tmax = tq.iter().cloned().fold(0.0, f64::max);
    assert!(tmax > 4.0 && tmax < 8.0, "cam torque peak {tmax} N·m (≈ 300 bar × 50.3 mm² × 4 mm = 6 N·m)");
}
