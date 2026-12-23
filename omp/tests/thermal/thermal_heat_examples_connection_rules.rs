//! Heat examples and the connection rules of heat interfaces. The examples `th_resistor_heatsink` and
//! `th_fe_heatsink_plate` pass the model check. In `th_resistor_heatsink`, a 4.8 Ω resistor (α_r = 0.004 /K at
//! T_ref = 25 °C) on 24 V feeds through R_tim = 0.1 K/W into a heat sink cooled by convection (h = 25 W/(m²·K),
//! A = 0.12 m², T_amb = 20 °C) and radiation (ε = 0.85, A = 0.12 m², T_env = 20 °C). Steady-state balance:
//!   Q(T_hs) = h·A·(T_hs − T_amb) + ε·σ·A·(T_hs⁴ − T_amb⁴) = V² / (R₀·(1 + α_r·(T_r − T_ref))),
//!   T_r = T_hs + R_tim·Q(T_hs),
//! giving T_hs = 48.722 °C, T_r = 59.275 °C, Q = 105.53 W (tolerance 0.3 K covers the finite 600 s ≈ 8 τ run).
//! A heat interface wires to a painted area of a thermal FE part, but not of an elastic one (the model check then names
//! "multiphysics thermal"), and a heat interface never wires to a mechanical interface of a rigid body.

use crate::common::*;
use omp::validate::check_connection;

#[test]
fn thermal_heat_examples_connection_rules() {
    for id in ["th_resistor_heatsink", "th_fe_heatsink_plate"] {
        let p = demo_id(id);
        assert!(validation_errors(&p).is_empty(), "{id}: {:?}", validation_errors(&p));
    }
    // Solve the steady-state coupled convection + radiation + Joule self-heating energy balance
    let (v, r0, alpha_r, t_ref_k, t_amb_k, r_tim) = (24.0_f64, 4.8, 0.004, 298.15, 293.15, 0.1);
    let (ha, eps_a, sigma) = (25.0 * 0.12, 0.85 * 0.12, 5.670_374_419e-8);
    let (mut lo, mut hi) = (t_amb_k, 400.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let q_out = ha * (mid - t_amb_k) + eps_a * sigma * (mid.powi(4) - t_amb_k.powi(4));
        let tr_k = mid + r_tim * q_out;
        let q_in = v * v / (r0 * (1.0 + alpha_r * (tr_k - t_ref_k)));
        if q_out < q_in { lo = mid } else { hi = mid }
    }
    let ths_eq_k = 0.5 * (lo + hi);
    let q_eq = ha * (ths_eq_k - t_amb_k) + eps_a * sigma * (ths_eq_k.powi(4) - t_amb_k.powi(4));
    let ths_eq_c = ths_eq_k - 273.15;
    let tr_eq_c = ths_eq_c + r_tim * q_eq;

    let r = run(&demo_id("th_resistor_heatsink"), 0);
    let ths = last(&r, "HeatSink", "temperature (°C)");
    assert!((ths - ths_eq_c).abs() < 0.3, "heat sink {ths} °C vs steady balance {ths_eq_c:.3} °C");
    let tr = last(&r, "PowerResistor", "temperature");
    assert!((tr - tr_eq_c).abs() < 0.3, "resistor {tr} °C vs steady balance {tr_eq_c:.3} °C");
    let q = last(&r, "AirCooling", "heat flow") + last(&r, "Radiation", "heat flow");
    assert_rel_below(q, last(&r, "PowerResistor", "power"), 0.02, "convective + radiative heat flow vs resistor power");
    assert_rel_below(q, q_eq, 0.02, "steady heat flow vs balance");
    // a heat interface wires to a painted area of a thermal FE part, but not of an elastic one
    let mut p = demo_id("th_fe_heatsink_plate");
    let plate = p.components.iter().find(|c| c.name == "Plate").unwrap().id;
    let mut b = B { p: p.clone() };
    let extra = b.add("th_convection", "Extra", 0.0, 0.0, &[]);
    p = b.p;
    let pa = omp::model::InterfaceRef { comp: extra, interface: "surface".into() };
    let pb = omp::model::InterfaceRef { comp: plate, interface: "top".into() };
    assert!(check_connection(&p, &pa, &pb).is_ok(), "{:?}", check_connection(&p, &pa, &pb));
    p.comp_mut(plate).unwrap().params.insert("physics".into(), ch("Elastic (corotational / ANCF)"));
    assert!(validation_errors(&p).iter().any(|e| e.contains("multiphysics thermal")), "{:?}", validation_errors(&p));
    // a heat interface never wires to a mechanical interface of a rigid body
    let mut b = B::new("x", "");
    let body = b.add("body", "Box", 0.0, 0.0, &[]);
    let m = b.add("th_mass", "M", 100.0, 0.0, &[]);
    let p = b.p;
    assert!(
        check_connection(
            &p,
            &omp::model::InterfaceRef { comp: m, interface: "node".into() },
            &omp::model::InterfaceRef { comp: body, interface: "frame".into() }
        )
        .is_err()
    );
}
