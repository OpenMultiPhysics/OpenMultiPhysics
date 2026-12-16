//! Engine-control chain at two commanded equivalence ratios (example `gas_spark_sweep`, case 2: 20° BTDC, 3000 rpm,
//! one port-injected CH4 cylinder, closed-loop trim off): the ECU command reaches the injector, the injected fuel reaches
//! the charge of the cylinder through the 'inj' interface, and the exhaust lambda sensor wired to the downpipe ('lambda'
//! interface) reads the resulting air-fuel ratio. The plenum pressure sensor ('map' on the plenum's 'c' interface) and the
//! throttle command ('cmd') are in the loop, as the throttle is wide open and the ECU sets the speed-density fueling.
//!
//! The fuel of the speed-density model is linear in the target equivalence ratio φ (m_f = VE·MAP·V_d/(R T)·(F/A)_st·φ).
//! Running φ = 0.9 and φ = 1.1 on the same engine at the same speed, everything that depends on φ only through the fuel
//! mass is proportional to it, and the quantities of the air side are the same:
//! * ECU fuel per cycle, mean of the last two cycles (0.04 s each): ratio 1.1/0.9 (2 %: the manifold pressure
//!   pulsation differs slightly with the heat release);
//! * the lambda sensor reading (the mean over the last two cycles): λ ∝ 1/φ, ratio 0.9/1.1 (5 %: mixing of the
//!   exhaust pulses in the downpipe; the sensor sees the elemental air-fuel ratio of the gas);
//! * the fuel energy supplied per cycle (the cylinder metric: lower heating value of the fuel in the trapped charge):
//!   ratio 1.1/0.9 (3 %), i.e. the fuel the ECU commands is the fuel of the charge (the chain command → injector →
//!   intake runner → cylinder conserves the fuel up to a φ-independent fraction);
//! * the sensor reads about the target: 0.85 < λ φ < 1.15 (the volumetric-efficiency table of the ECU is a
//!   linear fit, so the delivered ratio is within 15 % of the target).

use crate::common::*;

fn run_phi(phi: f64) -> (f64, f64, f64) {
    let mut p = demo_id("gas_spark_sweep");
    p.cases.params.iter_mut().find(|c| c.name == "phi").expect("phi case parameter").values[2] = phi;
    let r = run(&p, 2);
    let t = &r.time;
    let k0 = t.iter().position(|&x| x >= 0.17).unwrap();
    let mean = |comp: &str, name: &str| -> f64 {
        let y = channel(&r, comp, name);
        y[k0..].iter().sum::<f64>() / (y.len() - k0) as f64
    };
    assert!(
        (last(&r, "ECU", "engine speed (rpm)") - 3000.0).abs() < 1.0,
        "engine speed {}",
        last(&r, "ECU", "engine speed (rpm)")
    );
    (
        mean("ECU", "fuel per cycle"),
        mean("ECU", "lambda (exhaust)"),
        metric(&r, "Cylinder1", "fuel energy supplied per cycle"),
    )
}

#[test]
fn commanded_equivalence_ratio_scales_the_fuel_of_the_charge_and_the_lambda_reading() {
    let (f_lean, l_lean, e_lean) = run_phi(0.9);
    let (f_rich, l_rich, e_rich) = run_phi(1.1);
    assert!(
        f_lean > 5.0 && l_lean > 0.5 && e_lean > 100.0,
        "lean run: fuel {f_lean} mg, lambda {l_lean}, supplied energy {e_lean} J"
    );
    assert!(
        rel(f_rich / f_lean, 1.1 / 0.9) < 0.015,
        "ECU fuel per cycle {f_lean} → {f_rich} mg, ratio {} vs 1.1/0.9",
        f_rich / f_lean
    );
    assert!(rel(l_lean / l_rich, 1.1 / 0.9) < 0.03, "lambda {l_lean} → {l_rich}, ratio {} vs 1.1/0.9", l_lean / l_rich);
    assert!(
        rel(e_rich / e_lean, 1.1 / 0.9) < 0.02,
        "fuel energy of the charge {e_lean} → {e_rich} J, ratio {} vs 1.1/0.9",
        e_rich / e_lean
    );
    assert!(
        l_lean * 0.9 > 0.85 && l_lean * 0.9 < 1.15 && l_rich * 1.1 > 0.85 && l_rich * 1.1 < 1.15,
        "lambda·φ: {} and {}",
        l_lean * 0.9,
        l_rich * 1.1
    );
    assert!(
        l_lean > 1.0 && l_rich < 1.0 + 0.15,
        "lean run reads lean (λ = {l_lean}), rich run near or below stoichiometric (λ = {l_rich})"
    );
}
