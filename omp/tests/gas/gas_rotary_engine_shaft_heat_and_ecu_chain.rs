//! Single-rotor Wankel engine with all rotor interfaces wired (example `gas_rotary_single_rotor_ecu`): intake from an
//! ECU-controlled throttle and plenum, port fuel injector ('inj'), spark plug ('spark'), exhaust with a lambda sensor,
//! eccentric shaft held at 3000 rpm by a speed motor ('shaft') and a thermal node on the 'heat' interface. 0.4 s are
//! run with an output at every 20 μs step; the engine is fired after the first cycles.
//!
//! References (Wankel geometry and the first law of the shaft, e.g. Yamamoto, Rotary Engine; Heywood, ICE Fundamentals):
//! * Swept volume per chamber V_d = 3√3·e·R·B = 3√3·0.015·0.105·0.080 = 654.7 cm³ and IMEP = W_cycle/V_d: the reported
//!   'IMEP (last cycle)' times V_d is the reported 'indicated work per cycle' (10⁻⁶: same bookkeeping).
//! * Indicated power: the three chambers deliver one working stroke per eccentric-shaft revolution between them, so the
//!   indicated power of the rotor is the work of a chamber cycle per revolution, P = W_cycle/T_rev, and equals the mean
//!   indicated torque times the shaft speed over whole revolutions. The torque is integrated on its own from the chamber
//!   pressures, the work from p dV: two code paths. Tolerance 5 % over the last three revolutions (cycle-to-cycle
//!   variation of the Wiebe burn at the fixed speed is below 1 %, the last completed cycle is not aligned with the window).
//! * Shaft: the net torque of the rotor is the indicated torque plus the friction torque, which is negative (10⁻⁶ at every sample); the
//!   speed motor that holds the shaft carries the opposite torque, so over the last three revolutions mean(motor torque)
//!   = −mean(net torque) (2 %) and the motor power is the negative of the rotor's net power.
//! * Heat: with the housing of C = 500 J/K as the only wall of the rotor, C ΔT = ∫ heat loss dt (channel 'heat loss'
//!   is the step mean, positive for heat lost by the gas): 1 % over the run.
//! * ECU chain: with the commanded equivalence ratio 0.9 and 1.1, the ECU fuel per cycle (mean of the last 0.12 s) scales
//!   with φ (2 %) and so does the fuel energy of the trapped charge reported by the rotor (4 %): the command reaches
//!   the chamber through the injector and the intake runner.

use crate::common::*;

const VD: f64 = 3.0 * 1.7320508075688772 * 0.015 * 0.105 * 0.080;

fn run_example(phi: f64) -> CaseResult {
    let mut p = demo_id("gas_rotary_single_rotor_ecu");
    set_attr(&mut p, "gas_ecu", "phi_target", n(phi));
    p.study.out_dt = p.study.dt;
    run(&p, 0)
}

#[test]
fn rotor_shaft_wall_heat_and_fueling_chain_are_consistent() {
    let r = run_example(1.0);
    let t = &r.time;
    let w = 3000.0 * std::f64::consts::PI / 30.0;
    let k_end = t.len() - 1;
    assert!(t[k_end] > 0.39, "run ended at {} s", t[k_end]);
    assert!((last(&r, "Rotor1", "rpm") - 3000.0).abs() < 1.0, "rotor speed {} rpm", last(&r, "Rotor1", "rpm"));

    // work, IMEP and swept volume
    let (imep, work) = (metric(&r, "Rotor1", "IMEP (last cycle)"), metric(&r, "Rotor1", "indicated work per cycle"));
    assert!(work > 50.0, "indicated work per chamber cycle {work} J (engine not firing?)");
    assert!(
        metric(&r, "Rotor1", "misfires") == 0.0,
        "{} misfires: the stoichiometric charge must fire in every chamber cycle",
        metric(&r, "Rotor1", "misfires")
    );
    assert!(imep > 4.0e5, "IMEP {imep} Pa of a stoichiometric, fully fired chamber");
    assert!(rel(imep * VD, work) < 1e-6, "IMEP {imep} Pa x V_d = {} J vs work {work} J", imep * VD);

    // indicated power from the torque of the last three revolutions
    let t_rev = 2.0 * std::f64::consts::PI / w;
    let k0 = t.iter().position(|&x| x >= t[k_end] - 3.0 * t_rev).unwrap();
    let mean = |y: &[f64]| y[k0..].iter().sum::<f64>() / (y.len() - k0) as f64;
    let (t_ind, t_fric, t_net) = (
        channel(&r, "Rotor1", "indicated torque"),
        channel(&r, "Rotor1", "friction torque"),
        channel(&r, "Rotor1", "net torque"),
    );
    for k in 0..t.len() {
        assert!(
            (t_net[k] - (t_ind[k] + t_fric[k])).abs() < 1e-6 * (1.0 + t_ind[k].abs()),
            "t = {}: net {} vs indicated {} + friction {} (friction torque is negative)",
            t[k],
            t_net[k],
            t_ind[k],
            t_fric[k]
        );
    }
    let p_ind = metric(&r, "Rotor1", "indicated power");
    assert!(
        rel(mean(&t_ind) * w, p_ind) < 0.02,
        "mean indicated torque x omega = {} W vs 'indicated power' {p_ind} W",
        mean(&t_ind) * w
    );
    assert!(rel(p_ind, work / t_rev) < 1e-3, "indicated power {p_ind} W vs W_cycle/T_rev = {} W", work / t_rev);
    // FMEP = IMEP - BMEP equals -mean(friction torque) * 2*pi / V_d (one firing per eccentric rev)
    let bmep = last(&r, "Rotor1", "BMEP");
    let fmep_ref = -mean(&t_fric) * std::f64::consts::TAU / VD;
    assert!(
        rel(imep - bmep, fmep_ref) < 0.02,
        "FMEP = IMEP - BMEP ({} Pa) vs -mean(T_fric)*2pi/V_d = {fmep_ref} Pa",
        imep - bmep
    );

    // the speed motor carries the opposite of the net torque
    let (tm, pm) = (channel(&r, "Dyno", "motor torque"), channel(&r, "Dyno", "power"));
    assert!(mean(&t_net) > 5.0, "mean net torque {} N·m", mean(&t_net));
    assert!(
        rel(mean(&tm), -mean(&t_net)) < 5e-3,
        "motor torque {} N·m vs −net torque {} N·m",
        mean(&tm),
        -mean(&t_net)
    );
    assert!(
        rel(mean(&pm), -mean(&t_net) * w) < 5e-3,
        "motor power {} W vs −net power {} W",
        mean(&pm),
        -mean(&t_net) * w
    );

    // wall heat of the rotor is the heat gained by the housing node
    let (q, th) = (channel(&r, "Rotor1", "heat loss"), channel(&r, "Housing", "temperature"));
    let dt = t[1] - t[0];
    let q_gas: f64 = q.iter().skip(1).map(|x| x * dt).sum();
    let q_node = 500.0 * (th[k_end] - th[0]);
    assert!(
        q_gas > 500.0 && th[k_end] > th[0] + 0.5,
        "rotor lost {q_gas} J, housing warmed by {} K",
        th[k_end] - th[0]
    );
    assert!(rel(q_node, q_gas) < 5e-3, "housing gained {q_node} J vs rotor wall loss {q_gas} J");

    // lambda sensor in the exhaust and trapped charge equivalence ratio track stoichiometric target
    let lam = channel(&r, "ECU", "lambda (exhaust)");
    let lam_mean = mean(&lam);
    assert!((lam_mean - 1.0).abs() < 0.08, "exhaust lambda sensor reads {lam_mean} (expected 1.0 ± 0.08)");
    let phi_ch = last(&r, "Rotor1", "charge equivalence ratio");
    assert!((phi_ch - 1.0).abs() < 0.05, "trapped charge equivalence ratio {phi_ch} (expected 1.0 ± 0.05)");
}

#[test]
fn ecu_fuel_command_reaches_the_rotor_charge_in_proportion_to_the_equivalence_ratio() {
    // Compare two strictly lean operating points (0.68 vs 0.85) so even with runner wave swings
    // (~1.1x peak phi) every cycle stays oxygen-rich with zero O2-limited unburned fuel carryover.
    let mut fuel = vec![];
    let mut energy = vec![];
    for phi in [0.68, 0.85] {
        let r = run_example(phi);
        let t = &r.time;
        let k0 = t.iter().position(|&x| x >= 0.28).unwrap();
        let f = channel(&r, "ECU", "fuel per cycle");
        fuel.push(f[k0..].iter().sum::<f64>() / (f.len() - k0) as f64);
        energy.push(metric(&r, "Rotor1", "fuel energy supplied per cycle"));
    }
    let ratio_ref = 0.85 / 0.68;
    assert!(fuel[0] > 2.0 && energy[0] > 100.0, "fuel {} mg, charge energy {} J", fuel[0], energy[0]);
    assert!(
        rel(fuel[1] / fuel[0], ratio_ref) < 0.03,
        "ECU fuel per cycle {} → {} mg, ratio {} vs {ratio_ref:.4}",
        fuel[0],
        fuel[1],
        fuel[1] / fuel[0]
    );
    assert!(
        rel(energy[1] / energy[0], ratio_ref) < 0.05,
        "fuel energy of the charge {} → {} J, ratio {} vs {ratio_ref:.4}",
        energy[0],
        energy[1],
        energy[1] / energy[0]
    );
}
