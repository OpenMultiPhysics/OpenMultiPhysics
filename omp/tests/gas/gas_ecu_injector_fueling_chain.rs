//! ECU -> fuel injector -> intake chain of the spark-timing example (`gas_spark_sweep`, case index 2 of 0..5: 20° BTDC, 3000 rpm,
//! one port-injected CH4 cylinder, closed-loop λ trim off): the fuel mass per cycle that the ECU commands (speed-density),
//! the pulse width of the injector and the timing of the pulses in the crank angle of the cylinder.
//!
//! References:
//! * Speed-density fueling (component description): m_f = VE(n)·(1 − k·(1 − MAP/p_amb))·MAP·V_d/(R·T_map)·(F/A)_st·φ,
//!   with VE(n) the table of the ECU (0.885 at 3000 rpm, linear between 2000 rpm: 0.85 and 4000 rpm: 0.92), k = 0.55,
//!   V_d = (π/4)·B²·S = (π/4)·0.086²·0.086 = 4.995·10⁻⁴ m³, φ = 1, (F/A)_st of CH4 in O2 + 3.76 N2 =
//!   16.043/(2·(31.998 + 3.76·28.013)) = 1/17.12 and R, T_map, MAP of the manifold gas read from the result channels
//!   (the ECU reports the filtered MAP and the sensor temperature it used). Tolerance 10⁻³ at every output step after the
//!   first (observed 2.5·10⁻⁵); the acceleration enrichment is switched off (its extra fuel acts on the pulsating MAP).
//! * Pulse width = fuel / static flow (component description): 'injector pulse width' [ms] = 10³·m_f/ṁ_inj with the
//!   static flow 4 g/s: 7.3 ms for 29 mg, to 10⁻⁶ (closed form).
//! * Pulse timing: each pulse ends at the end-of-injection angle (300° of the cycle) and starts at 300° − m_f/ṁ_inj·ω with
//!   ω in deg/s (18 000 deg/s at 3000 rpm: 131° for 29.3 mg). Resolved to the output step (0.36° per 20 μs step),
//!   tolerance 1° at each end (observed 0.5° late at the start).
//! * The fuel of one pulse is ∫ṁ_inj dt = m_f of the ECU at the start of the pulse. The pulse is armed and closed on the
//!   step grid, so it can start up to one step (0.36°) late and end one step (0.36°) late: 0.7° of the 115° - 131° pulse,
//!   0.6 % of the dose (observed 0.5 – 0.7 % low); tolerance 1.5 %. The first 45 ms (a start-up with the extra pulses
//!   for the rising manifold pressure) are not evaluated; the five following pulses are.
//! * The spark advance computed by the ECU reaches the cylinder: both channels read the case value 20° BTDC (exact).

use crate::common::*;

const VD: f64 = std::f64::consts::PI * 0.25 * 0.086 * 0.086 * 0.086;
const RATE: f64 = 4.0e-3;
const EOI: f64 = 300.0;

#[test]
fn ecu_fuel_command_pulse_width_and_pulse_timing_follow_speed_density_and_the_injector_rate() {
    let mut p = demo_id("gas_spark_sweep");
    set_attr(&mut p, "gas_ecu", "accel_enrich", n(0.0));
    p.study.out_dt = p.study.dt; // every step: the pulse edges are resolved to 0.36°
    let r = run(&p, 2);

    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let fa = 16.043 / (2.0 * (31.998 + 3.76 * 28.013));
    let ve = |rpm: f64| {
        if rpm <= 2000.0 {
            0.85
        } else if rpm >= 4000.0 {
            0.92
        } else {
            0.85 + (rpm - 2000.0) / 2000.0 * 0.07
        }
    };

    let rpm = channel(&r, "ECU", "engine speed (rpm)");
    let map = channel(&r, "ECU", "manifold pressure"); // bar
    let tm = channel(&r, "ECU", "manifold temperature");
    let fuel = channel(&r, "ECU", "fuel per cycle"); // mg
    let pw = channel(&r, "ECU", "injector pulse width"); // ms
    let rate_ch = channel(&r, "Injector1", "injector flow");
    let ang = channel(&r, "Cylinder1", "crank angle (cycle)");
    let t = &r.time;
    let k = t.len();
    assert!(k > 5000, "{k} samples");
    // fuel command and pulse width at every step after the first
    for j in 1..k {
        let mp = map[j] * 1e5;
        let m_ref = ve(rpm[j]) * (1.0 - 0.55 * (1.0 - mp / 101325.0).clamp(0.0, 1.0)) * mp * VD / (air.r * tm[j]) * fa;
        let m = fuel[j] * 1e-6;
        assert!(
            rel(m, m_ref) < 1e-3,
            "t = {} s: ECU fuel {:.4} mg vs speed-density {:.4} mg (MAP {mp:.0} Pa, T {} K, {} rpm)",
            t[j],
            1e6 * m,
            1e6 * m_ref,
            tm[j],
            rpm[j]
        );
        assert!(rel(pw[j], m / RATE * 1e3) < 1e-6, "pulse width {} ms vs fuel/rate {} ms", pw[j], m / RATE * 1e3);
    }
    assert!((rpm[k - 1] - 3000.0).abs() < 1.0, "engine speed {} rpm", rpm[k - 1]);
    // spark advance of the case reaches the cylinder
    assert!(
        (last(&r, "ECU", "spark advance") - 20.0).abs() < 1e-9
            && (last(&r, "Cylinder1", "spark advance") - 20.0).abs() < 1e-9,
        "spark advance"
    );

    // pulses: first and last sample of every open window of the injector (the first window is a partial one)
    let open: Vec<bool> = rate_ch.iter().map(|x| *x > 0.5 * RATE).collect();
    let mut pulses: Vec<(usize, usize)> = vec![];
    let mut s0 = None;
    for j in 1..k {
        match (open[j - 1], open[j]) {
            (false, true) => s0 = Some(j),
            (true, false) => {
                if let Some(a) = s0.take() {
                    pulses.push((a, j));
                }
            }
            _ => {}
        }
    }
    assert!(pulses.len() >= 4, "only {} complete injector pulses in {} s", pulses.len(), t[k - 1]);
    pulses.retain(|(a, _)| t[*a] > 0.045);
    assert!(pulses.len() >= 4, "only {} injector pulses after the start-up", pulses.len());
    for (a, e) in pulses.iter() {
        let m_cmd = fuel[*a] * 1e-6; // commanded mass latched at the start of the pulse
        let w_deg = rpm[*a] * 6.0;
        let start_ref = EOI - m_cmd / RATE * w_deg;
        assert!(
            (ang[*a] - start_ref).abs() < 1.0,
            "pulse starts at {}° vs eoi − m/ṁ·ω = {start_ref}° (t = {} s)",
            ang[*a],
            t[*a]
        );
        assert!(
            (ang[*e - 1] - EOI).abs() < 1.0 && (ang[*e] - EOI).abs() < 1.5,
            "pulse ends at {}° / {}° vs eoi = {EOI}°",
            ang[*e - 1],
            ang[*e]
        );
        let dose: f64 = (*a..*e).map(|j| 0.5 * (rate_ch[j] + rate_ch[j + 1]) * (t[j + 1] - t[j])).sum();
        assert!(
            rel(dose, m_cmd) < 0.015,
            "pulse at t = {} s delivers {:.4} mg vs commanded {:.4} mg",
            t[*a],
            1e6 * dose,
            1e6 * m_cmd
        );
    }
}
