//! PMSM driven by a Chrono shaft as a generator into a balanced resistive load: electrical power in = mechanical power +
//! copper loss (+ d/dt magnetic energy), the sign of every flow, and the closed-form phasor solution.
//! Machine (Custom): p = 3, R_s = 0.5 Ω, L_d = L_q = 5 mH, ψ_f = 0.1 Wb (peak, amplitude-invariant dq model), star load
//! R_L = 2 Ω per phase to ground, shaft J = 5 kg·m² turning at ω₀ = 100 rad/s (ω_e = p·ω = 300 rad/s). Per phase the peak
//! EMF is E = ω_e·ψ_f = 30 V in series with R_s + jω_e·L; the load and loss powers follow with the peak current
//! I = E/sqrt((R_s + R_L)² + (ω_e·L)²) = 10.29 A:
//! P_load = 3/2·I²·R_L = 318 W, P_cu = 3/2·I²·R_s = 79 W, so the shaft supplies P_mech = −(P_load + P_cu) = −3/2·I²·(R_s + R_L)
//! ≈ 397 W, i.e. T_e = −3.97 N·m (the machine brakes the shaft). Same dq-model references as the no-load test
//! (amplitude √3·p·ω·ψ_f line to line).
//! Checks, per output sample after the 0.05 s start-up (electrical time constant L/(R_s + R_L) = 2 ms, evaluated with the
//! instantaneous shaft speed since the shaft slows by only ≈ 0.25 %):
//! * |i| = I (current amplitude channel): 5e-3 relative (second-order scheme at 100 steps per electrical period, speed
//!   drift);
//! * Tellegen: p_el + Σ v²/R over the three load resistors = 0, within 1e-4 of p_el (KCL at the terminals: the machine
//!   current is the one the nodal equations inject);
//! * p_el = p_cu + T_e·ω within 1 % (steady state, the magnetic energy is constant);
//! * generator signs: p_el < 0, T_e < 0, the shaft decelerates.
//! Over the whole run (start-up included) the energy balance closes: the kinetic energy lost by the shaft
//! ½·J·(ω₀² − ω_end²) = ∫P_load dt + ∫P_cu dt + W_mag(t_end), W_mag = 3/2·(½·L_d·i_d² + ½·L_q·i_q²) (zero initial currents):
//! 1.5 % (trapezoid sums at dt = 0.1 ms; staggered shaft exchange of one step).

use crate::common::*;

#[test]
fn pmsm_generator_on_a_chrono_shaft_conserves_power() {
    let (pp, rs, ls, psif, rl, j, w0) = (3.0, 0.5, 5e-3, 0.1, 2.0, 5.0, 100.0);
    let mut m = B::new("pmsm generator", "");
    let g = m.add("el_ground", "GND", 0.0, 0.0, &[]);
    let mot = m.add(
        "el_pmsm",
        "Gen",
        100.0,
        0.0,
        &[("preset", ch("Custom")), ("pp", i(3)), ("rs", n(rs)), ("ld", n(ls)), ("lq", n(ls)), ("psif", n(psif))],
    );
    let sh = m.add("shaft", "Rotor", 300.0, 0.0, &[("inertia", n(j)), ("speed0", n(w0))]);
    m.con(mot, "shaft", sh, "shaft");
    for ph in ["a", "b", "c"] {
        let r = m.add("el_resistor", &format!("RL{ph}"), 0.0, 100.0, &[("r", n(rl))]);
        m.con(mot, ph, r, "p");
        m.con(r, "n", g, "p");
    }
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.3;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-4;
    let r = run(&p, 0);

    let w = channel(&r, "Rotor", "speed");
    let (p_el, p_cu, te, amp) = (
        channel(&r, "Gen", "electrical power"),
        channel(&r, "Gen", "copper loss"),
        channel(&r, "Gen", "electromagnetic torque"),
        channel(&r, "Gen", "current amplitude"),
    );
    let pl: Vec<Vec<f64>> = ["RLa", "RLb", "RLc"].iter().map(|c| channel(&r, c, "power")).collect();
    let k0 = r.time.iter().position(|t| *t >= 0.05).unwrap();
    for q in k0..r.time.len() {
        let we = pp * w[q];
        let i_ref = we * psif / ((rs + rl).powi(2) + (we * ls).powi(2)).sqrt();
        assert!(rel(amp[q], i_ref) < 5e-3, "t = {}: current amplitude {} A vs {i_ref} A", r.time[q], amp[q]);
        let p_load: f64 = pl.iter().map(|x| x[q]).sum();
        assert!(
            (p_el[q] + p_load).abs() < 1e-4 * p_el[q].abs(),
            "t = {}: Tellegen, p_el {} W vs −Σ load {} W",
            r.time[q],
            p_el[q],
            -p_load
        );
        let p_mech = te[q] * w[q];
        assert!(
            (p_el[q] - p_cu[q] - p_mech).abs() < 1e-2 * p_el[q].abs(),
            "t = {}: p_el {} W vs p_cu + T·ω = {} W",
            r.time[q],
            p_el[q],
            p_cu[q] + p_mech
        );
        assert!(
            p_el[q] < 0.0 && te[q] < 0.0,
            "t = {}: generator signs, p_el {} W, T_e {} N·m",
            r.time[q],
            p_el[q],
            te[q]
        );
    }
    assert!(w[w.len() - 1] < w[0], "the shaft must slow down: {} -> {} rad/s", w[0], w[w.len() - 1]);
    // electrical power level at the start speed: 3/2·I²·(R_s + R_L)
    let i0 = pp * w0 * psif / ((rs + rl).powi(2) + (pp * w0 * ls).powi(2)).sqrt();
    let p_ref = 1.5 * i0 * i0 * (rs + rl);
    assert!(rel(-te[k0] * w[k0], p_ref) < 1e-2, "shaft power {} W vs {p_ref} W", -te[k0] * w[k0]);

    // energy balance over the whole run
    let trap =
        |y: &[f64]| r.time.windows(2).zip(y.windows(2)).map(|(t, y)| 0.5 * (y[0] + y[1]) * (t[1] - t[0])).sum::<f64>();
    let p_load_t: Vec<f64> = (0..r.time.len()).map(|q| pl.iter().map(|x| x[q]).sum::<f64>()).collect();
    let (e_load, e_cu) = (trap(&p_load_t), trap(&p_cu));
    let (id, iq) = (last(&r, "Gen", "id"), last(&r, "Gen", "iq"));
    let w_mag = 1.5 * (0.5 * ls * id * id + 0.5 * ls * iq * iq);
    let w_end = w[w.len() - 1];
    let e_kin = 0.5 * j * (w[0] * w[0] - w_end * w_end);
    let rhs = e_load + e_cu + w_mag;
    println!("kinetic energy lost {e_kin} J = load {e_load} + copper {e_cu} + magnetic {w_mag} = {rhs}");
    assert!(rel(e_kin, rhs) < 1.5e-2, "kinetic energy lost {e_kin} J vs load + copper + magnetic = {rhs} J");
}
