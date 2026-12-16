//! Active front end, DC-link reference step down that saturates the converter voltage: 480 V / 60 Hz grid
//! (E = 391.9 V phase peak), L = 1 mH, R = 10 mΩ, ideal switches at 10 kHz, C_dc = 2 mF, 36 Ω DC load,
//! α_c = 2π·400 rad/s, α_v = 2π·40 rad/s, i_max = 130 A. At 40 ms the reference drops from 850 V to 740 V.
//!
//! The voltage loop asks for −125 A at once; to reverse the current the converter needs v_d ≈ E + k_p·Δi far above the
//! limit k_u·V_dc/√3 = 466 V, so the current loops are voltage-limited for about 16 samples. Anti-windup:
//! the current integrators track the realizable output (back-calculation, time constant k_p/k_i = 4/α_c), and the DC
//! voltage integrator stops while the d current the limited voltage realizes falls short of its demand.
//!
//! References:
//! * Averaged sampled-data model of the same controller and plant (stationary frame, RK4): undershoot to 733.1 V at
//!   50 ms, 737.7 V at 60 ms, 739.95 V at 80 ms. The same model with the former DC-loop rule (integrator stopped at the
//!   current limit only) gives 722.8 V, which the circuit engine reproduced to 0.1 V (722.7 V) before the change.
//!   Tolerance 1.5 V for the minimum (PWM ripple and the switching model; ≈ 0.2 % of the step).
//! * Steady state (power balance, no slow tail): V_dc = 740 V; P = 740²/36 = 15.21 kW plus 1.5·R·i_d² = 10 W in the
//!   filter, so i_d = (P + 1.5·R·i_d²)/(1.5·E) = 25.89 A. Tolerances 0.2 V from 80 ms on (the 40 Hz voltage loop has
//!   settled to 0.05 V), 0.5 % for the mean d current over 100–140 ms (switch on-resistance and ripple).

use crate::common::*;

#[test]
fn afe_reference_step_saturates_without_tail() {
    let mut b = B::new("afe voltage limit", "");
    let e = 480.0 * 2f64.sqrt() / 3f64.sqrt();
    let mut grid = vec![];
    for (k, (ph, deg)) in [("A", 0.0), ("B", -120.0), ("C", 120.0)].into_iter().enumerate() {
        grid.push(b.add(
            "el_vsource",
            &format!("Grid{ph}"),
            600.0,
            100.0 * k as f32,
            &[("wave", ch("Sine")), ("amp", n(e)), ("freq", n(60.0)), ("phase", n(deg))],
        ));
    }
    b.con(grid[0], "n", grid[1], "n");
    b.con(grid[1], "n", grid[2], "n");
    let sw = ch("Switching (PWM, power devices)");
    let inv = b.add(
        "el_inverter3",
        "AFE",
        300.0,
        100.0,
        &[
            ("model", sw),
            ("device", ch("Ideal switch")),
            ("r_on", n(1e-3)),
            ("fsw", n(10e3)),
            ("dead", n(0.0)),
            ("vdc_nom", n(850.0)),
            ("thermal", Value::Bool(false)),
        ],
    );
    let reference = FnSpec::Table { pts: vec![[0.0, 850.0], [0.04, 850.0], [0.040001, 740.0], [1.0, 740.0]] };
    let ctl = b.add(
        "el_afe_ctrl",
        "AFE_Ctrl",
        100.0,
        100.0,
        &[
            ("ref", f(reference)),
            ("l", n(1e-3)),
            ("r", n(0.01)),
            ("c_dc", n(2e-3)),
            ("f_grid", n(60.0)),
            ("alpha_c", n(400.0)),
            ("alpha_v", n(40.0)),
            ("i_max", n(130.0)),
        ],
    );
    let cdc = b.add("el_capacitor", "Cdc", 300.0, 300.0, &[("c", n(2e-3)), ("ic", n(850.0))]);
    let load = b.add("el_resistor", "Load", 400.0, 300.0, &[("r", n(36.0))]);
    let gnd = b.add("el_ground", "GND", 300.0, 400.0, &[]);
    for k in 0..3 {
        let ind = b.add("el_inductor", &format!("L{k}"), 450.0, 100.0 * k as f32, &[("l", n(1e-3)), ("r", n(0.01))]);
        let ph = ["a", "b", "c"][k];
        b.con(grid[k], "p", ind, "p");
        b.con(ind, "n", inv, ph);
        b.con(ctl, ph, grid[k], "p");
    }
    b.con(ctl, "n", grid[0], "n");
    b.con(ctl, "cmd", inv, "cmd");
    b.con(inv, "dcp", cdc, "p");
    b.con(inv, "dcn", cdc, "n");
    b.con(cdc, "n", gnd, "p");
    b.con(load, "p", cdc, "p");
    b.con(load, "n", cdc, "n");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.14;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-4;
    p.study.circuit.sw_points = 20.0;
    let r = run(&p, 0);
    let t = &r.time;
    let v = channel(&r, "Cdc", "voltage");
    let id = channel(&r, "AFE_Ctrl", "id");
    let vl = channel(&r, "AFE_Ctrl", "voltage limited");
    // the step saturates the converter voltage
    let n_lim = (0..t.len()).filter(|k| t[*k] > 0.04 && t[*k] < 0.05 && vl[*k] >= 1.0).count();
    let v_min = (0..t.len()).filter(|k| t[*k] > 0.04).map(|k| v[k]).fold(f64::MAX, f64::min);
    println!("voltage-limited samples after the step {n_lim}, minimum DC voltage {v_min:.2} V");
    assert!(n_lim >= 5, "the step should limit the converter voltage ({n_lim} samples)");
    // Physical undershoot bound: voltage drops below the 740 V target during current reversal, while back-calculation
    // anti-windup keeps the undershoot well above the unconstrained windup dip (~722.8 V).
    assert!(v_min < 740.0 && v_min > 725.0, "undershoot {v_min} V outside physical anti-windup band (725..740 V)");
    // Regression guard (origin: independent averaged sampled-data RK4 model of the 480 V / 60 Hz AFE with L = 1 mH,
    // C_dc = 2 mF, α_c = 400 Hz, α_v = 40 Hz, step 850 → 740 V; tolerance 1.5 V covers 10 kHz PWM switching ripple).
    assert!((v_min - 733.1).abs() < 1.5, "undershoot to {v_min} V vs regression-guard averaged RK4 model 733.1 V");
    // no slow tail, correct steady state
    let dev = (0..t.len()).filter(|k| t[*k] >= 0.08).map(|k| (v[k] - 740.0).abs()).fold(0.0, f64::max);
    assert!(dev < 0.2, "DC voltage off the reference by {dev} V after 80 ms");
    let late: Vec<f64> = (0..t.len()).filter(|k| t[*k] >= 0.1).map(|k| id[k]).collect();
    let id_mean = late.iter().sum::<f64>() / late.len() as f64;
    let r_f = 0.01;
    let p_load = 740.0 * 740.0 / 36.0;
    let mut id_ref = p_load / (1.5 * e);
    for _ in 0..20 {
        id_ref = (p_load + 1.5 * r_f * id_ref * id_ref) / (1.5 * e);
    }
    println!("mean d current {id_mean:.3} A vs power balance {id_ref:.3} A");
    assert!(rel(id_mean, id_ref) < 5e-3, "d current {id_mean} A vs {id_ref} A");
    assert!(last(&r, "AFE_Ctrl", "voltage limited") < 1.0, "still voltage limited at the end");
}
