//! Two-way electro-thermal-aging feedback from `ctl_life_battery` (`aging_feedback = true` with
//! `time_accel`) back into `el_battery`: capacity fade and internal resistance growth increase
//! terminal voltage sag, deepen SOC drop, and elevate Joule heating in a coupled thermal mass.
//!
//! Model: 1s1p 3.0 Ah NMC cell (`el_battery`, $R_0 = 0.05\;\Omega$, 0 RC pairs, $\text{SOC}_0 = 90\%$)
//! discharging through a $0.5\;\Omega$ load resistor (`el_resistor`) into ground (`el_ground`),
//! with its `heat` interface wired to an adiabatic lumped thermal mass (`th_mass`, $C = 40\text{ J/K}$,
//! $T_0 = 298.15\text{ K}$).
//! A `ctl_life_battery` monitor (NMC/NCA Schmalstieg 2014 model) tracks current, temperature, and
//! voltage.
//!
//! Checks:
//! 1. With `aging_feedback = true` and `time_accel = 1.0e5`: live capacity scale drops below 0.97,
//!    live resistance scale rises above 1.05, and `el_battery` series resistance $R_0$ increases
//!    relative to the `aging_feedback = false` baseline.
//! 2. Two-way electro-thermal consequence: aged cell exhibits lower terminal voltage (larger $I R_0$
//!    sag + faster SOC depletion) and higher Joule heating / temperature rise than the unaged baseline!
//! 3. Energy balance: cell thermal mass + convection heat matches battery heat energy.
//! 4. Step-halving check ($\Delta t = 1.0\text{ s}$ vs $\Delta t = 0.5\text{ s}$): live capacity loss,
//!    resistance scale, terminal voltage, and cell temperature converge within 2%.

use crate::common::*;

const BAT_CHEM: (&str, &str, &str) =
    ("ctl_life_battery", "chemistry", "NMC / NCA (Schmalstieg 2014 + resistance rise)");

fn build_battery_aging_model(aging_feedback: bool, time_accel: f64, dt: f64) -> Project {
    let mut bld = B::new("battery_aging_feedback", "");
    let bat = bld.add(
        "el_battery",
        "Bat",
        100.0,
        100.0,
        &[
            ("capacity", n(3.0)),
            ("r0", n(0.05)),
            ("n_rc", ch("0 (R_int only)")),
            ("soc0", n(90.0)),
            ("ns", n(1.0)),
            ("np", n(1.0)),
            ("alpha_r", n(0.0)),
        ],
    );
    let rload = bld.add("el_resistor", "Load", 300.0, 100.0, &[("r", n(0.5))]);
    let gnd = bld.add("el_ground", "Gnd", 200.0, 220.0, &[]);
    bld.con(bat, "p", rload, "p");
    bld.con(rload, "n", gnd, "p");
    bld.con(bat, "n", gnd, "p");

    let th = bld.add("th_mass", "CellMass", 100.0, 260.0, &[("c", n(40.0)), ("T0", n(298.15))]);
    bld.con(bat, "heat", th, "node");

    let _mon = bld.add(
        BAT_CHEM.0,
        "BatLife",
        450.0,
        260.0,
        &[
            ("meas", Value::Text("Bat | current (discharge +)".into())),
            ("t_meas", Value::Text("CellMass | temperature".into())),
            ("v_meas", Value::Text("Bat | terminal voltage".into())),
            (BAT_CHEM.1, ch(BAT_CHEM.2)),
            ("cap_ah", n(3.0)),
            ("soc0", n(0.90)),
            ("aging_feedback", b(aging_feedback)),
            ("time_accel", n(time_accel)),
        ],
    );

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 60.0;
    p.study.dt = dt;
    p.study.out_dt = 1.0;
    p
}

#[test]
fn life_battery_aging_feedback_two_way_and_step_halving() {
    let time_accel = 1.0e5;
    let r_base = run(&build_battery_aging_model(false, time_accel, 1.0), 0);
    let r_aged_c = run(&build_battery_aging_model(true, time_accel, 1.0), 0);
    let r_aged_f = run(&build_battery_aging_model(true, time_accel, 0.5), 0);

    // (a) Capacity fades and internal resistance grows with aging_feedback = true
    let cap_scale = last(&r_aged_f, "BatLife", "live capacity scale");
    let r_scale = last(&r_aged_f, "BatLife", "live resistance scale");
    assert!(cap_scale < 0.97 && cap_scale >= 0.20, "expected noticeable capacity fade: cap_scale={cap_scale:.4}");
    assert!(r_scale > 1.05, "expected noticeable resistance growth: r_scale={r_scale:.4}");

    let r0_base = last(&r_base, "Bat", "series resistance R0");
    let r0_aged = last(&r_aged_f, "Bat", "series resistance R0");
    assert_rel_close(r0_aged, r0_base * r_scale, 0.02, "el_battery R0 matches r_scale * R0_base");

    // (b) Two-way electro-thermal impact: bigger voltage sag, deeper SOC drop, higher Joule heat & temperature
    let v_base = last(&r_base, "Bat", "terminal voltage");
    let v_aged = last(&r_aged_f, "Bat", "terminal voltage");
    let soc_base = last(&r_base, "Bat", "state of charge");
    let soc_aged = last(&r_aged_f, "Bat", "state of charge");
    let t_base = last(&r_base, "CellMass", "temperature");
    let t_aged = last(&r_aged_f, "CellMass", "temperature");
    let q_base = last(&r_base, "Bat", "heat energy");
    let q_aged = last(&r_aged_f, "Bat", "heat energy");

    assert!(v_aged < v_base - 0.02, "aged cell voltage must sag more: V_aged={v_aged:.4} V vs V_base={v_base:.4} V");
    assert!(soc_aged < soc_base - 0.1, "reduced capacity must deepen SOC drop: SOC_aged={soc_aged:.3}% vs {soc_base:.3}%");
    assert!(q_aged > q_base * 1.03, "higher R0 must raise Joule heating: Q_aged={q_aged:.2} J vs Q_base={q_base:.2} J");
    assert!(t_aged > t_base + 0.05, "higher Joule heating must raise temperature: T_aged={t_aged:.3} K vs T_base={t_base:.3} K");

    // (c) Thermal energy balance on adiabatic cell mass: C * (T_end - T_0) == Q_heat_energy
    assert_rel_close(40.0 * (t_aged - 298.15), q_aged, 0.02, "aged battery thermal energy balance");

    // (d) Step-halving convergence (dt = 1.0 s vs 0.5 s)
    let cap_scale_c = last(&r_aged_c, "BatLife", "live capacity scale");
    let r_scale_c = last(&r_aged_c, "BatLife", "live resistance scale");
    let v_aged_c = last(&r_aged_c, "Bat", "terminal voltage");
    let t_aged_c = last(&r_aged_c, "CellMass", "temperature");
    assert_rel_close(cap_scale_c, cap_scale, 0.02, "step-halving capacity scale");
    assert_rel_close(r_scale_c, r_scale, 0.02, "step-halving resistance scale");
    assert_rel_close(v_aged_c, v_aged, 0.01, "step-halving terminal voltage");
    assert_rel_close(t_aged_c - 298.15, t_aged - 298.15, 0.02, "step-halving temperature rise");
}
