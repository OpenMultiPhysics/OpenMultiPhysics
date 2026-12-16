//! FOC field weakening: the generic 2.2 kW interior-magnet PMSM (p = 3, R_s = 3.6 Ω, L_d = 36 mH, L_q = 51 mH,
//! ψ_f = 0.545 Wb, i_max = 12 A) on an averaged 540 V inverter (v_max = 0.95·540/√3 = 296.2 V, weakening target
//! v_fw = 0.95·v_max = 281.4 V) accelerates its built-in rotor (J = 0.05 kg·m², b = 10⁻³ N·m·s) from rest to 4000 rpm,
//! about 3.6 times the base speed at full current (≈ 1100 rpm).
//!
//! References:
//! * Torque–speed envelope: at the electrical speed ω_e the largest torque T = 1.5·p·(ψ_f·i_q + (L_d − L_q)·i_d·i_q)
//!   with i_d² + i_q² ≤ i_max² and the steady-state voltage
//!   |(R·i_d − ω_e·L_q·i_q, R·i_q + ω_e·(L_d·i_d + ψ_f))| ≤ v_fw, found here by a scan over i_d. While the speed loop
//!   asks for more than that, the drive must deliver it (reference model of the sampled loop: within 0.08 % at
//!   1500 … 3500 rpm; tolerance 0.5 % for the rotor acceleration within one 1 ms output step and the 100 µs sampling).
//!   ψ_f/L_d = 15.1 A > i_max: the envelope is the current circle ∩ voltage ellipse up to ≈ 7900 rpm (no MTPV region).
//! * Zero steady-state error: 4000 rpm is reachable (no-load weakening current −9.0 A), the speed PI integrates until
//!   the error vanishes; the steady state stays 5 % below the voltage limit (|v_unlimited|/v_max = 0.949), so the
//!   current loops are not limited: 'voltage demand / limit' stays below 1 and the 'voltage limited' flag is 0. Tolerance 0.05 rpm (the integrator leaves
//!   none; reference model 10⁻⁸ rpm).
//! * Smooth d-current reference: during the weakening ramp (0.25–1.15 s) the second difference of the 'id reference'
//!   channel at the 1 ms output rate stays below 2·10⁻³ A (reference model 6.3·10⁻⁴ A; the former law, integrating the
//!   unlimited voltage excess with fixed gains, rippled by 0.05 A).

use crate::common::*;

const PP: f64 = 3.0;
const RS: f64 = 3.6;
const LD: f64 = 0.036;
const LQ: f64 = 0.051;
const PSIF: f64 = 0.545;

fn v_ss(id: f64, iq: f64, we: f64) -> f64 {
    (RS * id - we * LQ * iq).hypot(RS * iq + we * (LD * id + PSIF))
}

fn torque(id: f64, iq: f64) -> f64 {
    1.5 * PP * (PSIF * iq + (LD - LQ) * id * iq)
}

/// Largest torque within the current limit and the voltage v at the electrical speed we.
fn envelope(we: f64, v: f64, imax: f64) -> f64 {
    let mut best: f64 = 0.0;
    for k in 0..=2400 {
        let id = -imax * k as f64 / 2400.0;
        let lim = (imax * imax - id * id).max(0.0).sqrt();
        if v_ss(id, 0.0, we) > v {
            continue;
        }
        let iq = if v_ss(id, lim, we) <= v {
            lim
        } else {
            let (mut lo, mut hi) = (0.0, lim);
            for _ in 0..50 {
                let m = 0.5 * (lo + hi);
                if v_ss(id, m, we) > v { hi = m } else { lo = m }
            }
            lo
        };
        best = best.max(torque(id, iq));
    }
    best
}

#[test]
fn foc_field_weakening_envelope_and_zero_error() {
    let mut b = B::new("foc field weakening", "");
    let vdc = b.add("el_vsource", "Vdc", 0.0, 0.0, &[("dc", n(540.0))]);
    let inv = b.add("el_inverter3", "Inverter", 200.0, 0.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let g = b.add("el_ground", "GND", 0.0, 200.0, &[]);
    let m = b.add("el_pmsm", "Motor", 400.0, 0.0, &[("j", n(0.05)), ("b", n(1e-3))]);
    let step = FnSpec::Step { t0: 0.01, y0: 0.0, t1: 0.0101, y1: 4000.0 };
    let foc = b.add(
        "el_foc",
        "FOC",
        300.0,
        -100.0,
        &[
            ("ref", f(step)),
            ("alpha_c", n(400.0)),
            ("alpha_s", n(10.0)),
            ("j_est", n(0.05)),
            ("i_max", n(12.0)),
            ("fw", Value::Bool(true)),
        ],
    );
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    for ph in ["a", "b", "c"] {
        b.con(inv, ph, m, ph);
    }
    b.con(foc, "meas", m, "sense");
    b.con(foc, "cmd", inv, "cmd");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.6;
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-3;
    // ten circuit steps per sampling period: the rotating dq voltage at up to 200 Hz electrical is integrated accurately
    p.study.circuit.step = 1e-5;
    let r = run(&p, 0);
    let t = &r.time;
    let rpm = channel(&r, "Motor", "speed (rpm)");
    let w = channel(&r, "Motor", "speed");
    let te = channel(&r, "Motor", "electromagnetic torque");
    let idr = channel(&r, "FOC", "id reference");
    let vlim = channel(&r, "FOC", "voltage demand / limit");
    let v_fw = 0.95 * 0.95 * 540.0 / 3f64.sqrt();
    // torque envelope during the acceleration
    for target in [1500.0, 2000.0, 2500.0, 3000.0, 3500.0] {
        let k = (0..t.len())
            .filter(|k| t[*k] > 0.02 && t[*k] < 1.18)
            .min_by(|a, b| (rpm[*a] - target).abs().total_cmp(&(rpm[*b] - target).abs()))
            .unwrap();
        let env = envelope(PP * w[k], v_fw, 12.0);
        println!("{:.0} rpm: torque {:.4} N·m, envelope {:.4} N·m", rpm[k], te[k], env);
        assert!(rel(te[k], env) < 5e-3, "{} rpm: torque {} vs envelope {env}", rpm[k], te[k]);
    }
    // smooth d-current reference while weakening
    let d2 = (1..t.len() - 1)
        .filter(|k| t[*k] > 0.25 && t[*k] < 1.15)
        .map(|k| (idr[k + 1] - 2.0 * idr[k] + idr[k - 1]).abs())
        .fold(0.0, f64::max);
    println!("largest second difference of the d-current reference while weakening: {d2:.3e} A");
    assert!(d2 < 2e-3, "id reference not smooth: second difference {d2} A");
    // the voltage stays at the weakening target, below the limit of the current loops
    let (vmin, vmax) = (0..t.len())
        .filter(|k| t[*k] > 0.3 && t[*k] < 1.15)
        .fold((f64::MAX, f64::MIN), |(a, b), k| (a.min(vlim[k]), b.max(vlim[k])));
    println!("|v_unlimited|/v_max while weakening: {vmin:.4} … {vmax:.4}");
    assert!(vmin > 0.94 && vmax < 0.96, "voltage while weakening {vmin} … {vmax} of the limit (target 0.95)");
    // zero steady-state error above base speed, not voltage limited, weakening current as the steady-state voltage equation gives
    let fin = *rpm.last().unwrap();
    println!(
        "final speed {fin} rpm, id reference {}, id field weakening {}, voltage limited {}",
        last(&r, "FOC", "id reference"),
        last(&r, "FOC", "id field weakening"),
        last(&r, "FOC", "voltage demand / limit")
    );
    assert!((fin - 4000.0).abs() < 0.05, "steady-state speed {fin} rpm vs 4000");
    assert!(
        last(&r, "FOC", "voltage demand / limit") < 0.951 && last(&r, "FOC", "voltage limited") == 0.0,
        "steady state voltage limited: demand / limit {}",
        last(&r, "FOC", "voltage demand / limit")
    );
    // Analytic steady-state field-weakening current solving |v_ss(id, iq(T_drag, id), ω_e)| = v_fw at 4000 rpm
    let wm_ss = 4000.0 * std::f64::consts::PI / 30.0;
    let we_ss = PP * wm_ss;
    let t_drag = 1e-3 * wm_ss;
    let iq_ss = |id: f64| t_drag / (1.5 * PP * (PSIF + (LD - LQ) * id));
    let (mut lo, mut hi) = (-12.0_f64, 0.0_f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if v_ss(mid, iq_ss(mid), we_ss) > v_fw { hi = mid } else { lo = mid }
    }
    let id_fw_eq = 0.5 * (lo + hi);
    assert!(
        (last(&r, "FOC", "id reference") - id_fw_eq).abs() < 0.05,
        "weakening d current {} vs steady voltage eq {id_fw_eq:.4} A",
        last(&r, "FOC", "id reference")
    );
    let peak = rpm.iter().cloned().fold(f64::MIN, f64::max);
    assert!(peak < 4010.0, "overshoot: peak {peak} rpm");
}
