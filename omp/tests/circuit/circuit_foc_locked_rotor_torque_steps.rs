//! FOC current loop, locked-rotor torque steps of 5, 10, 20, 30 N·m and one above the current limit (40 N·m) on the
//! generic 2.2 kW interior-magnet PMSM (p = 3, R_s = 3.6 Ω, L_d = 36 mH, L_q = 51 mH, ψ_f = 0.545 Wb) behind an averaged
//! 540 V inverter (SVPWM, k_u = 0.95: v_max = 296.2 V), α_c = 2π·400 rad/s, T_s = 100 µs, i_max = 12 A.
//!
//! Reference: the exact sampled-data loop. With the rotor at rest the dq axes decouple: per axis the zero-order-held
//! voltage gives i_{k+1} = a·i_k + (1 − a)·v_k/R, a = e^(−T_s·R/L), and the controller is
//! v = k_p·e + I (k_p = α_c·L), the vector limited to v_max, I += T_s·k_i·(e + (v_lim − v)/k_p) with
//! k_i = k_p·(1 − a)/T_s. The PI zero cancels the plant pole, so unlimited the error decays as ρ^k,
//! ρ = 1 − (1 − a)·α_c·L/R ≈ 0.75 per sample; a limited step slews at ≈ v_max/L and then decays the same way,
//! without an L/R tail (anti-windup to the realizable reference keeps I = R·i). The test integrates that loop with the
//! controller's own current references and compares the machine's q current at every sample.
//!
//! Expected (reference model): |i_q/i_q,ref − 1| at 3 ms = 0.018 / 0.024 / 0.093 / 0.455 % for 5 / 10 / 20 / 30 N·m
//! (the larger steps are slew-limited by the voltage for 0 / 4 / 11 / 18 samples), < 0.002 % at 10 ms. 40 N·m is above
//! the 30.866 N·m that 12 A give on the MTPA curve (i_d = −3.347 A, i_q = 11.524 A): the reference sits exactly on the
//! current-limit circle and 'current limited' is 1.
//!
//! Settling of the voltage-limited steps: the flux has to change by Δψ = (L_d·i_d,ref, L_q·i_q,ref) with |v| ≤ v_max, so
//! no step can come within 0.5 % before t_min = |Δψ|/v_max (resistance neglected: 1.36 / 1.97 / 2.03 ms for 20 / 30 /
//! 40 N·m); after the limitation ends the error falls by ρ ≈ 0.75 per sample. The exact loop reaches 0.5 % for good at
//! 2.5 / 3.0 / 3.1 ms. So the 3 ms criterion holds for the steps within the current limit (30 N·m: 0.455 %), while the
//! 40 N·m step to the 12 A circle (|Δψ| 2.6 % larger) needs one sample more (0.523 % at 3.0 ms, 0.392 % at 3.1 ms).
//! The test checks for every step that the engine settles at the same sample as the exact loop (±1) and not before
//! t_min, the 3 ms criterion for 5 … 30 N·m, and 3.2 ms (model + one sample) for 40 N·m.
//!
//! Tolerances: 0.5 % at 3 ms and 0.05 % at 10 ms (requirements of the current loop); 1 % of i_q,ref between the circuit
//! engine and the reference model at every sample (the engine integrates the machine with one TR-BDF2 step per
//! sampling period, restarted at each new controller output: local error O((T_s·R/L)³) ≈ 1e-7).

use crate::common::*;

fn locked_rotor(t_ref: f64) -> Project {
    let mut b = B::new("foc locked rotor", "");
    let vdc = b.add("el_vsource", "Vdc", 0.0, 0.0, &[("dc", n(540.0))]);
    let inv = b.add("el_inverter3", "Inverter", 200.0, 0.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let g = b.add("el_ground", "GND", 0.0, 200.0, &[]);
    // 10⁶ kg·m²: the rotor stays at rest (30 N·m turn it by 5·10⁻⁶ rad/s in 12 ms)
    let m = b.add("el_pmsm", "Motor", 400.0, 0.0, &[("j", n(1e6)), ("b", n(0.0))]);
    let foc = b.add(
        "el_foc",
        "FOC",
        300.0,
        -100.0,
        &[("mode", ch("Torque")), ("ref", f(FnSpec::Const { v: t_ref })), ("alpha_c", n(400.0)), ("i_max", n(12.0))],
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
    p.study.t_end = 0.012;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-4;
    p
}

/// Exact sampled-data locked-rotor loop: q-current samples i_q(k·T_s), k = 0..n.
fn reference_iq(idr: f64, iqr: f64, n: usize) -> Vec<f64> {
    let (rs, ld, lq, ts): (f64, f64, f64, f64) = (3.6, 0.036, 0.051, 1e-4);
    let alpha = 2.0 * std::f64::consts::PI * 400.0;
    let vmax = 0.95 * 540.0 / 3f64.sqrt();
    let l = [ld, lq];
    let rf = [idr, iqr];
    let a = [(-ts * rs / ld).exp(), (-ts * rs / lq).exp()];
    let (mut i, mut int) = ([0.0f64; 2], [0.0f64; 2]);
    let mut out = vec![0.0];
    for _ in 0..n {
        let kp = [alpha * l[0], alpha * l[1]];
        let e = [rf[0] - i[0], rf[1] - i[1]];
        let v = [kp[0] * e[0] + int[0], kp[1] * e[1] + int[1]];
        let mag = v[0].hypot(v[1]);
        let s = if mag > vmax { vmax / mag } else { 1.0 };
        for x in 0..2 {
            let vl = v[x] * s;
            int[x] += kp[x] * (1.0 - a[x]) * (e[x] + (vl - v[x]) / kp[x]);
            i[x] = a[x] * i[x] + (1.0 - a[x]) * vl / rs;
        }
        out.push(i[1]);
    }
    out
}

#[test]
fn foc_locked_rotor_torque_steps() {
    for t_ref in [5.0, 10.0, 20.0, 30.0, 40.0] {
        let r = run(&locked_rotor(t_ref), 0);
        let iq = channel(&r, "Motor", "iq");
        let (idr, iqr) = (last(&r, "FOC", "id reference"), last(&r, "FOC", "iq reference"));
        let at = |t: f64| {
            iq[r.time.iter().position(|x| (*x - t).abs() < 1e-7).unwrap_or_else(|| panic!("no sample at {t}"))]
        };
        let (e3, e10) = ((at(0.003) / iqr - 1.0).abs(), (at(0.010) / iqr - 1.0).abs());
        let model = reference_iq(idr, iqr, 120);
        let worst =
            r.time.iter().zip(&iq).map(|(t, i)| (i - model[(t / 1e-4).round() as usize]).abs()).fold(0.0, f64::max);
        let cl = channel(&r, "FOC", "current limited").iter().cloned().fold(0.0, f64::max);
        println!(
            "{t_ref} N·m: i_ref ({idr:.5}, {iqr:.5}) A, error {:.4} % at 3 ms, {:.5} % at 10 ms, largest deviation from the sampled-data model {worst:.2e} A, current limited {cl}",
            100.0 * e3,
            100.0 * e10
        );
        // first sample from which the q current stays within 0.5 % of its reference (engine and exact loop)
        let settle =
            |y: &[f64]| (0..y.len()).find(|k| y[*k..].iter().all(|v| (v / iqr - 1.0).abs() < 5e-3)).unwrap_or(y.len());
        let (k_eng, k_mod) = (settle(&iq), settle(&model[..iq.len().min(model.len())]));
        let vmax = 0.95 * 540.0 / 3f64.sqrt();
        let t_min = (0.036 * idr).hypot(0.051 * iqr) / vmax;
        println!("   within 0.5 % from sample {k_eng} (exact loop {k_mod}), volt-second bound {:.3} ms", 1e3 * t_min);
        assert!(k_eng.abs_diff(k_mod) <= 1, "{t_ref} N·m: settles at sample {k_eng}, the exact loop at {k_mod}");
        assert!(
            k_eng as f64 * 1e-4 >= t_min - 1e-4,
            "{t_ref} N·m: within 0.5 % at {} s, before the volt-second bound {t_min} s",
            k_eng as f64 * 1e-4
        );
        if t_ref <= 30.0 {
            assert!(e3 < 5e-3, "{t_ref} N·m: |iq/iq_ref − 1| = {e3} at 3 ms");
        } else {
            assert!(k_eng <= 32, "{t_ref} N·m: within 0.5 % only from {} ms (exact loop 3.1 ms)", k_eng as f64 * 0.1);
        }
        assert!(e10 < 5e-4, "{t_ref} N·m: |iq/iq_ref − 1| = {e10} at 10 ms");
        assert!(worst < 0.01 * iqr, "{t_ref} N·m: deviation from the sampled-data model {worst} A");
        if t_ref > 30.9 {
            // above the current limit: closed-form MTPA point on the i_max = 12 A circle
            let (pp, ld, lq, psif, imax): (f64, f64, f64, f64, f64) = (3.0, 0.036, 0.051, 0.545, 12.0);
            let dl = ld - lq;
            let id_mtpa = 2.0 * dl * imax * imax / (psif + (psif * psif + 8.0 * dl * dl * imax * imax).sqrt());
            let iq_mtpa = (imax * imax - id_mtpa * id_mtpa).sqrt();
            let t_mtpa = 1.5 * pp * (psif * iq_mtpa + dl * id_mtpa * iq_mtpa);
            assert!((idr.hypot(iqr) - imax).abs() < 1e-6, "reference amplitude {} A", idr.hypot(iqr));
            assert!(
                (idr - id_mtpa).abs() < 1e-3 && (iqr - iq_mtpa).abs() < 1e-3,
                "MTPA point at 12 A: ({idr}, {iqr}) vs ({id_mtpa:.4}, {iq_mtpa:.4})"
            );
            assert!(cl == 1.0, "current limited flag {cl}");
            assert!(
                (last(&r, "FOC", "realizable torque") - t_mtpa).abs() < 0.01,
                "realizable torque {} vs MTPA {t_mtpa:.4}",
                last(&r, "FOC", "realizable torque")
            );
            assert!(
                (last(&r, "Motor", "electromagnetic torque") - t_mtpa).abs() < 0.01,
                "torque {} vs MTPA {t_mtpa:.4}",
                last(&r, "Motor", "electromagnetic torque")
            );
        } else {
            assert!(cl == 0.0, "{t_ref} N·m is within the current limit, flag {cl}");
            assert!(
                rel(last(&r, "Motor", "electromagnetic torque"), t_ref) < 5e-4,
                "torque {} vs {t_ref}",
                last(&r, "Motor", "electromagnetic torque")
            );
        }
    }
}
