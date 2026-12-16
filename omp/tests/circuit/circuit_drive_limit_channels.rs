//! Limitation channels of the drive controllers: 'modulation index', 'voltage demand / limit' (max-hold of
//! |v_unlimited|/v_max), 'current limited' and 'voltage limited' (max-hold 0/1 flags) and the FOC's 'realizable torque' /
//! 'id field weakening', appended after the older channels (whose order must not move).
//!
//! * FOC in torque mode at a held 1500 rpm (generic 2.2 kW IPM PMSM: p = 3, R_s = 3.6 Ω, L_d = 36 mH, L_q = 51 mH,
//!   ψ_f = 0.545 Wb, 540 V averaged SVPWM inverter, k_u = 0.95, α_c = 2π·400 rad/s, i_max = 12 A, no field weakening),
//!   30 N·m requested: within the 12 A MTPA limit (30.87 N·m) so 'current limited' stays 0, but the back-EMF
//!   ω_e·ψ_f = 256.8 V leaves too little voltage headroom below v_max = 0.95·V_dc/√3 = 296.18 V, so the current loops
//!   saturate at |v| = v_max for good (modulation index |v|/(V_dc/√3) = 0.95, 'voltage limited' = 1).
//!   Closed-form steady voltage-limited equilibrium with anti-windup back-calculation (I_d = R_s·i_d, I_q = R_s·i_q) and
//!   circular scaling (v_d, v_q) = λ·(v_{d,l}, v_{q,l}), λ = 1 + μ = |v_unlimited|/v_max ≥ 1:
//!     v_{d,l} = R_s·i_d − ω_e·L_q·i_q,  v_{q,l} = R_s·i_q + ω_e·(L_d·i_d + ψ_f),  |(v_{d,l}, v_{q,l})| = v_max,
//!     (k_pd + μ·R_s)·i_d − μ·ω_e·L_q·i_q = k_pd·i_d*,
//!     μ·ω_e·L_d·i_d + (k_pq + μ·R_s)·i_q = k_pq·i_q* − μ·ω_e·ψ_f,
//!   solved uniquely for μ > 0: λ = 4.2213, i_d = 0.3827 A, i_q = 4.2415 A, T_e = 1.5·p·(ψ_f·i_q + (L_d − L_q)·i_d·i_q)
//!   = 10.2928 N·m. Tolerance: 1 % between 'realizable torque' and motor torque; 3 % against the continuous-time dq
//!   equilibrium for ZOH rotating-frame voltage integration over T_s = 100 µs (ω_e·T_s = 0.047 rad).
//! * Modulation index of the FOC at every output: |(v_d, v_q) command|·√3/V_dc (identity, 10⁻⁹).
//! * V/Hz start-up example (600 V link, SVPWM): at 50 Hz the amplitude is 400·√(2/3) = 326.6 V, so the modulation
//!   index and 'voltage demand / limit' (amplitude per linear range V_dc/√3) are both 326.6·√3/600 = 0.9428, flag 0.

use crate::common::*;

/// Closed-form steady voltage-limited equilibrium of the PMSM + FOC current loop under circular voltage
/// scaling (v_d, v_q) = λ·(v_{d,l}, v_{q,l}) and realizable-reference anti-windup (I = R_s·i).
/// Returns `(te_eq, lambda_eq)` for the requested torque `t_req` at mechanical speed `omega_m`.
fn steady_voltage_limited_foc(
    pp: f64,
    rs: f64,
    ld: f64,
    lq: f64,
    psif: f64,
    omega_m: f64,
    vmax: f64,
    alpha_c_rad: f64,
    t_req: f64,
) -> (f64, f64) {
    let we = pp * omega_m;
    let (kpd, kpq) = (alpha_c_rad * ld, alpha_c_rad * lq);
    let torque = |id: f64, iq: f64| 1.5 * pp * (psif * iq + (ld - lq) * id * iq);
    // MTPA current references for t_req: id(iq) = (ψ_f − √(ψ_f² + 4(L_q − L_d)² i_q²)) / (2(L_q − L_d))
    let dq = lq - ld;
    let id_of = |iq: f64| (psif - (psif * psif + 4.0 * dq * dq * iq * iq).sqrt()) / (2.0 * dq);
    let mut iq_r = t_req / (1.5 * pp * psif);
    for _ in 0..30 {
        let f = torque(id_of(iq_r), iq_r) - t_req;
        let e = 1e-6;
        let df = (torque(id_of(iq_r + e), iq_r + e) - torque(id_of(iq_r - e), iq_r - e)) / (2.0 * e);
        iq_r -= f / df;
    }
    let id_r = id_of(iq_r);
    // 2×2 linear equilibrium for (id, iq) as a function of μ = λ − 1 ≥ 0
    let solve_mu = |mu: f64| {
        let (a11, a12) = (kpd + mu * rs, -mu * we * lq);
        let (a21, a22) = (mu * we * ld, kpq + mu * rs);
        let (b1, b2) = (kpd * id_r, kpq * iq_r - mu * we * psif);
        let det = a11 * a22 - a12 * a21;
        let id = (a22 * b1 - a12 * b2) / det;
        let iq = (-a21 * b1 + a11 * b2) / det;
        let vd = rs * id - we * lq * iq;
        let vq = rs * iq + we * (ld * id + psif);
        (id, iq, vd.hypot(vq))
    };
    let (mut lo, mut hi) = (0.0, 20.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if solve_mu(mid).2 > vmax { lo = mid } else { hi = mid }
    }
    let mu = 0.5 * (lo + hi);
    let (id, iq, _) = solve_mu(mu);
    (torque(id, iq), 1.0 + mu)
}

#[test]
fn drive_limit_channels() {
    let mut b = B::new("drive limit channels", "");
    let vdc = b.add("el_vsource", "Vdc", 0.0, 0.0, &[("dc", n(540.0))]);
    let inv = b.add("el_inverter3", "Inverter", 200.0, 0.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let g = b.add("el_ground", "GND", 0.0, 200.0, &[]);
    let w = 1500.0 * std::f64::consts::PI / 30.0;
    let m = b.add("el_pmsm", "Motor", 400.0, 0.0, &[("j", n(1e9)), ("b", n(0.0)), ("w0", n(w))]);
    let foc = b.add(
        "el_foc",
        "FOC",
        300.0,
        -100.0,
        &[("mode", ch("Torque")), ("ref", f(FnSpec::Const { v: 30.0 })), ("alpha_c", n(400.0)), ("i_max", n(12.0))],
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
    p.study.t_end = 0.1;
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-3;
    p.study.circuit.step = 1e-5;
    let r = run(&p, 0);
    // channel order: the eight older FOC channels first, the limitation channels appended
    let names: Vec<&str> = r.channels.iter().filter(|c| c.comp == "FOC").map(|c| c.name.as_str()).collect();
    let want = [
        "speed reference",
        "torque reference",
        "id reference",
        "iq reference",
        "id",
        "iq",
        "vd command",
        "vq command",
        "modulation index",
        "voltage demand / limit",
        "current limited",
        "realizable torque",
        "id field weakening",
        "voltage limited",
    ];
    assert_eq!(names, want, "FOC channels");
    // modulation index = |v|·√3/V_dc at every output
    let (vd, vq, mi) =
        (channel(&r, "FOC", "vd command"), channel(&r, "FOC", "vq command"), channel(&r, "FOC", "modulation index"));
    for k in 0..r.time.len() {
        assert!(
            (mi[k] - vd[k].hypot(vq[k]) * 3f64.sqrt() / 540.0).abs() < 1e-9,
            "t = {}: modulation index {} vs |v| {}",
            r.time[k],
            mi[k],
            vd[k].hypot(vq[k])
        );
    }
    // steady voltage limitation: independent closed-form dq voltage-balance equilibrium
    let vmax = 0.95 * 540.0 / 3f64.sqrt();
    let (te_eq, lambda_eq) =
        steady_voltage_limited_foc(3.0, 3.6, 0.036, 0.051, 0.545, w, vmax, 2.0 * std::f64::consts::PI * 400.0, 30.0);
    let (vl, vf, cl) = (
        last(&r, "FOC", "voltage demand / limit"),
        last(&r, "FOC", "voltage limited"),
        last(&r, "FOC", "current limited"),
    );
    let (t_real, te, t_req) = (
        last(&r, "FOC", "realizable torque"),
        last(&r, "Motor", "electromagnetic torque"),
        last(&r, "FOC", "torque reference"),
    );
    println!(
        "modulation index {}, voltage demand / limit {vl} (eq {lambda_eq:.4}), flag {vf}, current limited {cl}, realizable torque {t_real}, motor torque {te} (eq {te_eq:.4}), requested {t_req}",
        mi.last().unwrap()
    );
    assert!((mi.last().unwrap() - 0.95).abs() < 1e-9, "modulation index at the voltage limit {}", mi.last().unwrap());
    assert!(
        rel(vl, lambda_eq) < 0.05 && vf == 1.0,
        "voltage demand / limit {vl} vs analytic {lambda_eq}, voltage limited flag {vf}"
    );
    assert!(cl == 0.0, "current limited {cl}");
    assert!(t_req == 30.0, "requested torque {t_req}");
    assert!(rel(t_real, te) < 0.01, "realizable torque {t_real} vs motor torque {te}");
    assert!(rel(te, te_eq) < 0.03, "voltage-limited torque {te} vs analytic dq equilibrium {te_eq} N·m");
    let share = r
        .metrics
        .iter()
        .find(|m| m.0 == "FOC" && m.1 == "voltage-limited share of the run")
        .map(|m| m.2)
        .expect("metric");
    assert!(share > 99.0, "voltage-limited share {share} %");
    assert!(r.log.iter().any(|l| l.contains("FOC: voltage limited for")), "no run-log note on the limited drive");
    // V/Hz: modulation index and voltage limit ratio at 50 Hz
    let mut p = demo_id("el_induction_vhz");
    p.study.t_end = 1.2;
    let r = run(&p, 0);
    let names: Vec<&str> = r.channels.iter().filter(|c| c.comp == "VHz").map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        ["stator frequency", "voltage amplitude", "modulation index", "voltage demand / limit", "voltage limited"],
        "V/Hz channels"
    );
    let expect = 400.0 * (2.0f64 / 3.0).sqrt() * 3f64.sqrt() / 600.0;
    let (mi, vl, vf) = (
        last(&r, "VHz", "modulation index"),
        last(&r, "VHz", "voltage demand / limit"),
        last(&r, "VHz", "voltage limited"),
    );
    assert!(
        (mi - expect).abs() < 1e-6 && (vl - expect).abs() < 1e-6 && vf == 0.0,
        "V/Hz modulation index {mi}, voltage demand / limit {vl} vs {expect}, flag {vf}"
    );
}
