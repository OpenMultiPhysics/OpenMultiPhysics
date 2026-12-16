//! End-to-end R-454B (zeotropic R-32/R-1234yf blend) cycle on the mixture refrigerant table: Static study,
//! quasi-steady solver. First-law closure of the loop and of the secondary streams, the reported evaporating
//! and condensing temperatures as the dew points (and the new bubble-point channels as the bubble points) of
//! the mixture model at the loop pressures, the condenser subcooling closure measured below the bubble point,
//! the evaporator inlet inside the glide (between the bubble and dew points of the suction pressure, at the
//! temperature of the mixture model's p–h equilibrium), the positive-displacement mass flow and the COP
//! recomputed from the cycle states with the direct mixture model.
//!
//! Tolerances: the table interpolation is ≤ 0.035 K in single-phase T, ≤ 8e-4 in v and ≤ 1.2e-2 K on the
//! glide (fluids_blend_tables_match_mixture), so 0.5 % on mass flow, power and COP as for the pure fluids and
//! 0.03 K on the saturation temperatures.

use crate::common::*;
use omp::fluids::blend;

#[test]
fn r454b_cycle_shows_glide_and_closes_the_energy_balance() {
    let label = "R-454B (R-32/R-1234yf blend)";
    let (eta_is, disp, rpm) = (0.7, 20.0, 3000.0);
    let (c_cond, c_evap) = (0.15 * 4180.0, 0.3 * 4180.0);
    let mut b = B::new("R-454B cycle", "");
    let comp = b.add(
        "ref_compressor",
        "Compressor",
        0.0,
        0.0,
        &[
            ("fluid", ch(label)),
            ("disp", n(disp)),
            ("eta_is", n(eta_is)),
            ("f_loss", n(0.0)),
            ("eta_motor", n(1.0)),
            ("subcool", n(3.0)),
            ("rpm", f(FnSpec::Const { v: rpm })),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "Condenser",
        200.0,
        0.0,
        &[
            ("ua", n(1500.0)),
            ("flow", n(0.15)),
            ("cp", n(4180.0)),
            ("arrangement", ch("Counter flow")),
            ("T_in", f(FnSpec::Const { v: 303.15 })),
        ],
    );
    let valve = b.add(
        "ref_valve",
        "Valve",
        400.0,
        0.0,
        &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))],
    );
    let evap = b.add(
        "ref_evaporator",
        "Evaporator",
        200.0,
        200.0,
        &[
            ("ua", n(1200.0)),
            ("flow", n(0.3)),
            ("cp", n(4180.0)),
            ("arrangement", ch("Counter flow")),
            ("T_in", f(FnSpec::Const { v: 281.15 })),
        ],
    );
    b.con(comp, "out", cond, "in");
    b.con(cond, "out", valve, "in");
    b.con(valve, "out", evap, "in");
    b.con(evap, "out", comp, "in");
    b.p.study.kind = StudyKind::Static;
    b.p.study.gravity = [0.0; 3];
    let r = run(&b.p, 0);
    let c = |n: &str| last(&r, "Compressor", n);
    let (qc, qh, pw, md) = (c("cooling capacity"), c("heating capacity"), c("shaft power"), c("mass flow"));
    assert!(qc > 1000.0 && md > 1e-3, "the cycle runs: cooling {qc} W, ṁ {md} kg/s");
    assert!(rel(qh, qc + pw) < 1e-4, "Q_cond {qh} W vs Q_evap + P {} W", qc + pw);
    let qcond = last(&r, "Condenser", "heat rejected");
    let dt_cond =
        last(&r, "Condenser", "secondary outlet temperature") - last(&r, "Condenser", "secondary inlet temperature");
    assert!(rel(qcond, c_cond * dt_cond) < 1e-3, "condenser water {} W vs {qcond} W", c_cond * dt_cond);
    let qevap = last(&r, "Evaporator", "heat absorbed");
    let dt_evap =
        last(&r, "Evaporator", "secondary inlet temperature") - last(&r, "Evaporator", "secondary outlet temperature");
    assert!(rel(qevap, c_evap * dt_evap) < 1e-3, "evaporator water {} W vs {qevap} W", c_evap * dt_evap);

    let m = blend("R454B").unwrap();
    let (ps, pd, ts) = (c("suction pressure"), c("discharge pressure"), c("suction temperature"));
    // saturation temperatures: dew points, plus the bubble points of the blend-only channels
    let ((bl, dl), (bh, dh)) = (m.bubble_dew(ps, None).unwrap(), m.bubble_dew(pd, None).unwrap());
    let (te, tk, tel, tkl) = (
        c("evaporating temperature"),
        c("condensing temperature"),
        c("evaporating bubble temperature"),
        c("condensing bubble temperature"),
    );
    assert!(
        (te - dl.t).abs() < 0.03 && (tk - dh.t).abs() < 0.03,
        "T_evap {te} vs dew {}, T_cond {tk} vs dew {}",
        dl.t,
        dh.t
    );
    assert!(
        (tel - bl.t).abs() < 0.03 && (tkl - bh.t).abs() < 0.03,
        "bubble points {tel} vs {}, {tkl} vs {}",
        bl.t,
        bh.t
    );
    assert!(
        te - tel > 1.2 && te - tel < 1.6 && tk - tkl > 1.2 && tk - tkl < 1.6,
        "R-454B glide {} K evaporating, {} K condensing",
        te - tel,
        tk - tkl
    );
    assert!((c("suction superheat") - 5.0).abs() < 0.05, "superheat above the dew point {}", c("suction superheat"));
    // the subcooling closure is measured below the bubble point
    let t3 = last(&r, "Valve", "inlet temperature");
    assert!(
        (last(&r, "Valve", "inlet subcooling") - 3.0).abs() < 0.05 && (bh.t - 3.0 - t3).abs() < 0.06,
        "valve inlet {t3} K, bubble point {} K",
        bh.t
    );
    // states by the direct mixture model
    let s1 = m.pt(ps, ts, false, None).unwrap();
    let eta_v = 0.95 * (1.0 - 0.04 * ((pd / ps).powf(1.0 / 1.1) - 1.0));
    let md_th = eta_v * s1.rho * disp * 1e-6 * rpm / 60.0;
    assert!(rel(md, md_th) < 0.005, "ṁ {md} vs η_v·ρ·V_d·n {md_th} kg/s");
    // isentropic discharge: bisection on T of the superheated vapor at the discharge pressure
    let (mut lo, mut hi) = (dh.t, 500.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if m.pt(pd, mid, false, None).unwrap().s > s1.s {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let h2s = m.pt(pd, 0.5 * (lo + hi), false, None).unwrap().h;
    assert!(
        rel(pw, md * (h2s - s1.h) / eta_is) < 0.005,
        "shaft power {pw} vs ṁ(h2s − h1)/η_is {} W",
        md * (h2s - s1.h) / eta_is
    );
    let h3 = m.pt(pd, t3, true, None).unwrap().h;
    let cop_hand = (s1.h - h3) * eta_is / (h2s - s1.h);
    assert!(rel(c("COP cooling"), cop_hand) < 0.005, "COP {} vs hand calculation {cop_hand}", c("COP cooling"));
    // evaporator inlet: the isenthalpic expansion ends inside the glide, at the equilibrium temperature of the
    // molar vapor fraction whose enthalpy is h3 (bisection on β)
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if m.flash_p_beta(ps, mid, None).unwrap().h > h3 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let t4 = m.flash_p_beta(ps, 0.5 * (lo + hi), None).unwrap().t;
    let t4_tab = last(&r, "Valve", "outlet temperature");
    assert!(t4_tab > tel && t4_tab < te, "evaporator inlet {t4_tab} K inside the glide [{tel}, {te}] K");
    assert!((t4_tab - t4).abs() < 0.03, "evaporator inlet {t4_tab} K vs mixture model {t4} K");
    assert!(te < 281.15 && tk > 303.15, "temperatures {te} K, {tk} K between the secondary streams");
}
