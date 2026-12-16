//! End-to-end R-290 (propane) cycle on the Helmholtz-EOS refrigerant table (no Cantera needed): Static
//! study, quasi-steady solver. First-law closure of the loop Q_cond = Q_evap + P_shaft, the secondary
//! streams Q = ṁ·c_p·ΔT, the positive-displacement flow ṁ = η_v·ρ_suction·V_d·n, the COP recomputed by hand
//! from the cycle states with the direct EOS (not the table), and the Carnot bound.

use crate::common::*;
use omp::fluids::pure_fluid;

#[test]
fn r290_cycle_closes_the_energy_balance() {
    let label = "R-290 (propane)";
    let (eta_is, disp, rpm) = (0.7, 10.0, 3000.0);
    let (c_cond, c_evap) = (0.25 * 1006.0, 0.15 * 1006.0);
    let mut b = B::new("R-290 cycle", "");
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
        &[("ua", n(120.0)), ("flow", n(0.25)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 308.15 }))],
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
        &[("ua", n(150.0)), ("flow", n(0.15)), ("cp", n(1006.0)), ("T_in", f(FnSpec::Const { v: 300.0 }))],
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
    assert!(qc > 500.0 && md > 1e-3, "the cycle runs: cooling {qc} W, ṁ {md} kg/s");
    // first law of the loop (Newton residual of the cycle solver)
    assert!(rel(qh, qc + pw) < 1e-4, "Q_cond {qh} W vs Q_evap + P {} W", qc + pw);
    let qcond = last(&r, "Condenser", "heat rejected");
    let dt_cond =
        last(&r, "Condenser", "secondary outlet temperature") - last(&r, "Condenser", "secondary inlet temperature");
    assert!(rel(qcond, c_cond * dt_cond) < 1e-3, "condenser air {} W vs {qcond} W", c_cond * dt_cond);
    let qevap = last(&r, "Evaporator", "heat absorbed");
    let dt_evap =
        last(&r, "Evaporator", "secondary inlet temperature") - last(&r, "Evaporator", "secondary outlet temperature");
    assert!(rel(qevap, c_evap * dt_evap) < 1e-3, "evaporator air {} W vs {qevap} W", c_evap * dt_evap);
    // states by the direct equation of state: the table interpolation (≤ 0.04 K equivalent in h, ≤ 4e-4 in
    // v below 0.8 p_c) bounds the differences to a few 1e-4, so 0.5 % as for the Cantera tables
    let f = pure_fluid("R290").unwrap();
    let (ps, pd, ts) = (c("suction pressure"), c("discharge pressure"), c("suction temperature"));
    let s1 = f.pt(ps, ts).unwrap();
    let eta_v = 0.95 * (1.0 - 0.04 * ((pd / ps).powf(1.0 / 1.1) - 1.0));
    let md_th = eta_v * s1.rho * disp * 1e-6 * rpm / 60.0;
    assert!(rel(md, md_th) < 0.005, "ṁ {md} vs η_v·ρ·V_d·n {md_th} kg/s");
    let h2s = f.ps(pd, s1.s).unwrap().h;
    assert!(
        rel(pw, md * (h2s - s1.h) / eta_is) < 0.005,
        "shaft power {pw} vs ṁ(h2s − h1)/η_is {} W",
        md * (h2s - s1.h) / eta_is
    );
    // saturation temperatures reported by the loop are those of the EOS at the loop pressures
    let (te, tk) = (c("evaporating temperature"), c("condensing temperature"));
    assert!(
        (te - f.sat_p(ps).unwrap().t).abs() < 0.01 && (tk - f.sat_p(pd).unwrap().t).abs() < 0.01,
        "T_evap {te}, T_cond {tk}"
    );
    assert!((c("suction superheat") - 5.0).abs() < 0.05, "superheat {}", c("suction superheat"));
    let t3 = last(&r, "Valve", "inlet temperature");
    let h3 = f.pt(pd, t3).unwrap().h;
    let cop_hand = (s1.h - h3) * eta_is / (h2s - s1.h);
    let cop = c("COP cooling");
    assert!(rel(cop, cop_hand) < 0.005, "COP {cop} vs hand calculation {cop_hand}");
    assert!(te < 300.0 && tk > 308.15, "temperatures {te} K, {tk} K between the secondary streams");
    assert!(cop < te / (tk - te), "COP {cop} above Carnot {}", te / (tk - te));
}
