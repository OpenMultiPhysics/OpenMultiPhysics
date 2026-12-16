//! Energy conservation of a closed lumped heat network with every kind of path: the change of the stored heat equals
//! the time integral of the sources minus what leaves through the convection, the radiation and the coolant stream.
//!
//! Network: source P(t) = 50 + 30·sin(2π·0.01·t) W → M1 (C1 = 200 J/K, 320 K) – Conduction 0.5 K/W – M2 (C2 = 0.1 kg ·
//! 1000 J/(kg·K) = 100 J/K, 290 K); M1 convects to 295 K (h·A = 15·0.4 = 6 W/K), M2 radiates to 280 K (ε = 0.7, F = 0.8,
//! A = 0.2 m²) and is flushed by a coolant stream (0.05 L/min, ρ = 1000 kg/m³, c_p = 4180 J/(kg·K): ṁ·c_p = 3.48 W/K)
//! from a 290 K inlet to a 290 K drain (two Coolant Flows, the second one follows the first).
//! Backward Euler conserves energy step by step when the nonlinear (T⁴) step is converged, so with the heat-transferred
//! channels (time integrals of the heat flows of the paths) and the source samples (one value per step, dt = out_dt)
//!   C1·ΔT1 + C2·ΔT2 = Σ P_i·dt + E_inlet − E_drain − E_convection − E_radiation
//! (the conduction between the masses is internal; the stream enters and leaves with the enthalpy relative to 0 °C, the
//! constants cancel because both sections carry the same flow). The network iteration stops at a temperature change
//! of 1e-7 K per step, so the imbalance per step is below ≈ 3e-5 J, ≈ 4e-2 J over the 1200 steps of the run; the
//! tolerance is 1e-5 of the energy supplied by the source (≈ 3e4 J, 0.3 J). A sign or area error in any path, a
//! missed stream or a mis-timed source evaluation is of the order of 1e3 … 1e4 J.

use crate::common::*;

#[test]
fn thermal_network_energy_audit() {
    let (c1, c2, dt) = (200.0, 100.0, 0.5);
    let mut b = B::new("audit", "");
    let q = b.add(
        "th_heat_source",
        "Q",
        0.0,
        0.0,
        &[("P", f(FnSpec::Sine { amp: 30.0, freq: 0.01, phase: 0.0, offset: 50.0 }))],
    );
    let m1 = b.add("th_mass", "M1", 150.0, 0.0, &[("c", n(c1)), ("T0", n(320.0))]);
    let kc = b.add("th_conduction", "Kc", 300.0, 0.0, &[("r", n(0.5))]);
    let m2 = b.add(
        "th_mass",
        "M2",
        450.0,
        0.0,
        &[("mode", ch("Mass × specific heat")), ("m", n(0.1)), ("cp", n(1000.0)), ("T0", n(290.0))],
    );
    let cv = b.add(
        "th_convection",
        "Cv",
        150.0,
        120.0,
        &[("h", n(15.0)), ("area", n(0.4)), ("Tf", f(FnSpec::Const { v: 295.0 }))],
    );
    let rd = b.add(
        "th_radiation",
        "Rd",
        450.0,
        120.0,
        &[("emissivity", n(0.7)), ("view", n(0.8)), ("area", n(0.2)), ("Tenv", f(FnSpec::Const { v: 280.0 }))],
    );
    let inlet = b.add("th_temperature", "Inlet", 450.0, -240.0, &[("T", f(FnSpec::Const { v: 290.0 }))]);
    let fin = b.add("th_flow", "Fin", 450.0, -120.0, &[("q", n(0.05)), ("rho", n(1000.0)), ("cp", n(4180.0))]);
    let fout = b.add("th_flow", "Fout", 600.0, 0.0, &[("same_as", Value::Text("Fin".into()))]);
    let drain = b.add("th_temperature", "Drain", 750.0, 0.0, &[("T", f(FnSpec::Const { v: 290.0 }))]);
    b.con(q, "node", m1, "node");
    b.con(kc, "a", m1, "node");
    b.con(kc, "b", m2, "node");
    b.con(cv, "surface", m1, "node");
    b.con(rd, "surface", m2, "node");
    b.con(fin, "in", inlet, "node");
    b.con(fin, "out", m2, "node");
    b.con(fout, "in", m2, "node");
    b.con(fout, "out", drain, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 600.0;
    p.study.dt = dt;
    p.study.out_dt = dt;
    assert!(validation_errors(&p).is_empty(), "{:?}", validation_errors(&p));
    let r = run(&p, 0);
    assert!((r.time[1] - r.time[0] - dt).abs() < 1e-9, "one sample per step is needed");
    let pw = channel(&r, "Q", "heat flow");
    let e_src: f64 = (1..r.time.len()).map(|i| pw[i] * (r.time[i] - r.time[i - 1])).sum();
    let (t1, t2) = (channel(&r, "M1", "temperature"), channel(&r, "M2", "temperature"));
    let stored = c1 * (t1.last().unwrap() - t1[0]) + c2 * (t2.last().unwrap() - t2[0]);
    let e = |c: &str| last(&r, c, "heat transferred");
    let balance = e_src + e("Fin") - e("Fout") - e("Cv") - e("Rd");
    println!(
        "stored {stored:.4} J, source {e_src:.2} J, stream in {:.2} J, out {:.2} J, convection {:.2} J, radiation {:.2} J",
        e("Fin"),
        e("Fout"),
        e("Cv"),
        e("Rd")
    );
    assert!(e_src > 2e4, "source energy {e_src} J");
    assert!((stored - balance).abs() < 1e-5 * e_src, "stored {stored} J vs sources − losses {balance} J");
    // convection and radiation carried heat out of the network (both masses stay above their surroundings)
    assert!(e("Cv") > 0.0 && e("Rd") > 0.0, "convection {} J, radiation {} J", e("Cv"), e("Rd"));
}
