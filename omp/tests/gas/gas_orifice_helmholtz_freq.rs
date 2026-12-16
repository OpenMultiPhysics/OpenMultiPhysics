//! Frequency-domain (plane-wave) acoustics of a Helmholtz resonator made of a gas volume and a thin orifice to
//! the open air: the compliance V/(ρc²) and the inertance ρ·l_eff/A of the aperture resonate at
//! f = c/(2π)·√(A/(V·l_eff)), with the end corrections of a thin circular aperture l_eff = 2·0.85·r.
//! A quarter-wave tube closed at the driven end and radiating from an unflanged open end resonates at
//! f₁ = c/(4·(L + 0.6133·a)) (Levine–Schwinger end correction).

use crate::common::*;

fn peak(r: &CaseResult, comp: &str, name: &str) -> f64 {
    let s =
        r.spectra.iter().find(|s| s.comp == comp && s.name == name).unwrap_or_else(|| panic!("spectrum {comp}:{name}"));
    s.freq.iter().zip(&s.data).fold((0.0, f64::MIN), |a, (f, v)| if *v > a.1 { (*f, *v) } else { a }).0
}

fn sound(t: f64) -> f64 {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap()).sound(t)
}

#[test]
fn orifice_resonator_and_open_tube_resonances() {
    // ---- volume + thin orifice
    let (v, d) = (1e-3, 0.01);
    let mut b = B::new("orifice resonator", "");
    let src = b.add("gas_source", "Source", 0.0, 0.0, &[("q_amp", n(1e-5))]);
    let cav = b.add("gas_volume", "Cavity", 200.0, 0.0, &[("v", n(v)), ("T0", n(300.0))]);
    let ori = b.add("gas_orifice", "Orifice", 400.0, 0.0, &[("d", n(d)), ("cd", n(1.0))]);
    let amb = b.add("gas_ambient", "Air", 600.0, 0.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(src, "node", cav, "a");
    b.con(cav, "b", ori, "a");
    b.con(ori, "b", amb, "node");
    b.add("gas_setup", "GasSetup", 0.0, 200.0, &[("T_amb", n(300.0))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    (s.f_min, s.f_max, s.n_freq, s.freq_log) = (80.0, 300.0, 1101, false);
    let r = run(&b.p, 0);
    let c = sound(300.0);
    let a = std::f64::consts::PI * 0.25 * d * d;
    let f0 = c / (2.0 * std::f64::consts::PI) * (a / (v * 0.85 * d)).sqrt();
    let fp = peak(&r, "Cavity", "pressure amplitude");
    assert!(rel(fp, f0) < 0.02, "resonator peak at {fp} Hz vs {f0} Hz (l_eff = 0.85·d)");

    // ---- closed–open tube
    let (l, dp) = (1.0, 0.05);
    let mut b = B::new("open tube", "");
    let src = b.add("gas_source", "Source", 0.0, 0.0, &[("q_amp", n(1e-5))]);
    let pipe = b.add(
        "gas_pipe",
        "Tube",
        200.0,
        0.0,
        &[
            ("length", n(l)),
            ("d_a", n(dp)),
            ("d_b", n(dp)),
            ("ncells", i(50)),
            ("T0", n(300.0)),
            ("losses", Value::Bool(false)),
        ],
    );
    let amb = b.add(
        "gas_ambient",
        "Air",
        400.0,
        0.0,
        &[("T", f(FnSpec::Const { v: 300.0 })), ("term", ch("Open end (unflanged)"))],
    );
    b.con(src, "node", pipe, "a");
    b.con(pipe, "b", amb, "node");
    b.add("gas_setup", "GasSetup", 0.0, 200.0, &[("T_amb", n(300.0))]);
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.gravity = [0.0; 3];
    (s.f_min, s.f_max, s.n_freq, s.freq_log) = (70.0, 100.0, 601, false);
    let r = run(&b.p, 0);
    let f1 = c / (4.0 * (l + 0.6133 * 0.5 * dp));
    let fp = peak(&r, "Tube", "pressure a amplitude");
    assert!(rel(fp, f1) < 0.005, "open tube peak at {fp} Hz vs c/(4(L + 0.6133a)) = {f1} Hz");
}
