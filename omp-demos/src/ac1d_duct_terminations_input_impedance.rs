#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// A 1 m, 40 mm tube with the end condition as case parameter: anechoic, flanged and unflanged open end (Levine-Schwinger radiation), rigid wall, pressure release and a prescribed impedance.
pub fn build() -> Project {
    let mut b = B::new(
        "Duct terminations - input impedance of a 1 m tube with six end conditions (end corrections, closed, open, impedance)",
        "A 1 m long, 40 mm diameter air duct at 20 °C (c = 343.2 m/s, ρ = 1.204 kg/m³) is driven at one end and terminated by one of six boundary conditions (case parameter): anechoic, flanged open end, unflanged open end (Levine-Schwinger radiation impedance), closed (rigid wall), pressure release and a prescribed normalised impedance ζ = 2. Frequency study 20-400 Hz. Checks with the characteristic impedance Z0 = ρc/S = 413.3 / 1.2566e-3 m² = 3.289e5 Pa·s/m³: (1) anechoic termination: the input impedance is flat and equal to Z0 (3.28883e5); (2) closed: Z_in = -j·Z0·cot(kL), so |Z_in| has its poles at kL = nπ, i.e. at f = n·c/(2L) = 171.6 Hz (|Z| = 4.7e7 at the 172 Hz grid line, the finite value from the damping of the model); (3) pressure release: Z_in = j·Z0·tan(kL) is nearly zero at 171.6 Hz (2.3e3) and peaks at the quarter-wave 85.8 Hz; (4) open ends: the radiated field adds the end correction ΔL = 0.8216·a (flanged) or 0.6133·a (unflanged, Levine and Schwinger 1948) with a = 20 mm, so the first quarter-wave peak of |Z_in| falls at c/(4(L + ΔL)) = 84.4 Hz (flanged), 84.8 Hz (unflanged), below the 85.8 Hz of the ideal pressure-release end. Transmission loss and insertion loss of the uniform tube are zero (0 dB) in every case; noise reduction depends on the end.",
    );
    let c1 = b.add("duct_source", "Source", 118.0, 110.0, &[("T", n(293.15))]);
    let c2 = b.add("duct_pipe", "Tube", 290.0, 110.0, &[("d", n(0.04)), ("len", n(1.0))]);
    let c3 = b.add("duct_end", "Termination", 462.0, 110.0, &[("end", Value::Param("termn".into())), ("zeta_re", n(2.0)), ("zeta_im", n(0.0))]);
    b.con(c1, "out", c2, "in");
    b.con(c2, "out", c3, "in");
    b.p.cases.cases = ["Anechoic", "Flanged open end", "Unflanged open end", "Closed", "Pressure release", "Impedance zeta = 2"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "termn".into(),
        description: "".into(),
        options: vec!["Anechoic", "Flanged open end", "Unflanged open end (Levine-Schwinger)", "Closed", "Pressure release", "Impedance (zeta = Z S / rho c)"].into_iter().map(String::from).collect(),
        values: vec!["Anechoic", "Flanged open end", "Unflanged open end (Levine-Schwinger)", "Closed", "Pressure release", "Impedance (zeta = Z S / rho c)"].into_iter().map(String::from).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 20.0;
    s.f_max = 400.0;
    s.n_freq = 381;
    s.freq_log = false;
    s.gravity = [0.0; 3];
    b.p
}
