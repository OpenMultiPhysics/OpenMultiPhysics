#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// An expansion chamber built from two zero-length duct transitions and a 0.4 m, 80 mm pipe between 40 mm ducts; four source impedances show that the transmission loss belongs to the muffler and the insertion loss to the source.
pub fn build() -> Project {
    let mut b = B::new(
        "Expansion chamber from two area transitions - transmission loss against source impedance",
        "A 40 mm duct expands abruptly into an 80 mm, 0.4 m chamber and contracts again (two zero-length area transitions with the plane-wave pressure and flow continuity conditions) into a 40 mm outlet ending anechoically. The source is a case parameter: matched (anechoic), constant pressure (Z_s = 0), constant velocity (Z_s → ∞) and a prescribed impedance ζ = 2. Frequency study 20-800 Hz. Checks (Munjal 1987, Acoustics of Ducts and Mufflers, eq. 4.6): the transmission loss of a single expansion chamber is TL = 10·log10(1 + ¼·(m - 1/m)²·sin²(kL)) with the area ratio m = S2/S1 = 4. Its maxima, 10·log10(1 + ¼·(4 - 0.25)²) = 6.547 dB, occur at kL = (2n - 1)π/2, i.e. 214.5 Hz and 643.6 Hz for L = 0.4 m (the model gives 6.547145 dB), and TL = 0 at 429 Hz and 858 Hz (kL = nπ). The transmission loss is the same in all four cases (it does not depend on the source: mean TL 4.20 dB over the band), while the insertion loss of the muffler does: with the matched source (and the anechoic outlet) it equals TL (mean 4.20 dB); the constant pressure, constant velocity and impedance sources give mean insertion losses of 4.05, 4.43 and 4.26 dB, since the muffler's reflections return to a non-matched source and the source impedance changes the power delivered.",
    );
    let c1 = b.add("duct_source", "Source", 118.0, 110.0, &[("T", n(293.15)), ("source", Value::Param("src".into())), ("zs_re", n(2.0)), ("zs_im", n(0.0))]);
    let c2 = b.add("duct_pipe", "Inlet", 290.0, 110.0, &[("d", n(0.04)), ("len", n(0.5))]);
    let c3 = b.add("duct_transition", "Expansion", 462.0, 110.0, &[("d1", n(0.04)), ("d2", n(0.08)), ("len", n(0.0))]);
    let c4 = b.add("duct_pipe", "Chamber", 634.0, 110.0, &[("d", n(0.08)), ("len", n(0.4))]);
    let c5 = b.add("duct_transition", "Contraction", 806.0, 110.0, &[("d1", n(0.08)), ("d2", n(0.04)), ("len", n(0.0))]);
    let c6 = b.add("duct_pipe", "Outlet", 978.0, 110.0, &[("d", n(0.04)), ("len", n(0.5))]);
    let c7 = b.add("duct_end", "Termination", 1150.0, 110.0, &[("end", ch("Anechoic"))]);
    b.con(c1, "out", c2, "in");
    b.con(c2, "out", c3, "in");
    b.con(c3, "out", c4, "in");
    b.con(c4, "out", c5, "in");
    b.con(c5, "out", c6, "in");
    b.con(c6, "out", c7, "in");
    b.p.cases.cases = ["Anechoic source", "Constant pressure", "Constant velocity", "Impedance zeta = 2"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "src".into(),
        description: "".into(),
        options: vec!["Anechoic (matched)", "Constant pressure (Zs = 0)", "Constant velocity (Zs -> infinity)", "Impedance (Zs = zeta rho c / S)"].into_iter().map(String::from).collect(),
        values: vec!["Anechoic (matched)", "Constant pressure (Zs = 0)", "Constant velocity (Zs -> infinity)", "Impedance (Zs = zeta rho c / S)"].into_iter().map(String::from).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Frequency;
    s.f_min = 20.0;
    s.f_max = 800.0;
    s.n_freq = 781;
    s.freq_log = false;
    s.gravity = [0.0; 3];
    b.p
}
