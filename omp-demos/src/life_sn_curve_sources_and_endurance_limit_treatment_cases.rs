#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, CaseParam, FnSpec, Project, StudyKind, Value};

/// S-N curve definitions and the treatment of cycles below the endurance limit in a rainflow fatigue monitor. Basquin law sigma_a = sigma_f' (2N)^b; construction of a curve through two points; the Shigley construction for a steel (f S_u at 10^3 cycles, S_e = S_u/2 at 10^6 cycles, f = 0.9 - 0.00014 (S_u - 483 MPa), Shigley's Mechanical Engineering Design, ch. 6); Haibach slope 2k - 1 below the knee (Haibach, Betriebsfestigkeit; Miner's elementary rule continues the line).
pub fn build() -> Project {
    let mut b = B::new(
        "S-N curve definitions and treatment below the endurance limit (cases)",
        concat!(
            "Two fatigue monitors (Rainflow + S-N) read a sinusoidal stress of 10 Hz over 2 s (20.5 counted cycles, zero mean, 19.5 equivalent cycles in the damage sum). Monitor 300 uses a stress amplitude of 300 MPa and the S-N curve of steel S355 (S_u = 510 MPa) given in three equivalent ways, selected by the cases: 'Basquin (sf, b)' with sigma_f' = 868.7 MPa and b = -0.08448, 'Two points (S1 at N1, S2 at N2)' with 457.07 MPa at 10^3 and 255 MPa at 10^6 cycles, and 'Material (E1 library)' (steel_s355, built with the Shigley construction). Monitor 200 uses the library material and an amplitude of 200 MPa, below the endurance limit S_e = 255 MPa, and the cases set 'Below the endurance limit' to 'Ignore (infinite life)', 'Haibach (slope 2k-1)' and 'Elementary (no limit)'.
",
            "Analytic check: with k = -1/b = 11.837, N = 10^3 (457.07 MPa/300 MPa)^k = 1.4606e5 cycles and damage 19.5/N = 1.3350e-4 for all three definitions (simulated 1.33506e-4 for Basquin and the two points, 1.33505e-4 for the material). For the 200 MPa amplitude: ignored, the damage is 0 (simulated 0); Haibach continues with slope 2k - 1 = 22.674 from the knee, N = 10^6 (255/200)^22.674 = 2.468e8 and damage 7.9016e-8 (simulated 7.9016e-8); elementary Miner continues the Basquin line, N = 10^3 (457.07/200)^k = 1.7738e7 and damage 1.0993e-6 (simulated 1.0993e-6).",
        ),
    );
    b.add(
        "ctl_math",
        "Stress 300",
        60.0,
        100.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("300e6*sin(2*pi*10*t)")),
        ],
    );
    b.add(
        "ctl_math",
        "Stress 200",
        60.0,
        300.0,
        &[
            ("op", ch("CustomExpr")),
            ("expr", txt("200e6*sin(2*pi*10*t)")),
        ],
    );
    b.add(
        "ctl_life_fatigue",
        "Fatigue 300 MPa",
        380.0,
        100.0,
        &[
            ("meas", txt("Stress 300 | out")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("method", ch("Rainflow + S-N (time history)")),
            ("sn_source", Value::Param("src".into())),
            ("sf", n(868682180.5711662)),
            ("b", n(-0.08448154234758225)),
            ("s1", n(457072200.0)),
            ("n1", n(1000.0)),
            ("s2", n(255000000.0)),
            ("n2", n(1000000.0)),
            ("material", txt("steel_s355")),
            ("su", n(510000000.0)),
            ("mean_corr", ch("None")),
        ],
    );
    b.add(
        "ctl_life_fatigue",
        "Fatigue 200 MPa",
        380.0,
        300.0,
        &[
            ("meas", txt("Stress 200 | out")),
            ("scale", n(1.0)),
            ("offset", n(0.0)),
            ("method", ch("Rainflow + S-N (time history)")),
            ("sn_source", ch("Material (E1 library)")),
            ("material", txt("steel_s355")),
            ("below_limit", Value::Param("below".into())),
            ("mean_corr", ch("None")),
        ],
    );
    b.p.cases.cases = vec![Case { name: "Basquin | Ignore".into(), active: true }, Case { name: "Two points | Haibach".into(), active: true }, Case { name: "Material | Elementary".into(), active: true }];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "src".into(), description: String::new(), options: vec!["Basquin (σf', b)".into(), "Two points (S1 at N1, S2 at N2)".into(), "Material (E1 library)".into()], values: vec!["Basquin (σf', b)".into(), "Two points (S1 at N1, S2 at N2)".into(), "Material (E1 library)".into()] },
        ChoiceCaseParam { name: "below".into(), description: String::new(), options: vec!["Ignore (infinite life)".into(), "Haibach (slope 2k-1)".into(), "Elementary (no limit)".into()], values: vec!["Ignore (infinite life)".into(), "Haibach (slope 2k-1)".into(), "Elementary (no limit)".into()] },
    ];
    let s = &mut b.p.study;
s.kind = StudyKind::Transient;
s.gravity = [0.0, 0.0, 0.0];
s.t_end = 2.0;
s.dt = 0.001;
s.out_dt = 0.001;
    b.p
}
