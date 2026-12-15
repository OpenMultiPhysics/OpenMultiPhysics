#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Thermal cycling of a solder joint: the Coffin-Manson, Norris-Landzberg and custom life presets of the Solder / Die-Attach Fatigue monitor (cases).
pub fn build() -> Project {
    let mut b = B::new(
        "Solder joint thermal cycling life - Coffin-Manson, Norris-Landzberg and custom constants (cases)",
        "A solder joint (modelled as a 1 J/K thermal mass, 10 W/K from the chamber so that it follows the chamber with a time constant of 0.1 s) is cycled by a temperature chamber between 20 °C and 100 °C in a triangular wave of 2 h period (12 cycles/day), 6 cycles over 12 h. A Solder / Die-Attach Fatigue monitor rainflow-counts the history (6 cycles of 79.998 K, Tmax = 373.15 K) and the cases switch its preset: 'Coffin-Manson (ΔT only)', 'SnPb eutectic (Norris-Landzberg)', 'SAC305 (Pan et al.)' and 'Custom (n, m, Ea/k)' (n = 2.2, m = 0.25, Ea/k = 1900 K). The reference test is N_ref = 3000 cycles to failure at ΔT_ref = 165 K (-40 to 125 °C), f_ref = 24 cycles/day, Tmax_ref = 398.15 K. Analytic check (Coffin 1954 / Manson 1953 for the ΔT term, Norris and Landzberg 1969 for the frequency and peak temperature terms): N = N_ref (ΔT_ref/ΔT)^n (f/f_ref)^m exp[Ea/k (1/Tmax - 1/Tmax_ref)], with ΔT_ref/ΔT = 2.0626, f/f_ref = 0.5 and exp[...] = exp(Ea/k × 1.683e-4 1/K). Coffin-Manson alone (n = 2, m = 0, Ea = 0): N = 3000 × 2.0626² = 12762 (simulated 12762.4); SnPb (n = 1.9, m = 1/3, Ea/k = 1414 K): 3000 × 3.957 × 0.7937 × 1.2687 = 11953 (simulated 11953.5); SAC305 (n = 2.65, m = 0.136, Ea/k = 2185 K): 26856 (simulated 26856.6); custom: 17077 (simulated 17077.4). The damage of the run is 6/N (4.70e-4, 5.02e-4, 2.23e-4 and 3.51e-4) and the life 12 h/damage (25526 h, 23908 h, 53717 h and 34157 h = 2.9 to 6.1 years of this duty). Look at the metrics 'Solder life | cycles to failure at the largest swing', damage, life and cycles counted.",
    );
    let chamber = b.add(
        "th_temperature",
        "Chamber",
        60.0,
        100.0,
        &[(
            "T",
            f(FnSpec::Table {
                pts: vec![
                    [0.0, 293.15],
                    [3600.0, 373.15],
                    [7200.0, 293.15],
                    [10800.0, 373.15],
                    [14400.0, 293.15],
                    [18000.0, 373.15],
                    [21600.0, 293.15],
                    [25200.0, 373.15],
                    [28800.0, 293.15],
                    [32400.0, 373.15],
                    [36000.0, 293.15],
                    [39600.0, 373.15],
                    [43200.0, 293.15],
                ],
            }),
        )],
    );
    let path = b.add(
        "th_conduction",
        "Path",
        220.0,
        100.0,
        &[("mode", ch("Thermal conductance")), ("g", n(10.0))],
    );
    let joint = b.add(
        "th_mass",
        "Joint",
        380.0,
        100.0,
        &[("c", n(1.0)), ("T0", n(293.15))],
    );
    b.add(
        "ctl_life_solder",
        "Solder life",
        560.0,
        100.0,
        &[
            ("meas", txt("Joint | temperature")),
            ("preset", Value::Param("preset".into())),
            ("n_exp", Value::Param("nexp".into())),
            ("f_exp", n(0.25)),
            ("ea_k", n(1900.0)),
            ("n_ref", n(3000.0)),
            ("dt_ref", n(165.0)),
            ("f_ref", n(24.0)),
            ("tmax_ref", n(398.15)),
            ("gate", n(5.0)),
            ("cycles_per_day", n(12.0)),
        ],
    );
    b.con(chamber, "node", path, "a");
    b.con(path, "b", joint, "node");
    b.p.cases.cases = ["Coffin-Manson", "SnPb", "SAC305", "Custom"]
        .iter()
        .map(|c| Case {
            name: c.to_string(),
            active: true,
        })
        .collect();
    b.p.cases.params = vec![CaseParam {
        name: "nexp".into(),
        unit: "-".into(),
        description: "Coffin-Manson exponent n of the Coffin-Manson and Custom cases".into(),
        values: vec![2.0, 2.2, 2.2, 2.2],
    }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "preset".into(),
        description: String::new(),
        options: vec![
            "Coffin-Manson (ΔT only)".into(),
            "SnPb eutectic (Norris-Landzberg)".into(),
            "SAC305 (Pan et al.)".into(),
            "Custom (n, m, Ea/k)".into(),
        ],
        values: vec![
            "Coffin-Manson (ΔT only)".into(),
            "SnPb eutectic (Norris-Landzberg)".into(),
            "SAC305 (Pan et al.)".into(),
            "Custom (n, m, Ea/k)".into(),
        ],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 43200.0;
    s.dt = 60.0;
    s.out_dt = 60.0;
    s.gravity = [0.0; 3];
    b.p
}
