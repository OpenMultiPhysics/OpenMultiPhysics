//! Models and helpers shared by the FMI tests.
#![allow(dead_code)]

use crate::common::*;
use omp::fmu_export::{FmuInput, FmuOutput, FmuParam, FmuParamKind, FmuSpec, SPEC_FORMAT};

/// Lumped thermal plant with a live heater: `Heater | P` [W] heats `Plant` (C = 500 J/K, 300 K) that loses heat to
/// 300 K ambient through the conductance `[g]` (case parameter, 10 W/K). Heater starts at 0 W.
///
/// Step response to a heater power P0: `T(t) = 300 + P0/g (1 - exp(-g t / C))`.
pub fn thermal_plant(t_end: f64, dt: f64, heater_w: f64) -> Project {
    thermal_plant_builder(t_end, dt, heater_w).p
}

/// [`thermal_plant`] as a builder, to add components to.
pub fn thermal_plant_builder(t_end: f64, dt: f64, heater_w: f64) -> B {
    let mut b = B::new("RC plant", "Heater, thermal mass and conductance to ambient");
    let heater = b.add("th_heat_source", "Heater", 100.0, 100.0, &[("P", f(FnSpec::Const { v: heater_w }))]);
    let plant =
        b.add("th_mass", "Plant", 300.0, 100.0, &[("mode", ch("Heat capacity")), ("c", n(500.0)), ("T0", n(300.0))]);
    let loss = b.add(
        "th_conduction",
        "Loss",
        500.0,
        100.0,
        &[("mode", ch("Thermal conductance")), ("g", Value::Param("g".into()))],
    );
    let amb = b.add("th_temperature", "Ambient", 700.0, 100.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(heater, "node", plant, "node");
    b.con(loss, "a", plant, "node");
    b.con(loss, "b", amb, "node");
    b.p.cases.params = vec![omp::model::CaseParam {
        name: "g".into(),
        unit: "W/K".into(),
        description: "conductance to ambient".into(),
        values: vec![10.0],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = t_end;
    s.dt = dt;
    s.out_dt = 1.0;
    s.gravity = [0.0; 3];
    b
}

/// Analytic temperature of [`thermal_plant`] at `t` for heater power `p0` and conductance `g`.
pub fn thermal_analytic(t: f64, p0: f64, g: f64) -> f64 {
    300.0 + p0 / g * (1.0 - (-g * t / 500.0).exp())
}

/// A hand-written interface: two inputs, two outputs, a Real and a String parameter, names that need XML escaping.
pub fn sample_spec() -> FmuSpec {
    let mut s = FmuSpec {
        format: SPEC_FORMAT,
        model_name: "Pump & <Loop>".into(),
        model_identifier: "pump_loop".into(),
        description: "a \"test\" model".into(),
        case: 0,
        dt: 0.01,
        t_end: 5.0,
        inputs: vec![
            FmuInput {
                name: "Heater | P".into(),
                unit: "W".into(),
                start: 0.0,
                min: 0.0,
                max: 1200.0,
                vr: 0,
                description: "P of Heater".into(),
            },
            FmuInput {
                name: "Valve | opening".into(),
                unit: "-".into(),
                start: 0.5,
                min: 0.0,
                max: 1.0,
                vr: 0,
                description: String::new(),
            },
        ],
        outputs: vec![
            FmuOutput {
                name: "Plant | temperature".into(),
                channel: "Plant | temperature".into(),
                unit: "K".into(),
                vr: 0,
                description: String::new(),
            },
            FmuOutput {
                name: "Heater | P".into(),
                channel: "Heater | P".into(),
                unit: "W".into(),
                vr: 0,
                description: String::new(),
            },
        ],
        params: vec![
            FmuParam {
                name: "g".into(),
                case_param: "g".into(),
                kind: FmuParamKind::Real,
                unit: "W/K".into(),
                start_real: 10.0,
                start_str: String::new(),
                options: vec![],
                vr: 0,
                description: String::new(),
            },
            FmuParam {
                name: "fidelity".into(),
                case_param: "fidelity".into(),
                kind: FmuParamKind::String,
                unit: String::new(),
                start_real: 0.0,
                start_str: "default".into(),
                options: vec!["default".into(), "lumped".into()],
                vr: 0,
                description: String::new(),
            },
        ],
    };
    s.assign_references();
    s
}

/// Unique scratch directory of a test.
pub fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("omp_fmi_{}_{}", std::process::id(), name));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The input of the exported thermal plant that sets the heater power.
pub fn heater_input(spec: &FmuSpec) -> &FmuInput {
    spec.inputs
        .iter()
        .find(|i| i.name.starts_with("Heater"))
        .unwrap_or_else(|| panic!("no heater input in {:?}", spec.inputs.iter().map(|i| &i.name).collect::<Vec<_>>()))
}

/// The output of the exported thermal plant that returns the plant temperature.
pub fn temperature_output(spec: &FmuSpec) -> &FmuOutput {
    spec.outputs.iter().find(|o| o.name == "Plant | temperature").unwrap_or_else(|| {
        panic!("no Plant temperature output in {:?}", spec.outputs.iter().map(|o| &o.name).collect::<Vec<_>>())
    })
}
