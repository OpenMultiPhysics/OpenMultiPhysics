//! `FmuSpec::from_project`: which live controls, result channels and case parameters become variables.

use crate::common::StudyKind;
use crate::support::*;
use omp::fmu_export::{FmuOptions, FmuParamKind, FmuSpec};

#[test]
fn interface_of_a_model_lists_controls_channels_and_case_parameters() {
    let project = thermal_plant(50.0, 0.25, 0.0);
    let spec = FmuSpec::from_project(&project, &FmuOptions::default()).unwrap();
    assert_eq!(spec.model_identifier, "RC_plant");
    assert_eq!((spec.dt, spec.t_end), (0.25, 50.0));
    let heater = heater_input(&spec);
    assert_eq!(heater.unit, "W");
    assert_eq!(heater.start, 0.0);
    temperature_output(&spec);
    assert_eq!(spec.params.len(), 1);
    assert_eq!(
        (spec.params[0].name.as_str(), spec.params[0].kind, spec.params[0].start_real, spec.params[0].unit.as_str()),
        ("g", FmuParamKind::Real, 10.0, "W/K")
    );
    spec.check().unwrap();
    // value references are 0..n in the order inputs, outputs, parameters
    let all: Vec<u32> = spec
        .inputs
        .iter()
        .map(|i| i.vr)
        .chain(spec.outputs.iter().map(|o| o.vr))
        .chain(spec.params.iter().map(|p| p.vr))
        .collect();
    assert_eq!(all, (0..all.len() as u32).collect::<Vec<_>>());
}

#[test]
fn options_select_variables_and_unknown_names_are_reported() {
    let project = thermal_plant(50.0, 0.25, 0.0);
    let all = FmuSpec::from_project(&project, &FmuOptions::default()).unwrap();
    let heater = heater_input(&all).name.clone();
    let opts = FmuOptions {
        inputs: Some(vec![heater.clone()]),
        outputs: Some(vec!["plant | TEMPERATURE".into()]),
        params: Some(vec![]),
        ..Default::default()
    };
    let spec = FmuSpec::from_project(&project, &opts).unwrap();
    assert_eq!(spec.inputs.len(), 1);
    assert_eq!(spec.inputs[0].name, heater);
    assert_eq!(spec.outputs.len(), 1, "names are matched without regard to case");
    assert_eq!(spec.outputs[0].name, "Plant | temperature");
    assert!(spec.params.is_empty());
    assert_eq!((spec.inputs[0].vr, spec.outputs[0].vr), (0, 1));

    let bad = FmuOptions { outputs: Some(vec!["Plant | nonsense".into()]), ..Default::default() };
    let e = FmuSpec::from_project(&project, &bad).unwrap_err();
    assert!(
        e.contains("Plant | nonsense") && e.contains("the model has"),
        "the message names the request and what exists: {e}"
    );
    let bad = FmuOptions { params: Some(vec!["nope".into()]), ..Default::default() };
    assert!(FmuSpec::from_project(&project, &bad).unwrap_err().contains("nope"));
}

#[test]
fn a_model_that_is_not_transient_cannot_be_exported() {
    let mut project = thermal_plant(50.0, 0.25, 0.0);
    project.study.kind = StudyKind::Static;
    assert!(FmuSpec::from_project(&project, &FmuOptions::default()).is_err());
}
