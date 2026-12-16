//! The FMI 3.0 `modelDescription.xml`: `instantiationToken`, `Float64` variables, `<Start value>` of Strings,
//! `<Output valueReference>` in the model structure and the Co-Simulation attributes of FMI 3.

use crate::support::sample_spec;
use omp::fmu_export::{FmiVersion, model_description_xml};
use omp::fmu_import::{FmuVarType, ModelDescription};
use std::collections::BTreeSet;

#[test]
fn fmi3_model_description_uses_float64_start_children_and_output_references() {
    let spec = sample_spec();
    let xml = model_description_xml(&spec, FmiVersion::V3, "token-42", "tester", "2026-01-01T00:00:00Z");
    let doc = roxmltree::Document::parse(&xml).expect("well-formed XML");
    let root = doc.root_element();
    assert_eq!(root.attribute("fmiVersion"), Some("3.0"));
    assert_eq!(root.attribute("instantiationToken"), Some("token-42"));
    assert!(root.attribute("guid").is_none(), "FMI 3 has no guid");

    let cs = root.children().find(|n| n.has_tag_name("CoSimulation")).unwrap();
    assert_eq!(cs.attribute("modelIdentifier"), Some("pump_loop"));
    assert_eq!(cs.attribute("fixedInternalStepSize").and_then(|v| v.parse::<f64>().ok()), Some(0.01));
    assert_eq!(cs.attribute("hasEventMode"), Some("false"));

    let mv = root.children().find(|n| n.has_tag_name("ModelVariables")).unwrap();
    assert!(mv.children().all(|n| !n.has_tag_name("ScalarVariable")), "FMI 3 variables are typed elements");
    let vars: Vec<_> = mv.children().filter(|n| n.is_element()).collect();
    assert_eq!(vars.len(), 7);
    let vrs: BTreeSet<u32> = vars.iter().map(|v| v.attribute("valueReference").unwrap().parse().unwrap()).collect();
    assert_eq!(vrs.len(), 7, "value references are unique");
    assert_eq!(vars.iter().filter(|v| v.has_tag_name("Float64")).count(), 6);

    let find = |name: &str| vars.iter().find(|v| v.attribute("name") == Some(name)).unwrap();
    let time_var = find("time");
    assert_eq!(time_var.tag_name().name(), "Float64");
    assert_eq!(time_var.attribute("causality"), Some("independent"));
    let heater_in = find("Heater | P");
    assert_eq!(heater_in.tag_name().name(), "Float64");
    assert_eq!(
        (heater_in.attribute("causality"), heater_in.attribute("start"), heater_in.attribute("unit")),
        (Some("input"), Some("0"), Some("W"))
    );
    let fid = find("fidelity");
    assert_eq!(fid.tag_name().name(), "String");
    assert_eq!(
        fid.children().find(|n| n.has_tag_name("Start")).expect("<Start value>").attribute("value"),
        Some("default")
    );
    assert!(fid.attribute("start").is_none(), "a String's start is a child element in FMI 3");

    let out_refs: Vec<u32> = root
        .children()
        .find(|n| n.has_tag_name("ModelStructure"))
        .unwrap()
        .children()
        .filter(|n| n.has_tag_name("Output"))
        .map(|n| n.attribute("valueReference").unwrap().parse().unwrap())
        .collect();
    let expected: Vec<u32> = spec.outputs.iter().map(|o| o.vr).collect();
    assert_eq!(out_refs, expected);
}

#[test]
fn fmi3_description_parses_back_into_the_interface() {
    let spec = sample_spec();
    let xml = model_description_xml(&spec, FmiVersion::V3, "token-42", "", "2026-01-01T00:00:00Z");
    let md = ModelDescription::parse(&xml).expect("the loader reads what the exporter writes");
    assert_eq!(md.version, FmiVersion::V3);
    assert_eq!(md.guid, "token-42");
    assert_eq!(md.cs_identifier.as_deref(), Some("pump_loop"));
    assert_eq!(md.names_with_causality("input").len(), 2);
    assert_eq!(md.names_with_causality("output").len(), 2);
    let fid = md.variable("fidelity").unwrap();
    assert_eq!((fid.ty, fid.start.as_deref()), (FmuVarType::String, Some("default")));
    let g = md.variable("g").unwrap();
    assert_eq!((g.ty, g.start.as_deref()), (FmuVarType::Real, Some("10")));
}
