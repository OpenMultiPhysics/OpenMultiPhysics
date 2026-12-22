//! The FMI 2.0 `modelDescription.xml` of an interface: value references, causality, variability, start values, units,
//! escaping and the output indices of the model structure.

use crate::support::sample_spec;
use omp::fmu_export::{FmiVersion, model_description_xml};
use omp::fmu_import::{FmuVarType, ModelDescription};
use std::collections::BTreeSet;

#[test]
fn fmi2_model_description_has_unique_references_and_the_causalities_of_the_interface() {
    let spec = sample_spec();
    let xml = model_description_xml(&spec, FmiVersion::V2, "guid-1234", "tester", "2026-01-01T00:00:00Z");
    let doc = roxmltree::Document::parse(&xml).expect("well-formed XML (the names contain & < > \" |)");
    let root = doc.root_element();
    assert_eq!(root.tag_name().name(), "fmiModelDescription");
    assert_eq!(root.attribute("fmiVersion"), Some("2.0"));
    assert_eq!(root.attribute("guid"), Some("guid-1234"));
    assert_eq!(root.attribute("modelName"), Some("Pump & <Loop>"), "escaped in the file, restored by the parser");
    assert_eq!(root.attribute("description"), Some("a \"test\" model"));

    let cs = root.children().find(|n| n.has_tag_name("CoSimulation")).expect("CoSimulation element");
    assert_eq!(cs.attribute("modelIdentifier"), Some("pump_loop"));
    assert_eq!(cs.attribute("canHandleVariableCommunicationStepSize"), Some("true"));
    assert_eq!(cs.attribute("canGetAndSetFMUstate"), Some("false"));

    let exp = root.children().find(|n| n.has_tag_name("DefaultExperiment")).expect("DefaultExperiment");
    assert_eq!(exp.attribute("stopTime").and_then(|v| v.parse::<f64>().ok()), Some(5.0));
    assert_eq!(exp.attribute("stepSize").and_then(|v| v.parse::<f64>().ok()), Some(0.01));

    let vars: Vec<_> = root
        .children()
        .find(|n| n.has_tag_name("ModelVariables"))
        .unwrap()
        .children()
        .filter(|n| n.has_tag_name("ScalarVariable"))
        .collect();
    assert_eq!(vars.len(), spec.inputs.len() + spec.outputs.len() + spec.params.len());
    let vrs: BTreeSet<u32> = vars.iter().map(|v| v.attribute("valueReference").unwrap().parse().unwrap()).collect();
    assert_eq!(vrs.len(), vars.len(), "value references are unique");
    let names: BTreeSet<&str> = vars.iter().map(|v| v.attribute("name").unwrap()).collect();
    assert_eq!(names.len(), vars.len(), "names are unique: the input and the output 'Heater | P' were told apart");

    let by_name =
        |n: &str| vars.iter().find(|v| v.attribute("name") == Some(n)).unwrap_or_else(|| panic!("no variable {n}"));
    let p_in = by_name("Heater | P");
    assert_eq!(p_in.attribute("causality"), Some("input"));
    assert_eq!(p_in.attribute("variability"), Some("continuous"));
    let real = p_in.children().find(|n| n.has_tag_name("Real")).expect("Real child");
    assert_eq!(real.attribute("start"), Some("0"));
    assert_eq!(real.attribute("unit"), Some("W"));
    assert_eq!(real.attribute("max"), Some("1200"));
    let valve = by_name("Valve | opening");
    let valve_real = valve.children().find(|n| n.has_tag_name("Real")).unwrap();
    assert_eq!(valve_real.attribute("unit"), None, "a plain number has no unit");
    assert_eq!(valve_real.attribute("start"), Some("0.5"));

    let t_out = by_name("Plant | temperature");
    assert_eq!(t_out.attribute("causality"), Some("output"));
    assert_eq!(t_out.attribute("initial"), Some("calculated"));
    assert!(
        t_out.children().find(|n| n.has_tag_name("Real")).unwrap().attribute("start").is_none(),
        "calculated outputs have no start value"
    );

    let g = by_name("g");
    assert_eq!((g.attribute("causality"), g.attribute("variability")), (Some("parameter"), Some("fixed")));
    let fid = by_name("fidelity");
    assert_eq!(fid.attribute("causality"), Some("parameter"));
    assert_eq!(
        fid.children().find(|n| n.has_tag_name("String")).expect("String child").attribute("start"),
        Some("default")
    );

    let units: Vec<&str> = root
        .children()
        .find(|n| n.has_tag_name("UnitDefinitions"))
        .expect("UnitDefinitions")
        .children()
        .filter(|n| n.has_tag_name("Unit"))
        .filter_map(|n| n.attribute("name"))
        .collect();
    assert_eq!(units, vec!["K", "W", "W/K"], "units used by the variables, sorted, without '-'");
}

#[test]
fn fmi2_model_structure_lists_the_outputs_by_one_based_index() {
    let spec = sample_spec();
    let xml = model_description_xml(&spec, FmiVersion::V2, "g", "", "2026-01-01T00:00:00Z");
    let doc = roxmltree::Document::parse(&xml).unwrap();
    let structure = doc.root_element().children().find(|n| n.has_tag_name("ModelStructure")).unwrap();
    let idx = |section: &str| -> Vec<usize> {
        structure
            .children()
            .find(|n| n.has_tag_name(section))
            .unwrap_or_else(|| panic!("no {section}"))
            .children()
            .filter(|n| n.has_tag_name("Unknown"))
            .map(|n| n.attribute("index").unwrap().parse().unwrap())
            .collect()
    };
    // ScalarVariables: 2 inputs, then the 2 outputs at positions 3 and 4
    assert_eq!(idx("Outputs"), vec![3, 4]);
    assert_eq!(idx("InitialUnknowns"), vec![3, 4]);
}

#[test]
fn fmi2_description_parses_back_into_the_interface() {
    let spec = sample_spec();
    let xml = model_description_xml(&spec, FmiVersion::V2, "guid-1234", "", "2026-01-01T00:00:00Z");
    let md = ModelDescription::parse(&xml).expect("the loader reads what the exporter writes");
    assert_eq!(md.version, FmiVersion::V2);
    assert_eq!(md.guid, "guid-1234");
    assert_eq!(md.cs_identifier.as_deref(), Some("pump_loop"));
    assert_eq!((md.start_time, md.stop_time, md.step_size), (0.0, Some(5.0), Some(0.01)));
    assert_eq!(md.names_with_causality("input").len(), 2);
    assert_eq!(md.names_with_causality("output").len(), 2);
    assert_eq!(md.names_with_causality("parameter").len(), 2);
    let g = md.variable("g").unwrap();
    assert_eq!((g.ty, g.start.as_deref(), g.unit.as_str()), (FmuVarType::Real, Some("10"), "W/K"));
    let fid = md.variable("fidelity").unwrap();
    assert_eq!((fid.ty, fid.start.as_deref()), (FmuVarType::String, Some("default")));
    for i in spec.inputs.iter() {
        assert_eq!(md.variable(&i.name).unwrap().vr, i.vr);
    }
}


// FMI and TDPF availability queries
mod merged_fmi_and_tdpf_availability {
    use omp::chrono::{FmiInstance, Sim, fmi_available, sensor_available, tdpf_available};

    #[test]
    fn fmi_and_tdpf_availability_queries() {
        let s_avail = sensor_available();
        let f_avail = fmi_available();
        let t_avail = tdpf_available();

        assert!(
            (0..=2).contains(&s_avail),
            "sensor_available() returned out-of-range status code {s_avail} (expected 0..=2)"
        );

        // When TDPF is unavailable (or given a nonexistent H5 path), tdpf_create must return Err cleanly.
        let mut sim = Sim::new(false).expect("create Sim");
        let tdpf_res = sim.tdpf_create("nonexistent_hydro_data_file.h5", 0.01);
        assert!(
            tdpf_res.is_err(),
            "tdpf_create should return Err for unavailable module or nonexistent H5 (tdpf_available={t_avail})"
        );
        let tdpf_err = tdpf_res.unwrap_err();
        assert!(!tdpf_err.is_empty(), "tdpf_create returned empty error string");

        // Similarly, FmiInstance::load on a nonexistent FMU must return Err cleanly without crashing.
        let fmi_res = FmiInstance::load(None, "probe_fmu", "nonexistent_model.fmu", "");
        assert!(
            fmi_res.is_err(),
            "FmiInstance::load should return Err for unavailable module or nonexistent FMU (fmi_available={f_avail})"
        );
        let fmi_err = fmi_res.err().unwrap();
        assert!(!fmi_err.is_empty(), "FmiInstance::load returned empty error string");
    }
}
