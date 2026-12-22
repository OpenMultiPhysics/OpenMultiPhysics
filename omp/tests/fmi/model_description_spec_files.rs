//! The `modelDescription.xml` reader (`omp::fmu_import::ModelDescription`) against descriptions that the exporter of this
//! repository did not write.
//!
//! `fixtures/fmi2_mass_spring_modelDescription.xml` and `fixtures/fmi3_stirrer_modelDescription.xml` were written by hand
//! from the element and attribute names of the public FMI 2.0 and FMI 3.0 standards (`fmiModelDescription`,
//! `CoSimulation`, `UnitDefinitions`, `TypeDefinitions`, `DefaultExperiment`, `ModelVariables` with `ScalarVariable` +
//! `Real` / `Integer` / `Boolean` / `String` children in FMI 2.0 and typed `Float64` / `Int32` / `Boolean` / `String` /
//! `Float32` elements with `<Start value>` for strings in FMI 3.0, `ModelStructure`). The expected values below are the
//! attribute values typed into those files, compared as text where the reader returns text (start values are returned
//! unparsed, so `0.0` must stay `0.0`).
//!
//! Defaults follow the standards: an FMI 2.0 `ScalarVariable` without `causality` / `variability` is `local` /
//! `continuous`. A unit that a variable takes from a `declaredType` in `TypeDefinitions` (what most tool exporters
//! write) is part of the standard schema and is asserted separately.

use omp::fmu_export::FmiVersion;
use omp::fmu_import::{FmuVarType, ModelDescription};

const FMI2: &str = include_str!("fixtures/fmi2_mass_spring_modelDescription.xml");
const FMI3: &str = include_str!("fixtures/fmi3_stirrer_modelDescription.xml");

/// `(valueReference, causality, variability, type, start, unit, description)`
type Expect<'a> = (u32, &'a str, &'a str, FmuVarType, Option<&'a str>, &'a str, &'a str);

fn check(md: &ModelDescription, name: &str, want: Expect) {
    let v = md.variable(name).unwrap_or_else(|| panic!("variable {name} missing"));
    assert_eq!(v.name, name);
    assert_eq!(v.vr, want.0, "{name}: valueReference");
    assert_eq!(v.causality, want.1, "{name}: causality");
    assert_eq!(v.variability, want.2, "{name}: variability");
    assert_eq!(v.ty, want.3, "{name}: type");
    assert_eq!(v.start.as_deref(), want.4, "{name}: start");
    assert_eq!(v.unit, want.5, "{name}: unit");
    assert_eq!(v.description, want.6, "{name}: description");
}

#[test]
fn fmi2_hand_written_description_is_read_field_by_field() {
    let md = ModelDescription::parse(FMI2).expect("FMI 2.0 description");
    assert_eq!(md.version, FmiVersion::V2);
    assert_eq!(md.model_name, "MassSpringDamper");
    assert_eq!(md.guid, "{8c4e810f-3df3-4a00-8276-176fa3c9f000}");
    assert_eq!(md.cs_identifier.as_deref(), Some("msd"));
    assert_eq!((md.start_time, md.stop_time, md.step_size, md.tolerance), (0.5, Some(10.0), Some(0.001), Some(1e-6)));
    assert_eq!(md.variables.len(), 10);
    // order of the file
    let names: Vec<&str> = md.variables.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(names, ["F_ext", "x", "v", "m", "k", "n_sub", "enabled", "label", "z_state", "x_decl"]);

    use FmuVarType::*;
    // causality and variability left out: local / continuous; the entity &amp; is decoded
    check(&md, "F_ext", (0, "input", "continuous", Real, Some("0.0"), "N", "external force & load"));
    check(&md, "x", (1, "output", "continuous", Real, None, "m", "position"));
    check(&md, "v", (2, "output", "continuous", Real, None, "m/s", "velocity"));
    check(&md, "m", (3, "parameter", "fixed", Real, Some("2.5"), "kg", "mass"));
    check(&md, "k", (4, "parameter", "tunable", Real, Some("400.0"), "N/m", "stiffness"));
    check(&md, "n_sub", (5, "parameter", "fixed", Integer, Some("3"), "", ""));
    check(&md, "enabled", (6, "input", "discrete", Boolean, Some("true"), "", ""));
    check(&md, "label", (7, "parameter", "fixed", String, Some("msd-1"), "", ""));
    check(&md, "z_state", (8, "local", "continuous", Real, Some("0.1"), "", ""));

    assert_eq!(md.names_with_causality("input"), ["F_ext", "enabled"]);
    assert_eq!(md.names_with_causality("output"), ["x", "v", "x_decl"]);
    assert_eq!(md.names_with_causality("parameter"), ["m", "k", "n_sub", "label"]);
    assert_eq!(md.names_with_causality("local"), ["z_state"]);
    // name lookup ignores the case when there is no exact match
    assert_eq!(md.variable("F_EXT").map(|v| v.vr), Some(0));
}

#[test]
fn fmi3_hand_written_description_is_read_field_by_field() {
    let md = ModelDescription::parse(FMI3).expect("FMI 3.0 description");
    assert_eq!(md.version, FmiVersion::V3);
    assert_eq!(md.model_name, "Stirrer");
    assert_eq!(md.guid, "{1AE5E10D-9521-4DE3-80B9-D0EAAA7D5AF1}", "instantiationToken");
    assert_eq!(md.cs_identifier.as_deref(), Some("stirrer"));
    assert_eq!((md.start_time, md.stop_time, md.step_size, md.tolerance), (0.0, Some(5.0), Some(0.002), Some(1e-5)));
    assert_eq!(md.variables.len(), 10);
    let names: Vec<&str> = md.variables.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(names, ["time", "tau", "omega", "J", "blades", "brake", "mode", "temp", "theta", "tau_decl"]);

    use FmuVarType::*;
    check(&md, "time", (0, "independent", "continuous", Real, None, "s", "simulation time"));
    check(&md, "tau", (1, "input", "continuous", Real, Some("0.0"), "N.m", "drive torque"));
    check(&md, "omega", (2, "output", "continuous", Real, None, "rad/s", "shaft speed"));
    check(&md, "J", (3, "parameter", "fixed", Real, Some("0.05"), "kg.m2", "inertia"));
    check(&md, "blades", (4, "parameter", "fixed", Integer, Some("4"), "", ""));
    check(&md, "brake", (5, "input", "discrete", Boolean, Some("false"), "", ""));
    // a String start value is the `value` of a <Start> child in FMI 3.0
    check(&md, "mode", (6, "parameter", "fixed", String, Some("auto"), "", ""));
    // Float32 is a type the loader does not handle: it is listed, as `Other`
    check(&md, "temp", (7, "output", "continuous", Other, None, "", ""));
    check(&md, "theta", (8, "local", "continuous", Real, Some("0.5"), "", ""));

    assert_eq!(md.names_with_causality("input"), ["tau", "brake"]);
    assert_eq!(md.names_with_causality("output"), ["omega", "temp", "tau_decl"]);
    assert_eq!(md.names_with_causality("parameter"), ["J", "blades", "mode"]);
    assert_eq!(md.names_with_causality("independent"), ["time"]);
}

#[test]
fn fmi2_unit_declared_in_type_definitions() {
    // <Real declaredType="Position"/> takes the unit "m" from <TypeDefinitions><SimpleType name="Position">
    let md = ModelDescription::parse(FMI2).expect("FMI 2.0 description");
    assert_eq!(md.variable("x_decl").expect("x_decl").unit, "m");
}

#[test]
fn fmi3_unit_declared_in_type_definitions() {
    // <Float64 declaredType="Torque"/> takes the unit "N.m" from <TypeDefinitions><Float64Type name="Torque">
    let md = ModelDescription::parse(FMI3).expect("FMI 3.0 description");
    assert_eq!(md.variable("tau_decl").expect("tau_decl").unit, "N.m");
}

#[test]
fn model_exchange_only_description_has_no_cosimulation_identifier() {
    let xml = r#"<?xml version="1.0"?>
<fmiModelDescription fmiVersion="2.0.3" modelName="Ball" guid="{abc}">
  <ModelExchange modelIdentifier="ball"/>
  <ModelVariables>
    <ScalarVariable name="h" valueReference="7"><Real start="1"/></ScalarVariable>
  </ModelVariables>
</fmiModelDescription>"#;
    let md = ModelDescription::parse(xml).expect("valid description");
    assert_eq!(md.version, FmiVersion::V2, "2.0.3 is an FMI 2 revision");
    assert_eq!(md.cs_identifier, None);
    assert_eq!((md.start_time, md.stop_time, md.step_size, md.tolerance), (0.0, None, None, None));
    check(&md, "h", (7, "local", "continuous", FmuVarType::Real, Some("1"), "", ""));
}

#[test]
fn invalid_descriptions_are_rejected() {
    // not well-formed XML: the closing tag does not match
    let e = ModelDescription::parse("<fmiModelDescription fmiVersion=\"2.0\"><ModelVariables></fmiModelDescription>")
        .expect_err("mismatched tags");
    assert!(e.starts_with("modelDescription.xml:"), "{e}");
    // empty input
    assert!(ModelDescription::parse("").is_err());
    // another root element
    let e = ModelDescription::parse("<modelDescription fmiVersion=\"2.0\"/>").expect_err("wrong root");
    assert!(e.contains("not fmiModelDescription"), "{e}");
    // FMI 1.0 and a missing version are not supported
    let e = ModelDescription::parse("<fmiModelDescription fmiVersion=\"1.0\" modelName=\"a\"/>").expect_err("FMI 1.0");
    assert!(e.contains("unsupported fmiVersion '1.0'"), "{e}");
    let e = ModelDescription::parse("<fmiModelDescription modelName=\"a\"/>").expect_err("no version");
    assert!(e.contains("unsupported fmiVersion ''"), "{e}");
    // truncated hand-written file
    assert!(ModelDescription::parse(&FMI2[..FMI2.len() / 2]).is_err());
    assert!(ModelDescription::parse(&FMI3[..FMI3.len() / 2]).is_err());
}
