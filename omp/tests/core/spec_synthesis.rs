//! Requirements specs (validation, derived optimization setup, acceptance checks) and the schemas of the
//! platform tools (`validate_spec`, `synthesize_from_spec`, `train_rom`, `predict_rom`, `attest_model`, `pkg_*`,
//! `run_on_workers`).

use omp::mcp::spec::{Criterion, Tolerance, validate};
use omp::mcp::tools::{Local, call_tool, check_args, tool_def, tool_defs};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

const PLATFORM_TOOLS: [&str; 11] = [
    "validate_spec",
    "synthesize_from_spec",
    "train_rom",
    "predict_rom",
    "train_field_rom",
    "save_rom",
    "export_rom",
    "attest_model",
    "pkg_search",
    "pkg_install",
    "run_on_workers",
];

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn good_spec() -> Value {
    json!({
        "schema_version": 1,
        "name": "Heated mass",
        "physics_scope": ["thermal"],
        "study": {"kind": "transient", "t_end": 3600.0, "dt": 1.0},
        "design_variables": [{"name": "hA", "component": "Convection", "attribute": "conductance", "unit": "W/K", "min": 0.2, "max": 5.0, "initial": 1.0}],
        "targets": [
            {"id": "min_hA", "expr": "[hA]", "goal": "minimize", "unit": "W/K"},
            {"id": "t_final", "expr": "final(\"Block | temperature\")", "goal": "at_most", "unit": "degC", "value": 80.0, "tolerance": {"abs": 0.5}}
        ],
        "constraints": [{"id": "t_peak", "expr": "max(\"Block | temperature\")", "goal": "at_most", "unit": "degC", "value": 85.0}],
        "budget": {"method": "auto", "max_evals": 40, "max_wall_s": 60.0}
    })
}

fn errors_of(v: &Value) -> String {
    let r = validate(v);
    assert!(!r.ok(), "expected errors for {v}");
    r.errors.join("\n")
}

#[test]
fn valid_spec_is_accepted_and_normalized() {
    let r = validate(&good_spec());
    assert!(r.ok(), "{:?}", r.errors);
    assert!(r.text().contains("is valid"));
    let sp = r.spec.expect("spec");
    assert_eq!(sp.targets.len(), 2);
    assert_eq!(sp.design_variables[0].kind.as_deref(), Some("continuous"));
}

#[test]
fn example_spec_file_and_schema_file_are_consistent() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let ex: Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("examples/requirements/heated_mass_cooling.json")).unwrap(),
    )
    .unwrap();
    let r = validate(&ex);
    assert!(r.ok(), "{:?}", r.errors);
    let schema: Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("examples/requirements/requirements_schema.json")).unwrap(),
    )
    .unwrap();
    // every top-level field the validator accepts is described by the schema file, and the reverse
    let props: Vec<&String> = schema["properties"].as_object().unwrap().keys().collect();
    for k in ex.as_object().unwrap().keys() {
        assert!(props.iter().any(|p| *p == k), "schema lacks '{k}'");
    }
    for f in [
        "study",
        "design_variables",
        "targets",
        "constraints",
        "budget",
        "verification",
        "geometry",
        "build_hints",
        "physics_scope",
    ] {
        assert!(props.iter().any(|p| *p == f), "schema lacks '{f}'");
    }
}

#[test]
fn verification_block_names_a_registered_check_set() {
    // the default set exists, `attest` and the former `certify` key are both read
    let mut s = good_spec();
    s["verification"] = json!({"attest": true, "check_set": "basic"});
    let r = validate(&s);
    assert!(r.ok(), "{:?}", r.errors);
    assert!(r.spec.unwrap().verification.unwrap().attest);
    s["verification"] = json!({"certify": true, "check_set": "ul9540a,ipc2152"});
    let r = validate(&s);
    assert!(r.ok(), "{:?}", r.errors);
    assert!(r.spec.unwrap().verification.unwrap().attest);
    // a set that is not registered is an error that lists the known ones (the old default 'standard' was not one)
    s["verification"] = json!({"check_set": "standard"});
    let e = errors_of(&s);
    assert!(e.contains("spec.verification.check_set 'standard'") && e.contains("basic"), "{e}");
}

#[test]
fn errors_name_the_field() {
    let mut s = good_spec();
    s["targets"][1]["unit"] = json!("furlongs");
    assert!(errors_of(&s).contains("targets[1].unit"), "unit");

    let mut s = good_spec();
    s["targets"][1]["expr"] = json!("final(");
    assert!(errors_of(&s).contains("targets[1].expr"), "expr");

    let mut s = good_spec();
    s["design_variables"][0]["min"] = json!(6.0);
    assert!(errors_of(&s).contains("design_variables[0]") && errors_of(&s).contains("below 'max'"));

    let mut s = good_spec();
    s["constraints"][0]["goal"] = json!("minimize");
    assert!(errors_of(&s).contains("constraints[0].goal"));

    let mut s = good_spec();
    s["targets"][1].as_object_mut().unwrap().remove("value");
    assert!(errors_of(&s).contains("needs 'value'"));

    let mut s = good_spec();
    s["bogus"] = json!(1);
    assert!(errors_of(&s).contains("unknown field 'bogus'"));

    let mut s = good_spec();
    s["constraints"][0]["id"] = json!("t_final");
    assert!(errors_of(&s).contains("used twice"));

    let mut s = good_spec();
    s["physics_scope"] = json!([]);
    assert!(errors_of(&s).contains("physics_scope"));

    let mut s = good_spec();
    s["budget"]["max_wall_s"] = json!(900.0);
    assert!(errors_of(&s).contains("max_wall_s"));

    let mut s = good_spec();
    s["design_variables"][0].as_object_mut().unwrap().remove("attribute");
    assert!(errors_of(&s).contains("together"));
}

#[test]
fn missing_bounds_and_bad_variable_names_are_refused() {
    let mut s = good_spec();
    s["design_variables"][0].as_object_mut().unwrap().remove("max");
    assert!(errors_of(&s).contains("needs 'min' and 'max'"));
    let mut s = good_spec();
    s["design_variables"][0]["name"] = json!("h A");
    assert!(errors_of(&s).contains("case parameter name"));
    let mut s = good_spec();
    s["design_variables"][0]["log_scale"] = json!(true);
    s["design_variables"][0]["min"] = json!(0.0);
    assert!(errors_of(&s).contains("log_scale"));
}

#[test]
fn derived_optimization_setup_converts_units_and_tolerances() {
    let sp = validate(&good_spec()).spec.unwrap();
    let plan = sp.opt_plan();
    assert_eq!(plan.bindings, vec![("hA".to_string(), "Convection".to_string(), "conductance".to_string())]);
    let objs = plan.define["objectives"].as_array().unwrap();
    assert_eq!(objs.len(), 1);
    assert_eq!(objs[0]["goal"], "minimize");
    let cons = plan.define["constraints"].as_array().unwrap();
    assert_eq!(cons.len(), 2);
    // constraints compare SI values: 80 degC is 353.15 K, the 0.5 degC tolerance is 0.5 K
    let t_final = cons.iter().find(|c| c["name"] == "t_final").unwrap();
    assert!((t_final["limit"].as_f64().unwrap() - 353.15).abs() < 1e-9, "{t_final}");
    assert!((t_final["tol"].as_f64().unwrap() - 0.5).abs() < 1e-9, "{t_final}");
    assert_eq!(t_final["op"], "le");
    assert_eq!(plan.define["vars"][0]["lo"], 0.2);
    assert_eq!(plan.run["max_evals"], 40);
}

#[test]
fn spec_without_objective_optimizes_the_first_bound_target() {
    let mut s = good_spec();
    s["targets"] = json!([{"id": "t_final", "expr": "final(\"Block | temperature\")", "goal": "at_most", "unit": "K", "value": 353.15}]);
    let r = validate(&s);
    assert!(r.ok(), "{:?}", r.errors);
    assert!(r.warnings.iter().any(|w| w.contains("no target to minimize")), "{:?}", r.warnings);
    let plan = r.spec.unwrap().opt_plan();
    assert_eq!(plan.define["objectives"].as_array().unwrap().len(), 1);
    assert!(!plan.notes.is_empty());
}

#[test]
fn criterion_checks_use_tolerances() {
    let c = |goal: &str, value: Option<f64>, tol: Tolerance| Criterion {
        id: "x".into(),
        expr: "1".into(),
        goal: goal.into(),
        value,
        tolerance: tol,
        ..Default::default()
    };
    let eq = c("equal", Some(100.0), Tolerance { abs: None, rel: Some(0.02) });
    assert!(eq.check(101.9).0 && !eq.check(102.5).0);
    // equal without tolerance: 1 % relative
    assert!(c("equal", Some(200.0), Tolerance::default()).check(201.9).0);
    let le = c("at_most", Some(80.0), Tolerance { abs: Some(0.5), rel: None });
    assert!(le.check(80.4).0 && !le.check(80.6).0);
    let ge = c("at_least", Some(10.0), Tolerance::default());
    assert!(ge.check(10.0).0 && !ge.check(9.9).0);
    let w = Criterion { goal: "within".into(), lower: Some(1.0), upper: Some(2.0), ..Default::default() };
    assert!(w.check(1.5).0 && !w.check(2.5).0);
    // a non-finite measurement never passes
    assert!(!le.check(f64::NAN).0);
}

#[test]
fn platform_tools_have_well_formed_schemas() {
    for name in PLATFORM_TOOLS {
        let d = tool_def(name).unwrap_or_else(|| panic!("tool {name} is not registered"));
        assert!(d.description.len() > 40, "{name}: description too short");
        assert_eq!(d.schema["type"], "object", "{name}");
        assert_eq!(d.schema["additionalProperties"], false, "{name}");
        let props = d.schema["properties"].as_object().unwrap_or_else(|| panic!("{name}: properties"));
        for r in d.schema["required"].as_array().unwrap() {
            assert!(props.contains_key(r.as_str().unwrap()), "{name}: required '{r}' is not a property");
        }
        for (k, p) in props {
            assert!(
                p.get("description").and_then(|x| x.as_str()).is_some_and(|s| !s.is_empty()),
                "{name}.{k}: no description"
            );
        }
        let m = d.mcp();
        assert_eq!(m["name"], name);
        assert!(m["inputSchema"].is_object());
    }
    // names are unique across the whole layer
    let mut names: Vec<&str> = tool_defs().iter().map(|d| d.name).collect();
    let n = names.len();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), n, "duplicate tool names");
}

#[test]
fn platform_tool_arguments_are_checked() {
    let d = tool_def("train_rom").unwrap();
    assert!(check_args(d, &json!({"name": "r"})).is_ok());
    assert!(check_args(d, &json!({})).unwrap_err().contains("missing required argument 'name'"));
    assert!(check_args(d, &json!({"name": "r", "bogus": 1})).unwrap_err().contains("unknown argument 'bogus'"));
    let d = tool_def("synthesize_from_spec").unwrap();
    assert!(check_args(d, &json!({"stage": "plan", "attest": true})).is_ok());
    // the former tool name is still accepted
    assert_eq!(tool_def("certify_model").unwrap().name, "attest_model");
}

#[test]
fn validate_spec_tool_reports_and_refuses() {
    let l = Local::new();
    let ok = call(&l, "validate_spec", json!({"spec": good_spec()})).unwrap();
    assert!(ok.contains("is valid") && ok.contains("2 target"), "{ok}");
    // the spec may arrive as JSON text
    let ok = call(&l, "validate_spec", json!({"spec": good_spec().to_string()})).unwrap();
    assert!(ok.contains("is valid"), "{ok}");
    let mut bad = good_spec();
    bad["targets"][0]["goal"] = json!("minimise");
    let e = call(&l, "validate_spec", json!({"spec": bad})).unwrap_err();
    assert!(e.contains("targets[0].goal") && e.contains("minimize"), "{e}");
    assert!(call(&l, "validate_spec", json!({})).unwrap_err().contains("'spec'"));
}

#[test]
fn synthesize_on_an_empty_model_returns_a_build_brief() {
    let l = Local::new();
    let r = call(&l, "synthesize_from_spec", json!({"spec": good_spec()})).unwrap();
    assert!(r.contains("PLAN for 'Heated mass'") && r.contains("NEEDS_BUILD"), "{r}");
    assert!(r.contains("Convection") && r.contains("hA"), "{r}");
    let p = call(&l, "synthesize_from_spec", json!({"spec": good_spec(), "stage": "plan"})).unwrap();
    assert!(p.contains("PLAN") && !p.contains("NEEDS_BUILD"), "{p}");
    assert!(
        call(&l, "synthesize_from_spec", json!({"spec": good_spec(), "stage": "dance"})).unwrap_err().contains("stage")
    );
    // an invalid spec is refused with the field names
    let mut bad = good_spec();
    bad["targets"] = json!([]);
    assert!(call(&l, "synthesize_from_spec", json!({"spec": bad})).unwrap_err().contains("targets"));
}

#[test]
fn rom_tools_check_their_input() {
    let l = Local::new();
    // too few samples for the parameter count
    let e = call(&l, "train_rom", json!({"name": "r", "param_names": ["a", "b"], "bounds": [[0, 1], [0, 1]], "inputs": [[0.1, 0.2]], "outputs": [[1.0]]})).unwrap_err();
    assert!(e.contains("at least 3"), "{e}");
    let e = call(&l, "train_rom", json!({"name": "r", "param_names": ["a"], "bounds": [[1, 0]], "inputs": [[0.1], [0.2]], "outputs": [[1.0], [2.0]]})).unwrap_err();
    assert!(e.contains("lo < hi"), "{e}");
    let e = call(&l, "predict_rom", json!({"name": "missing", "params": [1.0]})).unwrap_err();
    assert!(e.contains("no ROM 'missing'"), "{e}");
}
