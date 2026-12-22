//! The tool layer of the assistant / MCP server: descriptions, error texts and run results.

use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Value) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

#[test]
fn describe_component_lists_channels_and_couplings() {
    let l = Local::new();
    // a shaft inertia: channels come from the code that fills the results
    let d = ok(&l, "describe_component", json!({"kind": "shaft"}));
    assert!(d.contains("result channels"), "{d}");
    assert!(d.contains("speed [rad/s]") && d.contains("angle [rad]"), "{d}");
    // a rigid body: x / y / z variants are collapsed into one entry
    let d = ok(&l, "describe_component", json!({"kind": "body"}));
    assert!(d.contains("position x/y/z [m]"), "{d}");
    // a bridge between two domains says what it couples; a single-domain kind does not
    let d = ok(&l, "describe_component", json!({"kind": "shaft_body"}));
    assert!(d.contains("couples:") && d.contains("1D shaft") && d.contains("3D mechanical"), "{d}");
    let d = ok(&l, "describe_component", json!({"kind": "el_pmsm"}));
    assert!(d.contains("couples:") && d.contains("heat"), "{d}");
    // thermal and circuit kinds list their channels too
    let d = ok(&l, "describe_component", json!({"kind": "th_mass"}));
    assert!(d.contains("temperature [K]"), "{d}");
    let d = ok(&l, "describe_component", json!({"kind": "el_resistor"}));
    assert!(d.contains("current [A]") && d.contains("voltage [V]"), "{d}");
    // kinds that cannot be probed say why instead of staying silent
    let d = ok(&l, "describe_component", json!({"kind": "cfd_domain"}));
    assert!(d.contains("result channels:"), "{d}");
}

#[test]
fn describe_component_shows_the_full_help_and_description() {
    let l = Local::new();
    // the in-app help of an attribute (docs.rs) reaches the tool
    let d = ok(&l, "describe_component", json!({"kind": "fe_line"}));
    assert!(d.contains("Rayleigh"), "{d}");
    // a long description is not cut at 500 characters
    let d = ok(&l, "describe_component", json!({"kind": "ref_compressor"}));
    assert!(!d.contains("more characters]\ninterfaces:"), "{d}");
}

#[test]
fn list_filters_cover_every_category_and_physics() {
    let l = Local::new();
    let defs = omp::mcp::tools::tool_defs();
    let lc = defs.iter().find(|d| d.name == "list_components").unwrap();
    let cat = lc.schema["properties"]["category"]["description"].as_str().unwrap();
    for w in ["rigid", "electrical", "heat", "gas", "chemistry", "cfd", "refrigeration"] {
        assert!(cat.contains(w), "category help lacks {w}: {cat}");
    }
    let ph = lc.schema["properties"]["physics"]["description"].as_str().unwrap();
    assert!(ph.contains("cfd"), "{ph}");
    assert!(ok(&l, "list_components", json!({"category": "refrigeration"})).contains("ref_compressor"));
    assert!(ok(&l, "list_components", json!({"physics": "cfd"})).contains("cfd_domain"));
    let e = call(&l, "list_components", json!({"physics": "plasma"})).unwrap_err();
    assert!(e.contains("cfd") && e.contains("thermal"), "{e}");
}

#[test]
fn attribute_lookup_suggests_and_accepts_aliases() {
    let l = Local::new();
    ok(&l, "add_component", json!({"kind": "body", "name": "B"}));
    let e = call(&l, "set_params", json!({"component": "B", "params": {"masss": 5}})).unwrap_err();
    assert!(e.contains("did you mean mass"), "{e}");
    // rho is the key of FE parts, density that of bodies
    let r = ok(&l, "set_params", json!({"component": "B", "params": {"rho": 2700}}));
    assert!(r.contains("density=2700"), "{r}");
    ok(&l, "add_component", json!({"kind": "fe_line", "name": "Bm"}));
    let r = ok(&l, "set_params", json!({"component": "Bm", "params": {"density": 2700}}));
    assert!(r.contains("rho=2700"), "{r}");
    // positions: center / location / origin name the position of a body
    let r = ok(&l, "set_params", json!({"component": "B", "params": {"center": [1, 2, 3]}}));
    assert!(r.contains("pos="), "{r}");
}

#[test]
fn numbers_accept_a_unit_suffix() {
    let l = Local::new();
    ok(&l, "add_component", json!({"kind": "fe_line", "name": "Bm"}));
    ok(&l, "set_params", json!({"component": "Bm", "params": {"wy": "20 mm"}}));
    let g = ok(&l, "get_component", json!({"component": "Bm"}));
    assert!(g.contains("wy = 0.02"), "{g}");
    ok(&l, "set_params", json!({"component": "Bm", "params": {"wy": "1.5cm"}}));
    assert!(ok(&l, "get_component", json!({"component": "Bm"})).contains("wy = 0.015"));
    // a unit of another kind is refused with the expected unit named
    let e = call(&l, "set_params", json!({"component": "Bm", "params": {"wy": "5 kg"}})).unwrap_err();
    assert!(e.contains("in m"), "{e}");
    // geometry preset fields accept unit suffixes too
    let cg = ok(&l, "create_geometry", json!({"name": "BallGeom", "preset": "Sphere", "params": {"radius": "20 mm"}}));
    assert!(cg.contains("created geometry asset_id=") && cg.contains("-0.02..0.02"), "{cg}");
    assert!(ok(&l, "list_geometries", json!({})).contains("BallGeom"));
    // angles and speeds convert too
    ok(&l, "add_component", json!({"kind": "shaft", "name": "S", "params": {"speed0": "60 rpm"}}));
    let g = ok(&l, "get_component", json!({"component": "S"}));
    assert!(g.contains("speed0 = 6.28"), "{g}");
}

#[test]
fn a_hidden_attribute_note_names_the_controlling_attribute() {
    let l = Local::new();
    ok(&l, "add_component", json!({"kind": "body", "name": "B"}));
    let r = ok(&l, "set_params", json!({"component": "B", "params": {"mass": 5}}));
    assert!(r.contains("mass_mode"), "{r}");
}

#[test]
fn connect_errors_give_the_reason() {
    let l = Local::new();
    ok(&l, "add_component", json!({"kind": "shaft", "name": "S"}));
    ok(&l, "add_component", json!({"kind": "body", "name": "B"}));
    // different domains: the bridging kinds are named
    let e = call(&l, "connect", json!({"a": "S", "b": "B"})).unwrap_err();
    assert!(e.contains("different domains") && e.contains("shaft_body"), "{e}");
    // both ends of a joint on the same body: the rule is named even with one interface given
    ok(&l, "add_component", json!({"kind": "revolute", "name": "J"}));
    ok(&l, "connect", json!({"a": "J", "b": "B", "port_a": "A"}));
    let e = call(&l, "connect", json!({"a": "J", "b": "B", "port_a": "B"})).unwrap_err();
    assert!(e.contains("same part"), "{e}");
}

#[test]
fn run_study_reports_model_check_warnings() {
    let l = Local::new();
    ok(&l, "add_component", json!({"kind": "shaft", "name": "S"}));
    // a shaft-body coupling whose body interface is open: a warning, not an error
    ok(&l, "add_component", json!({"kind": "shaft_body", "name": "SB", "connect_to": "S"}));
    ok(&l, "set_study", json!({"kind": "transient", "t_end": 0.05, "dt": 0.01, "out_dt": 0.01}));
    assert!(ok(&l, "validate_model", json!({})).contains("warning"));
    let r = ok(&l, "run_study", json!({}));
    assert!(r.contains("model check warnings") && r.contains("unconnected"), "{r}");
    // the model summary shows the first issues, not only their number
    let s = ok(&l, "model_summary", json!({}));
    assert!(s.contains("warning SB"), "{s}");
}

#[test]
fn set_study_schema_explains_frequency() {
    let defs = omp::mcp::tools::tool_defs();
    let st = defs.iter().find(|d| d.name == "set_study").unwrap();
    let kind = st.schema["properties"]["kind"]["description"].as_str().unwrap();
    assert!(kind.contains("Steady State") && kind.contains("AC sweep"), "{kind}");
}

#[test]
fn prompts_name_every_domain_and_the_bridges() {
    for p in [omp::mcp::prompt::SERVER_INSTRUCTIONS, omp::mcp::prompt::SYSTEM_PROMPT] {
        for w in ["control signal", "refrigerant line", "shaft_body", "el_ground", "omp-lbm", "heat interface also"] {
            assert!(p.contains(w), "prompt lacks '{w}'");
        }
    }
}

#[test]
fn every_kind_can_be_described() {
    let l = Local::new();
    let t0 = std::time::Instant::now();
    let mut with = 0;
    let mut without = vec![];
    for d in omp::library::library() {
        let text = ok(&l, "describe_component", json!({"kind": d.kind}));
        assert!(text.contains("interfaces:") && text.contains("result channels"), "{}: {text}", d.kind);
        // the description is complete: no 'more characters' cut inside the first lines
        assert!(!text.lines().take(2).any(|x| x.contains("more characters]")), "{}: description cut", d.kind);
        if text.contains("result channels (default attributes") {
            with += 1;
        } else {
            without.push(d.kind);
        }
    }
    eprintln!(
        "channels listed for {with} kinds in {:.1} s; not listed for {}: {without:?}",
        t0.elapsed().as_secs_f64(),
        without.len()
    );
    // most kinds are probed (the rest need other components around them or hardware)
    assert!(with * 2 > omp::library::library().len(), "only {with} kinds list channels; without: {without:?}");
}

#[test]
fn prompts_carry_the_layout_rules() {
    for p in [omp::mcp::prompt::SERVER_INSTRUCTIONS, omp::mcp::prompt::SYSTEM_PROMPT] {
        for w in
            ["arrange_layout", "left to right", "line crossings", "overlaps", "lines through boxes", "descriptive name"]
        {
            assert!(p.contains(w), "prompt lacks '{w}'");
        }
    }
    // only the built-in assistant gets images in the conversation
    assert!(omp::mcp::prompt::SYSTEM_PROMPT.contains("attach images"));
}

#[test]
fn arrange_layout_reports_what_is_left() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "layout"}));
    ok(&l, "add_component", json!({"kind": "body", "name": "A"}));
    ok(&l, "add_component", json!({"kind": "body", "name": "B", "connect_to": "A"}));
    let r = ok(&l, "arrange_layout", json!({}));
    assert!(r.starts_with("model map arranged (2 components)"), "{r}");
    assert!(r.contains("box overlaps") && r.contains("line crossings"), "{r}");
    // two boxes do not overlap after arranging
    assert!(r.contains("0 box overlaps"), "{r}");
    let defs = omp::mcp::tools::tool_defs();
    let d = defs.iter().find(|d| d.name == "arrange_layout").unwrap();
    assert!(
        d.description.contains("box sizes by role") && d.description.contains("left to right"),
        "{}",
        d.description
    );
}

#[test]
fn attached_images_are_scaled_and_encoded() {
    use omp::mcp::attach::{Image, MAX_EDGE};
    let img = Image::from_rgba(2 * MAX_EDGE as usize, 100, vec![128; 2 * MAX_EDGE as usize * 100 * 4]).unwrap();
    assert_eq!(img.width, MAX_EDGE);
    assert_eq!(img.mime, "image/png");
    assert!(img.data_uri().starts_with("data:image/png;base64,"));
    let (w, h, px) = img.thumbnail(64).unwrap();
    assert_eq!(w, 64);
    assert_eq!(px.len(), w * h * 4);
    assert!(Image::from_file_bytes(b"junk").is_err());
}

#[test]
fn attached_files_are_classified_for_the_models() {
    use omp::mcp::attach::{Attachment, File, FileKind};
    // text goes inline with its name, a PDF stays a PDF, other binaries become a note
    let csv = File::new("run.csv", b"t,x\n0,1\n".to_vec()).unwrap();
    assert_eq!(csv.kind, FileKind::Text);
    assert!(csv.as_text().starts_with("<file name=\"run.csv\">") && csv.as_text().contains("t,x"));
    assert_eq!(File::new("a.pdf", b"%PDF-1.7".to_vec()).unwrap().kind, FileKind::Pdf);
    let bin = File::new("a.dat", vec![0, 159, 146, 150]).unwrap();
    assert_eq!(bin.kind, FileKind::Binary);
    assert!(bin.as_text().contains("could not be sent"), "{}", bin.as_text());
    // the size limit has a clear message
    let e = File::new("big.txt", vec![b'a'; omp::mcp::attach::MAX_FILE_BYTES as usize + 1]).unwrap_err();
    assert!(e.contains("limit") && e.contains("big.txt"), "{e}");
    // an OpenMultiPhysics model is recognised, saved, and named with the path open_model needs
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "attached"}));
    ok(&l, "add_component", json!({"kind": "body", "name": "A"}));
    let dir = std::env::temp_dir().join(format!("omp_attach_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.json");
    ok(&l, "save_model", json!({"path": path.display().to_string()}));
    let a = Attachment::from_path_in(&path, &dir).unwrap();
    let Attachment::File(m) = a else { panic!("a model file is a file attachment") };
    assert_eq!(m.kind, FileKind::Model);
    let saved = m.saved_path().expect("models are saved for open_model");
    assert!(m.as_text().contains("open_model") && m.as_text().contains(&saved.display().to_string()));
    let r = ok(&Local::new(), "open_model", json!({"path": saved.display().to_string()}));
    assert!(r.contains("1 components"), "{r}");
    let _ = std::fs::remove_dir_all(&dir);
    for p in [omp::mcp::prompt::SYSTEM_PROMPT] {
        assert!(p.contains("attach images") && p.contains("open_model"), "prompt lacks the attachment guidance");
    }
}

#[test]
fn prompts_document_design_space_workflow_and_guardrails() {
    for p in [omp::mcp::prompt::SERVER_INSTRUCTIONS, omp::mcp::prompt::SYSTEM_PROMPT] {
        for w in [
            "define_optimization",
            "run_doe",
            "train_surrogate",
            "screen_surrogate",
            "promote_and_verify",
            "apply_design",
            "define_monte_carlo",
            "run_monte_carlo",
            "run_reliability",
            "run_mop",
            "define_random_field",
            "\"verified\": false",
        ] {
            assert!(p.contains(w), "prompt lacks design-space keyword '{w}'");
        }
    }
}

#[test]
fn design_space_tools_registered_and_validate_inputs() {
    let defs = omp::mcp::tools::tool_defs();
    for name in [
        "define_optimization",
        "define_monte_carlo",
        "run_doe",
        "run_optimization",
        "run_monte_carlo",
        "run_reliability",
        "run_mop",
        "define_random_field",
        "train_surrogate",
        "screen_surrogate",
        "get_design_space_summary",
        "promote_and_verify",
        "apply_design",
    ] {
        assert!(defs.iter().any(|d| d.name == name), "missing tool '{name}'");
    }

    let l = Local::new();
    ok(&l, "new_model", json!({"name": "opt_check"}));
    ok(&l, "add_component", json!({"kind": "body", "name": "Mass", "params": {"mass": "[m]"}}));

    // Invalid measurement expression must fail early
    let bad_expr = call(
        &l,
        "define_optimization",
        json!({
            "vars": [{"param": "m", "kind": "continuous", "lo": 1.0, "hi": 5.0, "unit": "kg"}],
            "objectives": [{"name": "bad", "expr": "not_a_func(Mass)"}]
        }),
    );
    assert!(bad_expr.is_err(), "expected invalid expr error");

    // Invalid bounds must fail early
    let bad_bounds = call(
        &l,
        "define_optimization",
        json!({
            "vars": [{"param": "m", "kind": "continuous", "lo": 5.0, "hi": 1.0}],
            "objectives": [{"name": "m_obj", "expr": "m"}]
        }),
    );
    assert!(bad_bounds.is_err(), "expected invalid bounds error");

    // Valid define_monte_carlo creates missing CaseParam and validates copula
    let mc_raw = ok(
        &l,
        "define_monte_carlo",
        json!({
            "vars": [{"param": "k", "unit": "N/m", "dist": {"type": "normal", "mean": 100.0, "std": 5.0}}],
            "outputs": [{"name": "k_out", "expr": "k", "unit": "N/m", "lsl": 80.0, "usl": 120.0}]
        }),
    );
    let mc_j: Value = serde_json::from_str(&mc_raw).expect("valid JSON");
    assert_eq!(mc_j["created_case_params"], json!(["k"]));
}

#[test]
fn agentic_doe_surrogate_screen_verify_and_apply_pipeline() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "spring_opt"}));
    ok(&l, "add_component", json!({"kind": "ground", "name": "Gnd"}));
    ok(
        &l,
        "add_component",
        json!({"kind": "body", "name": "Mass", "params": {"mass_mode": "Point mass", "mass": 1.0, "pos": [0, 0, 0], "vel": [0.1, 0, 0]}}),
    );
    ok(&l, "add_component", json!({"kind": "tsda", "name": "Spring", "params": {"k": "[stiffness]"}}));
    ok(&l, "connect", json!({"a": "Spring", "b": "Gnd", "interface_a": "A"}));
    ok(&l, "connect", json!({"a": "Spring", "b": "Mass", "interface_a": "B"}));
    ok(&l, "set_study", json!({"kind": "transient", "t_end": 0.2, "dt": 0.01, "out_dt": 0.02}));
    // Define CaseParam in kN/m so apply_design unit conversion from N/m -> kN/m is exercised
    ok(&l, "set_case_param", json!({"name": "stiffness", "value": 1.0, "unit": "kN/m"}));

    let def_raw = ok(
        &l,
        "define_optimization",
        json!({
            "vars": [{"param": "stiffness", "kind": "continuous", "lo": 500.0, "hi": 2000.0, "unit": "N/m"}],
            "objectives": [{"name": "peak_z", "expr": "max(\"Mass.position z\")", "goal": "minimize", "unit": "m"}],
            "constraints": [{"name": "min_k", "expr": "stiffness", "op": "ge", "limit": 600.0}],
            "settings": {"doe_sampler": "sobol", "doe_samples": 5, "surrogate_kind": "gp_matern52"}
        }),
    );
    let def_j: Value = serde_json::from_str(&def_raw).expect("valid JSON");
    assert_eq!(def_j["ok"], json!(true));

    // Run DOE (KpiOnly)
    let doe_raw = ok(&l, "run_doe", json!({"doe_samples": 5, "top_k": 3}));
    let doe_j: Value = serde_json::from_str(&doe_raw).expect("valid JSON");
    assert_eq!(doe_j["n_evaluated"], json!(5));
    assert!(!doe_j["top_candidates"].as_array().unwrap().is_empty());

    // Train GP surrogate
    let train_raw = ok(&l, "train_surrogate", json!({"kind": "gp_matern52"}));
    let train_j: Value = serde_json::from_str(&train_raw).expect("valid JSON");
    assert_eq!(train_j["trained"], json!(2));

    // Screen surrogate (ReadOnly -> verified must be false)
    let scr_raw = ok(&l, "screen_surrogate", json!({"n_candidates": 200, "top_k": 3}));
    let scr_j: Value = serde_json::from_str(&scr_raw).expect("valid JSON");
    let screened = scr_j["candidates"].as_array().unwrap();
    assert!(!screened.is_empty());
    for c in screened {
        assert_eq!(c["verified"], json!(false));
    }
    let top_params = screened[0]["params"].clone();

    // Guardrail: apply_design must refuse unverified params without allow_unverified=true
    let blocked = call(&l, "apply_design", json!({"params": top_params}));
    assert!(blocked.is_err(), "expected unverified apply_design to be refused");
    assert!(blocked.unwrap_err().contains("promote_and_verify"));

    // Promote and verify top screened design in Full mode
    let ver_raw = ok(&l, "promote_and_verify", json!({"designs": [top_params], "eval_mode": "full"}));
    let ver_j: Value = serde_json::from_str(&ver_raw).expect("valid JSON");
    assert_eq!(ver_j["n_verified"], json!(1));
    assert_eq!(ver_j["results_updated"], json!(true));
    let ver_cand = &ver_j["candidates"][0];
    assert_eq!(ver_cand["verified"], json!(true));
    let cid = ver_cand["id"].as_u64().unwrap();

    // Apply verified design (converts N/m -> kN/m)
    let app_raw = ok(&l, "apply_design", json!({"candidate_id": cid, "mode": "update_case", "case": 0}));
    let app_j: Value = serde_json::from_str(&app_raw).expect("valid JSON");
    assert_eq!(app_j["verified"], json!(true));
    assert_eq!(app_j["applied_params"][0]["unit"], json!("kN/m"));
    // the verified design lies inside the bounds and constraint (500 to 2000 N/m, stiffness >= 600 N/m), and the case
    // parameter holds the same stiffness in kN/m: the value is the N/m value divided by 1000
    let k_nm = ver_cand["params"][0].as_f64().expect("verified stiffness [N/m]");
    assert!((600.0..=2000.0).contains(&k_nm), "verified stiffness {k_nm} N/m outside 600 .. 2000 N/m");
    let k_applied = app_j["applied_params"][0]["value"].as_f64().expect("applied value");
    assert!((k_applied - k_nm / 1000.0).abs() <= 1e-12 * k_nm, "applied {k_applied} kN/m vs {k_nm} N/m / 1000");

    // Summary & .ompr persistence check
    let sum_raw = ok(&l, "get_design_space_summary", json!({"limit": 10, "include_log": true}));
    let sum_j: Value = serde_json::from_str(&sum_raw).expect("valid JSON");
    assert!(sum_j["design_log"].as_array().unwrap().len() >= 4);

    let dir = std::env::temp_dir().join(format!("omp_opt_mcp_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ompr = dir.join("design.ompr");
    ok(&l, "save_model", json!({"path": ompr.display().to_string(), "with_results": true}));
    let l2 = Local::new();
    ok(&l2, "open_model", json!({"path": ompr.display().to_string()}));
    let sum2: Value = serde_json::from_str(&ok(&l2, "get_design_space_summary", json!({}))).expect("valid JSON");
    assert_eq!(sum2["has_opt_result"], json!(true));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stringified_object_args_are_accepted_by_tools() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "coercion"}));
    ok(&l, "add_component", json!({"kind": "gas_pipe", "name": "AirFilterPipe"}));

    // Exact regression case: LLM sends `params` as a JSON-encoded string
    let r = ok(&l, "set_params", json!({"component": "AirFilterPipe", "params": "{\"dx\": 0.02}"}));
    assert!(r.contains("dx=0.02"), "{r}");
    assert!(ok(&l, "get_component", json!({"component": "AirFilterPipe"})).contains("dx = 0.02"));

    // Double-encoded JSON string for `params`
    let r = ok(&l, "set_params", json!({"component": "AirFilterPipe", "params": "\"{\\\"dx\\\": 0.015}\""}));
    assert!(r.contains("dx=0.015"), "{r}");

    // Entire top-level tool arguments passed as a JSON-encoded string
    let top_level = Value::String("{\"component\": \"AirFilterPipe\", \"params\": \"{\\\"dx\\\": 0.025}\"}".into());
    let r = ok(&l, "set_params", top_level);
    assert!(r.contains("dx=0.025"), "{r}");

    // Stringified `params` in `add_component`
    let r =
        ok(&l, "add_component", json!({"kind": "body", "name": "B", "params": "{\"mass\": 5, \"pos\": [1, 2, 3]}"}));
    assert!(r.contains("B"), "{r}");
    let g = ok(&l, "get_component", json!({"component": "B"}));
    assert!(g.contains("mass = 5") && g.contains("pos = (1, 2, 3)"), "{g}");

    // Stringified `params` in `create_geometry`
    let cg =
        ok(&l, "create_geometry", json!({"name": "Ball", "preset": "Sphere", "params": "{\"radius\": \"20 mm\"}"}));
    assert!(cg.contains("created geometry asset_id=") && cg.contains("-0.02..0.02"), "{cg}");

    // Stringified `components` array and `params` object in subassembly tools
    ok(&l, "create_subassembly", json!({"name": "PipeSub", "components": "[\"AirFilterPipe\"]"}));
    ok(&l, "enter_subassembly", json!({"subassembly": "PipeSub"}));
    ok(&l, "expose_param", json!({"component": "AirFilterPipe", "key": "dx", "name": "cell_dx"}));
    ok(&l, "exit_subassembly", json!({}));
    let r = ok(
        &l,
        "add_subassembly_instance",
        json!({"subassembly": "PipeSub", "name": "PipeSub2", "params": "{\"cell_dx\": 0.04}"}),
    );
    assert!(r.contains("PipeSub2"), "{r}");
    assert!(ok(&l, "get_component", json!({"component": "PipeSub2"})).contains("cell_dx = 0.04"));
}

#[test]
fn stringified_array_args_and_nested_items_are_accepted() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "array_coercion"}));
    ok(&l, "add_component", json!({"kind": "ground", "name": "Gnd"}));
    ok(&l, "add_component", json!({"kind": "body", "name": "B1"}));
    ok(&l, "add_component", json!({"kind": "body", "name": "B2"}));
    ok(&l, "add_component", json!({"kind": "tsda", "name": "S1"}));
    ok(&l, "add_component", json!({"kind": "tsda", "name": "S2"}));

    // Stringified `gravity` array in `set_study`
    let r = ok(&l, "set_study", json!({"kind": "transient", "gravity": "[0, -9.81, 0]"}));
    assert!(r.contains("Transient") && r.contains("(0, -9.81, 0)"), "{r}");

    // Stringified `links` array containing former key names (`port_a`)
    let r = ok(
        &l,
        "connect",
        json!({"links": "[{\"a\": \"S1\", \"b\": \"Gnd\", \"port_a\": \"A\"}, {\"a\": \"S1\", \"b\": \"B1\", \"port_a\": \"B\"}]"}),
    );
    assert!(r.contains("S1") && r.contains("B1"), "{r}");

    // Array of stringified link objects
    let r = ok(
        &l,
        "connect",
        json!({"links": ["{\"a\": \"S2\", \"b\": \"Gnd\", \"interface_a\": \"A\"}", "{\"a\": \"S2\", \"b\": \"B2\", \"interface_a\": \"B\"}"]}),
    );
    assert!(r.contains("S2") && r.contains("B2"), "{r}");

    // Stringified `points` and legacy `bend_points`
    ok(&l, "set_connection_points", json!({"a": "S1", "b": "B1", "points": "[[10, 20], [30, 40]]"}));
    ok(&l, "set_connection_points", json!({"a": "S2", "b": "B2", "bend_points": "[[15, 25]]"}));

    // Stringified arrays and settings object in `define_optimization`
    ok(&l, "set_case_param", json!({"name": "m", "value": 2.0, "unit": "kg"}));
    ok(&l, "set_params", json!({"component": "B1", "params": {"mass": "[m]"}}));
    let def_raw = ok(
        &l,
        "define_optimization",
        json!({
            "vars": "[{\"param\": \"m\", \"kind\": \"continuous\", \"lo\": 1.0, \"hi\": 5.0, \"unit\": \"kg\"}]",
            "objectives": "[{\"name\": \"m_obj\", \"expr\": \"m\", \"goal\": \"minimize\"}]",
            "settings": "{\"doe_sampler\": \"sobol\", \"doe_samples\": 4}"
        }),
    );
    let def_j: Value = serde_json::from_str(&def_raw).expect("valid JSON");
    assert_eq!(def_j["ok"], json!(true));
}

#[test]
fn stringified_param_values_for_vec3_and_functions_are_accepted() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "param_coercion"}));
    ok(&l, "add_component", json!({"kind": "body", "name": "B"}));
    ok(&l, "add_component", json!({"kind": "applied_torque", "name": "T"}));
    ok(&l, "set_case_param", json!({"name": "a", "value": 1.5}));
    ok(&l, "set_case_param", json!({"name": "b", "value": 2.5}));
    ok(&l, "set_case_param", json!({"name": "c", "value": 3.5}));

    // Vec3 as stringified JSON array or JSON object
    ok(&l, "set_params", json!({"component": "B", "params": {"pos": "[1, 2, 3]"}}));
    assert!(ok(&l, "get_component", json!({"component": "B"})).contains("pos = (1, 2, 3)"));
    ok(&l, "set_param", json!({"component": "B", "key": "pos", "value": "{\"x\": 4, \"y\": 5, \"z\": 6}"}));
    assert!(ok(&l, "get_component", json!({"component": "B"})).contains("pos = (4, 5, 6)"));

    // Vec3 case parameter expression "[a; b; c]" still works, while "[a]" is still rejected
    ok(&l, "set_params", json!({"component": "B", "params": {"pos": "[a; b; c]"}}));
    assert!(ok(&l, "get_component", json!({"component": "B"})).contains("pos = [a; b; c]"));
    let e = call(&l, "set_params", json!({"component": "B", "params": {"pos": "[a]"}})).unwrap_err();
    assert!(e.contains("';'"), "{e}");

    // Function as stringified JSON object and stringified table array
    ok(
        &l,
        "set_params",
        json!({"component": "T", "params": {"torque": "{\"type\": \"sine\", \"amp\": 2, \"freq\": 5}"}}),
    );
    let g = ok(&l, "get_component", json!({"component": "T"}));
    assert!(g.contains("sine(amp=2, freq=5 Hz"), "{g}");

    ok(&l, "set_param", json!({"component": "T", "key": "torque", "value": "[[0, 0], [1, 10]]"}));
    let g = ok(&l, "get_component", json!({"component": "T"}));
    assert!(g.contains("table (0, 0) (1, 10)"), "{g}");

    // Function as stringified object with a case parameter expression inside
    ok(
        &l,
        "set_params",
        json!({"component": "T", "params": {"torque": "{\"type\": \"sine\", \"amp\": \"[a]\", \"freq\": 2}"}}),
    );
    let g = ok(&l, "get_component", json!({"component": "T"}));
    assert!(g.contains("sine("), "{g}");

    // Function as case parameter reference still works
    ok(&l, "set_params", json!({"component": "T", "params": {"torque": "[a]"}}));
    assert!(ok(&l, "get_component", json!({"component": "T"})).contains("torque = [a]"));
}

#[test]
fn invalid_stringified_args_are_still_rejected_and_text_is_preserved() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "strict_checks"}));
    ok(&l, "add_component", json!({"kind": "gas_pipe", "name": "AirFilterPipe"}));

    // Malformed JSON string for object argument is still rejected cleanly
    let e = call(&l, "set_params", json!({"component": "AirFilterPipe", "params": "{\"dx\": 0.02"})).unwrap_err();
    assert!(e.contains("must be of type object"), "{e}");

    // JSON array string where an object is required is still rejected
    let e = call(&l, "set_params", json!({"component": "AirFilterPipe", "params": "[1, 2, 3]"})).unwrap_err();
    assert!(e.contains("must be of type object"), "{e}");

    // JSON object string where an array is required is still rejected
    let e = call(&l, "set_study", json!({"gravity": "{\"x\": 1}"})).unwrap_err();
    assert!(e.contains("must be of type array"), "{e}");

    // String arguments that happen to look like JSON stay plain strings
    let r = ok(&l, "set_model_info", json!({"description": "{\"note\": 1}"}));
    assert!(r.contains("strict_checks"), "{r}");

    // Missing required argument and unknown argument checks remain intact
    let e = call(&l, "set_params", json!({"component": "AirFilterPipe"})).unwrap_err();
    assert!(e.contains("missing required argument 'params'"), "{e}");
    let e = call(&l, "set_params", json!({"component": "AirFilterPipe", "params": "{\"dx\": 0.02}", "bogus": 1}))
        .unwrap_err();
    assert!(e.contains("unknown argument 'bogus'"), "{e}");
}

#[test]
fn describe_component_lists_channels_of_skipped_kinds() {
    let l = Local::new();
    // fixed lists come from the bearing laws themselves
    let d = ok(&l, "describe_component", json!({"kind": "bearing_rolling"}));
    assert!(d.contains("radial force Fr [N]") && d.contains("min film thickness [m]"), "{d}");
    let d = ok(&l, "describe_component", json!({"kind": "bearing_journal"}));
    // dimensionless channels are listed without a unit bracket
    assert!(
        d.contains("eccentricity ratio, attitude angle [deg]")
            && d.contains("Sommerfeld number, friction torque [N·m]"),
        "{d}"
    );
    assert!(!d.contains("Sommerfeld number ["), "{d}");
    // standalone solvers and spectra: a note naming the real channels / curves
    let d = ok(&l, "describe_component", json!({"kind": "pde_field_2d"}));
    assert!(d.contains("probe") && d.contains("heat inflow"), "{d}");
    let d = ok(&l, "describe_component", json!({"kind": "fvm_flow_2d"}));
    assert!(d.contains("u probe") && d.contains("pressure drop inlet-outlet"), "{d}");
    let d = ok(&l, "describe_component", json!({"kind": "duct_pipe"}));
    assert!(d.contains("transmission loss") && d.contains("input impedance"), "{d}");
    let d = ok(&l, "describe_component", json!({"kind": "rayl_radiator"}));
    assert!(d.contains("radiation efficiency") && d.contains("SPL at point"), "{d}");
    let d = ok(&l, "describe_component", json!({"kind": "th_s2s_enclosure"}));
    assert!(d.contains("radiation heat flow"), "{d}");
}

#[test]
fn field_rom_tools_check_their_input() {
    let l = Local::new();
    // no results yet: the error says what to run
    let e = call(&l, "train_field_rom", json!({"name": "f"})).unwrap_err();
    assert!(e.contains("no results") && e.contains("run_study"), "{e}");
    let e = call(&l, "train_field_rom", json!({"name": "f", "source": "channels"})).unwrap_err();
    assert!(e.contains("channels"), "{e}");
    let e = call(&l, "train_field_rom", json!({"name": "f", "source": "bogus"})).unwrap_err();
    assert!(e.contains("source"), "{e}");
    // saving and exporting need a trained ROM
    let e = call(&l, "save_rom", json!({"name": "missing", "path": "x.omprom"})).unwrap_err();
    assert!(e.contains("no ROM 'missing'"), "{e}");
    let e = call(&l, "export_rom", json!({"name": "missing", "format": "c99", "path": "x.h"})).unwrap_err();
    assert!(e.contains("no ROM 'missing'"), "{e}");
}

#[test]
fn scalar_rom_saves_and_exports() {
    let l = Local::new();
    let dir = std::env::temp_dir().join(format!("omp_rom_tools_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    ok(
        &l,
        "train_rom",
        json!({"name": "lin", "param_names": ["a"], "bounds": [[0, 1]], "inputs": [[0.0], [0.25], [0.5], [0.75], [1.0]], "outputs": [[1.0, 0.0], [1.5, 0.5], [2.0, 1.0], [2.5, 1.5], [3.0, 2.0]]}),
    );
    let rom = dir.join("lin.omprom");
    let r = ok(&l, "save_rom", json!({"name": "lin", "path": rom.to_string_lossy()}));
    assert!(r.contains("ctl_rom") && rom.is_file(), "{r}");
    let h = dir.join("lin.h");
    ok(&l, "export_rom", json!({"name": "lin", "format": "c99", "path": h.to_string_lossy(), "prefix": "lin"}));
    assert!(std::fs::read_to_string(&h).unwrap().contains("lin_decode"));
    let o = dir.join("lin.onnx");
    ok(&l, "export_rom", json!({"name": "lin", "format": "onnx", "path": o.to_string_lossy()}));
    assert!(std::fs::metadata(&o).unwrap().len() > 0);
    let e = call(&l, "export_rom", json!({"name": "lin", "format": "pdf", "path": dir.join("x").to_string_lossy()}))
        .unwrap_err();
    assert!(e.contains("format"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}
