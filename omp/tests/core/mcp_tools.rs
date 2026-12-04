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
    let d = ok(&l, "describe_component", json!({"kind": "beam"}));
    assert!(d.contains("Rayleigh"), "{d}");
    // a long description is not cut at 500 characters
    let d = ok(&l, "describe_component", json!({"kind": "ref_compressor"}));
    assert!(!d.contains("more characters]\nports:"), "{d}");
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
    // rho is the key of beams and plates, density that of bodies
    let r = ok(&l, "set_params", json!({"component": "B", "params": {"rho": 2700}}));
    assert!(r.contains("density=2700"), "{r}");
    ok(&l, "add_component", json!({"kind": "beam", "name": "Bm"}));
    let r = ok(&l, "set_params", json!({"component": "Bm", "params": {"density": 2700}}));
    assert!(r.contains("rho=2700"), "{r}");
    // positions: center / location / origin name the position of a body
    let r = ok(&l, "set_params", json!({"component": "B", "params": {"center": [1, 2, 3]}}));
    assert!(r.contains("pos="), "{r}");
}

#[test]
fn numbers_accept_a_unit_suffix() {
    let l = Local::new();
    ok(&l, "add_component", json!({"kind": "body", "name": "B", "params": {"shape": "Sphere"}}));
    ok(&l, "set_params", json!({"component": "B", "params": {"radius": "20 mm"}}));
    let g = ok(&l, "get_component", json!({"component": "B"}));
    assert!(g.contains("radius = 0.02"), "{g}");
    ok(&l, "set_params", json!({"component": "B", "params": {"radius": "1.5cm"}}));
    assert!(ok(&l, "get_component", json!({"component": "B"})).contains("radius = 0.015"));
    // a unit of another kind is refused with the expected unit named
    let e = call(&l, "set_params", json!({"component": "B", "params": {"radius": "5 kg"}})).unwrap_err();
    assert!(e.contains("in m"), "{e}");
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
        for w in ["control signal", "refrigerant line", "shaft_body", "el_ground", "OpenCL", "heat interface also"] {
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
    eprintln!("channels listed for {with} kinds in {:.1} s; not listed for {}: {without:?}", t0.elapsed().as_secs_f64(), without.len());
    // most kinds are probed (the rest need other components around them or hardware)
    assert!(with * 2 > omp::library::library().len(), "only {with} kinds list channels; without: {without:?}");
}

#[test]
fn prompts_carry_the_layout_rules() {
    for p in [omp::mcp::prompt::SERVER_INSTRUCTIONS, omp::mcp::prompt::SYSTEM_PROMPT] {
        for w in ["arrange_layout", "left to right", "line crossings", "overlaps", "lines through boxes", "descriptive name"] {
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
    assert!(d.description.contains("box sizes by role") && d.description.contains("left to right"), "{}", d.description);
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
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.json");
    ok(&l, "save_model", json!({"path": path.display().to_string()}));
    let a = Attachment::from_path(&path).unwrap();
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
