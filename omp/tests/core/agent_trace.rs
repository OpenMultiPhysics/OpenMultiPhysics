//! Integration tests for the Agent Trace subsystem (`omp::mcp::trace`) and its MCP tools
//! (`trace_plan`, `trace_log`, `trace_search`, `trace_get`, `trace_export`).
//!
//! Reference physics for the end-to-end DC circuit workflow (Ohm's law / voltage divider):
//! a 10 V DC source driving two series resistors R1 = 1 kOhm and R2 = 1 kOhm yields
//! I = V / (R1 + R2) = 5.0 mA and V_R2 = V * R2 / (R1 + R2) = 5.0 V (exact linear MNA solution,
//! tolerance 1e-9 V / 1e-12 A for floating-point round-off).

use omp::mcp::tools::{Access, Local, call_tool, check_args, tool_def, tool_defs};
use omp::mcp::trace::{
    self, AgentTrace, CorrectionSource, ModelLinkRole, ModelSnapshot, RunLink, TraceQuery,
    TraceStatus, TraceStepKind, context_brief, diff_snapshots, import_trace, list_traces,
    load_trace, save_trace, search_traces,
};
use omp::model::{Project, StudyKind, Value};
use serde_json::{Value as Json, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const TRACE_TOOLS: [&str; 5] = [
    "trace_plan",
    "trace_log",
    "trace_search",
    "trace_get",
    "trace_export",
];

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("omp_trace_test_{}_{tag}_{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp trace dir");
    dir
}

/// Cleans up a per-test scratch directory on drop without touching process environment variables.
struct TempDirGuard {
    dir: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        TempDirGuard { dir: unique_temp_dir(tag) }
    }

    fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Scopes `trace::traces_dir()` and active-trace state to the current thread using an isolated
/// per-test scratch directory (no process-global env mutation and no `unsafe`).
///
/// Field declaration order drops `_guard` first (restoring thread-local trace state) before `dir`
/// removes the scratch directory on disk.
struct ScopedTraceDir {
    _guard: trace::ThreadTraceDirGuard,
    dir: TempDirGuard,
}

impl ScopedTraceDir {
    fn new(tag: &str) -> Self {
        let dir = TempDirGuard::new(tag);
        let guard = trace::enter_thread_traces_dir(dir.path().to_path_buf());
        ScopedTraceDir { _guard: guard, dir }
    }

    fn dir(&self) -> &Path {
        self.dir.path()
    }
}

fn call(l: &Local, tool: &str, args: Json) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Json) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

#[test]
fn trace_tool_schemas_are_strict_and_complete() {
    let all_defs = tool_defs();

    for name in TRACE_TOOLS {
        assert!(
            all_defs.iter().any(|d| d.name == name),
            "expected tool '{name}' to be registered in tool_defs()"
        );
        let def = tool_def(name).unwrap_or_else(|| panic!("tool_def('{name}') returned None"));
        assert!(
            def.description.len() > 30,
            "{name}: description too short: {}",
            def.description
        );
        assert_eq!(def.schema["type"], "object", "{name}: schema type must be object");
        assert_eq!(
            def.schema["additionalProperties"], false,
            "{name}: schema must set additionalProperties = false"
        );

        let props = def.schema["properties"]
            .as_object()
            .unwrap_or_else(|| panic!("{name}: missing properties object"));
        let required = def.schema["required"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: missing required array"));

        for req in required {
            let key = req.as_str().unwrap_or_else(|| panic!("{name}: non-string required key {req}"));
            assert!(
                props.contains_key(key),
                "{name}: required key '{key}' is not declared in properties"
            );
        }

        for (prop_name, prop_schema) in props {
            let desc = prop_schema
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            assert!(
                !desc.trim().is_empty(),
                "{name}.{prop_name}: property description must be non-empty"
            );
        }

        let mcp_entry = def.mcp();
        assert_eq!(mcp_entry["name"], name);
        assert!(mcp_entry["inputSchema"].is_object());
    }

    // Nested plan step item schema is also strict.
    let plan_def = tool_def("trace_plan").unwrap();
    let step_item = &plan_def.schema["properties"]["steps"]["items"];
    assert_eq!(step_item["additionalProperties"], false);
    let step_props = step_item["properties"].as_object().unwrap();
    assert!(step_props.contains_key("title"));
    assert_eq!(step_item["required"], json!(["title"]));

    // `check_args` enforces required keys and rejects unknown keys on every trace tool.
    assert!(
        check_args(plan_def, &json!({"steps": [{"title": "Build model"}]})).is_ok(),
        "valid trace_plan args should pass"
    );
    let err = check_args(plan_def, &json!({})).unwrap_err();
    assert!(err.contains("missing required argument 'steps'"), "{err}");
    let err = check_args(plan_def, &json!({"steps": [], "bogus_key": 1})).unwrap_err();
    assert!(err.contains("unknown argument 'bogus_key'"), "{err}");

    let log_def = tool_def("trace_log").unwrap();
    assert!(
        check_args(log_def, &json!({"kind": "decision", "title": "Resistor sizing"})).is_ok(),
        "valid trace_log args should pass"
    );
    let err = check_args(log_def, &json!({})).unwrap_err();
    assert!(err.contains("missing required argument 'kind'"), "{err}");
    let err = check_args(log_def, &json!({"kind": "decision"})).unwrap_err();
    assert!(err.contains("missing required argument 'title'"), "{err}");
    let err = check_args(log_def, &json!({"kind": "note", "title": "t", "extra": true})).unwrap_err();
    assert!(err.contains("unknown argument 'extra'"), "{err}");

    for name in ["trace_search", "trace_get", "trace_export"] {
        let def = tool_def(name).unwrap();
        assert!(check_args(def, &json!({})).is_ok(), "{name} should accept empty args");
        let err = check_args(def, &json!({"unexpected_field": 42})).unwrap_err();
        assert!(err.contains("unknown argument 'unexpected_field'"), "{name}: {err}");
    }
}

#[test]
fn non_trace_tools_do_not_pollute_store_without_active_trace() {
    let guard = ScopedTraceDir::new("no_pollution");
    assert!(trace::active_trace_id().is_none(), "active trace should be cleared");

    let l = Local::new();
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R1"}));
    ok(&l, "set_params", json!({"component": "R1", "params": {"r": 2200.0}}));
    let val = ok(&l, "validate_model", json!({}));
    assert!(val.contains("Electrical Ground"), "unexpected validate_model output: {val}");

    assert!(
        list_traces(guard.dir()).is_empty(),
        "non-trace tool calls must not create trace files when no active trace is attached"
    );
    let json_files: Vec<PathBuf> = std::fs::read_dir(guard.dir())
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    assert!(json_files.is_empty(), "expected zero trace files on disk, found {json_files:?}");
}

#[test]
fn end_to_end_engineering_workflow_trace_linking_problems_and_runs() {
    let guard = ScopedTraceDir::new("e2e_workflow");
    let export_guard = TempDirGuard::new("e2e_export");
    let import_guard = TempDirGuard::new("e2e_import");

    let l = Local::new();
    ok(&l, "new_model", json!({"name": "VoltageDividerTrace"}));

    // 1. Start an active trace via `trace_plan` with 3 engineering steps.
    let plan_out = ok(
        &l,
        "trace_plan",
        json!({
            "title": "Voltage divider static DC verification",
            "steps": [
                {"title": "Build voltage divider circuit", "status": "in_progress", "note": "10 V source with two 1 kOhm resistors"},
                {"title": "Validate circuit and fix reference node", "status": "pending"},
                {"title": "Run DC static study and verify midpoint voltage", "status": "pending"}
            ]
        }),
    );
    assert!(plan_out.contains("plan (3 steps)"), "{plan_out}");
    let tid = trace::active_trace_id().expect("trace_plan should activate a trace");

    // 2. Build a pure-circuit resistor divider intentionally missing `el_ground`.
    ok(&l, "add_component", json!({"kind": "el_vsource", "name": "V1", "params": {"dc": 10.0}}));
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R1", "params": {"r": 1000.0}}));
    ok(&l, "add_component", json!({"kind": "el_resistor", "name": "R2", "params": {"r": 1000.0}}));
    ok(&l, "connect", json!({"a": "V1", "b": "R1", "interface_a": "p", "interface_b": "p"}));
    ok(&l, "connect", json!({"a": "R1", "b": "R2", "interface_a": "n", "interface_b": "p"}));
    ok(&l, "connect", json!({"a": "R2", "b": "V1", "interface_a": "n", "interface_b": "n"}));

    let val_err = ok(&l, "validate_model", json!({}));
    assert!(
        val_err.contains("(errors block a run)") && val_err.contains("Electrical Ground"),
        "expected missing Electrical Ground error, got: {val_err}"
    );

    // Verify `trace_get` and persisted `AgentTrace` automatically captured the validation problem.
    let get_before_fix = ok(&l, "trace_get", json!({"id": "current"}));
    assert!(
        get_before_fix.contains("problems:") && get_before_fix.contains("[open]") && get_before_fix.contains("Electrical Ground"),
        "trace_get should report open validation problem:\n{get_before_fix}"
    );
    let loaded = load_trace(guard.dir(), &tid).expect("load active trace");
    assert!(
        loaded.problems.iter().any(|p| {
            p.source == "validation"
                && p.tool_name.as_deref() == Some("validate_model")
                && !p.resolved
                && p.summary.contains("Electrical Ground")
        }),
        "expected unresolved validation problem in trace.problems, got: {:?}",
        loaded.problems
    );

    // 3. Add `el_ground`, wire it, and resolve the problem explicitly via `trace_log`.
    ok(&l, "add_component", json!({"kind": "el_ground", "name": "GND"}));
    ok(&l, "connect", json!({"a": "GND", "b": "V1", "interface_a": "p", "interface_b": "n"}));
    ok(
        &l,
        "trace_log",
        json!({
            "kind": "problem",
            "title": "Electrical Ground",
            "resolution": "Added el_ground reference node",
            "resolved": true
        }),
    );

    let loaded = load_trace(guard.dir(), &tid).expect("load trace after resolution");
    assert!(
        loaded.problems.iter().any(|p| {
            p.source == "validation"
                && p.resolved
                && p.summary.contains("Electrical Ground")
                && p.resolution.as_deref() == Some("Added el_ground reference node")
        }),
        "expected Electrical Ground validation problem to be resolved, got: {:?}",
        loaded.problems
    );
    let val_ok = ok(&l, "validate_model", json!({}));
    assert!(val_ok.contains("ready to run"), "{val_ok}");

    // 4. Record an engineering decision with alternatives, rationale, and search tags.
    ok(
        &l,
        "trace_log",
        json!({
            "kind": "decision",
            "title": "Divider resistor sizing",
            "chosen": "1 kOhm / 1 kOhm",
            "alternatives": ["100 Ohm / 100 Ohm", "10 kOhm / 10 kOhm"],
            "rationale": "Balances quiescent power and source impedance",
            "tags": ["circuit", "divider"]
        }),
    );

    // 5. Run DC static study and verify `RunLink` + matching `ModelLink` SHA-256 + Ohm's law values.
    ok(&l, "set_study", json!({"kind": "static"}));
    let run_out = ok(&l, "run_study", json!({}));
    assert!(!run_out.contains("FAILED"), "static divider run failed: {run_out}");

    // Verify exact DC voltage divider physics from stored results: V_R2 = 5.0 V, I = 5.0 mA.
    let dc_vals = l
        .edit(
            "check_divider_results",
            Box::new(|c| {
                let r = c.results.first().ok_or("no case result stored")?;
                let find = |comp: &str, ch: &str| -> Result<f64, String> {
                    let k = r
                        .channels
                        .iter()
                        .position(|d| d.comp == comp && d.name == ch)
                        .ok_or_else(|| format!("missing channel {comp} | {ch}"))?;
                    r.data[k].last().copied().ok_or_else(|| format!("empty channel {comp} | {ch}"))
                };
                Ok(json!({
                    "v_r2": find("R2", "voltage")?,
                    "i_r2": find("R2", "current")?,
                }))
            }),
        )
        .expect("read static divider channels");
    let v_r2 = dc_vals["v_r2"].as_f64().unwrap();
    let i_r2 = dc_vals["i_r2"].as_f64().unwrap();
    // MNA adds gmin = 1e-12 S to ground on every node, shifting a 1 kOhm / 1 kOhm divider by 2.5e-9 V.
    assert!((v_r2 - 5.0).abs() < 1e-8, "V_R2 = {v_r2} V vs analytic 5.0 V");
    assert!((i_r2 - 5e-3).abs() < 1e-11, "I_R2 = {i_r2} A vs analytic 5e-3 A");

    let loaded = load_trace(guard.dir(), &tid).expect("load trace after run_study");
    let run_link = loaded
        .run_links
        .iter()
        .rev()
        .find(|r| r.tool_name == "run_study" && r.model_name == "VoltageDividerTrace")
        .unwrap_or_else(|| panic!("expected RunLink for VoltageDividerTrace, got: {:?}", loaded.run_links));
    assert_eq!(run_link.status, "ok", "run_link: {run_link:?}");
    assert_eq!(run_link.study_kind, "Static", "run_link: {run_link:?}");
    assert_eq!(run_link.model_sha256.len(), 64, "expected full SHA-256 hex");
    assert!(
        loaded
            .model_links
            .iter()
            .any(|m| m.role == ModelLinkRole::Run && m.model_sha256 == run_link.model_sha256),
        "expected ModelLink(Run) with matching SHA-256 {}, got: {:?}",
        run_link.model_sha256,
        loaded.model_links
    );
    let run_sha = run_link.model_sha256.clone();

    // Mark all plan steps done for the final record.
    ok(
        &l,
        "trace_plan",
        json!({
            "title": "Voltage divider static DC verification",
            "steps": [
                {"title": "Build voltage divider circuit", "status": "done", "note": "10 V source with two 1 kOhm resistors"},
                {"title": "Validate circuit and fix reference node", "status": "done", "note": "Added el_ground"},
                {"title": "Run DC static study and verify midpoint voltage", "status": "done", "note": "V_R2 = 5.0 V, I = 5.0 mA"}
            ]
        }),
    );

    // 6. Simulate a manual engineer edit on a cloned `Project`, diff snapshots, and save an
    //    auto-detected `EngineerCorrection`.
    let project_json = l
        .edit(
            "clone_project",
            Box::new(|c| serde_json::to_value(&*c.project).map_err(|e| e.to_string())),
        )
        .expect("serialize project");
    let before_project: Project = serde_json::from_value(project_json).expect("deserialize project");
    let before_snap = ModelSnapshot::from_project(&before_project, None);
    let mut after_project = before_project.clone();
    let r2_comp = after_project
        .components
        .iter_mut()
        .find(|c| c.name == "R2")
        .expect("R2 component in cloned project");
    r2_comp.params.insert("r".into(), Value::Num(2200.0));
    let after_snap = ModelSnapshot::from_project(&after_project, None);
    assert_ne!(before_snap.sha256, after_snap.sha256);

    let diff_lines = diff_snapshots(&before_snap, &after_snap);
    assert!(
        diff_lines.iter().any(|line| line.contains("R2") && line.contains(".r:") && line.contains("1000") && line.contains("2200")),
        "expected diff_lines to name component R2 and parameter r (1000 -> 2200), got: {diff_lines:?}"
    );

    let mut edited_trace = load_trace(guard.dir(), &tid).expect("load trace for correction");
    edited_trace.record_correction(
        CorrectionSource::AutoDetected,
        "Engineer raised R2 to 2.2 kOhm",
        "Shift divider ratio from 0.5 to 0.6875",
        diff_lines.clone(),
        Some(before_snap.sha256.clone()),
        Some(after_snap.sha256.clone()),
    );
    save_trace(guard.dir(), &edited_trace).expect("save trace with correction");

    let reloaded = load_trace(guard.dir(), &tid).expect("reload trace with correction");
    assert!(
        reloaded.corrections.iter().any(|c| {
            c.source == CorrectionSource::AutoDetected
                && c.diff_lines.iter().any(|line| line.contains("R2.r"))
        }),
        "expected persisted AutoDetected EngineerCorrection with R2.r diff, got: {:?}",
        reloaded.corrections
    );

    // 7. Verify `trace_search` across keyword, `this_model`, structured filters, and non-match.
    let s_kw = ok(&l, "trace_search", json!({"query": "divider"}));
    assert!(
        s_kw.contains(&tid) && s_kw.contains("    * ") && s_kw.contains("Divider resistor sizing"),
        "keyword search 'divider' should hit trace with snippets:\n{s_kw}"
    );

    let s_model = ok(&l, "trace_search", json!({"this_model": true}));
    assert!(
        s_model.contains(&tid) && s_model.contains("VoltageDividerTrace"),
        "this_model search should match open model:\n{s_model}"
    );

    let s_filters = ok(
        &l,
        "trace_search",
        json!({"has_problems": true, "has_corrections": true, "has_runs": true}),
    );
    assert!(
        s_filters.contains(&tid),
        "combined problem/correction/run filter should match trace:\n{s_filters}"
    );

    let s_miss = ok(&l, "trace_search", json!({"query": "supersonic_nonexistent_xyz"}));
    assert!(
        s_miss.contains("no matching traces found"),
        "non-matching query should return no matches, got:\n{s_miss}"
    );

    // 8. Verify `trace_export` to inline Markdown, Markdown file, and JSON file + `import_trace`.
    let md_inline = ok(&l, "trace_export", json!({"id": "current", "format": "markdown"}));
    let short_sha = &run_sha[..12];
    for expected in [
        "# Agent Trace: Voltage divider static DC verification",
        short_sha,
        "## Execution Plan",
        "- [x] **Build voltage divider circuit**",
        "## Decisions & Options Considered",
        "Divider resistor sizing",
        "1 kOhm / 1 kOhm",
        "100 Ohm / 100 Ohm",
        "10 kOhm / 10 kOhm",
        "Balances quiescent power and source impedance",
        "## Problems & Resolutions",
        "Electrical Ground",
        "Added el_ground reference node",
        "## Engineer Corrections",
        "auto-detected",
        "~ R2.r: 1000 -> 2200",
        "## Linked Simulation Runs",
        "`run_study`",
        "Static",
    ] {
        assert!(
            md_inline.contains(expected),
            "exported Markdown missing '{expected}':\n{md_inline}"
        );
    }

    let md_file = export_guard.path().join("divider_trace.md");
    let md_file_msg = ok(
        &l,
        "trace_export",
        json!({"id": "current", "format": "markdown", "path": md_file.display().to_string()}),
    );
    assert!(md_file_msg.contains("exported trace"), "{md_file_msg}");
    let md_disk = std::fs::read_to_string(&md_file).expect("read exported Markdown file");
    assert_eq!(md_disk, md_inline, "file export should match inline Markdown export");

    let json_file = export_guard.path().join("divider_trace.json");
    let json_file_msg = ok(
        &l,
        "trace_export",
        json!({"id": "current", "format": "json", "path": json_file.display().to_string()}),
    );
    assert!(json_file_msg.contains("as json"), "{json_file_msg}");
    assert!(json_file.is_file(), "JSON export file should exist");

    // Path validation: mismatched extension and non-existent parent directory must be rejected.
    let bad_md_ext = export_guard.path().join("divider_trace.sh");
    let err_md_ext = call(
        &l,
        "trace_export",
        json!({"id": "current", "format": "markdown", "path": bad_md_ext.display().to_string()}),
    )
    .unwrap_err();
    assert!(!err_md_ext.is_empty() && !bad_md_ext.exists(), "expected markdown .sh rejection: {err_md_ext}");

    let bad_json_ext = export_guard.path().join("divider_trace.txt");
    let err_json_ext = call(
        &l,
        "trace_export",
        json!({"id": "current", "format": "json", "path": bad_json_ext.display().to_string()}),
    )
    .unwrap_err();
    assert!(!err_json_ext.is_empty() && !bad_json_ext.exists(), "expected json .txt rejection: {err_json_ext}");

    let missing_parent = export_guard.path().join("nonexistent_subdir").join("divider_trace.md");
    let err_parent = call(
        &l,
        "trace_export",
        json!({"id": "current", "format": "markdown", "path": missing_parent.display().to_string()}),
    )
    .unwrap_err();
    assert!(!err_parent.is_empty() && !missing_parent.exists(), "expected missing-parent rejection: {err_parent}");

    let imported = import_trace(import_guard.path(), &json_file).expect("import exported trace JSON");
    assert_eq!(imported.format, trace::FORMAT);
    assert_eq!(imported.title, "Voltage divider static DC verification");
    assert!(imported.decisions.iter().any(|d| d.title == "Divider resistor sizing"));
    assert!(imported.problems.iter().any(|p| p.resolved && p.resolution.as_deref() == Some("Added el_ground reference node")));
    assert!(imported.corrections.iter().any(|c| c.source == CorrectionSource::AutoDetected));
    assert!(imported.run_links.iter().any(|r| r.model_sha256 == run_sha));
    assert_eq!(list_traces(import_guard.path()).len(), 1);
}

#[test]
fn trace_search_ranks_multiple_projects_and_reuses_prior_fixes() {
    let dir_guard = TempDirGuard::new("multi_project_search");
    let dir = dir_guard.path();

    // Project 1: Gearbox CFD splash lubrication (pinned, full workflow records).
    let mut p_gb = Project::default();
    p_gb.name = "GearboxSplashLubrication".into();
    p_gb.study.kind = StudyKind::Transient;
    p_gb.add("cfd_domain", [0.0, 0.0]);
    let snap_gb = ModelSnapshot::from_project(&p_gb, Some(Path::new("/projects/gearbox_lubrication.json")));

    let mut t_gb = AgentTrace::new(
        "Stabilize splash lubrication CFD model for helical gearbox with voxel refinement",
        "Anthropic",
        Some(&snap_gb),
    );
    t_gb.add_tags(&["lubrication".into(), "gearbox".into(), "convergence".into()]);
    t_gb.record_decision(
        "Lattice relaxation and turbulence closure",
        "Smagorinsky LES with tau = 0.62",
        vec!["BGK tau = 0.505".into(), "TRT magic = 0.25".into()],
        "Controls high-shear velocity gradients around gear tooth mesh",
        Some(snap_gb.sha256.clone()),
    );
    t_gb.record_problem(
        "run_failure",
        Some("run_study".into()),
        "Courant lattice velocity exceeded stability bound in oil splash zone",
        "Max lattice velocity reached 0.34 > 0.25 limit",
    );
    t_gb.resolve_problem(
        Some("Courant"),
        "Applied voxel refinement dx = 1 mm and halved dt for stable lubrication splash",
    );
    t_gb.record_correction(
        CorrectionSource::AutoDetected,
        "Engineer raised sump oil fill depth",
        "Matched test-rig sight glass level before lubrication run",
        vec!["~ Housing.fill_depth: 0.04 -> 0.055".into()],
        Some(snap_gb.sha256.clone()),
        Some("fedcba9876540000".into()),
    );
    t_gb.link_run(RunLink {
        timestamp: t_gb.updated_utc.clone(),
        tool_name: "run_study".into(),
        study_kind: "Transient".into(),
        model_name: p_gb.name.clone(),
        model_sha256: snap_gb.sha256.clone(),
        case_count: 1,
        status: "ok".into(),
        duration_ms: 1420,
        summary: "Gearbox splash lubrication converged after voxel refinement".into(),
    });
    t_gb.pinned = true;
    t_gb.finish(
        TraceStatus::Completed,
        Some("Splash lubrication stabilized after voxel refinement and sump fill update."),
    );
    save_trace(dir, &t_gb).expect("save gearbox trace");

    // Project 2: Cantilever FEA modal analysis (mentions "refinement" only in a low-weight note).
    let mut p_fe = Project::default();
    p_fe.name = "CantileverModalBeam".into();
    p_fe.study.kind = StudyKind::Modal;
    p_fe.add("fe_line", [0.0, 0.0]);
    let snap_fe = ModelSnapshot::from_project(&p_fe, Some(Path::new("/projects/cantilever_modal.json")));

    let mut t_fe = AgentTrace::new(
        "Extract first four bending eigenfrequencies of steel cantilever beam",
        "OpenAI",
        Some(&snap_fe),
    );
    t_fe.add_tags(&["modal".into(), "vibration".into()]);
    t_fe.record_decision(
        "Beam element choice",
        "Euler-Bernoulli 2-node beam",
        vec!["Timoshenko beam".into(), "Hex8 solid mesh".into()],
        "Slenderness L/h = 40 keeps shear deformation below 0.5%",
        Some(snap_fe.sha256.clone()),
    );
    t_fe.record_problem(
        "validation",
        Some("validate_model".into()),
        "Unconstrained rigid-body modes at cantilever root",
        "Fixed support not attached to end A",
    );
    t_fe.resolve_problem(Some("rigid-body"), "Attached fixed_support to Beam end A");
    t_fe.add_step(
        TraceStepKind::Note,
        "Checked mesh refinement sensitivity",
        "First mode frequency changed by < 0.1% at 20 elements",
        None,
        None,
        Some(true),
        None,
        Some(snap_fe.sha256.clone()),
    );
    save_trace(dir, &t_fe).expect("save cantilever trace");

    // Project 3: Thermal heatsink sizing.
    let mut p_th = Project::default();
    p_th.name = "ExtrudedAlHeatsink".into();
    p_th.study.kind = StudyKind::Static;
    p_th.add("th_mass", [0.0, 0.0]);
    let snap_th = ModelSnapshot::from_project(&p_th, Some(Path::new("/projects/heatsink.json")));

    let mut t_th = AgentTrace::new(
        "Size extruded aluminum heatsink fins for 65 W power module",
        "Anthropic",
        Some(&snap_th),
    );
    t_th.add_tags(&["heatsink".into(), "cooling".into()]);
    t_th.record_decision(
        "Natural-convection fin pitch",
        "6 mm fin spacing",
        vec!["3 mm dense fins".into(), "10 mm sparse fins".into()],
        "Matches Elenbaas vertical-plate optimum",
        Some(snap_th.sha256.clone()),
    );
    save_trace(dir, &t_th).expect("save heatsink trace");

    assert_eq!(list_traces(dir).len(), 3);

    // Relevance ranking: both gearbox and cantilever match "refinement", but gearbox matches
    // in prompt, resolution, run summary, final summary, and is pinned -> must rank strictly first.
    let hits = search_traces(dir, &TraceQuery { query: "refinement".into(), ..Default::default() });
    assert_eq!(hits.len(), 2, "expected gearbox and cantilever to match 'refinement': {hits:?}");
    assert_eq!(hits[0].summary.id, t_gb.id, "gearbox trace must rank first");
    assert_eq!(hits[1].summary.id, t_fe.id, "cantilever trace must rank second");
    assert!(
        hits[0].score > hits[1].score,
        "expected strictly higher relevance score for gearbox ({}) vs cantilever ({})",
        hits[0].score,
        hits[1].score
    );

    // Domain-specific queries rank the matching project first.
    let hits_fe = search_traces(
        dir,
        &TraceQuery { query: "cantilever modal Euler-Bernoulli".into(), ..Default::default() },
    );
    assert_eq!(hits_fe.len(), 1);
    assert_eq!(hits_fe[0].summary.id, t_fe.id);

    let hits_th = search_traces(
        dir,
        &TraceQuery { query: "heatsink Elenbaas".into(), ..Default::default() },
    );
    assert_eq!(hits_th.len(), 1);
    assert_eq!(hits_th[0].summary.id, t_th.id);

    // Metadata filters: `model_name`, `model_sha256` (prefix and full), `tag` (case-insensitive),
    // `only_pinned`, and `limit`.
    let by_name = search_traces(
        dir,
        &TraceQuery { model_name: Some("CantileverModalBeam".into()), ..Default::default() },
    );
    assert_eq!(by_name.len(), 1);
    assert_eq!(by_name[0].summary.id, t_fe.id);

    let by_sha_prefix = search_traces(
        dir,
        &TraceQuery { model_sha256: Some(snap_th.sha256[..12].to_string()), ..Default::default() },
    );
    assert_eq!(by_sha_prefix.len(), 1);
    assert_eq!(by_sha_prefix[0].summary.id, t_th.id);

    let by_sha_full = search_traces(
        dir,
        &TraceQuery { model_sha256: Some(snap_gb.sha256.clone()), ..Default::default() },
    );
    assert_eq!(by_sha_full.len(), 1);
    assert_eq!(by_sha_full[0].summary.id, t_gb.id);

    let by_tag = search_traces(
        dir,
        &TraceQuery { tag: Some("FEA".into()), ..Default::default() },
    );
    assert_eq!(by_tag.len(), 1);
    assert_eq!(by_tag[0].summary.id, t_fe.id);

    let pinned_only = search_traces(
        dir,
        &TraceQuery { only_pinned: true, ..Default::default() },
    );
    assert_eq!(pinned_only.len(), 1);
    assert_eq!(pinned_only[0].summary.id, t_gb.id);

    let limited_2 = search_traces(dir, &TraceQuery { limit: 2, ..Default::default() });
    assert_eq!(limited_2.len(), 2, "limit = 2 should cap 3 matching traces to 2");
    let limited_1 = search_traces(dir, &TraceQuery { limit: 1, ..Default::default() });
    assert_eq!(limited_1.len(), 1, "limit = 1 should return 1 trace");
    assert_eq!(limited_1[0].summary.id, t_gb.id, "pinned trace should lead empty-query results");

    // `context_brief` exposes decisions, alternatives, resolved problems, and corrections for reuse.
    let brief = context_brief(&t_gb);
    for expected in [
        t_gb.id.as_str(),
        &snap_gb.sha256[..12],
        "Lattice relaxation and turbulence closure",
        "Smagorinsky LES with tau = 0.62",
        "BGK tau = 0.505",
        "TRT magic = 0.25",
        "Courant lattice velocity exceeded stability bound",
        "Applied voxel refinement dx = 1 mm",
        "Engineer raised sump oil fill depth",
        "~ Housing.fill_depth: 0.04 -> 0.055",
    ] {
        assert!(
            brief.contains(expected),
            "context_brief missing '{expected}':\n{brief}"
        );
    }
}
