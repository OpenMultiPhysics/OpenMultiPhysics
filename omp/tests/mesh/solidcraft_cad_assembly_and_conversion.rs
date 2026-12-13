//! SolidCraft embedded CAD submodule validation tests.
//!
//! Verifies:
//! 1. Real `solidcore` NURBS/B-rep parametric evaluation, exact analytical volume/area/inertia,
//!    live parametric rebuild (`parameters.change`), and undo/redo.
//! 2. Native STEP AP214/AP242 export & re-import round-trip via `solidcore-step`, and persistent
//!    `GeomSelector::CadFace` interface generation on `GeometryAsset`.
//! 3. End-to-end `CaseSetup` geometric parameter sweep -> unified material density -> SolidCraft
//!    joint migration (Grübler DOF M = 1) -> simulation prep -> `convert_assembly_to_project` ->
//!    live Chrono multibody transient run matching compound-pendulum oscillation period
//!    T(π/2) = 2π·√(I₀/(m·g·d))·(2/π)·K(sin(π/4)).
//! 4. MCP `cad_brep_command` end-to-end execution.

use crate::common::{period, rel};
use omp::geom::cad_bridge::{ConvertOptions, convert_assembly_to_project};
use omp::geom::solidcraft_bridge::{
    apply_casesetup_to_solidcraft, body_to_evaluated_solid, body_to_geometry_asset,
    evaluate_solidcraft_assembly_for_case, expose_solidcraft_params_to_project,
    host_to_assembly_asset, import_step_to_assembly,
};
use omp::materials::find_builtin_material;
use omp::mcp::tools::{Local, call_tool};
use omp::model::{Case, Integrator, Project, StudyKind};
use omp::run::run_case;
use omp::validate::validate;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use omp_cad::{
    AssemblyJoint, FluidVolumeMode, JointKind, extract_beam_centerline, extract_fluid_volume,
    heal_mesh, migrate_joints,
};
use serde_json::json;
use solidcraft_embed::SolidCraftHost;

#[test]
fn solidcraft_brep_parametric_rebuild_and_exact_mass_properties() {
    let mut host = SolidCraftHost::new("BrepBlock");
    host.add_parameter("L", "100 mm", "mm", "Length").expect("add L");
    host.add_parameter("W", "60 mm", "mm", "Width").expect("add W");
    host.add_parameter("H", "20 mm", "mm", "Height").expect("add H");
    host.add_parameter("R", "10 mm", "mm", "Bore radius").expect("add R");

    host.execute(
        "solid.box",
        json!({
            "length": "L",
            "width": "W",
            "height": "H",
            "center": [0.0, 0.0, 0.0],
            "operation": "new",
            "body_name": "Plate"
        }),
    )
    .expect("solid.box");
    host.execute(
        "solid.cylinder",
        json!({
            "radius": "R",
            "height": "H + 10 mm",
            "base": [0.0, 0.0, -15.0],
            "operation": "cut"
        }),
    )
    .expect("solid.cylinder cut");

    let bodies = host.bodies_si();
    assert_eq!(bodies.len(), 1, "expected 1 cut solid body");
    let b0 = &bodies[0];
    let v_exact_0 = 0.10 * 0.06 * 0.02 - std::f64::consts::PI * 0.01_f64.powi(2) * 0.02;
    let rel_err_0 = (b0.volume_m3 - v_exact_0).abs() / v_exact_0;
    assert!(
        rel_err_0 < 1e-4,
        "solidcore B-rep volume mismatch: got {:.8e}, expected {:.8e} (rel {:.3e})",
        b0.volume_m3,
        v_exact_0,
        rel_err_0
    );
    assert!(b0.faces_count >= 7, "cut plate should have >= 7 B-rep faces, got {}", b0.faces_count);
    assert!(b0.edges_count >= 12, "cut plate should have >= 12 B-rep edges, got {}", b0.edges_count);

    // Parametric rebuild: double length L = 200 mm -> exact updated volume
    host.set_parameter("L", "200 mm").expect("change L");
    let bodies_1 = host.bodies_si();
    let v_exact_1 = 0.20 * 0.06 * 0.02 - std::f64::consts::PI * 0.01_f64.powi(2) * 0.02;
    let rel_err_1 = (bodies_1[0].volume_m3 - v_exact_1).abs() / v_exact_1;
    assert!(
        rel_err_1 < 1e-4,
        "parametric rebuild volume mismatch: got {:.8e}, expected {:.8e}",
        bodies_1[0].volume_m3,
        v_exact_1
    );

    // Undo / Redo round-trip
    assert!(host.can_undo());
    host.undo().expect("undo");
    let bodies_undo = host.bodies_si();
    assert!(
        (bodies_undo[0].volume_m3 - v_exact_0).abs() / v_exact_0 < 1e-4,
        "undo should restore original volume"
    );
    assert!(host.can_redo());
    host.redo().expect("redo");
    let bodies_redo = host.bodies_si();
    assert!(
        (bodies_redo[0].volume_m3 - v_exact_1).abs() / v_exact_1 < 1e-4,
        "redo should restore updated volume"
    );
}

#[test]
fn solidcraft_step_roundtrip_and_persistent_geometry_asset() {
    let mut host = SolidCraftHost::new("StepPart");
    host.add_box_si(0.08, 0.05, 0.03, [0.0, 0.0, 0.0], "new").expect("box");
    let v_orig = host.bodies_si()[0].volume_m3;
    let v_exact = 0.08 * 0.05 * 0.03;
    assert!((v_orig - v_exact).abs() / v_exact < 1e-4);

    let tmp_path = std::env::temp_dir().join(format!("omp_sc_step_rt_{}.step", std::process::id()));
    let pstr = tmp_path.to_string_lossy().to_string();
    host.export_step(&pstr).expect("export_step");
    assert!(tmp_path.is_file(), "STEP file was not written");

    let asm = import_step_to_assembly(&pstr, "StepImported", Some("steel_s355")).expect("import_step");
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(asm.parts.len(), 1, "imported STEP assembly should have 1 part");
    assert!(asm.solidcraft_json.is_some(), "imported STEP assembly should retain solidcraft_json");

    let mut host2 =
        SolidCraftHost::from_design_json(asm.solidcraft_json.as_deref().unwrap()).expect("reload doc");
    let bodies2 = host2.bodies_si();
    assert_eq!(bodies2.len(), 1);
    assert!(
        (bodies2[0].volume_m3 - v_exact).abs() / v_exact < 1e-3,
        "STEP roundtrip volume mismatch: got {:.8e}, expected {:.8e}",
        bodies2[0].volume_m3,
        v_exact
    );

    // Persistent CadFace selectors on OMP GeometryAsset
    let asset = body_to_geometry_asset(&bodies2[0], Some("steel_s355"));
    assert!(
        asset.interfaces.len() >= 6,
        "expected >= 6 persistent CadFace interfaces on box, got {}",
        asset.interfaces.len()
    );
    assert!(
        asset.regions.iter().any(|r| r.name == "steel_s355"),
        "expected material region tag"
    );
}

#[test]
fn solidcraft_casesetup_materials_mate_migration_and_chrono_run() {
    let mut host = SolidCraftHost::new("PendulumTest");
    host.add_parameter("bar_len", "400 mm", "mm", "Bar length").expect("param");
    host.execute(
        "solid.box",
        json!({
            "length": "bar_len",
            "width": 40.0,
            "height": 20.0,
            "center": [200.0, 0.0, 0.0],
            "operation": "new",
            "body_name": "Arm"
        }),
    )
    .expect("box");

    // Simulation prep on SolidCraft B-rep solid
    let body0 = host.bodies_si().remove(0);
    let eval_solid = body_to_evaluated_solid(&body0);
    let (_healed, hrep) = heal_mesh(&eval_solid, 1e-6);
    assert!(hrep.is_watertight, "solidcore box must be watertight");
    let beam = extract_beam_centerline(&eval_solid).expect("beam centerline");
    assert!((beam.length - 0.40).abs() < 0.01, "beam length expected ~0.40 m, got {}", beam.length);
    let fluid = extract_fluid_volume(
        &eval_solid,
        FluidVolumeMode::Enclosure { pad_neg: [0.1, 0.1, 0.1], pad_pos: [0.1, 0.1, 0.1] },
    )
    .expect("fluid enclosure");
    assert!(!fluid.tris.is_empty(), "CFD fluid enclosure should have triangles");

    // Project setup with CaseSetup parameter sweep (Case 0: 0.40 m, Case 1: 0.60 m)
    let mut setup_proj = Project::default();
    setup_proj.cases.cases = vec![
        Case { name: "L=0.40".into(), active: true },
        Case { name: "L=0.60".into(), active: false },
    ];
    let added = expose_solidcraft_params_to_project(&host, &mut setup_proj);
    assert_eq!(added, 1, "expected 1 exposed SolidCraft parameter");
    setup_proj.cases.params[0].values = vec![0.40, 0.60];

    let mut asm = host_to_assembly_asset(&mut host, "PendulumAsm", Some("al6061_t6"));
    asm.instances[0].fixed = false;
    let arm_id = asm.instances[0].id.clone();
    asm.joints.push(AssemblyJoint {
        id: "rev_0".into(),
        name: "Pivot".into(),
        kind: JointKind::Revolute,
        part_a: None,
        part_b: arm_id,
        frame_origin: [0.0, 0.0, 0.0],
        axis: [0.0, 0.0, 1.0],
        axis_b: None,
        limits: None,
        motor: None,
        offset_param: None,
        source_mate: "solidcraft:revolute".into(),
    });

    // Verify CaseSetup live SolidCraft parametric rebuild on Case 0 vs Case 1
    let mut ov0 = std::collections::BTreeMap::new();
    ov0.insert(setup_proj.cases.params[0].name.clone(), 0.40);
    let mut ov1 = std::collections::BTreeMap::new();
    ov1.insert(setup_proj.cases.params[0].name.clone(), 0.60);
    let eval0 = evaluate_solidcraft_assembly_for_case(&asm, &ov0).expect("case 0");
    let eval1 = evaluate_solidcraft_assembly_for_case(&asm, &ov1).expect("case 1");
    let ratio = eval1.measure.total_volume_m3 / eval0.measure.total_volume_m3;
    assert!(
        (ratio - 1.5).abs() < 1e-3,
        "Case 1 (L=0.60) / Case 0 (L=0.40) volume ratio expected 1.5, got {ratio:.6}"
    );

    // Verify Mate Migration Wizard Grübler DOF M = 1
    let mrep = migrate_joints(&asm);
    assert_eq!(mrep.grubler_dof, 1, "single revolute pendulum must have Grübler DOF M = 1");

    // Convert to OMP Model & run live Chrono simulation
    let mats = find_builtin_material("al6061_t6").into_iter().collect::<Vec<_>>();
    let crep = convert_assembly_to_project(&asm, &mats, &ConvertOptions::default())
        .expect("convert_assembly_to_project");
    assert_eq!(crep.bodies_created, 1);
    assert_eq!(crep.joints_created, 1);

    let mut project = crep.project;
    let expected_mass = 0.40 * 0.04 * 0.02 * 2700.0;
    let body_comp = project
        .components
        .iter()
        .find(|c| c.kind == "body")
        .expect("converted body component");
    let body_name = body_comp.name.clone();
    let mass_val = match body_comp.params.get("mass") {
        Some(omp::model::Value::Num(m)) => *m,
        other => panic!("unexpected mass param: {other:?}"),
    };
    assert!(
        (mass_val - expected_mass).abs() / expected_mass < 1e-3,
        "converted mass {mass_val:.6} kg != analytical {expected_mass:.6} kg"
    );

    project.study.kind = StudyKind::Transient;
    project.study.integrator = Integrator::Hht;
    project.study.t_end = 3.0;
    project.study.dt = 1.0e-3;
    project.study.out_dt = 2.0e-3;
    project.study.gravity = [0.0, -9.81, 0.0];

    let issues = validate(&project);
    let errs: Vec<_> = issues.iter().filter(|i| i.error).collect();
    assert!(errs.is_empty(), "converted SolidCraft model validation errors: {errs:?}");

    let cancel = AtomicBool::new(false);
    let res = run_case(&project, 0, &cancel, &mut |_| {});
    assert!(res.error.is_none(), "Chrono run of converted SolidCraft pendulum failed: {:?}", res.error);
    assert!(res.time.len() > 50, "expected transient output samples");
    let wz_idx = res
        .channels
        .iter()
        .position(|c| c.comp == body_name && c.name == "angular velocity z")
        .expect("arm angular velocity z channel");
    let wz = &res.data[wz_idx];
    // Compound pendulum released horizontally (θ₀ = π/2) about z-axis pivot at x = 0:
    // I₀ / m = (L² + W²)/12 + d² with L = 0.40 m, W = 0.04 m, d = 0.20 m.
    // Energy conservation gives peak angular speed ω_max = √(2·g·d / (I₀ / m)).
    // Small-angle period T₀ = 2π·√(I₀ / (m·g·d)); exact large-angle period T(π/2) = T₀·(2/π)·K(sin(π/4))
    // evaluated via the arithmetic-geometric mean (AGM).
    let (bar_l, bar_w, d_com, g) = (0.40f64, 0.04f64, 0.20f64, 9.81f64);
    let io_over_m = (bar_l * bar_l + bar_w * bar_w) / 12.0 + d_com * d_com;
    let w_peak = wz.iter().copied().map(f64::abs).fold(0.0f64, f64::max);
    let w_exact = (2.0 * g * d_com / io_over_m).sqrt();
    assert!(
        rel(w_peak, w_exact) < 0.02,
        "compound pendulum peak angular speed {w_peak:.4} rad/s vs exact {w_exact:.4} rad/s"
    );
    let t0 = 2.0 * std::f64::consts::PI * (io_over_m / (g * d_com)).sqrt();
    let (mut agm_a, mut agm_b) = (1.0f64, std::f64::consts::FRAC_PI_4.cos());
    for _ in 0..20 {
        (agm_a, agm_b) = (0.5 * (agm_a + agm_b), (agm_a * agm_b).sqrt());
    }
    let t_exact = t0 / agm_a; // (2/π)·K(k) = 1 / AGM(1, sqrt(1 − k²))
    let t_num = period(&res.time, wz, 0.0);
    assert!(
        rel(t_num, t_exact) < 0.02,
        "compound pendulum period {t_num:.5} s vs exact {t_exact:.5} s (T₀ = {t0:.5} s, {:.2} % off)",
        100.0 * rel(t_num, t_exact)
    );

    // Also verify apply_casesetup_to_solidcraft direct update
    let n_upd = apply_casesetup_to_solidcraft(&mut host, &setup_proj.cases, 1).expect("apply case 1");
    assert_eq!(n_upd, 1);
}

#[test]
fn solidcraft_mcp_cad_command_executes_brep_features() {
    let local = Local::new();
    let cancel = Arc::new(AtomicBool::new(false));
    let r1 = call_tool(
        &local,
        "cad_brep_command",
        &json!({
            "assembly": "McpSolid",
            "command": "solid.box",
            "params": { "length": 50.0, "width": 40.0, "height": 30.0, "operation": "new", "body_name": "Block" }
        }),
        &cancel,
    )
    .expect("cad_brep_command solid.box");
    let v1: serde_json::Value = serde_json::from_str(&r1).expect("valid JSON");
    let vol = v1["bodies"][0]["volume_m3"].as_f64().unwrap_or(0.0);
    let expected = 0.05 * 0.04 * 0.03;
    assert!((vol - expected).abs() / expected < 1e-4, "MCP solid.box volume {vol} != {expected}");

    // The pre-rename tool name stays accepted as a deprecated alias.
    let r2 = call_tool(
        &local,
        "cad_solidcraft_command",
        &json!({
            "assembly": "McpSolid",
            "command": "solid.box",
            "params": { "length": 10.0, "width": 10.0, "height": 10.0, "operation": "new", "body_name": "Cube" }
        }),
        &cancel,
    )
    .expect("deprecated alias cad_solidcraft_command");
    assert!(serde_json::from_str::<serde_json::Value>(&r2).is_ok(), "alias reply is JSON");
}
