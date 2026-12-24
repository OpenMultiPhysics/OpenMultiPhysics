//! Parametric CAD finite-difference shape sensitivity (`TierADomain::ShapeFd`), built-in
//! CAD / workcell / DFM KPI evaluation (`omp::opt::kpi`), and robotic arc-welding workcell
//! optimization (`mfg_workcell_reach_tipping_opt`) validation tests.
//!
//! Analytic references (SI units):
//! 1. **Parametric box mass derivative (`ShapeFd`):**
//!    A steel S355 (`rho = 7850 kg/m^3`) rectangular prism of width `W = 0.05 m`, height
//!    `H = 0.04 m`, and variable length `L in [0.10, 0.50] m` has mass `m(L) = rho * W * H * L`
//!    and exact length sensitivity `dm/dL = rho * W * H = 15.70 kg/m`. Held statically by a
//!    `fixed_joint` under gravity `g = 9.81 m/s^2`, the reaction magnitude is `F_R(L) = m(L) * g`,
//!    so `m_meas(L) = F_R(L) / g`. Minimizing `(m_meas(L) - 4.71)^2` has unique interior optimum
//!    `L* = 4.71 / 15.70 = 0.30 m`.
//! 2. **Built-in CAD, workcell, and DFM KPIs:**
//!    - Separated boxes (`0.10 x 0.06 x 0.02 m` Al 6061-T6 at `x = 0` and `0.08 x 0.05 x 0.01 m`
//!      S355 steel at `x = 0.115 m`): `m_tot = 2700*1.2e-4 + 7850*4.0e-5 = 0.638 kg`,
//!      `min_clearance = 0.075 - 0.050 = 0.025 m`, `interference_volume = 0 m^3`,
//!      `dfm_min_wall_thickness = min(0.020, 0.010) = 0.010 m`.
//!    - Overlapping boxes (`[-0.05, 0.05] x [-0.03, 0.03] x [-0.01, 0.01]` and
//!      `[0.03, 0.11] x [-0.02, 0.02] x [-0.01, 0.01]`): `min_clearance = 0 m`, exact overlap
//!      volume `0.02 * 0.04 * 0.02 = 1.6e-5 m^3`.
//!    - Workcell joint margin `min_k min(q_k - q_min, q_max - q_k)`: `0.30 rad` on `J1`,
//!      `0.15 rad` on `J2`, global `0.15 rad`; negative `-0.05 rad` when limits are exceeded.
//! 3. **Robotic workcell reach & tipping optimization (`mfg_workcell_reach_tipping_opt`):**
//!    Rigid-body statics about the pedestal anchor gives dwell overturning moment
//!    `M_tip = sin(q_reach) * 9.81 * (32*0.40 + 18*1.15 + 1.50*m_pay) N*m`:
//!    Case 0 (`18 kg, pi/2`) -> `593.505 N*m`; Case 1 (`10 kg, 1.05 rad`) -> `412.707 N*m`.
//!    Over the move the shoulder follows the sine-step (cycloidal) profile `q = Q (s - sin(2 pi s) / (2 pi))`,
//!    `s = t / t_move`, so with `S = sum m r = 32*0.40 + 18*1.15 + 1.50*m_pay`, `I = sum (m r^2 + I_cm)` and the
//!    shoulder height `H0 = 0.70 m` the anchor moment is
//!    `T = S g sin q - (I + H0 S cos q) q'' + H0 S sin q q'^2` (angular momentum about the anchor).
//!    Peak `|T|`: 658.8 N*m (18 kg, pi/2, 3.5 s), 475.2 N*m (10 kg, 1.05 rad, 2.5 s).
//!    Optimum of `J = t_move - 0.8*sin(q_reach)` subject to `max |T| <= M_stab = 240*9.81*0.28 = 659.23 N*m` and
//!    `q_reach >= 1.05 rad`: on the reach bound, `t_move = 1.9756 s` (bisection on the formula), `J* = 1.2816 s`.

use crate::common::*;
use omp::geom::cad_bridge::{ConvertOptions, convert_assembly_to_project, sync_assemblies_for_case};
use omp::geom::solidcraft_bridge::host_to_assembly_asset;
use omp::materials::find_builtin_material;
use omp::model::Case;
use omp::opt::kpi::{
    cad_interference_volume, cad_min_clearance, cad_total_mass, compute_project_cad_kpi_metrics,
    dfm_min_wall_thickness, eval_measurement, workcell_joint_margin,
};
use omp::opt::run_optimization;
use omp::opt::schema::{DesignVar, GradMode, Objective, OptGoal, OptMethod, OptSettings, OptSetup, VarKind};
use omp::run::{ChannelMeta, EvalMode, run_case_with_mode};
use omp_cad::{
    AssemblyAsset, AssemblyJoint, CadPart, JointKind, PartInstance, PhysicsRole, Transform3D, mesh_box,
};
use serde_json::json;
use solidcraft_embed::SolidCraftHost;

fn blank_case_result(channels: Vec<ChannelMeta>, time: Vec<f64>, data: Vec<Vec<f64>>) -> CaseResult {
    CaseResult {
        case: 0,
        case_name: "synthetic".into(),
        kind: StudyKind::Transient,
        channels,
        time,
        data,
        frames: vec![],
        modes: vec![],
        spectra: vec![],
        visuals: vec![],
        arrows: vec![],
        fields: vec![],
        metrics: vec![],
        size: 1.0,
        log: vec![],
        error: None,
        wall_time: 0.0,
        simulated_time: None,
        solver_wall_time: None,
        n_coords: (0, 0, 0),
        field_name: String::new(),
        harmonics: vec![],
        flow: None,
        flow_frames: vec![],
        audio: vec![],
        curves: vec![],
        pathways: vec![],
        circ: None,
        mech: None,
        therm: None,
        vehicles: vec![],
        cfd: None,
        nozzle_fields: vec![],
        pde_fields: vec![],
        mag: None,
        mag_3d: None,
        sensor_raw: vec![],
        stress_tensors: vec![],
        fe_volumes: vec![],
        fatigue_maps: vec![],
        audit: None,
        topopt: None,
        store: None,
        store_key: omp::run::StoreKey::fresh(),
        sections: Default::default(),
    }
}

#[test]
fn shape_fd_sensitivity_matches_analytic_box_mass_derivative() {
    let (w, h, rho, g) = (0.05_f64, 0.04_f64, 7850.0_f64, 9.81_f64);
    let dm_dl_exact = rho * w * h; // 15.70 kg/m
    let (l_lo, l_hi, l_mid) = (0.10_f64, 0.50_f64, 0.25_f64);

    // 1. Build parametric SolidCraft box assembly anchored rigidly to ground.
    let mut host = SolidCraftHost::new("ShapeFdBox");
    host.add_parameter("bar_len", "250 mm", "mm", "Parametric box length").expect("add bar_len");
    host.execute(
        "solid.box",
        json!({
            "length": "bar_len",
            "width": 50.0,
            "height": 40.0,
            "center": [0.0, 0.0, 0.0],
            "operation": "new",
            "body_name": "BoxBody"
        }),
    )
    .expect("solid.box");

    let mut asm = host_to_assembly_asset(&mut host, "ShapeFdAsm", Some("steel_s355"));
    asm.instances[0].fixed = false;
    let body_inst_id = asm.instances[0].id.clone();
    asm.joints.push(AssemblyJoint {
        id: "anchor_joint".into(),
        name: "Anchor".into(),
        kind: JointKind::Fixed,
        part_a: None,
        part_b: body_inst_id,
        frame_origin: [0.0, 0.0, 0.0],
        axis: [0.0, 0.0, 1.0],
        axis_b: None,
        shaft_b: None,
        flipped: false,
        limits: None,
        motor: None,
        offset_param: None,
        source_mate: "solidcraft:fixed".into(),
    });

    let mats = find_builtin_material("steel_s355").into_iter().collect::<Vec<_>>();
    let mut project = convert_assembly_to_project(&asm, &mats, &ConvertOptions::default())
        .expect("convert_assembly_to_project")
        .project;

    project.cases.cases = vec![Case { name: "Base".into(), active: true }];
    project.study.kind = StudyKind::Transient;
    project.study.integrator = Integrator::EulerImplicit;
    project.study.t_end = 0.02;
    project.study.dt = 1.0e-2;
    project.study.out_dt = 1.0e-2;
    project.study.gravity = [0.0, 0.0, -g];

    let errs = validation_errors(&project);
    assert!(errs.is_empty(), "ShapeFd project validation errors: {errs:?}");

    // 2. Central finite-difference sensitivity check at L = 0.25 m with unit step h = 1e-3
    //    (matching eval_shape_fd's h_nom = 1e-3 in unit coordinates -> dL = 4e-4 m).
    let dl = 1e-3 * (l_hi - l_lo);
    let cancel = AtomicBool::new(false);

    let eval_mass_at = |len_m: f64| -> (f64, f64) {
        let mut trial = project.clone();
        trial.cases = trial.cases.with_overrides(0, &[("bar_len".to_string(), len_m)]);

        // Direct CadLink synced mass on the body component.
        let mut sync_trial = trial.clone();
        sync_assemblies_for_case(&mut sync_trial, 0).expect("sync_assemblies_for_case");
        let synced_mass =
            match sync_trial.components.iter().find(|c| c.kind == "body").and_then(|c| c.params.get("mass")) {
                Some(Value::Num(m)) => *m,
                other => panic!("unexpected synced body mass: {other:?}"),
            };

        // End-to-end Chrono physics reaction force F_R / g.
        let res = run_case_with_mode(&trial, 0, EvalMode::KpiOnly, &cancel, &mut |_| {}, &mut |_| {}, None);
        assert!(res.error.is_none(), "KpiOnly run at L={len_m}: {:?}", res.error);
        let phys_mass =
            eval_measurement("final(\"Anchor.reaction |F|\") / 9.81", &res, &[("bar_len".to_string(), len_m)], "")
                .expect("eval_measurement reaction mass");
        (synced_mass, phys_mass)
    };

    let (m_sync_p, m_phys_p) = eval_mass_at(l_mid + dl);
    let (m_sync_m, m_phys_m) = eval_mass_at(l_mid - dl);
    let dm_dl_sync = (m_sync_p - m_sync_m) / (2.0 * dl);
    let dm_dl_phys = (m_phys_p - m_phys_m) / (2.0 * dl);

    assert_rel_close(dm_dl_sync, dm_dl_exact, 1e-4, "CadLink synced central-FD dm/dL");
    assert_rel_close(dm_dl_phys, dm_dl_exact, 1e-3, "Chrono reaction central-FD dm/dL");

    // 3. End-to-end TierADomain::ShapeFd dispatch via L-BFGS-B targeting m* = 4.71 kg (L* = 0.30 m).
    let l_target = 0.30_f64;
    let m_target = dm_dl_exact * l_target; // 4.71 kg
    project.opt = Some(OptSetup {
        vars: vec![DesignVar {
            param: "bar_len".into(),
            kind: VarKind::Continuous { lo: l_lo, hi: l_hi, log_scale: false },
            unit: "m".into(),
            initial: Some(0.16),
        }],
        objectives: vec![Objective {
            name: "target_mass_sq_err".into(),
            expr: format!("pow(final(\"Anchor.reaction |F|\") / 9.81 - {m_target:.6}, 2)"),
            goal: OptGoal::Minimize,
            weight: 1.0,
            unit: String::new(),
        }],
        constraints: vec![],
        settings: OptSettings {
            method: OptMethod::LbfgsB,
            max_evals: 20,
            use_gradients: GradMode::On,
            seed: 1,
            ..Default::default()
        },
    });

    let opt_errs = validation_errors(&project);
    assert!(opt_errs.is_empty(), "ShapeFd OptSetup validation errors: {opt_errs:?}");

    let opt_res = run_optimization(&project, &cancel, None).expect("ShapeFd L-BFGS-B opt");
    assert_eq!(
        opt_res.method_used, "LbfgsB (Adjoint: Shape FD)",
        "expected TierADomain::ShapeFd dispatch, got '{}'",
        opt_res.method_used
    );
    let best = &opt_res.candidates[opt_res.best_index.expect("ShapeFd best candidate")];
    assert!(best.feasible);
    assert!(
        (best.params[0] - l_target).abs() < 2e-3,
        "ShapeFd converged length L = {:.6} m vs exact L* = {l_target:.6} m",
        best.params[0]
    );
    assert!(best.objectives[0] < 1e-4, "ShapeFd residual objective = {:.4e}, expected < 1e-4", best.objectives[0]);
}

#[test]
fn cad_workcell_and_dfm_kpi_expressions_evaluate_accurately() {
    let make_box_part = |id: &str, name: &str, mat: &str, size: [f64; 3]| -> CadPart {
        let solid = mesh_box(size, [0.0, 0.0, 0.0]);
        let mut p = CadPart::from_solid(id, name, &solid, name);
        p.material_id = Some(mat.into());
        p
    };

    // 1. Separated boxes + workcell joints with travel limits.
    let part_a = make_box_part("box_a", "BoxA", "al_6061_t6", [0.10, 0.06, 0.02]);
    let part_b = make_box_part("box_b", "BoxB", "steel_s355", [0.08, 0.05, 0.01]);

    let mut sep_asm = AssemblyAsset::new("SepAsm");
    sep_asm.parts = vec![part_a.clone(), part_b];
    sep_asm.instances = vec![
        PartInstance {
            id: "inst_a".into(),
            name: "BoxA".into(),
            part_id: "box_a".into(),
            transform: Transform3D::identity(), // x in [-0.05, 0.05]
            fixed: true,
            material_override: None,
            physics_role: PhysicsRole::RigidBody,
        },
        PartInstance {
            id: "inst_b".into(),
            name: "BoxB".into(),
            part_id: "box_b".into(),
            transform: Transform3D::from_translation([0.115, 0.0, 0.0]), // x in [0.075, 0.155]
            fixed: false,
            material_override: None,
            physics_role: PhysicsRole::RigidBody,
        },
    ];

    let mut bld = B::new("CadKpiCheck", "");
    bld.add("revolute", "J1", 100.0, 100.0, &[("limits", b(true)), ("lim_min", n(-1.5)), ("lim_max", n(1.5))]);
    bld.add("revolute", "J2", 250.0, 100.0, &[("limits", b(true)), ("lim_min", n(-0.5)), ("lim_max", n(1.0))]);
    let mut sep_proj = bld.p;
    sep_proj.assemblies.push(sep_asm);

    let mut sep_res = blank_case_result(
        vec![
            ChannelMeta { comp: "J1".into(), name: "angle".into(), unit: "rad".into() },
            ChannelMeta { comp: "J2".into(), name: "angle".into(), unit: "rad".into() },
        ],
        vec![0.0, 0.5, 1.0],
        vec![
            vec![-1.2, 0.0, 1.1],   // margin = min(0.30, 0.40) = 0.30 rad
            vec![-0.35, 0.2, 0.85], // margin = min(0.15, 0.15) = 0.15 rad
        ],
    );
    sep_res.metrics.extend(compute_project_cad_kpi_metrics(&sep_proj, 0, &sep_res));

    let exact_mass = 2700.0 * (0.10 * 0.06 * 0.02) + 7850.0 * (0.08 * 0.05 * 0.01); // 0.638 kg
    let exact_clear = 0.075 - 0.050; // 0.025 m

    assert_rel_close(cad_total_mass(&sep_res, None).unwrap(), exact_mass, 1e-9, "cad_total_mass()");
    assert_rel_close(
        eval_measurement("cad_total_mass(\"SepAsm\")", &sep_res, &[], "kg").unwrap(),
        exact_mass,
        1e-9,
        "eval cad_total_mass(\"SepAsm\")",
    );
    assert_rel_close(cad_min_clearance(&sep_res, None).unwrap(), exact_clear, 1e-9, "cad_min_clearance()");
    assert_rel_close(
        eval_measurement("cad_min_clearance()", &sep_res, &[], "mm").unwrap(),
        25.0,
        1e-9,
        "eval cad_min_clearance() in mm",
    );
    assert_eq!(
        cad_interference_volume(&sep_res, None).unwrap(),
        0.0,
        "separated boxes must have zero interference volume"
    );
    assert_eq!(eval_measurement("cad_interference_volume(\"SepAsm\")", &sep_res, &[], "").unwrap(), 0.0);

    assert_rel_close(
        dfm_min_wall_thickness(&sep_res, Some("box_a")).unwrap(),
        0.020,
        1e-6,
        "dfm_min_wall_thickness(box_a)",
    );
    assert_rel_close(
        dfm_min_wall_thickness(&sep_res, Some("box_b")).unwrap(),
        0.010,
        1e-6,
        "dfm_min_wall_thickness(box_b)",
    );
    assert_rel_close(
        eval_measurement("dfm_min_wall_thickness()", &sep_res, &[], "mm").unwrap(),
        10.0,
        1e-6,
        "eval dfm_min_wall_thickness() global in mm",
    );

    assert_rel_close(
        workcell_joint_margin(&sep_res, None, None).unwrap(),
        0.15,
        1e-12,
        "global workcell_joint_margin()",
    );
    assert_rel_close(
        eval_measurement("workcell_joint_margin(\"J1\")", &sep_res, &[], "rad").unwrap(),
        0.30,
        1e-12,
        "eval workcell_joint_margin(\"J1\")",
    );
    assert_rel_close(
        eval_measurement("workcell_joint_margin(\"J1.angle\", -1.5, 1.5)", &sep_res, &[], "").unwrap(),
        0.30,
        1e-12,
        "eval 3-arg workcell_joint_margin inside limits",
    );
    // Out-of-limits margin: J2 reaches -0.35 and 0.85 against [-0.30, 0.80] -> margin = -0.05 rad.
    let viol_margin = eval_measurement("workcell_joint_margin(\"J2.angle\", -0.3, 0.8)", &sep_res, &[], "").unwrap();
    close(viol_margin, -0.05, 1e-12, "3-arg workcell_joint_margin violation");

    // 2. Overlapping boxes: x overlap [0.03, 0.05] (0.02 m), y [-0.02, 0.02] (0.04 m),
    //    z [-0.01, 0.01] (0.02 m) -> clearance = 0 m, overlap volume = 1.6e-5 m^3.
    let part_c = make_box_part("box_c", "BoxC", "steel_s355", [0.08, 0.04, 0.02]);
    let mut clash_asm = AssemblyAsset::new("ClashAsm");
    clash_asm.parts = vec![part_a, part_c];
    clash_asm.instances = vec![
        PartInstance {
            id: "inst_a".into(),
            name: "BoxA".into(),
            part_id: "box_a".into(),
            transform: Transform3D::identity(),
            fixed: true,
            material_override: None,
            physics_role: PhysicsRole::RigidBody,
        },
        PartInstance {
            id: "inst_c".into(),
            name: "BoxC".into(),
            part_id: "box_c".into(),
            transform: Transform3D::from_translation([0.07, 0.0, 0.0]),
            fixed: false,
            material_override: None,
            physics_role: PhysicsRole::RigidBody,
        },
    ];

    let mut clash_proj = Project::default();
    clash_proj.assemblies.push(clash_asm);
    let mut clash_res = blank_case_result(vec![], vec![], vec![]);
    clash_res.metrics.extend(compute_project_cad_kpi_metrics(&clash_proj, 0, &clash_res));

    assert_eq!(
        eval_measurement("cad_min_clearance(\"ClashAsm\")", &clash_res, &[], "").unwrap(),
        0.0,
        "overlapping boxes must report 0 m clearance"
    );
    let exact_overlap_vol = 0.02 * 0.04 * 0.02; // 1.6e-5 m^3
    assert_rel_close(
        eval_measurement("cad_interference_volume(\"ClashAsm\")", &clash_res, &[], "").unwrap(),
        exact_overlap_vol,
        1e-9,
        "overlapping boxes interference volume",
    );
}

/// Largest anchor moment `|T|` over a sine-step move from upright to `q_reach` in `t_move` (module doc formula).
fn workcell_peak_moment(m_pay: f64, q_reach: f64, t_move: f64) -> f64 {
    use std::f64::consts::TAU;
    let (g, h0) = (9.81, 0.70);
    let s_m = 32.0 * 0.40 + 18.0 * 1.15 + m_pay * 1.50;
    let inertia = 32.0 * 0.40 * 0.40 + 1.75 + 18.0 * 1.15 * 1.15 + 0.75 + m_pay * 1.50 * 1.50 + 0.06;
    (0..=20_000)
        .map(|k| {
            let s = k as f64 / 20_000.0;
            let q = q_reach * (s - (TAU * s).sin() / TAU);
            let qd = q_reach / t_move * (1.0 - (TAU * s).cos());
            let qdd = TAU * q_reach / (t_move * t_move) * (TAU * s).sin();
            (s_m * g * q.sin() - (inertia + h0 * s_m * q.cos()) * qdd + h0 * s_m * q.sin() * qd * qd).abs()
        })
        .fold(0.0, f64::max)
}

#[test]
fn mfg_workcell_reach_tipping_opt_demo_is_valid_and_converges() {
    let mut p = demo_id("mfg_workcell_reach_tipping_opt");

    // 1. Model & OptSetup must validate with zero errors.
    let errs = validation_errors(&p);
    assert!(errs.is_empty(), "mfg_workcell_reach_tipping_opt validation errors: {errs:?}");

    // 4.5 s covers the longest move (t_move <= 4.0 s) plus a dwell; dt = 5 ms keeps the runtime short.
    p.study.t_end = 4.5;
    p.study.dt = 5.0e-3;
    p.study.out_dt = 2.5e-2;

    // 2. Analytic static overturning moment check on Case 0 (18 kg, pi/2) and Case 1 (10 kg, 1.05 rad).
    let r0 = run(&p, 0);
    let r1 = run(&p, 1);
    let m_tip_0_exact = 9.81 * (32.0 * 0.40 + 18.0 * 1.15 + 18.0 * 1.50); // 593.505 N*m
    let m_tip_1_exact = 1.05_f64.sin() * 9.81 * (32.0 * 0.40 + 18.0 * 1.15 + 10.0 * 1.50); // 412.707 N*m
    let m_tip_0 = last(&r0, "PedestalAnchor", "reaction |T|");
    let m_tip_1 = last(&r1, "PedestalAnchor", "reaction |T|");
    // 2% tolerance allows minor residual dwell vibration after the step move.
    assert_rel_close(m_tip_0, m_tip_0_exact, 0.02, "Case 0 dwell overturning moment");
    assert_rel_close(m_tip_1, m_tip_1_exact, 0.02, "Case 1 dwell overturning moment");

    // Peak over the move against the closed form; 1 % covers the 25 ms output sampling and the 5 ms step.
    let moves = [(&r0, 18.0, std::f64::consts::FRAC_PI_2, 3.5), (&r1, 10.0, 1.05, 2.5)];
    for (case, (r, m_pay, q, t_move)) in moves.into_iter().enumerate() {
        let peak = channel(r, "PedestalAnchor", "reaction |T|").iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert_rel_close(peak, workcell_peak_moment(m_pay, q, t_move), 0.01, &format!("Case {case} peak moment"));
    }

    // Verify embedded SimReady assembly CAD KPI metrics are recorded and finite.
    let asm_mass = cad_total_mass(&r0, None).expect("workcell CAD total_mass metric");
    let asm_ivol = cad_interference_volume(&r0, None).expect("workcell CAD interference_volume metric");
    // The assembly comes from an external kit asset, so its mass has no hand value: record it for the run.
    measure("workcell_asm_mass_kg", asm_mass, f64::NAN);
    measure("workcell_asm_interference_volume_m3", asm_ivol, 0.0);
    assert!(asm_mass.is_finite() && asm_mass > 0.0, "workcell CAD mass = {asm_mass}");
    // The welded part must not interpenetrate itself; the measured interference volume is exactly 0 (bound 1 mm^3).
    assert!(asm_ivol.is_finite() && (0.0..1e-9).contains(&asm_ivol), "workcell CAD interference_volume = {asm_ivol}");

    // 3. Fast constrained Bayesian optimization run verifying feasibility and convergence.
    let opt = p.opt.as_mut().expect("demo must have OptSetup");
    opt.settings.doe_samples = 8;
    opt.settings.max_evals = 20;
    opt.settings.seed = 42;
    opt.settings.deterministic = true;

    let cancel = AtomicBool::new(false);
    let opt_res = run_optimization(&p, &cancel, None).expect("workcell run_optimization");
    let best_idx = opt_res.best_index.expect("workcell optimization must find a feasible candidate");
    let best = &opt_res.candidates[best_idx];

    assert!(best.feasible, "best workcell candidate must be feasible (constraints = {:?})", best.constraints);
    assert!(
        best.objectives.iter().all(|v| v.is_finite()) && best.constraints.iter().all(|v| v.is_finite()),
        "workcell optimization KPIs must be finite: obj={:?}, con={:?}",
        best.objectives,
        best.constraints
    );
    assert!(
        best.constraints[0] <= 0.0,
        "overturning moment constraint margin must be <= 0, got {}",
        best.constraints[0]
    );
    // Reach bound q_reach >= 1.05 rad is active; the shortest move whose peak |T| (module doc formula) stays at
    // M_stab there is found by bisection on t_move.
    let m_stab = 240.0 * 9.81 * 0.28;
    let (mut lo, mut hi) = (1.0_f64, 4.0_f64);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if workcell_peak_moment(18.0, 1.05, mid) > m_stab {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t_star = hi; // 1.9756 s
    let j_star = t_star - 0.8 * 1.05_f64.sin(); // 1.2816 s
    measure("workcell_best_J", best.objectives[0], j_star);
    measure("workcell_best_constraint", best.constraints[0], 0.0);
    for (k, v) in best.params.iter().enumerate() {
        measure(&format!("workcell_best_param{k}"), *v, f64::NAN);
    }
    // A feasible design can beat J* only by the time-step error of the simulated peak; 20 evaluations stop a few
    // milliseconds above it.
    let gap = best.objectives[0] - j_star;
    assert!(
        (-0.005..0.03).contains(&gap),
        "optimized workcell objective J = {:.4} s vs analytic optimum {j_star:.4} s",
        best.objectives[0]
    );
    assert!((best.params[0] - 1.05).abs() < 0.02, "q_reach = {} rad, expected on its 1.05 rad bound", best.params[0]);
    assert!((best.params[1] - t_star).abs() < 0.05, "t_move = {} s, expected {t_star:.4} s", best.params[1]);
}
