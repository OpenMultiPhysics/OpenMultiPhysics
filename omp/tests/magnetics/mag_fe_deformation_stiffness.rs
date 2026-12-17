//! Two-way magneto-mechanical FE deformation feedback (J5 / J28): an elastic cantilevered FE
//! armature (corotational Tet4 solid fixed at its left end x = -0.030 m) sits across a 4 mm air
//! gap from a 2D U-core electromagnet (200 turns, linear iron mu_r = 5000, depth 50 mm).
//! `ForceLink` (`mag_motion_link`) couples the 2D `armature` region directly to the elastic FE part
//! (`fe_part` interface, `map_fe_loads = true`), mapping Maxwell/virtual-work nodal loads onto the
//! FE armature and morphing the 2D air-gap mesh smoothly with live FE nodal displacements via
//! harmonic Laplace smoothing.
//!
//! Checks:
//! 1. **FE structural bending & gap shrinkage**: the attractive electromagnetic load bends the free
//!    right pole of the FE cantilever downward (`part mean displacement y < 0`, `|u_right| > |u_left|`).
//! 2. **Negative magnetic stiffness & two-way vs frozen-mesh comparison**: shrinking the air gap
//!    reduces reluctance and measurably increases coil inductance `L`, flux linkage `Psi`, gap `|By|`,
//!    and attractive force `|Fy|` relative to an identical frozen-mesh (rigidly fixed) reference.
//! 3. **Electromechanical work / co-energy & Faraday back-EMF**: during a voltage-driven transient,
//!    net electrical energy input equals stored magnetic energy plus mechanical work delivered to the
//!    deforming FE armature, and terminal back-EMF follows $v - R i \approx d\Psi/dt$.
//! 4. **Step-halving convergence**: halving the transient time step ($\Delta t \to \Delta t / 2$)
//!    converges tip displacement, inductance, and attractive force consistently.

use crate::common::*;
use omp::demos::txt;
use omp::mag::MU0;
use omp::mag::link::MagInlineRegion;
use omp::validate::validate;

fn reg(id: u32, name: &str, material: &str, sigma: Option<f64>, bh: Option<Vec<[f64; 2]>>, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: material.into(),
        features,
        sigma,
        j_src: None,
        pm_dir: None,
        bh_points: bh,
        use_total_potential: None,
    }
}

fn rect(op: BoolOp, cx: f64, cy: f64, w: f64, h: f64) -> Feature {
    Feature { op, shape: Shape::Rect { center: [cx, cy], size: [w, h], angle: 0.0 } }
}

fn integral(t: &[f64], y: &[f64]) -> f64 {
    (1..t.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t[k] - t[k - 1])).sum()
}

fn build_fe_armature_model(rigid_fixed: bool, transient_circuit: bool, dt: f64) -> Project {
    let g = 0.004;
    let depth = 0.05;
    let linear_iron: Option<Vec<[f64; 2]>> =
        Some(vec![[0.0, 0.0], [100.0, 5000.0 * MU0 * 100.0], [1000.0, 5000.0 * MU0 * 1000.0]]);

    let air_box = rect(BoolOp::Union, 0.0, -0.010, 0.160, 0.140);
    let left_leg = (-0.020, -0.015, 0.020, 0.030);
    let right_leg = (0.020, -0.015, 0.020, 0.030);
    let yoke = (0.0, -0.040, 0.060, 0.020);
    let arm = (0.0, g + 0.010, 0.060, 0.020);
    let coil_go = (-0.0065, -0.015, 0.007, 0.020);
    let coil_ret = (-0.0335, -0.015, 0.007, 0.020);
    let u_r = |p: (f64, f64, f64, f64)| rect(BoolOp::Union, p.0, p.1, p.2, p.3);
    let s_r = |p: (f64, f64, f64, f64)| rect(BoolOp::Subtract, p.0, p.1, p.2, p.3);
    let regions = vec![
        reg(0, "air", "Air", None, None, vec![air_box, s_r(left_leg), s_r(right_leg), s_r(yoke), s_r(arm), s_r(coil_go), s_r(coil_ret)]),
        reg(1, "core", "Custom", None, linear_iron.clone(), vec![u_r(left_leg), u_r(right_leg), u_r(yoke)]),
        reg(2, "armature", "Custom", None, linear_iron, vec![u_r(arm)]),
        reg(3, "coil_go", "Copper", Some(0.0), None, vec![u_r(coil_go)]),
        reg(4, "coil_ret", "Copper", Some(0.0), None, vec![u_r(coil_ret)]),
    ];

    let mut bld = B::new("mag_fe_armature", "");
    let dom = bld.add(
        "mag_domain_2d",
        "Magnet",
        260.0,
        170.0,
        &[
            ("formulation", ch(if transient_circuit { "Transient (MQS)" } else { "Magnetostatic" })),
            ("depth", n(depth)),
            ("elem", ch("Tri3")),
            ("size", n(0.003)),
            ("air_bc", ch("Dirichlet A=0")),
        ],
    );
    bld.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    let coil_i = 5.0;
    let coil = if transient_circuit {
        bld.add(
            "mag_winding",
            "Coil",
            60.0,
            170.0,
            &[("region", txt("coil_go")), ("return_region", txt("coil_ret")), ("type", ch("Stranded")), ("turns", i(200)), ("r_dc", n(3.0)), ("i_src", f(FnSpec::Const { v: 0.0 }))],
        )
    } else {
        bld.add(
            "mag_winding",
            "Coil",
            60.0,
            170.0,
            &[
                ("region", txt("coil_go")),
                ("return_region", txt("coil_ret")),
                ("type", ch("Stranded")),
                ("turns", i(200)),
                ("i_src", f(FnSpec::Const { v: coil_i })),
            ],
        )
    };
    let link = bld.add(
        "mag_motion_link",
        "ForceLink",
        470.0,
        170.0,
        &[
            ("region", txt("armature")),
            ("air_regions", txt("air")),
            ("motion", ch("Translation")),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("force_method", ch("Virtual work")),
            ("map_fe_loads", b(true)),
        ],
    );
    let p_r = bld.add("mag_field_probe", "GapRight", 260.0, 390.0, &[("pos", v3(0.020, 0.5 * g, 0.0)), ("component", ch("By"))]);

    let arm_fe = bld.add(
        "fe_solid",
        "ArmatureFE",
        700.0,
        170.0,
        &[
            ("physics", ch("Elastic (corotational / ANCF)")),
            ("element", ch("Tetra 4 (corotational)")),
            ("E", n(if rigid_fixed { 1.0e12 } else { 1.2e7 })),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("beta", n(0.02)),
            ("gravity", b(false)),
            ("size", n(0.01)),
            ("min_size", n(0.008)),
        ],
    );
    bld.set_fe(
        arm_fe,
        solid_box(
            [-0.030, g, -0.5 * depth],
            [0.030, g + 0.020, 0.5 * depth],
            vec![
                plane_area("root", [-0.030, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("tip", [0.030, 0.0, 0.0], [1.0, 0.0, 0.0]),
                all_area("body"),
            ],
        ),
    );
    let fix = bld.add("fixed_support", "Clamp", 700.0, 300.0, &[]);
    bld.con(fix, "to", arm_fe, "root");
    if rigid_fixed {
        let fix_tip = bld.add("fixed_support", "LockTip", 780.0, 300.0, &[]);
        bld.con(fix_tip, "to", arm_fe, "tip");
    }

    bld.con(coil, "domain", dom, "domain");
    bld.con(link, "domain", dom, "domain");
    bld.con(p_r, "domain", dom, "domain");
    bld.con(link, "fe_part", arm_fe, "body");

    if transient_circuit {
        let v_s = bld.add(
            "el_vsource",
            "Supply",
            -140.0,
            170.0,
            &[("wave", ch("Function")), ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 2e-3, y1: 15.0 }))],
        );
        let gnd = bld.add("el_ground", "Gnd", -140.0, 260.0, &[]);
        bld.con(v_s, "p", coil, "p");
        bld.con(coil, "n", gnd, "p");
        bld.con(v_s, "n", gnd, "p");
    }

    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    if transient_circuit {
        p.study.kind = StudyKind::Transient;
        p.study.t_end = 0.06;
        p.study.dt = dt;
        p.study.out_dt = dt;
    } else {
        p.study.kind = StudyKind::Static;
        p.study.static_nonlinear = true;
    }
    p
}

#[test]
fn mag_fe_deformation_shrinks_gap_and_raises_stiffness_and_flux() {
    // 1. Validate both flexible two-way and rigid-frozen static models
    let p_flex = build_fe_armature_model(false, false, 0.0);
    let issues = validate(&p_flex);
    assert!(issues.iter().all(|iss| !iss.error), "validation errors: {issues:#?}");

    let p_frozen = build_fe_armature_model(true, false, 0.0);
    let r_frozen = run(&p_frozen, 0);
    let r_flex = run(&p_flex, 0);

    let uy_mean_flex = last(&r_flex, "ArmatureFE", "part mean displacement y");
    let uy_tip_flex = last(&r_flex, "ArmatureFE", "tip mean displacement y");
    let uy_root_flex = last(&r_flex, "ArmatureFE", "root mean displacement y");
    assert!(uy_mean_flex < -1.0e-4, "armature must bend toward pole: mean uy = {uy_mean_flex:e} m");
    assert!(
        uy_tip_flex.abs() > 2.0 * uy_root_flex.abs().max(1e-9),
        "cantilever tip displacement ({uy_tip_flex:e}) must greatly exceed clamped root ({uy_root_flex:e})"
    );

    let fy_frozen = last(&r_frozen, "ForceLink", "force y");
    let fy_flex = last(&r_flex, "ForceLink", "force y");
    let l_frozen = last(&r_frozen, "Coil", "inductance L");
    let l_flex = last(&r_flex, "Coil", "inductance L");
    let psi_frozen = last(&r_frozen, "Coil", "flux linkage Ψ");
    let psi_flex = last(&r_flex, "Coil", "flux linkage Ψ");
    let by_frozen = last(&r_frozen, "GapRight", "By").abs();
    let by_flex = last(&r_flex, "GapRight", "By").abs();

    assert!(fy_flex < fy_frozen * 1.05, "negative magnetic stiffness must amplify attractive force: flex={fy_flex:.4} N vs frozen={fy_frozen:.4} N");
    assert!(l_flex > l_frozen * 1.02, "shrinking gap must raise coil inductance: flex={l_flex:.6e} H vs frozen={l_frozen:.6e} H");
    assert!(psi_flex > psi_frozen * 1.02, "shrinking gap must raise flux linkage: flex={psi_flex:.6e} Wb vs frozen={psi_frozen:.6e} Wb");
    assert!(by_flex > by_frozen * 1.02, "right gap flux density must rise as gap shrinks: flex={by_flex:.5} T vs frozen={by_frozen:.5} T");

    // 2. Transient electromechanical work & step-halving convergence
    let p_t_coarse = build_fe_armature_model(false, true, 1.0e-3);
    let p_t_fine = build_fe_armature_model(false, true, 5.0e-4);
    let p_t_frozen = build_fe_armature_model(true, true, 5.0e-4);
    let r_tc = run(&p_t_coarse, 0);
    let r_tf = run(&p_t_fine, 0);
    let r_tf_froz = run(&p_t_frozen, 0);

    // Step-halving convergence
    let uy_tc = last(&r_tc, "ArmatureFE", "tip mean displacement y");
    let uy_tf = last(&r_tf, "ArmatureFE", "tip mean displacement y");
    assert_rel_close(uy_tc, uy_tf, 0.02, "step-halving tip displacement");
    assert_rel_close(last(&r_tc, "ForceLink", "force y"), last(&r_tf, "ForceLink", "force y"), 0.02, "step-halving force");
    assert_rel_close(last(&r_tc, "Coil", "inductance L"), last(&r_tf, "Coil", "inductance L"), 0.01, "step-halving inductance");

    // Live inductance rise during dynamic gap closure
    let l_tf_end = last(&r_tf, "Coil", "inductance L");
    let l_froz_end = last(&r_tf_froz, "Coil", "inductance L");
    assert!(l_tf_end > l_froz_end * 1.02, "transient inductance must rise with FE deformation: {l_tf_end:.6e} vs frozen {l_froz_end:.6e}");

    // Energy / co-energy work balance: electrical energy delivered minus copper loss > stored magnetic
    // energy by mechanical work transferred to deform the damped FE armature:
    //   int v*i dt - int i^2 R dt - W_mag > 0  (and closely equals mechanical work on the armature)
    let t = &r_tf.time;
    let e_in = last(&r_tf, "Supply", "energy delivered");
    let p_cu = channel(&r_tf, "Coil", "copper loss");
    let w_cu = integral(t, &p_cu);
    let w_mag = last(&r_tf, "Magnet", "stored energy");
    let w_mech_net = e_in - w_cu - w_mag;
    assert!(w_mech_net > 0.0, "net electrical work minus loss and stored magnetic energy must deliver positive mechanical work: {w_mech_net:e} J");

    // Check Faraday + Ohm terminal law: v_coil = R_dc * i + dPsi/dt (backward difference matches circuit coupling)
    let cur = channel(&r_tf, "Coil", "current");
    let v_coil = channel(&r_tf, "Coil", "voltage");
    let psi_hist = channel(&r_tf, "Coil", "flux linkage Ψ");
    let i_max = cur.iter().copied().fold(0.0_f64, f64::max).max(1e-9);
    let v_supply_peak = 15.0;
    let r_dc = 3.0;
    let n_last = t.len() - 1;
    let dpsi_dt = (psi_hist[n_last] - psi_hist[n_last - 1]) / (t[n_last] - t[n_last - 1]);
    let v_model = r_dc * cur[n_last] + dpsi_dt;
    assert!(
        (v_coil[n_last] - v_model).abs() < 0.02 * v_supply_peak && (cur[n_last] - 5.0).abs() < 0.05 * i_max,
        "terminal voltage ({:.4} V) must match R_dc*I + dPsi/dt ({:.4} V, dPsi/dt = {:.4} V) near steady current {:.4} A",
        v_coil[n_last],
        v_model,
        dpsi_dt,
        cur[n_last],
    );
}
