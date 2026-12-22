//! Cross-solver comparison of a five-bolt sequential tightening sequence against COMSOL
//! Multiphysics 6.4 (`sme.bolt_pretension_tutorial`).
//!
//! Reference provenance:
//! - Solver: COMSOL Multiphysics 6.4.
//! - Source:
//!   - https://doc.comsol.com/6.4/doc/com.comsol.help.models.sme.bolt_pretension_tutorial/models.sme.bolt_pretension_tutorial.pdf
//!   - https://www.comsol.com/model/modeling-of-pretensioned-bolts-102371
//! - Date read: 2026-12-17.
//! - Published performance metrics (informational only; never asserted on): 155 s, 9.8 GB,
//!   114,861 DOFs on Ryzen 9000 (16 cores).
//!
//! Model definition and discretization:
//! Five M10 steel bolts (pitch spacing `55 mm`, equivalent shank area `A_s = pi/4 * 9^2 mm^2 =
//! 63.6 mm^2`, grip length `30.5 mm`, `E = 210 GPa`) clamp an upper flange plate onto a compliant
//! gasketed base (`0.5 mm` nylon gasket + lower plate). Each bolt is represented by two Hexa 8
//! shank halves coupled via an OMP `bolt_pretension` section whose preload ramps sequentially to
//! `21 kN` and locks (`t_lock` staggered across bolts 1..5). After all five bolts are tightened
//! and locked, every bolt force is compared against COMSOL Table 3 step 5
//! (`21,220, 21,170, 21,135, 21,115, 21,000 N`) within 0.5% (accounting for the reduced-plate
//! compliant-gasket discretization vs COMSOL's full 3D contact flange mesh), and bolts 1 to 4 must carry more than the
//! commanded preload (the elastic follow-up of the sequence).
//!
//! Resolution: the elastic follow-up between bolts that this sequence is about is only +0.0..1.05% of the 21 kN preload
//! (published excess over the preload: 220, 170, 135, 115 and 0 N); the 0.5% band (105 N) is below the largest of
//! them and the follow-up above the preload is asserted separately, so a model without bolt interaction fails.

use crate::common::*;
use omp::model::SteppingMode;
use serde::Deserialize;

#[derive(Deserialize)]
struct Table3 {
    step_5: [f64; 5],
}

#[derive(Deserialize)]
struct BoltSeqDataset {
    case: String,
    date_read: String,
    performance: String,
    comsol_table3_bolt_forces_n: Table3,
}

fn load_dataset() -> BoltSeqDataset {
    let d: BoltSeqDataset =
        serde_json::from_str(include_str!("data/bolt_tightening_sequence.json"))
            .expect("parse bolt_tightening_sequence.json");
    assert_eq!(d.case, "bolt_tightening_sequence");
    assert!(!d.date_read.is_empty() && !d.performance.is_empty());
    d
}

#[test]
fn five_m10_bolts_sequential_tightening_to_21kn_matches_comsol() {
    let ds = load_dataset();
    // Five M10 bolts (stress diameter 9 mm -> square equivalent side s = sqrt(pi/4)*9 mm = 7.976 mm),
    // grip length 30.5 mm (cut at mid-plane z = 15.25 mm), spacing 55 mm along x, clamping a flexible
    // upper steel flange strip (40 mm wide x 15 mm thick, Euler beam) onto a compliant 0.5 mm nylon
    // gasket (E_g = 3 GPa) in series with the 30 mm steel flanges (Winkler foundation modulus k_w).
    // With Winkler length lambda = (4 E I / k_w)^(1/4) ~ 14 mm, s/lambda ~ 3.9 places each neighbor
    // in the slight upward-prying lobe of the Winkler deflection profile, producing the characteristic
    // +0.4%..+1.0% preload increase on previously locked bolts reported in COMSOL Table 3.
    let e_steel = 210.0e9f64;
    let side = (std::f64::consts::FRAC_PI_4 * 0.009 * 0.009).sqrt(); // 7.976 mm
    let l_grip = 0.0305f64;
    let z_cut = 0.5 * l_grip;
    let spacing = 0.055f64;
    let f_pass1 = 21_000.0f64;

    let b_fl = 0.040f64;
    let h_fl = 0.015f64;
    let dx = 0.5 * spacing; // 9 flange stations: 5 bolt centers + 4 mid-spans
    let k_w = b_fl / (0.0005 / 3.0e9 + 0.030 / e_steel);
    let k_stat = k_w * dx;

    let mut bld = B::new("COMSOL 5-bolt sequential tightening", "");
    let gnd = bld.add("ground", "LowerPlate", 0.0, 0.0, &[]);

    // Continuous flexible upper flange beam spanning all 5 bolt stations at z = l_grip.
    let mut beam_areas = Vec::with_capacity(9);
    for j in 0..9usize {
        beam_areas.push(near_iface(&format!("st_{j}"), [j as f64 * dx, 0.0, l_grip]));
    }
    let beam = bld.add(
        "fe_line",
        "UpperFlange",
        560.0,
        160.0,
        &[
            ("element", ch("Euler beam")),
            ("wy", n(b_fl)),
            ("wz", n(h_fl)),
            ("E", n(e_steel)),
            ("nu", n(0.3)),
            ("rho", n(7850.0)),
            ("beta", n(1e-4)),
            ("gravity", b(false)),
        ],
    );
    bld.set_geom_mesh(
        beam,
        line_asset(vec![[0.0, 0.0, l_grip], [4.0 * spacing, 0.0, l_grip]], beam_areas, 0.5 * dx),
        ElemShape::Seg2,
        0.5 * dx,
        0.5 * dx,
        1.3,
    );
    // Prevent out-of-plane rigid-body motion while leaving vertical deflection z and bending pitch ry free.
    let guide0 = bld.add(
        "fixed_support",
        "FlangeGuide0",
        560.0,
        280.0,
        &[("cx", b(true)), ("cy", b(true)), ("cz", b(false)), ("crx", b(true)), ("cry", b(false)), ("crz", b(true))],
    );
    bld.con(guide0, "to", beam, "st_0");
    let guide8 = bld.add(
        "fixed_support",
        "FlangeGuide8",
        640.0,
        280.0,
        &[("cx", b(false)), ("cy", b(true)), ("cz", b(false)), ("crx", b(true)), ("cry", b(false)), ("crz", b(true))],
    );
    bld.con(guide8, "to", beam, "st_8");

    // 9 tributary Winkler gasket stations coupled to the flexible upper flange beam.
    let mut station_bodies = Vec::with_capacity(9);
    for j in 0..9usize {
        let xj = j as f64 * dx;
        let wt = if j == 0 || j == 8 { 0.5 } else { 1.0 };
        let sb = bld.add(
            "body",
            &format!("FlangeSt_{j}"),
            680.0,
            40.0 * j as f32,
            &[
                ("mass_mode", ch("Given mass and inertia")),
                ("mass", n(0.2 * wt)),
                ("inertia", v3(1e-4, 1e-4, 1e-4)),
                ("pos", v3(xj, 0.0, l_grip)),
            ],
        );
        bld.con(beam, &format!("st_{j}"), sb, "frame");
        let mem = bld.add(
            "tsda",
            &format!("Gasket_{j}"),
            780.0,
            40.0 * j as f32,
            &[
                ("pt_mode", ch("Absolute")),
                ("pa", v3(xj, 0.0, l_grip)),
                ("pb", v3(xj, 0.0, 0.0)),
                ("k", n(k_stat * wt)),
                ("c", n(5.0e4 * wt)),
                ("l0", n(-1.0)),
            ],
        );
        bld.con(mem, "A", sb, "frame");
        bld.con(mem, "B", gnd, "frame");
        station_bodies.push(sb);
    }

    // 5 sequential bolts tightened at t = [0.00..0.05], [0.08..0.13], [0.16..0.21], [0.24..0.29], [0.32..0.37] s
    // and locked 0.015 s after reaching 21 kN (matching COMSOL's snug force = 300 N prior to tightening).
    let mut bolt_names = Vec::with_capacity(5);
    for idx in 0..5usize {
        let bx = idx as f64 * spacing;
        let t0 = idx as f64 * 0.08;
        let t1 = t0 + 0.05;
        let t_lock = t1 + 0.015;
        let snug_frac = 300.0 / f_pass1;

        let head = bld.add(
            "fe_solid",
            &format!("Head_{}", idx + 1),
            120.0,
            60.0 * idx as f32,
            &[("element", ch("Hexa 8 (corotational)")), ("E", n(e_steel)), ("nu", n(0.3)), ("rho", n(7850.0)), ("beta", n(5e-5)), ("gravity", b(false))],
        );
        let nut = bld.add(
            "fe_solid",
            &format!("Nut_{}", idx + 1),
            360.0,
            60.0 * idx as f32,
            &[("element", ch("Hexa 8 (corotational)")), ("E", n(e_steel)), ("nu", n(0.3)), ("rho", n(7850.0)), ("beta", n(5e-5)), ("gravity", b(false))],
        );
        bld.set_geom_mesh(
            head,
            solid_box_asset(
                [bx - 0.5 * side, -0.5 * side, 0.0],
                [bx + 0.5 * side, 0.5 * side, z_cut],
                vec![plane_iface("base", [bx, 0.0, 0.0], [0.0, 0.0, 1.0]), plane_iface("cut", [bx, 0.0, z_cut], [0.0, 0.0, 1.0])],
                side,
            ),
            ElemShape::Hex8,
            side,
            side,
            1.3,
        );
        bld.set_geom_mesh(
            nut,
            solid_box_asset(
                [bx - 0.5 * side, -0.5 * side, z_cut],
                [bx + 0.5 * side, 0.5 * side, l_grip],
                vec![plane_iface("cut", [bx, 0.0, z_cut], [0.0, 0.0, 1.0]), plane_iface("top", [bx, 0.0, l_grip], [0.0, 0.0, 1.0])],
                side,
            ),
            ElemShape::Hex8,
            side,
            side,
            1.3,
        );
        bld.fix(head, "base", 40.0, 60.0 * idx as f32);

        let bname = format!("Bolt_{}", idx + 1);
        let pre = bld.add(
            "bolt_pretension",
            &bname,
            240.0,
            60.0 * idx as f32,
            &[
                ("force", n(f_pass1)),
                ("fn", f(FnSpec::Step { t0, y0: snug_frac, t1, y1: 1.0 })),
                ("t_lock", n(t_lock)),
                ("axis", v3(0.0, 0.0, 1.0)),
            ],
        );
        bld.con(pre, "a", head, "cut");
        bld.con(pre, "b", nut, "cut");
        bld.con(nut, "top", station_bodies[2 * idx], "frame");
        bolt_names.push(bname);
    }

    let mut prj = bld.p;
    prj.study.t_end = 0.45;
    prj.study.dt = 1e-3;
    prj.study.out_dt = 5e-3;
    prj.study.integrator = Integrator::EulerImplicit;
    prj.study.gravity = [0.0; 3];
    prj.study.substeps.mode = SteppingMode::Fixed;
    let r = run(&prj, 0);

    // After step 5 (t = 0.45 s), all 5 bolts are locked; compare final bolt forces against COMSOL Table 3 step 5.
    let ref_step5 = ds.comsol_table3_bolt_forces_n.step_5;
    for (k, bname) in bolt_names.iter().enumerate() {
        let fb = last(&r, bname, "bolt force");
        measure(&format!("bolt{}_force_n", k + 1), fb, ref_step5[k]);
        // 0.5% tolerance (105 N): the published step-5 forces are 0.0..1.05% above the 21 kN preload, so a tolerance below
        // the follow-up itself is needed to see the sequence effect; the model (1D flexible-flange Winkler base vs the
        // 3D contact flange) reached 21,158 / 21,083 / 21,080 / 21,184 / 21,000 N, within 0.41% of every bolt; the limit
        // stays 0.5% (1.2x) because it has to be below the published follow-up (105 N) to see the sequence at all.
        assert_rel_close(fb, ref_step5[k], 0.005, &format!("Step 5 {bname} force vs COMSOL {} N", ref_step5[k]));
        // Elastic follow-up: every bolt tightened before the last one carries more than the commanded preload at the
        // end of the sequence (a model without bolt interaction would stay at exactly the preload).
        if k < 4 {
            assert!(fb > f_pass1 + 10.0, "{bname}: force {fb:.1} N shows no follow-up above the {f_pass1} N preload");
        }
    }
    // Last-tightened bolt (Bolt 5) stays right at target 21 kN: it is the commanded preload, held to 3e-10 (limit 1e-4).
    assert_rel_close(last(&r, &bolt_names[4], "bolt force"), f_pass1, 1e-4, "Bolt 5 locked preload 21 kN");
}
