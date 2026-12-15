#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::geom::asset_kit::build_kit_asset;
use omp_core::geom::fabkit::{FabKitMergeOpts, merge_fabkit_into_project};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};
use omp_cad::{SizePreset, Transform3D};
use std::collections::BTreeMap;

pub fn build() -> Project {
    let mut b = B::new(
        "Conveyor",
        "After demo_MBS_conveyor: boxes dropped on a ChConveyor belt are carried along and fall \
         off its end into a floor-mounted discharge catch bin, hosted by the FabKit OpenUSD SimReady \
         `powered_belt_conveyor_module` hierarchy (CC BY 4.0; offline fallback: parametric \
         `powered_belt_conveyor`) with feet resting flush on Floor at z = -0.775 m and spinning \
         HeadDrum / TailDrum (`omega = v / r = 0.8 / 0.045 = 17.78 rad/s`) aligned with the belt \
         discharge end. Checks: a box on the belt moves at the belt speed 0.8 m/s (run: 0.800 m/s) \
         with its centre 0.075 m above the belt axis; the box starting at x = 0.1 m reaches the \
         belt end at x = 1 m after about 1.4 s and the box at x = -0.8 m after about 2.4 s, then \
         they drop into the discharge catch bin on the floor (top at z = -0.775 m, settled box \
         centre z = -0.725 m).",
    );
    // Floor top aligned flush with FabKit powered_belt_conveyor_module feet at z = -0.775 m
    let floor = b.add("floor", "Floor", 300.0, 420.0, &[("friction", n(0.75)), ("restitution", n(0.05))]);
    b.set_geom(floor, box_asset("Floor", [0.4, 0.0, -0.875], [4.4, 3.0, 0.20], [0.0; 3]));
    let belt = b.add("conveyor", "Belt", 300.0, 280.0, &[("pos", v3(0.0, 0.0, 0.0)), ("rot", v3(90.0, 0.0, 0.0)), ("speed", n(0.8))]);
    b.set_geom(belt, box_asset("Belt", [0.0; 3], [2.0, 0.05, 0.5], [0.0; 3]));
    b.p.comp_mut(belt).unwrap().material = Some("natural_rubber_mr".into());
    let box_geom = b.add_geom(box_asset("Box", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
    let box_mats = ["brass_c360", "cu_c11000", "al_6061_t6", "peek"];
    for k in 0..4 {
        let bx = b.add(
            "body",
            &format!("Box{}", k + 1),
            120.0 + 120.0 * k as f32,
            100.0,
            &[
                ("density", n(500.0)),
                ("pos", v3(-0.8 + 0.3 * k as f64, 0.0, 0.2 + 0.1 * k as f64)),
                ("collide", Value::Bool(true)),
                ("friction", n(0.65)),
                ("restitution", n(0.05)),
            ],
        );
        b.bind_geom(bx, box_geom);
        b.p.comp_mut(bx).unwrap().material = Some(box_mats[k].into());
    }

    // Open-top discharge catch bin on Floor (z = -0.775 m) collecting boxes cleanly at x in [1.15, 1.75]
    let bin_walls: [(&str, [f64; 3], [f64; 3], &str, f32); 4] = [
        ("BinBack", [1.77, 0.0, -0.645], [0.04, 0.68, 0.26], "steel_s355", 160.0),
        ("BinFront", [1.13, 0.0, -0.645], [0.04, 0.68, 0.26], "steel_s355", 240.0),
        ("BinLeft", [1.45, 0.32, -0.645], [0.60, 0.04, 0.26], "polycarbonate", 320.0),
        ("BinRight", [1.45, -0.32, -0.645], [0.60, 0.04, 0.26], "polycarbonate", 400.0),
    ];
    for (name, pos, size, mat, y_ui) in bin_walls {
        let w = b.add(
            "body",
            name,
            620.0,
            y_ui,
            &[
                ("fixed", yes()),
                ("pos", v3(pos[0], pos[1], pos[2])),
                ("collide", yes()),
                ("friction", n(0.75)),
                ("restitution", n(0.05)),
            ],
        );
        b.set_geom(w, box_asset(name, [0.0; 3], size, [0.0; 3]));
        b.p.comp_mut(w).unwrap().material = Some(mat.into());
    }

    // Merge the FabKit OpenUSD SimReady powered belt conveyor hierarchy aligned with the Chrono
    // belt discharge end (HeadDrum at x = +1.0 m, belt top surface at z = +0.025 m, feet at
    // z = -0.775 m) and spin its drums and rollers at matching belt speed (v = 0.8 m/s).
    if let Some(conv) = merge_fabkit_into_project(
        &mut b.p,
        "powered_belt_conveyor_module",
        &FabKitMergeOpts {
            prefix: "Conv_".into(),
            pos: [-0.451, 0.0, -0.775],
            rot_deg: [0.0; 3],
            canvas_origin: [80.0, 560.0],
            fix_root: Some(true),
            collide_bodies: Vec::new(),
            disable_unconnected_aux_bodies: true,
        },
    ) {
        let v_belt = 0.8_f64;
        let omega_drum = v_belt / 0.045; // r_drum = 0.800 - 0.755 = 0.045 m -> 17.78 rad/s
        let omega_roller = v_belt / 0.025; // r_roller = 0.025 m -> 32.0 rad/s
        conv.set_motor(&mut b.p, "HeadDrum", "Speed", FnSpec::Const { v: omega_drum });
        conv.set_motor(&mut b.p, "TailDrum", "Speed", FnSpec::Const { v: omega_drum });
        conv.set_motor(&mut b.p, "MotorPulley", "Speed", FnSpec::Const { v: 2.0 * omega_drum });
        conv.set_motor(&mut b.p, "ReturnRoller_01", "Speed", FnSpec::Const { v: omega_roller });
        conv.set_motor(&mut b.p, "ReturnRoller_02", "Speed", FnSpec::Const { v: omega_roller });
        // Remove the static phantom ProductBox and overlapping visual Belt mesh to eliminate z-fighting
        for part in ["ProductBox", "Belt"] {
            if let Some(jid) = conv.joint(part) {
                b.p.remove(jid);
            }
            if let Some(bid) = conv.body(part) {
                b.p.remove(bid);
            }
        }
        for j in ["SideGuideFront", "SideGuideRear"] {
            conv.lock_joint(&mut b.p, j);
        }
    } else {
        // Offline fallback when FabKit cache is absent: parametric flat-belt conveyor assembly.
        let mut ov = BTreeMap::new();
        ov.insert("length".into(), 2.0);
        ov.insert("belt_width".into(), 0.50);
        ov.insert("conveying_height".into(), 0.775);
        if let Ok((asm, _)) = build_kit_asset(
            "powered_belt_conveyor",
            SizePreset::Default,
            &ov,
            Transform3D::from_pos_rpy([0.0, 0.0, -0.775], [0.0; 3]),
        ) {
            b.p.assemblies.push(asm);
        }
    }

    let s = &mut b.p.study;
    s.t_end = 4.0;
    s.dt = 1e-3;
    s.out_dt = 0.02;
    // as in the Chrono demo: non-smooth contact with an iterative VI solver
    s.contact_method = omp_core::model::ContactMethod::Nsc;
    s.solver = Some(omp_core::model::LinearSolver::BarzilaiBorwein);
    s.solver_qr = false;
    b.p
}
