//! Stress outputs of solid parts: a block on three symmetry rollers pulled by a uniform traction p on
//! its face x = L is in uniaxial stress σx = p, so the max principal stress is p, the min principal
//! stress 0, the hydrostatic stress p/3 and the von Mises stress p (every corotational element).
//! Multiphysics solids: a hyperelastic bar in tension (σ = p) and a fully held, heated thermo-elastic
//! block (σ = −E·α·ΔT/(1 − 2ν) in every direction).

use crate::common::*;

#[test]
fn fe_principal_stress() {
    let (l, bw, e, nu, pr) = (0.4f64, 0.1f64, 1e9f64, 0.3f64, 1e6f64);
    let mut fails = vec![];
    for el in ["Tetra 4 (corotational)", "Tetra 10 (corotational)", "Hexa 8 (corotational)", "Hexa 20 (corotational)"] {
        let mut bld = B::new("tension", "");
        let blk = bld.add(
            "fe_solid",
            "Block",
            300.0,
            100.0,
            &[
                ("element", ch(el)),
                ("size", n(0.05)),
                ("min_size", n(0.05)),
                ("E", n(e)),
                ("nu", n(nu)),
                ("rho", n(1000.0)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            blk,
            solid_box(
                [0.0; 3],
                [l, bw, bw],
                vec![
                    plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                    plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                    plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                    plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                ],
            ),
        );
        for (k, (area, mask)) in [("x0", "cx"), ("y0", "cy"), ("z0", "cz")].iter().enumerate() {
            let prm: Vec<(&str, Value)> =
                ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(c == mask))).collect();
            let s = bld.add("fixed_support", &format!("Roller {area}"), 100.0, 100.0 + 80.0 * k as f32, &prm);
            bld.con(s, "to", blk, area);
        }
        // a negative pressure is a traction
        let p = bld.add("pressure", "Load", 500.0, 100.0, &[("p", n(-pr)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
        bld.con(p, "surface", blk, "x1");
        let mut prj = bld.p;
        static_study(&mut prj);
        prj.study.static_nonlinear = false;
        let r = run(&prj, 0);
        for (what, got, exact) in [
            ("max principal", last(&r, "Block", "max principal stress"), pr),
            ("hydrostatic", last(&r, "Block", "hydrostatic stress (peak)"), pr / 3.0),
            ("von Mises max", last(&r, "Block", "von Mises stress max"), pr),
        ] {
            if rel(got, exact) >= 0.01 {
                fails.push(format!("{el} {what}: {got:.6e} vs {exact:.6e}"));
            }
        }
        let smin = last(&r, "Block", "min principal stress");
        if smin.abs() >= 0.01 * pr {
            fails.push(format!("{el} min principal: {smin:.6e} vs 0"));
        }
    }

    // multiphysics solids (Cauchy stress from the material-point deformation gradient and PK2 stress). They take
    // only fully fixed supports, so: a hyperelastic bar (L/b = 20) clamped at x = 0 and pulled by the traction p
    // at x = L is in uniaxial stress p away from the clamp (element-mean von Mises; small strain)
    for el in ["Hexa 8 (corotational)", "Tetra 4 (corotational)"] {
        let (l, bw) = (0.4f64, 0.02f64);
        let mut bld = B::new("hyperelastic bar", "");
        let bar = bld.add(
            "fe_solid",
            "Bar",
            300.0,
            100.0,
            &[
                ("physics", ch("Hyperelastic Neo-Hookean (multiphysics)")),
                ("element", ch(el)),
                ("size", n(0.01)),
                ("min_size", n(0.01)),
                ("E", n(e)),
                ("nu", n(nu)),
                ("rho", n(1000.0)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            bar,
            solid_box(
                [0.0; 3],
                [l, bw, bw],
                vec![plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
            ),
        );
        bld.fix(bar, "x0", 100.0, 100.0);
        let p = bld.add("pressure", "Load", 500.0, 100.0, &[("p", n(-pr)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
        bld.con(p, "surface", bar, "x1");
        let mut prj = bld.p;
        static_study(&mut prj);
        let r = run(&prj, 0);
        let got = last(&r, "Bar", "von Mises stress mean");
        if rel(got, pr) >= 0.01 {
            fails.push(format!("multiphysics {el} mean von Mises: {got:.6e} vs {pr:.6e}"));
        }
    }
    // a thermo-elastic block with its whole surface held, heated by ΔT: no strain at all, so the stress is
    // hydrostatic, σ = −E·α·ΔT/(1 − 2ν) in every direction, with zero von Mises stress
    let (e2, alpha, dt) = (2e11f64, 1.2e-5f64, 50.0f64);
    let sig = -e2 * alpha * dt / (1.0 - 2.0 * nu);
    for el in ["Hexa 8 (corotational)", "Tetra 4 (corotational)"] {
        let mut bld = B::new("constrained block", "");
        let blk = bld.add(
            "fe_solid",
            "Block",
            300.0,
            100.0,
            &[
                ("physics", ch("Thermo-elastic (multiphysics)")),
                ("element", ch(el)),
                ("size", n(0.01)),
                ("min_size", n(0.01)),
                ("E", n(e2)),
                ("nu", n(nu)),
                ("alpha", n(alpha)),
                ("T0", n(293.0)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(blk, solid_box([0.0; 3], [0.4, 0.02, 0.02], vec![all_area("all")]));
        bld.fix(blk, "all", 100.0, 100.0);
        let t = bld.add("temperature_bc", "Heat", 500.0, 100.0, &[("T", f(FnSpec::Const { v: 293.0 + dt }))]);
        bld.con(t, "surface", blk, "all");
        let mut prj = bld.p;
        prj.study.kind = StudyKind::Static;
        prj.study.static_nonlinear = false;
        prj.study.gravity = [0.0; 3];
        let r = run(&prj, 0);
        for (what, got) in [
            ("hydrostatic", last(&r, "Block", "hydrostatic stress (peak)")),
            ("min principal", last(&r, "Block", "min principal stress")),
            ("max principal", last(&r, "Block", "max principal stress")),
        ] {
            if rel(got, sig) >= 1e-3 {
                fails.push(format!("thermo-elastic {el} {what}: {got:.6e} vs {sig:.6e}"));
            }
        }
        let vm = last(&r, "Block", "von Mises stress max");
        if vm.abs() >= 1e-3 * sig.abs() {
            fails.push(format!("thermo-elastic {el} von Mises max: {vm:.6e} vs 0"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
