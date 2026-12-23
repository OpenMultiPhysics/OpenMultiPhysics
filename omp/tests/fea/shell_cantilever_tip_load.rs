//! Mirrors Chrono's btest_FEA_ANCFshell_3443 / 3833_LargeDisplacement and btest_FEA_ANCFshell
//! (cantilever plates of ANCF shells) in the linear regime: a plate strip (ν = 0) clamped at one
//! end with a tip line load deflects as a beam, δ = P·L³/(3·E·b·t³/12).

use crate::common::*;

#[test]
fn shell_cantilever_tip_load() {
    let (l, bw, t, e, p) = (1.0f64, 0.1f64, 0.01f64, 2e9f64, 0.5f64);
    let exact = p * l.powi(3) / (3.0 * e * bw * t.powi(3) / 12.0);
    let rows = [
        ("fe_shell", "element", "ANCF shell 3423 (4-node)"),
        ("fe_shell", "element", "ANCF shell 3443 (4-node)"),
        ("fe_shell", "element", "ANCF shell 3833 (8-node)"),
        ("fe_shell", "element", "Reissner shell (4-node)"),
    ];
    for (kind, key, el) in rows {
        let mut bld = B::new("plate", "");
        let sh = bld.add(
            kind,
            "Plate",
            300.0,
            100.0,
            &[
                (key, ch(el)),
                ("size", n(0.05)),
                ("min_size", n(0.05)),
                ("t", n(t)),
                ("E", n(e)),
                ("nu", n(0.0)),
                ("rho", n(1000.0)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            sh,
            shell(
                vec![union(Shape::Rect { center: [0.5 * l, 0.5 * bw], size: [l, bw], angle: 0.0 })],
                vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
            ),
        );
        bld.fix(sh, "root", 100.0, 100.0);
        let fz = bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -p))]);
        bld.con(fz, "to", sh, "tip");
        let mut pr = bld.p;
        static_study(&mut pr);
        let r = run(&pr, 0);
        let z = last(&r, "Plate", "tip mean displacement z");
        measure(&format!("shell_tip_{}", el.replace([' ', '(', ')'], "_")), -z, exact);
        assert_rel_below(-z, exact, 0.03, &format!("{el}: tip deflection vs closed form"));
    }
}
