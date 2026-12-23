//! Linear motors act along their axis: a position-controlled slider follows x(t) = f(t) along the
//! given axis (X), and a force-controlled slider of mass m pushed by a constant force F moves along
//! its axis (Y) as F·t²/(2m).

use crate::common::*;

#[test]
fn linear_motor_axis() {
    let (m, force) = (2.0, 10.0);
    let mut bld = B::new("linear motors", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let s1 = bld.add(
        "body",
        "Slider",
        100.0,
        0.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(1.0)), ("pos", v3(0.0, 0.0, 0.0))],
    );
    bld.set_geom(s1, box_asset("Slider", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
    let s2 = bld.add(
        "body",
        "Pushed",
        100.0,
        100.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(m)), ("pos", v3(1.0, 0.0, 0.0))],
    );
    bld.set_geom(s2, box_asset("Pushed", [0.0; 3], [0.1, 0.1, 0.1], [0.0; 3]));
    let m1 = bld.add(
        "motor_lin",
        "Position",
        50.0,
        0.0,
        &[("mode", ch("Position")), ("axis", v3(1.0, 0.0, 0.0)), ("fn", f(FnSpec::Ramp { y0: 0.0, slope: 0.3 }))],
    );
    let m2 = bld.add(
        "motor_lin",
        "Force",
        50.0,
        100.0,
        &[("mode", ch("Force")), ("axis", v3(0.0, 1.0, 0.0)), ("fn", f(FnSpec::Const { v: force }))],
    );
    bld.con(m1, "slider", s1, "frame");
    bld.con(m1, "guide", gnd, "frame");
    bld.con(m2, "slider", s2, "frame");
    bld.con(m2, "guide", gnd, "frame");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    let r = run(&p, 0);
    let (x1, y1) = (last(&r, "Slider", "position x"), last(&r, "Slider", "position y"));
    assert!(rel(x1, 0.3) < 1e-3 && y1.abs() < 1e-9, "position motor: ({x1}, {y1}) vs (0.3, 0)");
    let (x2, y2) = (last(&r, "Pushed", "position x"), last(&r, "Pushed", "position y"));
    assert!(
        (x2 - 1.0).abs() < 1e-9 && rel(y2, force / (2.0 * m)) < 1e-2,
        "force motor: ({x2}, {y2}) vs (1, {})",
        force / (2.0 * m)
    );
    assert_rel_below(last(&r, "Position", "position"), 0.3, 1e-3, "motor position channel");
}
