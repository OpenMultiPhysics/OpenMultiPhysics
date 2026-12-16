//! Prescribed Motion imposes absolute displacements and a rotation about an absolute axis, also on
//! a body that starts rotated. The reaction of a sinusoidal motion x = A·sin ωt (no gravity) has the
//! amplitude m·A·ω².

use crate::common::*;

#[test]
fn prescribed_motion_world_axes() {
    let m = 2.0;
    let mut bld = B::new("imposed motion", "");
    let blk = bld.add(
        "body",
        "Block",
        100.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(m)),
            ("pos", v3(1.0, 2.0, 3.0)),
            ("rot", v3(90.0, 0.0, 45.0)),
        ],
    );
    bld.set_geom(blk, box_asset("Block", [0.0; 3], [0.2, 0.1, 0.05], [0.0; 3]));
    let pm = bld.add(
        "prescribed_motion",
        "Motion",
        0.0,
        0.0,
        &[
            ("x", f(FnSpec::Ramp { y0: 0.0, slope: 0.1 })),
            ("y", f(FnSpec::Const { v: 0.0 })),
            ("z", f(FnSpec::Const { v: 0.0 })),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("angle", f(FnSpec::Ramp { y0: 0.0, slope: 0.5 })),
        ],
    );
    // a point one meter along the body's local x axis (world direction R0·x̂ at the start)
    let pp = bld.add("point_probe", "Tip", 200.0, 0.0, &[("point", v3(1.0, 0.0, 0.0))]);
    bld.con(pm, "to", blk, "frame");
    bld.con(pp, "at", blk, "frame");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    let r = run(&p, 0);
    let pos = [last(&r, "Block", "position x"), last(&r, "Block", "position y"), last(&r, "Block", "position z")];
    assert!(
        (pos[0] - 1.1).abs() < 1e-6 && (pos[1] - 2.0).abs() < 1e-6 && (pos[2] - 3.0).abs() < 1e-6,
        "position {pos:?}"
    );
    // R0 = Rz(45°)·Rx(90°): local x → (cos 45°, sin 45°, 0); after a further 0.5 rad about world Z
    let a = 45f64.to_radians() + 0.5;
    let tip = [
        last(&r, "Tip", "position x") - pos[0],
        last(&r, "Tip", "position y") - pos[1],
        last(&r, "Tip", "position z") - pos[2],
    ];
    let exact = [a.cos(), a.sin(), 0.0];
    for k in 0..3 {
        assert!((tip[k] - exact[k]).abs() < 1e-6, "body x axis {tip:?} vs {exact:?}");
    }

    // reaction amplitude of a sinusoidal motion
    let (amp, fr) = (0.01, 2.0);
    let mut p2 = p.clone();
    let c = p2.components.iter_mut().find(|c| c.name == "Motion").unwrap();
    c.params.insert("x".into(), f(FnSpec::Sine { amp, freq: fr, phase: 0.0, offset: 0.0 }));
    c.params.insert("angle".into(), f(FnSpec::Const { v: 0.0 }));
    p2.study.t_end = 1.0;
    p2.study.dt = 1e-4;
    p2.study.out_dt = 1e-3;
    let r = run(&p2, 0);
    let fx = channel(&r, "Motion", "reaction |F|");
    let peak = fx.iter().skip(10).fold(0.0f64, |a, x| a.max(*x));
    let w = 2.0 * std::f64::consts::PI * fr;
    assert!(rel(peak, m * amp * w * w) < 1e-2, "reaction amplitude {peak} vs {}", m * amp * w * w);
}
