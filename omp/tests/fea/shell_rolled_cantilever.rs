//! Large rotation of a shell: a clamped strip loaded by a bending moment M at its free edge takes a constant curvature
//! κ = M / (E I) (pure bending, ν = 0 so the strip bends without anticlastic curvature), and for M = 2π E I / L the
//! centre line is a closed circle of radius L / (2π) (Timoshenko and Gere, Mechanics of Materials: the moment of an
//! elastica with constant curvature; Timoshenko and Woinowsky-Krieger for the plate strip). The free edge returns to the
//! clamped end after a rotation of 360°: the tip displacement is (−L, 0, 0). A small-rotation theory has no shortening and
//! puts the tip at x = 0 and z = κ L² / 2 = π L, far from that.
//!
//! Strip L = 1 m, width 0.1 m, t = 10 mm, E = 2 GPa, ν = 0 (EI = E·b·t³/12 = 16.67 N·m, M = 104.72 N·m), 10 × 1
//! Reissner shell elements. Verified across three solvers:
//! 1. Dynamic damped ramp (HHT, dt = 4 ms, β = 2 ms, 8 s) for both ±M.
//! 2. Static nonlinear load control (adaptive step subdivision up to λ = 1.0) for both ±M.
//! 3. Static arc-length continuation (`StaticContinuation::ArcLength`) up to λ = 1.0.
//! Tolerance: 1 % of L on the tip position (−L, 0).

use crate::common::*;

fn build_strip(m: f64, fn_spec: FnSpec) -> Project {
    let (l, bw, t, e) = (1.0f64, 0.1f64, 0.01f64, 2e9f64);
    let mut bld = B::new("rolled strip", "");
    let sh = bld.add(
        "fe_shell",
        "Strip",
        300.0,
        100.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("size", n(0.1)),
            ("min_size", n(0.1)),
            ("t", n(t)),
            ("E", n(e)),
            ("nu", n(0.0)),
            ("rho", n(1000.0)),
            ("beta", n(2e-3)),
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
    let mo = bld.add(
        "force",
        "EndMoment",
        500.0,
        100.0,
        &[("type", ch("Moment")), ("dir", v3(0.0, m, 0.0)), ("fn", f(fn_spec))],
    );
    bld.con(mo, "to", sh, "tip");
    bld.p
}

fn tip_after_moment(m: f64) -> (f64, f64) {
    let ramp = FnSpec::Table { pts: vec![[0.0, 0.0], [2.0, 1.0], [10.0, 1.0]] };
    let mut p = build_strip(m, ramp);
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 8.0;
    p.study.dt = 4e-3;
    p.study.out_dt = 8.0;
    p.study.integrator = Integrator::Hht;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    (last(&r, "Strip", "tip mean displacement x"), last(&r, "Strip", "tip mean displacement z"))
}

#[test]
fn shell_rolled_cantilever() {
    let (l, bw, t, e) = (1.0f64, 0.1f64, 0.01f64, 2e9f64);
    let ei = e * bw * t.powi(3) / 12.0;
    let m = 2.0 * std::f64::consts::PI * ei / l;
    for sign in [1.0, -1.0] {
        let (x, z) = tip_after_moment(sign * m);
        println!("dynamic moment {:+.3} N·m: tip displacement ({x:+.5}, {z:+.5}) m, closed circle (−1, 0)", sign * m);
        assert!((x + l).abs() < 0.01 * l, "tip displacement x {x} m vs {} m (closed circle)", -l);
        assert!(z.abs() < 0.01 * l, "tip displacement z {z} m vs 0 (closed circle)");
    }
}

#[test]
fn shell_rolled_cantilever_static_load_control() {
    let (l, bw, t, e) = (1.0f64, 0.1f64, 0.01f64, 2e9f64);
    let ei = e * bw * t.powi(3) / 12.0;
    let m = 2.0 * std::f64::consts::PI * ei / l;
    for sign in [1.0, -1.0] {
        let mut p = build_strip(sign * m, FnSpec::Const { v: 1.0 });
        static_study(&mut p);
        p.study.static_nonlinear = true;
        let r = run(&p, 0);
        let x = last(&r, "Strip", "tip mean displacement x");
        let z = last(&r, "Strip", "tip mean displacement z");
        println!("static load control moment {:+.3} N·m: tip displacement ({x:+.5}, {z:+.5}) m", sign * m);
        assert!((x + l).abs() < 0.01 * l, "static load control tip x {x} m vs {} m", -l);
        assert!(z.abs() < 0.01 * l, "static load control tip z {z} m vs 0");
    }
}

#[test]
fn shell_rolled_cantilever_static_arclength() {
    let (l, bw, t, e) = (1.0f64, 0.1f64, 0.01f64, 2e9f64);
    let ei = e * bw * t.powi(3) / 12.0;
    let m = 2.0 * std::f64::consts::PI * ei / l;
    let mut p = build_strip(m, FnSpec::Const { v: 1.0 });
    static_study(&mut p);
    p.study.static_nonlinear = true;
    p.study.static_continuation = omp::model::StaticContinuation::ArcLength;
    p.study.arc_lambda_end = 1.0;
    p.study.arc_dlambda = 0.05;
    p.study.arc_steps = 200;
    let r = run(&p, 0);
    let lambda = last(&r, "study", "load factor");
    let x = last(&r, "Strip", "tip mean displacement x");
    let z = last(&r, "Strip", "tip mean displacement z");
    println!("static arc-length: lambda = {lambda:.5}, tip displacement ({x:+.5}, {z:+.5}) m");
    assert!(rel(lambda, 1.0) < 1e-4, "arc-length stalled at lambda = {lambda} < 1.0");
    assert!((x + l).abs() < 0.01 * l, "arc-length tip x {x} m vs {} m", -l);
    assert!(z.abs() < 0.01 * l, "arc-length tip z {z} m vs 0");
}
