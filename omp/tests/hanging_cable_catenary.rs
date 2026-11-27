//! A slack cable hanging between two pins at the same height (span S, length L > S) takes the shape
//! of a catenary: L = 2a·sinh(S/(2a)), mid-span sag = a·(cosh(S/(2a)) − 1). ANCF cable (light
//! bending stiffness and stretch), built as a circular arc of length L, settles under gravity in a
//! nonlinear static analysis.

mod common;
use common::*;

#[test]
fn hanging_cable_catenary() {
    let (span, ang) = (2.0f64, 60f64.to_radians());
    let rad = 0.5 * span / (0.5 * ang).sin();
    let len = rad * ang;
    let zc = rad * (0.5 * ang).cos(); // arc centre height above the chord
    let pts: Vec<[f64; 3]> = (0..=60)
        .map(|k| {
            let t = -0.5 * ang + ang * k as f64 / 60.0;
            [0.5 * span + rad * t.sin(), 0.0, zc - rad * t.cos()]
        })
        .collect();
    let z_mid0 = pts[30][2];
    let mut bld = B::new("cable", "");
    let cb = bld.add("fe_line", "Cable", 300.0, 100.0, &[("element", ch("ANCF cable")), ("size", n(0.05)), ("min_size", n(0.05)), ("d", n(0.002)), ("E", n(1e9)), ("rho", n(7800.0)), ("beta", n(0.0))]);
    bld.set_fe(cb, line(pts, vec![near_area("mid", [0.5 * span, 0.0, z_mid0])]));
    for (k, end) in ["end A", "end B"].iter().enumerate() {
        let s = bld.add("fixed_support", &format!("Pin {k}"), 100.0, 100.0 + 100.0 * k as f32, &[("crx", b(false)), ("cry", b(false)), ("crz", b(false))]);
        bld.con(s, "to", cb, end);
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = true;
    p.study.gravity = [0.0, 0.0, -9.81];
    let r = run(&p, 0);
    let sag = -(z_mid0 + last(&r, "Cable", "mid displacement z"));
    // catenary parameter a from L = 2a·sinh(S/2a) (bisection)
    let (mut lo, mut hi) = (0.05f64, 100.0f64);
    for _ in 0..200 {
        let a = 0.5 * (lo + hi);
        if 2.0 * a * (span / (2.0 * a)).sinh() > len { lo = a } else { hi = a }
    }
    let a = 0.5 * (lo + hi);
    let exact = a * ((span / (2.0 * a)).cosh() - 1.0);
    assert!(rel(sag, exact) < 0.02, "sag {sag:.5} m vs catenary {exact:.5} m (arc start {:.5} m)", -z_mid0);
}
