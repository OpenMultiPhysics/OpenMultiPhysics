//! Heavy symmetric top on a ball joint with its axis horizontal: steady precession at
//! Ω = m·g·l / (I3·ω3), exact for a horizontal axis (no nutation when started on it).

use crate::common::*;

#[test]
fn heavy_top_precession() {
    let (r, len, rho, l, w3, g) = (0.1, 0.02, 7800.0, 0.2, 300.0, 9.81);
    let pi = std::f64::consts::PI;
    let m = pi * r * r * len * rho;
    let i3 = 0.5 * m * r * r;
    let om = m * g * l / (i3 * w3);
    let mut bld = B::new("heavy top", "");
    let disc = bld.add(
        "body",
        "Disc",
        100.0,
        0.0,
        &[("density", n(rho)), ("pos", v3(l, 0.0, 0.0)), ("vel", v3(0.0, om * l, 0.0)), ("angvel", v3(w3, 0.0, om))],
    );
    bld.set_geom(disc, cyl_asset("Disc", [-0.5 * len, 0.0, 0.0], [0.5 * len, 0.0, 0.0], r));
    let ball = bld.add("spherical", "Pivot", 0.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    bld.con(ball, "A", disc, "frame");
    let mut p = bld.p;
    p.study.gravity = [0.0, 0.0, -g];
    p.study.t_end = 2.0;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-2;
    p.study.integrator = Integrator::Hht;
    let res = run(&p, 0);
    let (x, y, z) =
        (channel(&res, "Disc", "position x"), channel(&res, "Disc", "position y"), channel(&res, "Disc", "position z"));
    let mut psi = vec![0.0];
    for k in 1..x.len() {
        let a = y[k].atan2(x[k]);
        let mut d = a - psi[k - 1];
        while d > pi {
            d -= 2.0 * pi;
        }
        while d < -pi {
            d += 2.0 * pi;
        }
        psi.push(psi[k - 1] + d);
    }
    let rate = psi.last().unwrap() / res.time.last().unwrap();
    let dip = z.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert!(rel(rate, om) < 1e-2, "precession {rate} rad/s vs {om}");
    assert!(dip < 0.01 * l, "nutation: the axis leaves the horizontal by {dip} m");
}
