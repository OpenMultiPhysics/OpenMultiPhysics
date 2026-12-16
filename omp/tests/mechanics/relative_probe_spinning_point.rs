//! Relative motion probe: the eight channels (distance, distance rate, relative position and velocity of point B with
//! respect to point A) of two free bodies equal the difference of the motions of the two body-fixed points,
//! including the velocity w × r of a point on a spinning body. Source: rigid-body kinematics, v_P = v_cm + ω × r.
//!
//! Body A: free isotropic body at the origin, v_A = (0.4, 0, 0.2) m/s, spinning at ω = 5 rad/s about z (torque-free, so
//! constant); probe point on A at body coordinates (0.3, 0, 0), i.e. x_P(t) = x_A + v_A·t + 0.3·(cos ωt, sin ωt, 0).
//! Body B: at (2, 1, 0.5) with v_B = (−0.3, 0.2, 0.1) m/s, not rotating; probe point at (0, 0.1, 0).
//! Relative position = x_B − x_P, relative velocity = v_B − (v_A + ω ẑ × r) with ω ẑ × r = 0.3·ω·(−sin ωt, cos ωt, 0), distance
//! = |x_B − x_P|, distance rate = (x_B − x_P)·(v_B − v_P)/|x_B − x_P|. No gravity.
//! Tolerance 1e-4 m (m/s): the spin of the torque-free isotropic body is integrated exactly (run: 1e-6).

use crate::common::*;

#[test]
fn relative_probe_spinning_point() {
    let (w, ra, pb) = (5.0f64, 0.3f64, [0.0, 0.1, 0.0]);
    let (xa0, va) = ([0.0, 0.0, 0.0], [0.4, 0.0, 0.2]);
    let (xb0, vb) = ([2.0, 1.0, 0.5], [-0.3, 0.2, 0.1]);
    let mut bld = B::new("relative probe", "");
    let a = bld.add(
        "body",
        "A",
        0.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.1, 0.1, 0.1)),
            ("pos", v3(xa0[0], xa0[1], xa0[2])),
            ("vel", v3(va[0], va[1], va[2])),
            ("angvel", v3(0.0, 0.0, w)),
        ],
    );
    let b = bld.add(
        "body",
        "B",
        100.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.1, 0.1, 0.1)),
            ("pos", v3(xb0[0], xb0[1], xb0[2])),
            ("vel", v3(vb[0], vb[1], vb[2])),
        ],
    );
    let probe =
        bld.add("relative_probe", "Rel", 50.0, 100.0, &[("pa", v3(ra, 0.0, 0.0)), ("pb", v3(pb[0], pb[1], pb[2]))]);
    bld.con(probe, "A", a, "frame");
    bld.con(probe, "B", b, "frame");
    let mut p = bld.p;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 0.01;
    let r = run(&p, 0);
    let ch_ = |name: &str| channel(&r, "Rel", name);
    let (px, py, pz) = (ch_("relative position x"), ch_("relative position y"), ch_("relative position z"));
    let (vx, vy, vz) = (ch_("relative velocity x"), ch_("relative velocity y"), ch_("relative velocity z"));
    let (dist, rate) = (ch_("distance"), ch_("distance rate"));
    for k in 0..r.time.len() {
        let t = r.time[k];
        let (s, c) = (w * t).sin_cos();
        let xp = [xa0[0] + va[0] * t + ra * c, xa0[1] + va[1] * t + ra * s, xa0[2] + va[2] * t];
        let vp = [va[0] - ra * w * s, va[1] + ra * w * c, va[2]];
        let xq = [xb0[0] + vb[0] * t + pb[0], xb0[1] + vb[1] * t + pb[1], xb0[2] + vb[2] * t + pb[2]];
        let rel_x = [xq[0] - xp[0], xq[1] - xp[1], xq[2] - xp[2]];
        let rel_v = [vb[0] - vp[0], vb[1] - vp[1], vb[2] - vp[2]];
        let d = (rel_x[0] * rel_x[0] + rel_x[1] * rel_x[1] + rel_x[2] * rel_x[2]).sqrt();
        let dd = (rel_x[0] * rel_v[0] + rel_x[1] * rel_v[1] + rel_x[2] * rel_v[2]) / d;
        for (name, got, exact) in [
            ("relative position x", px[k], rel_x[0]),
            ("relative position y", py[k], rel_x[1]),
            ("relative position z", pz[k], rel_x[2]),
            ("distance", dist[k], d),
        ] {
            assert!((got - exact).abs() < 1e-4, "t = {t}: {name} = {got} vs {exact}");
        }
        for (name, got, exact) in [
            ("relative velocity x", vx[k], rel_v[0]),
            ("relative velocity y", vy[k], rel_v[1]),
            ("relative velocity z", vz[k], rel_v[2]),
            ("distance rate", rate[k], dd),
        ] {
            assert!((got - exact).abs() < 1e-4, "t = {t}: {name} = {got} vs {exact}");
        }
    }
}
