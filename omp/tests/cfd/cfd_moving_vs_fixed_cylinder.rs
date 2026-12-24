//! Galilean invariance of the fluid forces on moving bodies (2D lattice, `omp-lbm`, Re = 40, steady wake): the mean drag
//! of a fixed cylinder in a stream U equals that of the same cylinder moving at −U through still air (moving boundary
//! re-voxelized every 4 LBM steps, momentum exchange with the wall velocity, conservative re-placements whose momentum
//! goes into the force, loads applied as the lattice impulse of each step), and that of a moving cylinder in a lattice
//! that follows it. Measured: moving −1.6 % (over t ≥ 2.5 s with 'revox' 1 / 2 / 8: −1.9 / −2.4 / −1.5 %). Before the
//! re-placements were made conservative (a covered cell took more mass than the bounce-back put there at the
//! high-pressure front, a released cell gave less in the wake) the moving drag was −7.9 % (−15 … −19 % with 'revox' 1).
//! Reference: C_d ≈ 1.5–1.6 at Re = 40 (Tritton 1959; Dennis & Chang 1970), a little higher with the 6 % blockage of
//! the box.
//! The three lattices run with the default grid refinement: the fixed cylinder and the one in the following lattice
//! stand in a fixed box, and the box of the moving cylinder, which travels 30 diameters, follows it by whole cells.
//! Measured with the boxes: fixed C_d 1.653, moving -1.7 %, in the following lattice -0.2 % (without boxes: -1.5 % and
//! -0.04 %). The helper's own comparison of a towed cylinder with a following box and a fixed one, at equal distances
//! to the faces, differs by 0.1 to 0.3 %; here the moving cylinder starts at once and 50 diameters from the face it
//! moves towards, the fixed one stands 10 diameters behind an inlet that is ramped.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;

const U: f64 = 0.06;
const D: f64 = 0.01;

#[test]
fn moving_and_fixed_cylinders_have_the_same_drag() {
    if !crate::common::require_lbm() {
        return;
    }
    let mut b = B::new("Moving vs fixed cylinder", "");
    let air = |cells: i64, u: f64| -> Vec<(&'static str, Value)> {
        vec![
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(cells)),
            ("u_inf", f(FnSpec::Const { v: u })),
            ("u_ref", n(U)),
            ("frame_px", i(16)),
        ]
    };
    // fixed cylinder in a stream
    let da = b.add("cfd_domain", "Tunnel", 0.0, 0.0, &air(640, U));
    b.set_geom(da, rect_asset("Tunnel", [0.0, 0.0], [0.4, 0.16], 0.0));
    let ca = b.add("cfd_body", "Fixed", 0.0, 100.0, &[("source", ch("Geometry asset"))]);
    b.set_geom(ca, circle_asset("Fixed", [-0.1, 0.0], 0.5 * D));
    b.con(ca, "domain", da, "objects");
    // cylinder moving at −U through still air: a heavy body coasting without gravity
    let db = b.add("cfd_domain", "Still air", 200.0, 0.0, &air(960, 0.0));
    b.set_geom(db, rect_asset("Still air", [0.0, 1.0], [0.6, 0.16], 0.0));
    let mb = b.add(
        "body",
        "Mover",
        200.0,
        200.0,
        &[("mass", n(1e6)), ("pos", v3(0.2, 1.0, 0.0)), ("vel", v3(-U, 0.0, 0.0))],
    );
    b.set_geom(mb, cyl_asset("Mover", [0.0, 0.0, -0.5], [0.0, 0.0, 0.5], 0.5 * D));
    let cb = b.add("cfd_body", "Moving", 200.0, 100.0, &[("source", ch("Wired body")), ("u_max", n(U))]);
    b.con(cb, "body", mb, "frame");
    b.con(cb, "domain", db, "objects");
    // the same in a lattice that follows the body (the far field sees +U)
    let dc = b.add("cfd_domain", "Following", 400.0, 0.0, &air(640, 0.0));
    b.set_geom(dc, rect_asset("Following", [0.1, 0.0], [0.4, 0.16], 0.0));
    let mc = b.add(
        "body",
        "Follower",
        400.0,
        200.0,
        &[("mass", n(1e6)), ("pos", v3(0.0, 2.0, 0.0)), ("vel", v3(-U, 0.0, 0.0))],
    );
    b.set_geom(mc, cyl_asset("Follower", [0.0, 0.0, -0.5], [0.0, 0.0, 0.5], 0.5 * D));
    let cc = b.add("cfd_body", "Followed", 400.0, 100.0, &[("source", ch("Wired body")), ("u_max", n(U))]);
    b.con(cc, "body", mc, "frame");
    b.con(cc, "domain", dc, "objects");
    b.con(dc, "follow", mc, "frame");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 5.0;
    p.study.dt = 5e-3;
    // every step: the force of a re-voxelized body jumps from step to step, a coarser output would alias it
    p.study.out_dt = 5e-3;
    let r = run(&p, 0);
    let q = 0.5 * 1.204 * U * U * D;
    let cd = |c: &str| {
        let fx = channel(&r, c, "force x");
        let n0 = r.time.iter().position(|t| *t >= 4.0).unwrap();
        (fx[n0..].iter().sum::<f64>() / (fx.len() - n0) as f64) / q
    };
    let (fixed, moving, followed) = (cd("Fixed"), cd("Moving"), cd("Followed"));
    measure("moving_vs_fixed_cd", moving, fixed);
    measure("followed_vs_fixed_cd", followed, fixed);
    assert!((1.4..1.9).contains(&fixed), "fixed cylinder C_d {fixed}");
    assert_rel_below(moving, fixed, 0.03, "moving cylinder C_d vs fixed");
    assert_rel_below(followed, fixed, 0.02, "followed cylinder C_d vs fixed");
}
