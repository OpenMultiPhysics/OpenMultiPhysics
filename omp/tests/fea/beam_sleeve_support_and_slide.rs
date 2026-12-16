//! Beam Sleeve (`beam_sleeve`, ChLinkBeamIGAFrame): an IGA (Cosserat rod) beam slides through a fixed frame that holds one
//! point of the beam on the outlet axis (a point constraint: the beam keeps its contact point on the axis and may slide
//! along it and rotate about it).
//!
//! Beam L = 1 m, 0.02 × 0.02 m section, E = 2e11 Pa, ρ = 7800 kg/m³ (m = 3.12 kg), lying along x from -0.5 m to 0.5 m
//! through a sleeve at the origin (to ground), element size 0.1 m, transient HHT with dt = 1 ms.
//!   1. Support: under gravity (0, 0, -9.81) the symmetric beam balances on the sleeve. Statics: the sleeve force is the
//!      weight, |F| = m·g = 30.607 N, purely vertical (Fx = Fy = 0), and the moment about the point is zero.
//!      Stiffness-proportional damping β = 5e-3 s settles the start-up transient within 0.3 s. Tolerance 1 % on |F|
//!      (the run gave 30.6072 N, equal to m·g within 5 digits), 1e-3·m·g on the horizontal components.
//!   2. Free sliding: without gravity a beam launched along its axis at v = 0.2 m/s slides through the sleeve without
//!      any axial force, so its mean x displacement is v·t (momentum conservation): 0.02 m at t = 0.1 s. Tolerance 0.5 %
//!      (the run gave 2.0000e-2 m).

use crate::common::*;

const L: f64 = 1.0;
const W: f64 = 0.02;
const RHO: f64 = 7800.0;
const G: f64 = 9.81;

fn sleeved_beam(gravity: bool, vel: f64, beta: f64, t_end: f64) -> CaseResult {
    let mut bld = B::new("beam sleeve", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch("IGA beam (Cosserat rod)")),
            ("wy", n(W)),
            ("wz", n(W)),
            ("E", n(2e11)),
            ("nu", n(0.0)),
            ("rho", n(RHO)),
            ("beta", n(beta)),
            ("gravity", b(gravity)),
            ("vel", v3(vel, 0.0, 0.0)),
        ],
    );
    bld.set_geom(
        bm,
        line_asset(
            vec![[-0.5 * L, 0.0, 0.0], [0.5 * L, 0.0, 0.0]],
            vec![geom_iface("all nodes", GeomEntityKind::Point, GeomSelector::All)],
            0.1,
        ),
    );
    let sl = bld.add("beam_sleeve", "Sleeve", 100.0, 100.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    bld.con(sl, "beam", bm, "all nodes");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = if gravity { [0.0, 0.0, -G] } else { [0.0; 3] };
    p.study.t_end = t_end;
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-2;
    p.study.integrator = Integrator::Hht;
    run(&p, 0)
}

#[test]
fn beam_sleeve_carries_the_weight_of_a_balanced_beam() {
    let r = sleeved_beam(true, 0.0, 5e-3, 0.3);
    let weight = RHO * W * W * L * G;
    let (fx, fy) = (last(&r, "Sleeve", "reaction Fx"), last(&r, "Sleeve", "reaction Fy"));
    let ty = last(&r, "Sleeve", "reaction Ty");
    let f = channel(&r, "Sleeve", "reaction |F|");
    let tail = &f[f.len() - 10..];
    let mean = tail.iter().sum::<f64>() / tail.len() as f64;
    assert!(rel(mean, weight) < 0.01, "sleeve force |F| = {mean} N (mean of the last 0.1 s) vs m·g = {weight} N");
    assert!(fx.abs() < 1e-3 * weight && fy.abs() < 1e-3 * weight, "horizontal sleeve force ({fx}, {fy}) N");
    assert!(ty.abs() < 1e-3 * weight, "sleeve moment Ty = {ty} N·m of a beam balanced on its centre");
}

#[test]
fn beam_sleeve_lets_the_beam_slide_freely() {
    let (v, t_end) = (0.2, 0.1);
    let r = sleeved_beam(false, v, 1e-4, t_end);
    let x = last(&r, "Beam", "all nodes mean displacement x");
    assert!(rel(x, v * t_end) < 0.005, "mean x displacement {x} m vs v·t = {} m", v * t_end);
}

#[test]
fn beam_sleeve_nonlinear_static_reaction_is_mesh_independent() {
    let weight = RHO * W * W * L * G;
    for h in [0.2, 0.1, 0.05] {
        let mut bld = B::new("beam sleeve static", "");
        let bm = bld.add(
            "fe_line",
            "Beam",
            300.0,
            100.0,
            &[
                ("element", ch("IGA beam (Cosserat rod)")),
                ("wy", n(W)),
                ("wz", n(W)),
                ("E", n(2e11)),
                ("nu", n(0.0)),
                ("rho", n(RHO)),
                ("gravity", b(true)),
            ],
        );
        bld.set_geom_mesh(
            bm,
            line_asset(
                vec![[-0.5 * L, 0.0, 0.0], [0.5 * L, 0.0, 0.0]],
                vec![
                    geom_iface("all nodes", GeomEntityKind::Point, GeomSelector::All),
                    geom_iface(
                        "left end",
                        GeomEntityKind::Point,
                        GeomSelector::Nearest { point: [-0.5 * L, 0.0, 0.0] },
                    ),
                ],
                h,
            ),
            ElemShape::Seg2,
            h,
            h,
            1.3,
        );
        let pin = bld.add(
            "fixed_support",
            "Pin",
            100.0,
            220.0,
            &[
                ("cx", b(true)),
                ("cy", b(true)),
                ("cz", b(true)),
                ("crx", b(true)),
                ("cry", b(false)),
                ("crz", b(false)),
            ],
        );
        bld.con(pin, "to", bm, "left end");
        let sl = bld.add("beam_sleeve", "Sleeve", 100.0, 100.0, &[("pos", v3(0.0, 0.0, 0.0))]);
        bld.con(sl, "beam", bm, "all nodes");
        let mut p = bld.p;
        static_study(&mut p);
        p.study.gravity = [0.0, 0.0, -G];
        let r = run(&p, 0);
        let (fx, fy, f_mag) =
            (last(&r, "Sleeve", "reaction Fx"), last(&r, "Sleeve", "reaction Fy"), last(&r, "Sleeve", "reaction |F|"));
        let ty = last(&r, "Sleeve", "reaction Ty");
        assert!(rel(f_mag, weight) < 1e-3, "h = {h}: sleeve |F| = {f_mag} N vs m·g = {weight} N");
        assert!(fx.abs() < 1e-3 * weight && fy.abs() < 1e-3 * weight, "h = {h}: horizontal force ({fx}, {fy}) N");
        assert!(ty.abs() < 1e-3 * weight, "h = {h}: sleeve moment Ty = {ty} N·m");
    }
}
