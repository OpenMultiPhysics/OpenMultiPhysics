//! Support reactions are the force the support exerts on the part, for rigid bodies and FE parts
//! alike: a body held by a Fixed Support under gravity reports Fz = +m·g, a cantilever's clamped end
//! carries its weight upward (Fz > 0), and a partial support fixes the absolute axes also on a
//! rotated body.

use crate::common::*;

#[test]
fn support_reaction_sign() {
    let (m, g) = (2.0, 9.81);
    let mut bld = B::new("supports", "");
    let blk = bld.add(
        "body",
        "Block",
        100.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(m)),
            ("pos", v3(0.0, 0.0, 1.0)),
            ("rot", v3(0.0, 0.0, 30.0)),
        ],
    );
    bld.set_geom(blk, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let s1 = bld.add("fixed_support", "Clamp", 0.0, 0.0, &[]);
    bld.con(s1, "to", blk, "frame");
    // a second block on a roller: only Z fixed (absolute), free to slide in X and Y and to rotate
    let blk2 = bld.add(
        "body",
        "Slider",
        100.0,
        100.0,
        &[
            ("mass_mode", ch("Given mass (scaled inertia)")),
            ("mass", n(m)),
            ("pos", v3(1.0, 0.0, 1.0)),
            ("rot", v3(45.0, 0.0, 0.0)),
            ("vel", v3(0.5, 0.0, 0.0)),
        ],
    );
    bld.set_geom(blk2, box_asset("Slider", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let s2 = bld.add(
        "fixed_support",
        "Roller",
        0.0,
        100.0,
        &[("cx", b(false)), ("cy", b(false)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))],
    );
    bld.con(s2, "to", blk2, "frame");
    let (l_beam, w_beam, rho_beam) = (1.0f64, 0.02f64, 7800.0f64);
    let m_beam = rho_beam * w_beam * w_beam * l_beam;
    // β = 0.01 s gives ζ₁ ≈ 0.53 on the 16.8 Hz first bending mode so the cantilever settles to static equilibrium within 0.5 s.
    let beam = bld.add(
        "fe_line",
        "Beam",
        200.0,
        0.0,
        &[("element", ch("Euler beam")), ("wy", n(w_beam)), ("wz", n(w_beam)), ("rho", n(rho_beam)), ("beta", n(0.01))],
    );
    bld.set_geom(
        beam,
        line_asset(
            vec![[0.0, 2.0, 0.0], [l_beam, 2.0, 0.0]],
            vec![geom_iface("all nodes", GeomEntityKind::Point, GeomSelector::All)],
            0.1,
        ),
    );
    let s3 = bld.add("fixed_support", "Root", 200.0, 100.0, &[]);
    bld.con(s3, "to", beam, "end A");
    let mut p = bld.p;
    p.study.gravity = [0.0, 0.0, -g];
    p.study.t_end = 0.5;
    let r = run(&p, 0);
    let fz = last(&r, "Clamp", "reaction Fz");
    assert!(rel(fz, m * g) < 1e-3, "rigid support: Fz = {fz} vs +{}", m * g);
    let fz = last(&r, "Roller", "reaction Fz");
    assert!(rel(fz, m * g) < 1e-3, "roller: Fz = {fz} vs +{}", m * g);
    let (x, z) = (last(&r, "Slider", "position x"), last(&r, "Slider", "position z"));
    assert!(
        rel(x - 1.0, 0.25) < 1e-3 && (z - 1.0).abs() < 1e-6,
        "roller: moves along world X ({x}) at constant height ({z})"
    );
    let fz = last(&r, "Root", "reaction Fz");
    assert!(rel(fz, m_beam * g) < 0.02, "FE support: Fz = {fz:.4} N vs +m·g = {:.4} N", m_beam * g);
}
