use crate::prelude::*;

/// The 2 kg ball with the swaged socket that takes the cable end (from -x). The origin is the center of the ball.
fn mass_asset() -> GeometryAsset {
    let x = |x: f64| pv3([x, 0.0, 0.0]);
    cad_union(
        "Mass",
        vec![
            ("Ball", GeomOp::Sphere { center: pv3([0.0; 3]), radius: pnum(0.04) }),
            ("Socket", GeomOp::Cone { a: x(-0.062), b: x(-0.03), ra: pnum(0.007), rb: pnum(0.017) }),
            ("Ferrule", GeomOp::Cylinder { a: x(-0.074), b: x(-0.06), radius: pnum(0.005) }),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Hanging cable",
        "An ANCF cable pinned to the ground at one end carries a 2 kg ball with a cable socket that swings down from a horizontal start (after demo_FEA_cables). Check: a 2 kg point mass on a rigid 1 m string reaches the bottom with sqrt(2 g L) = 4.43 m/s after T/4 = 1.854 sqrt(L / g) = 0.592 s. The 5 mm cable (E = 2 GPa, EI = 6 N m^2) is not a string: it resists bending and shortens the swing slightly, giving 4.25 m/s at 0.573 s (-4 %) with the mass 0.977 m below the pin; a 2 mm cable gives 4.36 m/s at 0.587 s and 0.995 m.",
    );
    let gnd = b.add("ground", "Anchor", 80.0, 200.0, &[]);
    let cable = b.add(
        "fe_line",
        "Cable",
        300.0,
        200.0,
        &[("element", ch("ANCF cable")), ("d", n(0.005)), ("E", n(2e9)), ("rho", n(1500.0))],
    );
    b.set_geom(cable, line_asset(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], vec![], 1.0 / 20.0));
    // inertia of a 2 kg solid ball of 40 mm radius about its center; the socket is only drawn
    let j = 0.4 * 2.0 * 0.04 * 0.04;
    let ball = b.add(
        "body",
        "Mass",
        520.0,
        200.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(2.0)),
            ("inertia", v3(j, j, j)),
            ("pos", v3(1.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(ball, mass_asset());
    b.con(cable, "end A", gnd, "frame");
    b.con(cable, "end B", ball, "frame");
    let s = &mut b.p.study;
    s.t_end = 1.5;
    s.dt = 5e-4;
    s.out_dt = 0.01;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.solver_qr = false;
    b.p
}
