use crate::prelude::*;
use std::f64::consts::PI;

/// Grip of one strip end: two jaws above and below the edge, clamp screws beside the strip and the drive shaft. The
/// origin is on the edge of the strip and `out` is the direction away from it along x.
fn grip_asset(name: &str, out: f64) -> GeometryAsset {
    let cube =
        |z: f64| GeomOp::Box { center: pv3([0.0, 0.0, z]), size: pv3([0.012, 0.10, 0.006]), rot_deg: pv3([0.0; 3]) };
    let screw = |y: f64| GeomOp::Cylinder { a: pv3([0.0, y, -0.009]), b: pv3([0.0, y, 0.009]), radius: pnum(0.0028) };
    let x = |x: f64| pv3([x * out, 0.0, 0.0]);
    cad_union(
        name,
        vec![
            ("Upper jaw", cube(0.0034)),
            ("Lower jaw", cube(-0.0034)),
            ("Screw front", screw(-0.045)),
            ("Screw rear", screw(0.045)),
            ("Drive shaft", GeomOp::Cylinder { a: x(0.003), b: x(0.034), radius: pnum(0.0055) }),
        ],
    )
}

/// Thin rectangular elastic shell strip (`ChElementShellReissner4`) twisted by opposing `motor_rot`
/// end bars past transverse buckling / wrinkling onset.
///
/// Analytic / physical reference (Timoshenko & Goodier, *Theory of Elasticity*; Green 1937,
/// *Proc. R. Soc. A* 161:197-220; Chopin & Kudrolli 2013, *Phys. Rev. Lett.* 111:174302):
/// - Strip geometry: length `L = 0.40 m`, width `W = 0.08 m` (`L/W = 5`), thickness `t = 0.8 mm`
///   (`W/t = 100`), meshed with `20 x 4 = 80` Quad4 Reissner shell elements (105 nodes).
/// - Material: `E = 50 MPa`, `nu = 0.30` -> `G = E / (2*(1 + nu)) = 19.231 MPa`, `rho = 1200 kg/m^3`,
///   `beta = 2e-3 s`, weightless (`gravity = false`).
/// - Left and right edges are rigidly tied (`fe_rbe2`, `CM = 123456`) to rigid end bars driven by
///   opposing angle-controlled Rotary Motors (`LeftMotor`: `guide = Revolute`, `0 -> -0.80 rad`;
///   `RightMotor`: `guide = Cylindrical`, `0 -> +0.80 rad`, allowing free axial contraction) over
///   `0..0.75 s` and held to `1.0 s`, giving total twist `theta_tot = 1.60 rad` (`91.7 deg`).
/// - Saint-Venant linear torsional constant:
///   `J = (1/3) * W * t^3 * (1 - 0.630 * t / W) = 1.3567e-11 m^4`,
///   `k_SV = G * J / L = 6.523e-4 N*m/rad` -> linear torque at `1.60 rad`: `M_SV = 1.044 mN*m`.
/// - Nonlinear Buckley-Green-Chopin torque-twist law (zero net axial force):
///   `M(theta) = (G*J/L)*theta + (E*t*W^5 / (360*L^3)) * theta^3`, with
///   `k_NL = 5.689e-3 N*m/rad^3` -> unbuckled upper bound at `1.60 rad`: `M_GC = 24.35 mN*m`.
/// - Transverse centerline buckling / wrinkling onset (Green 1937):
///   `sigma_xx(0) = -(E/24)*(theta/L)^2*W^2` reaches plate buckling threshold around
///   `theta_c ~= pi * sqrt(2 / (1 - nu^2)) * (L / W) * (t / W) = 0.233 rad` (`13.3 deg`).
///   Past `theta_c`, a small 1 mN out-of-plane center perturbation triggers transverse wrinkling:
///   torque remains equal and opposite at both ends (`LeftMotor | torque ~= -RightMotor | torque`),
///   exceeding `M_SV` while softening below `M_GC`, and `RightBar` contracts axially along `-X`.
pub fn build() -> Project {
    let length: f64 = 0.40;
    let width: f64 = 0.08;
    let thick: f64 = 0.0008;
    let e_mod: f64 = 5.0e7;
    let nu: f64 = 0.30;
    let rho: f64 = 1200.0;
    let g_mod = e_mod / (2.0 * (1.0 + nu));
    let j_sv = (width * thick.powi(3) / 3.0) * (1.0 - 0.630 * thick / width);
    let k_sv = g_mod * j_sv / length;
    let k_nl = e_mod * thick * width.powi(5) / (360.0 * length.powi(3));
    let theta_half: f64 = 0.80;
    let theta_tot: f64 = 2.0 * theta_half;
    let m_sv = k_sv * theta_tot;
    let m_gc = m_sv + k_nl * theta_tot.powi(3);
    let theta_cr = PI * (2.0 / (1.0 - nu * nu)).sqrt() * (length / width) * (thick / width);

    let mut b = B::new(
        "Twisted thin elastic shell strip - wrinkling and buckling onset",
        &format!(
            "A thin rectangular polymer shell strip (L = {length:.2} m, W = {width:.2} m, t = {:.1} mm, \
             W/t = 100, E = 50 MPa, nu = {nu:.2}, G = {:.2} MPa, rho = {rho:.0} kg/m^3, 20x4 Reissner \
             4-node shells, weightless) is rigidly tied at both ends (fe_rbe2, CM = 123456) to rigid end \
             grips (50 g each, mass properties of a 12 x 100 x 12 mm bar) driven by opposing angle-controlled Rotary Motors: LeftMotor (Revolute guide) turns to \
             -{theta_half:.2} rad and RightMotor (Cylindrical guide, free axial contraction) turns to \
             +{theta_half:.2} rad over 0..0.75 s and holds to 1.0 s (total twist theta = {theta_tot:.2} rad \
             = {:.1} deg). A 1 mN center out-of-plane perturbation seeds transverse buckling. Analytic checks \
             (Timoshenko & Goodier; Green 1937; Chopin & Kudrolli 2013): (1) Saint-Venant linear torsional \
             stiffness G*J/L = {:.3e} N*m/rad predicts linear torque M_SV = {:.3} mN*m at {theta_tot:.2} rad; \
             (2) longitudinal edge tension and centerline compression yield cubic Wagner stiffening \
             M_GC = (G*J/L)*theta + (E*t*W^5/(360*L^3))*theta^3 = {:.2} mN*m (unbuckled upper bound); \
             (3) transverse wrinkling/buckling begins near theta_c ~= {:.3} rad ({:.1} deg), softening \
             the post-buckled torque between M_SV and M_GC while preserving equal-and-opposite end torques \
             (LeftMotor | torque ~= -RightMotor | torque), growing MidProbe | node displacement |u|, and \
             axial shortening of RightBar.",
            thick * 1e3,
            g_mod * 1e-6,
            theta_tot.to_degrees(),
            k_sv,
            m_sv * 1e3,
            m_gc * 1e3,
            theta_cr,
            theta_cr.to_degrees(),
        ),
    );

    let half_l = 0.5 * length;

    let sh = b.add(
        "fe_shell",
        "Ribbon",
        500.0,
        220.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("t", n(thick)),
            ("E", n(e_mod)),
            ("nu", n(nu)),
            ("rho", n(rho)),
            ("beta", n(2.0e-3)),
            ("gravity", no()),
        ],
    );
    b.set_geom_mesh(
        sh,
        shell_asset(
            vec![geom_union(GeomOp::Rect {
                center: pv2([0.0, 0.0]),
                size: pv2([length, width]),
                angle_deg: pnum(0.0),
            })],
            vec![
                plane_iface("left", [-half_l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_iface("right", [half_l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                near_iface("center", [0.0, 0.0, 0.0]),
            ],
            0.02,
        ),
        ElemShape::Quad4,
        0.02,
        0.02,
        1.0,
    );

    // mass and inertia of a 50 g bar of 12 x 100 x 12 mm; the grips are only drawn
    let (bar_m, long, side) = (0.05f64, 0.10f64, 0.012f64);
    let across = bar_m * (long * long + side * side) / 12.0;
    let bar_j = [across, bar_m * 2.0 * side * side / 12.0, across];
    let grip = |b: &mut B, name: &str, x: f32, out: f64| {
        let bar = b.add(
            "body",
            name,
            x,
            220.0,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(bar_m)),
                ("inertia", v3(bar_j[0], bar_j[1], bar_j[2])),
                ("pos", v3(out * half_l, 0.0, 0.0)),
            ],
        );
        b.set_geom(bar, grip_asset(name, out));
        bar
    };
    let left_bar = grip(&mut b, "LeftBar", 240.0, -1.0);
    let right_bar = grip(&mut b, "RightBar", 760.0, 1.0);

    let left_tie = b.add("fe_rbe2", "LeftTie", 370.0, 220.0, &[("cm", txt("123456"))]);
    let right_tie = b.add("fe_rbe2", "RightTie", 630.0, 220.0, &[("cm", txt("123456"))]);

    let left_motor = b.add(
        "motor_rot",
        "LeftMotor",
        120.0,
        220.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Revolute")),
            ("pos", v3(-half_l, 0.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.75, y1: -theta_half })),
        ],
    );
    let right_motor = b.add(
        "motor_rot",
        "RightMotor",
        880.0,
        220.0,
        &[
            ("mode", ch("Angle")),
            ("guide", ch("Cylindrical")),
            ("pos", v3(half_l, 0.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.75, y1: theta_half })),
        ],
    );

    let left_gnd = b.add("ground", "LeftFrame", 20.0, 220.0, &[]);
    let right_gnd = b.add("ground", "RightFrame", 980.0, 220.0, &[]);

    let perturb = b.add(
        "force",
        "MidPerturb",
        500.0,
        80.0,
        &[("dir", v3(0.0, 0.0, 1.0e-3)), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    let mid_probe = b.add("point_probe", "MidProbe", 500.0, 360.0, &[]);

    b.con(left_motor, "stator", left_gnd, "frame");
    b.con(left_motor, "rotor", left_bar, "frame");
    b.con(left_tie, "ref", left_bar, "frame");
    b.con(left_tie, "nodes", sh, "left");

    b.con(right_tie, "nodes", sh, "right");
    b.con(right_tie, "ref", right_bar, "frame");
    b.con(right_motor, "rotor", right_bar, "frame");
    b.con(right_motor, "stator", right_gnd, "frame");

    b.con(perturb, "to", sh, "center");
    b.con(mid_probe, "at", sh, "center");

    b.note(
        80.0,
        30.0,
        "Twisted Reissner shell strip (0.40 x 0.08 x 0.0008 m): theta = 1.60 rad past buckling onset theta_c ~= 0.23 rad; M_SV = 1.04 mN*m < |M| < M_GC = 24.3 mN*m",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 2.0e-3;
    s.out_dt = 0.01;
    s.max_iters = 25;
    s.gravity = [0.0; 3];
    s.integrator = Integrator::Hht;
    s.solver_qr = true;
    if LinearSolver::PardisoMkl.available() {
        s.solver = Some(LinearSolver::PardisoMkl);
    }
    b.p
}
