use crate::prelude::*;

/// The carrier that holds the latch root (24 x 20 x 16 mm): a body with two clamp lips around the latch, side guide
/// rails and a finger groove at the back. The latch leaves the face x = +12 mm.
fn plug_asset() -> GeometryAsset {
    let cube = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    let groove =
        GeomOp::Cylinder { a: pv3([-0.006, -0.012, 0.0085]), b: pv3([-0.006, 0.012, 0.0085]), radius: pnum(0.0035) };
    cad_csg(
        "Plug",
        vec![
            ("Body", BoolOpOrMod::Union, cube([-0.003, 0.0, 0.0], [0.018, 0.018, 0.016])),
            ("Upper lip", BoolOpOrMod::Union, cube([0.009, 0.0, 0.00325], [0.006, 0.014, 0.0035])),
            ("Lower lip", BoolOpOrMod::Union, cube([0.009, 0.0, -0.00325], [0.006, 0.014, 0.0035])),
            ("Guide rail left", BoolOpOrMod::Union, cube([-0.003, -0.01, -0.005], [0.018, 0.004, 0.004])),
            ("Guide rail right", BoolOpOrMod::Union, cube([-0.003, 0.01, -0.005], [0.018, 0.004, 0.004])),
            ("Finger groove", BoolOpOrMod::Subtract, groove),
        ],
    )
}

/// Engineering cantilever snap-fit latch insertion solved with FEA non-smooth contact (NSC + ADMM).
///
/// System & parameters (acetal / POM polymer snap-fit cantilever, Euler-Bernoulli beam theory):
/// - Flexible cantilever latch (`fe_line`, Euler beam): length L = 60 mm along +x, rectangular
///   section width b = 12 mm (wy) by thickness t = 3 mm (wz), E = 2.8 GPa, nu = 0.35, rho = 1410 kg/m^3,
///   Rayleigh stiffness damping beta = 2e-3 s, gravity off.
///   - Second moment of area: I = b * t^3 / 12 = 2.70e-11 m^4
///   - Euler-Bernoulli tip bending stiffness: k = 3 * E * I / L^3 = 1050.0 N/m
///   - Fundamental cantilever frequency: f1 = 189.7 Hz (quasi-static insertion over 0.35 s)
///   - Integral tip catch lug of height h_lug = 6 mm at x = L (polyline [0,0,0] -> [L,0,0] -> [L,0,h_lug],
///     6 mm element size: 10 shank elements + 1 lug element). Contact surface: Node cloud, r_c = 1.5 mm
///     (top of shank at z = +1.5 mm, top of tip lug at z = +7.5 mm), mu = 0.15, e = 0.05.
/// - Rigid plug (`body`, 24 x 20 x 16 mm, m = 0.05 kg) welded to the latch root (`RootWeld`) and
///   driven along +x by a smooth position actuator (`InsertDrive`, stroke 0 -> 28 mm over 0..0.35 s,
///   then held to 0.45 s).
/// - Rigid socket ramp (`SocketRamp`, fixed box 16 x 24 x 6 mm tilted alpha = 25 deg about +y,
///   mu = 0.15, e = 0.05): bottom-right crest placed at (x = 78.0 mm, z = 4.5 mm), giving exact
///   undercut interference delta = (h_lug + r_c) - z_crest = 3.00 mm (shank clears crest by 3.0 mm).
/// - Rigid socket base (`SocketBase`, fixed lower guide at z_top = -6.0 mm, 1.5 mm clear of the
///   fully deflected shank).
///
/// Analytic reference (cantilever snap-fit insertion mechanics, Bonenberger / Euler-Bernoulli beam +
/// inclined-plane Coulomb friction wedge):
/// - Peak vertical deflection at catch crest: delta = 3.00 mm (max outer-fiber bending stress
///   sigma_max = 3*E*t*delta/(2*L^2) = 10.5 MPa, well inside linear elastic limit)
/// - Wedge friction factor (alpha = 25 deg, mu = 0.15):
///   (tan(alpha) + mu) / (1 - mu * tan(alpha)) = 0.6627
/// - Textbook nominal peak insertion force (neglecting tip-lug moment eccentricity):
///   F_peak = (3 * E * I * delta / L^3) * (tan(alpha) + mu) / (1 - mu * tan(alpha))
///          = 3.150 N * 0.6627 = 2.087 N
/// - Refined beam estimate accounting for horizontal lug moment M_y = -F_x * h_lug at end of the
///   flat ramp (delta_ramp = 2.86 mm, stiffness factor 1 / (1 - 1.5 * 0.6627 * h_lug/L) = 1.110):
///   F_peak,ecc = 2.21 N
/// - Contact begins at stroke 11.2 mm, peaks just before crest clearance at stroke 17.4..18.0 mm
///   (TipProbe | displacement z -> -3.00 mm, InsertDrive | force -> ~2.1..2.2 N), then snaps back
///   to zero deflection and zero insertion force inside the retention pocket (stroke 20..28 mm).
pub fn build() -> Project {
    let (l_beam, wy, wz) = (0.060_f64, 0.012_f64, 0.003_f64);
    let h_lug = 0.006_f64;
    let r_c = 0.0015_f64;
    let delta = 0.0030_f64;
    let alpha_deg = 25.0_f64;
    let alpha = alpha_deg.to_radians();
    let mu = 0.15_f64;

    // SocketRamp box (Lr x Wr x Tr) rotated by +alpha_deg about +y so its bottom face slopes
    // downward along +x and its bottom-right crest vertex sits at (x_crest, 0, z_crest).
    let (lr, wr, tr) = (0.016_f64, 0.024_f64, 0.006_f64);
    let x_crest = 0.078_f64;
    let z_crest = (h_lug - delta) + r_c;
    let ramp_cx = x_crest - (0.5 * lr * alpha.cos() - 0.5 * tr * alpha.sin());
    let ramp_cz = z_crest - (-0.5 * lr * alpha.sin() - 0.5 * tr * alpha.cos());

    let mut b = B::new(
        "Snap-fit cantilever latch insertion (FEA NSC contact, ADMM)",
        "A polymer cantilever snap-fit latch (FE Line Part, Euler beam, L = 60 mm, 12 x 3 mm section, \
E = 2.8 GPa, I = 2.70e-11 m^4, k = 3*E*I/L^3 = 1050 N/m, 6 mm integral tip lug, Node cloud contact r_c = 1.5 mm, \
mu = 0.15) is welded to a rigid plug and driven 28 mm into a fixed rigid socket ramp (alpha = 25 deg, mu = 0.15, \
undercut delta = 3.00 mm) using non-smooth FEA contact (ChSystemNSC, ChSolverADMM, dt = 1 ms, t_end = 0.45 s). \
Analytic checks (Euler-Bernoulli beam bending + Coulomb friction wedge): peak cantilever deflection \
delta = 3.00 mm (TipProbe | displacement z = -3.00 mm, max bending stress 10.5 MPa); nominal peak insertion \
force F_peak = (3*E*I*delta/L^3)*(tan(alpha) + mu)/(1 - mu*tan(alpha)) = 3.150 * 0.6627 = 2.087 N (2.21 N \
with the 6 mm tip-lug bending-moment eccentricity at ramp exit; read InsertDrive | force). Contact starts at \
11.2 mm stroke, peaks at 17.4..18.0 mm, and snaps back to zero deflection and zero force in the retention pocket.",
    );

    let gnd = b.add("ground", "Ground", 100.0, 320.0, &[]);

    // mass and inertia of a solid 50 g block of 24 x 20 x 16 mm; the carrier detail is only drawn
    let (pm, px, py, pz) = (0.05f64, 0.024f64, 0.020f64, 0.016f64);
    let plug = b.add(
        "body",
        "Plug",
        320.0,
        200.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(pm)),
            (
                "inertia",
                v3(pm * (py * py + pz * pz) / 12.0, pm * (px * px + pz * pz) / 12.0, pm * (px * px + py * py) / 12.0),
            ),
            ("pos", v3(-0.012, 0.0, 0.0)),
            ("collide", Value::Bool(false)),
        ],
    );
    b.set_geom(plug, plug_asset());

    let drive = b.add(
        "motor_lin",
        "InsertDrive",
        180.0,
        200.0,
        &[
            ("mode", ch("Position")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(-0.012, 0.0, 0.0)),
            ("axis", v3(1.0, 0.0, 0.0)),
            ("fn", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.35, y1: 0.028 })),
        ],
    );
    b.con(drive, "slider", plug, "frame");
    b.con(drive, "guide", gnd, "frame");

    let latch = b.add(
        "fe_line",
        "Latch",
        560.0,
        200.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Rectangular")),
            ("wy", n(wy)),
            ("wz", n(wz)),
            ("ydir", v3(0.0, 1.0, 0.0)),
            ("E", n(2.8e9)),
            ("nu", n(0.35)),
            ("rho", n(1410.0)),
            ("beta", n(2.0e-3)),
            ("gravity", Value::Bool(false)),
            ("contact", ch("Node cloud")),
            ("contact_radius", n(r_c)),
            ("contact_friction", n(mu)),
            ("contact_restitution", n(0.05)),
        ],
    );
    b.set_geom(latch, line_asset(vec![[0.0, 0.0, 0.0], [l_beam, 0.0, 0.0], [l_beam, 0.0, h_lug]], vec![], 0.006));

    let weld = b.add("fixed_joint", "RootWeld", 440.0, 200.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    b.con(weld, "A", latch, "end A");
    b.con(weld, "B", plug, "frame");

    let ramp = b.add(
        "body",
        "SocketRamp",
        740.0,
        140.0,
        &[
            ("fixed", Value::Bool(true)),
            ("density", n(1410.0)),
            ("pos", v3(ramp_cx, 0.0, ramp_cz)),
            ("rot", v3(0.0, alpha_deg, 0.0)),
            ("collide", Value::Bool(true)),
            ("friction", n(mu)),
            ("restitution", n(0.05)),
        ],
    );
    b.set_geom(ramp, box_asset("SocketRamp", [0.0; 3], [lr, wr, tr], [0.0; 3]));

    let base = b.add(
        "body",
        "SocketBase",
        740.0,
        280.0,
        &[
            ("fixed", Value::Bool(true)),
            ("density", n(1410.0)),
            ("pos", v3(0.078, 0.0, -0.009)),
            ("collide", Value::Bool(true)),
            ("friction", n(mu)),
            ("restitution", n(0.05)),
        ],
    );
    b.set_geom(base, box_asset("SocketBase", [0.0; 3], [0.036, wr, 0.006], [0.0; 3]));

    let tip = b.add("point_probe", "TipProbe", 560.0, 340.0, &[]);
    b.con(tip, "at", latch, "end B");

    b.add("energy_probe", "Energy", 740.0, 380.0, &[]);

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.contact_method = ContactMethod::Nsc;
    s.solver = Some(LinearSolver::Admm);
    s.solver_qr = false;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.gravity = [0.0, 0.0, 0.0];
    s.t_end = 0.45;
    s.dt = 1e-3;
    s.out_dt = 2e-3;
    b.p
}
