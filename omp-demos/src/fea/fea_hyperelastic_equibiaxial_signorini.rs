use crate::prelude::*;

/// 3D Signorini hyperelastic rubber sheet stretched equibiaxially (lambda = 1.50, 50 % engineering
/// strain in both x and y) using per-DOF `prescribed_motion` (`cx/cy/cz` masks) and three symmetry
/// rollers, showcasing large-strain incompressible transverse thinning and the Rivlin closed-form
/// equibiaxial stress check.
///
/// Material (`Signorini (multiphysics)`):
///   W = C10 (I1_bar - 3) + C01 (I2_bar - 3) + C20 (I1_bar - 3)^2 + 1/2 kappa (J - 1)^2
///   C10 = 0.35 MPa, C01 = 0.08 MPa, C20 = 0.02 MPa, kappa = 200 MPa (nu_0 ~ 0.498), rho = 1100 kg/m^3.
///
/// Geometry: quarter-symmetry octant 40 x 40 x 20 mm (representing an 80 x 80 x 40 mm elastomer pad,
/// Hexa 8 Q1P0 mean-dilatation mesh, 4 x 4 x 2 = 32 elements).
///
/// Analytic check (Rivlin 1948; Treloar, The Physics of Rubber Elasticity, 1975):
///   For incompressible equibiaxial stretch lambda_x = lambda_y = lambda = 1.50:
///   - Transverse stretch lambda_z = lambda^-2 = 0.4444 => free top face thins by
///     u_z = h (lambda^-2 - 1) = -11.111 mm (a 55.6 % thickness reduction).
///   - Invariants: I1 = 2 lambda^2 + lambda^-4 = 4.6975, I2 = lambda^4 + 2 lambda^-2 = 5.9514.
///   - Cauchy stress: sigma = 2 (lambda^2 - lambda^-4) (C10 + 2 C20 (I1 - 3) + lambda^2 C01) = 2.454 MPa
///     (vs. 2.176 MPa for Mooney-Rivlin with C20 = 0, a +12.8 % Signorini quadratic stiffening).
///   - Nominal (1st Piola-Kirchhoff) stress: P = sigma / lambda = 1.636 MPa.
///   - Edge reaction force on A_ref = 40 x 20 mm = 8.0e-4 m^2: F_x = F_y = P A_ref = 1309.0 N.
pub fn build() -> Project {
    let mut b = B::new(
        "Signorini rubber sheet - equibiaxial stretch and transverse thinning (3D FEA)",
        "A quarter-symmetry octant (40 x 40 x 20 mm, 32 Hexa 8 Q1P0 mean-dilatation elements) of a \
         filled rubber pad modeled with the three-term polynomial Signorini hyperelastic law \
         W = C10 (I1_bar - 3) + C01 (I2_bar - 3) + C20 (I1_bar - 3)^2 + (1/2) kappa (J - 1)^2 \
         (C10 = 0.35 MPa, C01 = 0.08 MPa, C20 = 0.02 MPa, kappa = 200 MPa, rho = 1100 kg/m^3) is \
         stretched equibiaxially to lambda = 1.50 (+20 mm along both x and y) in a nonlinear Static \
         study. Three symmetry rollers ('SymX', 'SymY', 'SymZ') restrain the inner symmetry faces, \
         while per-DOF Prescribed Motion components ('PullX' with cx only, 'PullY' with cy only) \
         impose uniform stretch while leaving transverse DOFs completely free so the sheet thins \
         homogeneously without edge clamping. Analytic check (Rivlin 1948; Treloar 1975, incompressible \
         equibiaxial tension at lambda = 1.50): transverse stretch lambda_z = lambda^-2 = 0.4444 gives \
         top-face thinning u_z = -11.11 mm (-55.6 % thickness); invariants I1 = 4.6975, I2 = 5.9514 \
         give Cauchy stress sigma = 2 (lambda^2 - lambda^-4) (C10 + 2 C20 (I1 - 3) + lambda^2 C01) \
         = 2.454 MPa (+12.8 % quadratic stiffening over Mooney-Rivlin's 2.176 MPa at C20 = 0), \
         nominal stress P = sigma / lambda = 1.636 MPa, and equal edge reaction forces \
         F_x = F_y = 1309.0 N (slight finite bulk compressibility at kappa = 200 MPa softens the \
         reaction by < 1 %).",
    );

    let has_mat = b.add_pbr_color(
        "silicone_elastomer",
        "signorini_rubber",
        "Vulcanized Elastomer",
        [52, 56, 62, 255],
        0.02,
        0.72,
    );

    let (lx, ly, hz) = (0.04, 0.04, 0.02);
    let ifaces = vec![
        plane_iface("x0", [0.0, ly / 2.0, hz / 2.0], [1.0, 0.0, 0.0]),
        plane_iface("y0", [lx / 2.0, 0.0, hz / 2.0], [0.0, 1.0, 0.0]),
        plane_iface("z0", [lx / 2.0, ly / 2.0, 0.0], [0.0, 0.0, 1.0]),
        plane_iface("x1", [lx, ly / 2.0, hz / 2.0], [1.0, 0.0, 0.0]),
        plane_iface("y1", [lx / 2.0, ly, hz / 2.0], [0.0, 1.0, 0.0]),
        plane_iface("z1", [lx / 2.0, ly / 2.0, hz], [0.0, 0.0, 1.0]),
    ];

    let sheet = b.add(
        "fe_solid",
        "Sheet",
        380.0,
        240.0,
        &[
            ("physics", ch("Signorini (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("c10", n(0.35e6)),
            ("c01", n(0.08e6)),
            ("c20", n(0.02e6)),
            ("kappa", n(200e6)),
            ("rho", n(1100.0)),
            ("gravity", no()),
        ],
    );
    b.set_geom_mesh(sheet, solid_box_asset([0.0; 3], [lx, ly, hz], ifaces, 0.01), ElemShape::Hex8, 0.01, 0.01, 1.3);
    if has_mat && let Some(c) = b.p.comp_mut(sheet) {
        c.material = Some("signorini_rubber".into());
    }

    let add_sym = |b: &mut B, name: &str, x: f32, y: f32, held: [bool; 3], face: &str| {
        let s = b.add(
            "fixed_support",
            name,
            x,
            y,
            &[
                ("cx", Value::Bool(held[0])),
                ("cy", Value::Bool(held[1])),
                ("cz", Value::Bool(held[2])),
                ("crx", no()),
                ("cry", no()),
                ("crz", no()),
            ],
        );
        b.con(s, "to", sheet, face);
    };
    add_sym(&mut b, "SymX", 120.0, 100.0, [true, false, false], "x0");
    add_sym(&mut b, "SymY", 120.0, 240.0, [false, true, false], "y0");
    add_sym(&mut b, "SymZ", 120.0, 380.0, [false, false, true], "z0");

    // Per-DOF prescribed equibiaxial stretch (lambda = 1.50 => dx = dy = 0.02 m) with transverse DOFs free.
    let pull_x = b.add(
        "prescribed_motion",
        "PullX",
        640.0,
        160.0,
        &[("cx", yes()), ("cy", no()), ("cz", no()), ("x", fc(0.02))],
    );
    let pull_y = b.add(
        "prescribed_motion",
        "PullY",
        640.0,
        320.0,
        &[("cx", no()), ("cy", yes()), ("cz", no()), ("y", fc(0.02))],
    );
    b.con(pull_x, "to", sheet, "x1");
    b.con(pull_y, "to", sheet, "y1");

    b.note(
        60.0,
        20.0,
        "Rivlin equibiaxial check (lambda=1.50): thinning u_z = -11.11 mm, Cauchy sigma = 2.454 MPa, nominal P = 1.636 MPa, F_x = F_y = 1309 N.",
    );

    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.static_nonlinear = true;
    s.gravity = [0.0; 3];
    b.p
}
