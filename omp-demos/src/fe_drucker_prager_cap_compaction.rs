#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Isotropic compression of a soil sample beyond the cap: Drucker-Prager cone alone against the cone with the hardening elliptical cap.
///
/// Sample: a quarter (0.1 x 0.1 x 0.2 m, three symmetry supports) of a 0.2 m cube of Hexa ANCF 3813_9 bricks, E = 50 MPa, nu = 0.3 (K = E / (3 (1 - 2 nu)) =
/// 41.67 MPa), strength c = 100 kPa, friction angle 30 deg. The same pressure p = 600 kPa acts on the three outer faces (constant-direction nodal forces).
///
/// The cone sqrt(J2) + eta p_t = xi c is open on the compression side of the hydrostatic axis, so an isotropic compression never yields it and the sample
/// stays elastic: eps_v = -p / K. The cap (p_t - p_c)^2 / beta^2 + J2 / eta^2 = a^2 with p_c = p_apex - a closes the cone at the hydrostatic compression
/// strength p_b = a (1 + beta) - p_apex (p_apex = xi c / eta), which the plastic compaction alpha raises along the table p_b(alpha) (DiMaggio and Sandler,
/// J. Eng. Mech. Div. ASCE 97(3), 1971; de Souza Neto, Peric and Owen, Computational Methods for Plasticity, 2008, ch. 6 and 8). On the hydrostatic axis the
/// flow is purely volumetric, so for a pressure p beyond p_b(0) the compaction alpha follows from p = p_b(alpha), and the volumetric strain is
/// eps_v = -(p / K + alpha). With the table 0:400 kPa, 0.01:800 kPa, 0.04:2 MPa: alpha = 0.01 (p - 400 kPa) / 400 kPa = 0.005 at 600 kPa, eps_v = -(0.0144 + 0.005).
/// Constant forces on shrinking faces give the Kirchhoff pressure tau = p lambda (lambda = linear stretch), which solves 3 ln(lambda) = -(tau / K + alpha(tau)):
/// lambda = 0.99524 (elastic) and 0.99362 (cap), alpha = 0.0049.
pub fn build() -> Project {
    let mut b = B::new(
        "Soil sample in isotropic compression - Drucker-Prager cap hardening and plastic compaction (cases)",
        "A quarter (0.1 x 0.1 x 0.2 m with three symmetry supports) of a soil cube of Hexa ANCF 3813_9 bricks (E = 50 MPa, nu = 0.3, bulk modulus 41.67 MPa, \
strength c = 100 kPa, friction angle 30 deg) is compressed by 600 kPa on its three outer faces. Two cases through [law]: 'Drucker-Prager' (cone only) and 'Drucker-Prager cap' with the hardening \
table 0:400 kPa, 0.01:800 kPa, 0.04:2 MPa (plastic volumetric compaction : hydrostatic compression strength) and the default cap ratio 0.5 tan(phi). Check: the cone is open along the \
hydrostatic axis, so the cone-only sample stays elastic, eps_v = -p/K; the cap yields at p_b(0) = 400 kPa and compacts the sample plastically by alpha = 0.01 (p - 400 kPa)/400 kPa = 0.005 at 600 kPa, so \
eps_v = -(p/K + alpha). Small-strain closed forms of the top face displacement ('z1 mean displacement z'): -0.960 mm (cone only) and -1.293 mm (cap). The run gives -0.967 mm and \
-1.315 mm (0.7 % and 1.7 % above the closed forms; the lateral face displacement 'x1 mean displacement x' is -0.484 mm and -0.658 mm). The cap adds about 36 % to the shortening. \
DiMaggio and Sandler (1971); de Souza Neto, Peric and Owen, Computational Methods for Plasticity (2008).",
    );
    let soil = b.add(
        "fe_solid",
        "Soil",
        380.0,
        230.0,
        &[
            ("element", ch("Hexa ANCF 3813_9")),
            ("E", n(5e7)),
            ("nu", n(0.3)),
            ("rho", n(1800.0)),
            ("beta", n(0.005)),
            ("gravity", no()),
            ("plasticity", Value::Param("law".into())),
            ("yield", n(1e5)),
            ("hardening_slope", n(0.0)),
            ("friction_angle", n(30.0)),
            ("dilatancy", n(0.0)),
            ("dp_match", ch("Shear")),
            ("cap_beta", n(0.0)),
            ("cap_hardening", txt("0:4e5, 0.01:8e5, 0.04:2e6")),
        ],
    );
    let faces = vec![
        plane_iface("x0", [0.0, 0.05, 0.1], [1.0, 0.0, 0.0]),
        plane_iface("y0", [0.05, 0.0, 0.1], [0.0, 1.0, 0.0]),
        plane_iface("z0", [0.05, 0.05, 0.0], [0.0, 0.0, 1.0]),
        plane_iface("x1", [0.1, 0.05, 0.1], [1.0, 0.0, 0.0]),
        plane_iface("y1", [0.05, 0.1, 0.1], [0.0, 1.0, 0.0]),
        plane_iface("z1", [0.05, 0.05, 0.2], [0.0, 0.0, 1.0]),
    ];
    b.set_geom_mesh(soil, solid_box_asset([0.0; 3], [0.1, 0.1, 0.2], faces, 0.05), ElemShape::Hex8, 0.05, 0.05, 1.3);
    // symmetry planes: each support holds the normal displacement of one face only
    let sym = |b: &mut B, name: &str, y: f32, held: [bool; 3], face: &str| {
        let s = b.add(
            "fixed_support",
            name,
            140.0,
            y,
            &[("cx", Value::Bool(held[0])), ("cy", Value::Bool(held[1])), ("cz", Value::Bool(held[2])), ("crx", no()), ("cry", no()), ("crz", no())],
        );
        b.con(s, "to", soil, face);
    };
    sym(&mut b, "Symmetry X", 110.0, [true, false, false], "x0");
    sym(&mut b, "Symmetry Y", 230.0, [false, true, false], "y0");
    sym(&mut b, "Symmetry Z", 350.0, [false, false, true], "z0");
    // the three pressures ramp together over 1 s and are held until 2 s
    let ramp = FnSpec::Table { pts: vec![[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]] };
    for (name, y, face) in [("Pressure X", 110.0, "x1"), ("Pressure Y", 230.0, "y1"), ("Pressure Z", 350.0, "z1")] {
        let l = b.add("pressure", name, 620.0, y, &[("p", n(6e5)), ("fn", f(ramp.clone()))]);
        b.con(l, "surface", soil, face);
    }
    b.note(380.0, 60.0, "600 kPa on all faces. Top face z: cone only -0.967 mm (elastic), cap -1.315 mm (plastic compaction).");
    b.p.cases.cases = vec![Case { name: "Drucker-Prager, cone only".into(), active: true }, Case { name: "Drucker-Prager cap".into(), active: true }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "law".into(),
        description: "plasticity law of the soil".into(),
        options: vec!["Drucker-Prager".into(), "Drucker-Prager cap".into()],
        values: vec!["Drucker-Prager".into(), "Drucker-Prager cap".into()],
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
