#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Triaxial compression of a soil sample with the finite-strain plasticity of the ANCF 3813_9 brick: J2 (von Mises) against the linear
/// Drucker-Prager cone matched at uniaxial compression and at pure shear.
///
/// Sample: a quarter of a 0.2 x 0.2 x 0.2 m cube (0.1 x 0.1 x 0.2 m with three symmetry supports), E = 50 MPa, nu = 0.3, rho = 1800 kg/m3, strength
/// c = 100 kPa, friction angle 30 deg, no dilatancy, linear hardening H = 10 MPa. Confinement s = 100 kPa on both lateral faces first, then the axial
/// pressure on the top face up to 340 kPa (constant-direction nodal forces, so the true stress follows the current areas).
///
/// Closed forms (axisymmetric stress, compression positive; q = sigma_a - s, p = (sigma_a + 2 s) / 3, t = tan(phi); de Souza Neto, Peric and Owen,
/// Computational Methods for Plasticity, 2008, ch. 6 and 8, and Drucker and Prager, Q. Appl. Math. 10, 1952):
/// - J2: yield at q = c, so sigma_a = c + s = 200 kPa; hardening q = c + H eps_p with eps_p = the axial plastic strain.
/// - Drucker-Prager cone sqrt(J2) + eta p_t = xi c with eta = t / sqrt(3), p_t = tr(sigma) / 3 (tension positive): q + t p_t = sqrt(3) xi c with
///   sqrt(3) xi = 1 - t / 3 (Compression match) or 1 (Shear match), so sigma_a = (sqrt(3) xi c + s (1 + 2 t / 3)) / (1 - t / 3): 271.5 kPa (Compression)
///   and 295.4 kPa (Shear). Unconfined, the Compression match yields at sigma_a = c exactly and the Shear match at c / (1 - t / 3) = 123.8 kPa.
/// - After yield, with a non-associated flow without dilatancy (`d alpha = sqrt(3) xi d eps_p`), the small-strain plastic axial strain is
///   eps_p = (sigma_a - sigma_y) (1 - t / 3) / (3 xi^2 H) = [(sigma_a - sigma_y) / (H sqrt(3) xi)] * (1 - t / 3) / (sqrt(3) xi)
///   with t = tan(phi) and sqrt(3) xi as above (J2: t = 0, sqrt(3) xi = 1), and the elastic one (sigma_a - 2 nu s) / E.
///
/// Reference: an exact finite-strain Kirchhoff stress integration of the same three laws (including the constant-force nominal stress
/// relation tau_a = lambda_a p_a, tau_l = lambda_l s of the Hencky brick) gives top displacement -3.717 / -2.649 / -1.766 mm and lateral
/// face displacement 0.727 / 0.453 / 0.229 mm (small-strain closed forms: -3.920 / -2.817 / -1.842 mm).
pub fn build() -> Project {
    let mut b = B::new(
        "Soil sample in triaxial compression - Drucker-Prager cone matches against J2 (cases)",
        "A quarter (0.1 x 0.1 x 0.2 m with three symmetry supports) of a 0.2 m soil cube of Hexa ANCF 3813_9 bricks (E = 50 MPa, nu = 0.3, \
strength c = 100 kPa, friction angle 30 deg, no dilatancy, hardening H = 10 MPa) is confined by 100 kPa on both lateral faces, then loaded axially to 340 kPa. Three cases \
through [law] and [match]: J2 (von Mises, 'yield' is the uniaxial strength), Drucker-Prager with the cone matched at uniaxial compression and the same cone matched at pure shear. \
Yield pressure from the cone sqrt(J2) + eta p = xi c (eta = tan(phi)/sqrt(3)) in the axisymmetric test: J2 sigma_a = c + s = 200 kPa; Drucker-Prager (compression) \
sigma_a = c + s (3 + 2 tan phi)/(3 - tan phi) = 271.5 kPa; Drucker-Prager (shear) sigma_a = (c + s (1 + 2 tan phi / 3))/(1 - tan phi / 3) = 295.4 kPa. Unconfined strengths: c, c and c/(1 - tan phi / 3) = 123.8 kPa. \
Check: the top face displacement ('z1 mean displacement z') is the elastic strain (sigma_a - 2 nu s)/E plus the small-strain plastic strain (sigma_a - sigma_y)(1 - tan phi / 3)/(3 xi^2 H) (xi: cone coefficient, 1/sqrt(3) for J2 with phi = 0): \
-3.717 mm (J2), -2.649 mm (compression match), -1.766 mm (shear match) for the finite-strain Kirchhoff constant-force law; small-strain closed forms -3.920 / -2.817 / -1.842 mm. Lateral face \
displacement ('x1 mean displacement x') 0.727 / 0.453 / 0.229 mm. Elastic only (no yield) would be -1.11 mm: the friction angle raises the strength of the confined sample, the cone match \
sets how strongly. Drucker and Prager (1952); de Souza Neto, Peric and Owen, Computational Methods for Plasticity (2008).",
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
            ("hardening_slope", n(1e7)),
            ("friction_angle", n(30.0)),
            ("dilatancy", n(0.0)),
            ("dp_match", Value::Param("match".into())),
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
    let sym = |b: &mut B, name: &str, x: f32, y: f32, held: [bool; 3], face: &str| {
        let s = b.add(
            "fixed_support",
            name,
            x,
            y,
            &[("cx", Value::Bool(held[0])), ("cy", Value::Bool(held[1])), ("cz", Value::Bool(held[2])), ("crx", no()), ("cry", no()), ("crz", no())],
        );
        b.con(s, "to", soil, face);
    };
    sym(&mut b, "Symmetry X", 140.0, 110.0, [true, false, false], "x0");
    sym(&mut b, "Symmetry Y", 140.0, 230.0, [false, true, false], "y0");
    sym(&mut b, "Symmetry Z", 140.0, 350.0, [false, false, true], "z0");
    // confinement first (0 - 0.4 s), then the axial pressure (0.4 - 1.4 s); hold until 2 s
    let lateral = FnSpec::Table { pts: vec![[0.0, 0.0], [0.4, 1.0], [2.0, 1.0]] };
    let axial = FnSpec::Table { pts: vec![[0.0, 0.0], [0.4, 0.0], [1.4, 1.0], [2.0, 1.0]] };
    for (name, p, y, face, fun) in [
        ("Confinement X", 1e5, 110.0, "x1", &lateral),
        ("Confinement Y", 1e5, 230.0, "y1", &lateral),
        ("Axial pressure", 3.4e5, 350.0, "z1", &axial),
    ] {
        let l = b.add("pressure", name, 620.0, y, &[("p", n(p)), ("fn", f(fun.clone()))]);
        b.con(l, "surface", soil, face);
    }
    b.note(380.0, 60.0, "Confinement 100 kPa, then axial 340 kPa. Top face z: J2 -3.72 mm, DP (compression) -2.65 mm, DP (shear) -1.77 mm.");
    b.p.cases.cases = vec![
        Case { name: "J2".into(), active: true },
        Case { name: "Drucker-Prager, compression match".into(), active: true },
        Case { name: "Drucker-Prager, shear match".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "law".into(),
            description: "plasticity law of the soil".into(),
            options: vec!["J2 (von Mises)".into(), "Drucker-Prager".into()],
            values: vec!["J2 (von Mises)".into(), "Drucker-Prager".into(), "Drucker-Prager".into()],
        },
        ChoiceCaseParam {
            name: "match".into(),
            description: "test the yield stress of the Drucker-Prager cone belongs to (unused by J2)".into(),
            options: vec!["Shear".into(), "Compression".into(), "Tension".into()],
            values: vec!["Compression".into(), "Compression".into(), "Shear".into()],
        },
    ];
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
