#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Uniaxial tension of a soil sample with the finite-strain plasticity of the ANCF 3813_9 brick: J2 (von Mises) against the linear Drucker-Prager cone
/// whose yield stress is matched at pure shear, at uniaxial compression or at uniaxial tension (`dp_match` 'Shear', 'Compression', 'Tension').
///
/// Sample: a quarter of a 0.2 x 0.2 x 0.2 m cube (0.1 x 0.1 x 0.2 m with three symmetry supports), E = 50 MPa, nu = 0.3, rho = 1800 kg/m3, yield stress
/// c = 100 kPa, friction angle 30 deg (t = tan phi = 0.5774), no dilatancy, hardening slope H = 10 MPa. A tensile pressure on the top face grows to 150 kPa in 1 s;
/// the lateral faces are free.
///
/// Closed forms (stress tension positive, p = tr(sigma) / 3; de Souza Neto, Peric and Owen, Computational Methods for Plasticity, 2008, ch. 6 and 8; Drucker and
/// Prager, Q. Appl. Math. 10, 1952): the cone sqrt(J2) + eta p = xi c, eta = t / sqrt(3), meets uniaxial tension (sqrt(J2) = sigma / sqrt(3), p = sigma / 3) at
/// sigma_t = sqrt(3) xi c / (1 + t / 3), with sqrt(3) xi = 1 + t / 3 (Tension), 1 (Shear) or 1 - t / 3 (Compression): 100.0, 83.9 and 67.7 kPa; J2 yields at 100 kPa.
pub fn build() -> Project {
    let mut b = B::new(
        "Soil sample in uniaxial tension - Drucker-Prager tension, shear and compression matches against J2 (cases)",
        "A quarter (0.1 x 0.1 x 0.2 m with three symmetry supports) of a 0.2 m soil cube of Hexa ANCF 3813_9 bricks (E = 50 MPa, nu = 0.3, yield stress c = 100 kPa, friction angle 30 deg, no dilatancy, hardening slope H = 10 MPa) \
is pulled by a tensile pressure on its top face (0 to 150 kPa in 1 s, then held to 2 s); the lateral faces are free. Four cases through [law] and [match]: J2 (von Mises) and the Drucker-Prager cone matched to the 'Shear', 'Compression' and 'Tension' test (option 'Tension': the yield stress is the uniaxial tensile strength). \
Analytic check: the cone sqrt(J2) + eta p = xi c (eta = tan(phi)/sqrt(3), p = tr(sigma)/3 positive in tension) meets uniaxial tension at sigma_t = sqrt(3) xi c / (1 + tan(phi)/3), with sqrt(3) xi = 1 + tan(phi)/3, 1 and 1 - tan(phi)/3: tensile strengths 100.0 kPa (Tension match, and J2), 83.9 kPa (Shear match) and 67.7 kPa (Compression match). \
The top face displacement 'z1 mean displacement z' leaves the elastic line sigma L/E (4.0 um per kPa) at 101.3 kPa (J2), 101.3 kPa (Tension), 84.8 kPa (Shear) and 69.8 kPa (Compression) in the run (output every 10 ms = 1.5 kPa). \
After yield the plastic strain follows from the slope of the hardened cone, d sigma / d eps_p = 3 xi^2 H / (1 + tan(phi)/3) (H for J2; the same relation with 1 - tan(phi)/3 in the denominator reproduces the small-strain triaxial top displacements of the triaxial example, 2.82 / 1.84 mm against its 2.80 / 1.83 mm): 1.19 H, 0.84 H and 0.55 H, so that the top displacement at 150 kPa is L (sigma/E + (sigma - sigma_t)/slope) = 1.60 mm (J2), 1.44 mm (Tension), 2.18 mm (Shear) and 3.61 mm (Compression); \
the run gives 1.632, 1.463, 2.231 and 3.750 mm (+2 % to +4 %: the constant-force pressure and the finite strain of the brick, growing with the plastic strain). The elastic displacement alone would be 0.60 mm. One case runs in a few seconds. Drucker and Prager (1952); de Souza Neto, Peric and Owen, Computational Methods for Plasticity (2008).",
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
    // tensile pressure on the top face (negative pressure), ramped over 1 s and held to 2 s
    let ramp = FnSpec::Table { pts: vec![[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]] };
    let pull = b.add("pressure", "Tension", 620.0, 230.0, &[("p", n(-1.5e5)), ("fn", f(ramp))]);
    b.con(pull, "surface", soil, "z1");
    b.note(380.0, 60.0, "Tensile strength 100.0 (J2, Tension), 83.9 (Shear), 67.7 kPa (Compression). Top face z at 150 kPa: 1.63 / 1.46 / 2.23 / 3.75 mm.");
    b.p.cases.cases = vec![
        Case { name: "J2".into(), active: true },
        Case { name: "Drucker-Prager, tension match".into(), active: true },
        Case { name: "Drucker-Prager, shear match".into(), active: true },
        Case { name: "Drucker-Prager, compression match".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "law".into(),
            description: "plasticity law of the soil".into(),
            options: vec!["J2 (von Mises)".into(), "Drucker-Prager".into()],
            values: vec!["J2 (von Mises)".into(), "Drucker-Prager".into(), "Drucker-Prager".into(), "Drucker-Prager".into()],
        },
        ChoiceCaseParam {
            name: "match".into(),
            description: "test the yield stress of the Drucker-Prager cone belongs to (unused by J2)".into(),
            options: vec!["Shear".into(), "Compression".into(), "Tension".into()],
            values: vec!["Shear".into(), "Tension".into(), "Shear".into(), "Compression".into()],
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
