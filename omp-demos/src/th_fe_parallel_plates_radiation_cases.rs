#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Case, CaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Two facing FE plates exchange heat by gray-diffuse surface-to-surface radiation through an enclosure component wired
/// directly to their painted faces. Closed forms: infinite plates q = sigma (T1^4 - T2^4) / (1/e1 + 1/e2 - 1); the finite
/// plates (aspect ratio 1000, F12 = 0.9980) add a small leak to the 293.15 K surroundings (three-surface radiosity).
pub fn build() -> Project {
    let (a, d, gap) = (0.5, 0.05, 0.0005);
    let mut b = B::new(
        "Facing FE plates exchanging surface-to-surface radiation - heat flows both ways (cases)",
        "Two aluminium plates (0.5 m x 0.5 m x 50 mm, k = 200 W/(m K), rho = 2700 kg/m^3, c_p = 900 J/(kg K), multiphysics thermal parts, Hexa 8) face each other 0.5 mm apart \
(aspect ratio a/gap = 1000, view factor F12 = 0.9980 from Hottel's closed form). Their painted inner faces are wired to the two surface interfaces of an S2S radiation enclosure \
(emissivity 0.8 on the first plate, 0.5 on the second, surroundings 293.15 K); the outer faces are held at the case parameters [t_back1] and [t_back2] by Fixed Temperatures: \
case 'Plate 1 hot' 400 K / 300 K, case 'Plate 1 cold' 300 K / 400 K (heat flows the other way). Transient run to steady state (slowest diffusion time 12 s, 200 s run = 16 of them). \
Analytic check: with the inner-face temperatures T1, T2 the net exchange is the radiosity solution of the three surfaces (plate 1, plate 2, black surroundings of area 2 A (1 - F12)); \
for infinite plates it reduces to q = sigma (T1^4 - T2^4) / (1/e1 + 1/e2 - 1) = 441 W/m^2 (about 439 W/m^2 reach the other plate, the rest leaves through the gap edges). \
The inner faces sit 0.11 K from the held faces (q d / k with q = 440 W/m^2). Energy balance across the interface: the heat conducted through plate 1, k A (T_held - T1) / d, equals \
what its face radiates (about 110.4 W); the heat conducted away through plate 2 equals what arrives from plate 1 minus its leak.",
    );
    // plate 1 faces the gap with its top face, plate 2 with its bottom face; the other face is held
    let make = |b: &mut B, name: &str, z0: f64, front_at_top: bool, x: f32, y: f32| -> u32 {
        let p = b.add(
            "fe_solid",
            name,
            x,
            y,
            &[("physics", ch("Thermal (multiphysics)")), ("element", ch("Hexa 8 (corotational)")), ("rho", n(2700.0)), ("k", n(200.0)), ("cp", n(900.0)), ("T0", n(350.0))],
        );
        let z1 = z0 + d;
        let (z_front, z_held) = if front_at_top { (z1, z0) } else { (z0, z1) };
        b.set_geom_mesh(
            p,
            solid_box_asset(
                [0.0, 0.0, z0],
                [a, a, z1],
                vec![plane_iface("front", [0.0, 0.0, z_front], [0.0, 0.0, 1.0]), plane_iface("held", [0.0, 0.0, z_held], [0.0, 0.0, 1.0])],
                0.05,
            ),
            ElemShape::Hex8,
            0.05,
            0.05,
            1.3,
        );
        p
    };
    let p1 = make(&mut b, "Plate1", 0.0, true, 300.0, 120.0);
    let p2 = make(&mut b, "Plate2", d + gap, false, 700.0, 120.0);
    let enc = b.add(
        "th_s2s_enclosure",
        "Plates",
        500.0,
        120.0,
        &[
            ("geometry", ch("Parallel plates")),
            ("a", n(a)),
            ("b", n(a)),
            ("gap", n(gap)),
            ("emissivity", n(0.8)),
            ("eps_list", txt("0.8, 0.5")),
            ("view_method", ch("Analytic (plates, box)")),
            ("smooth", yes()),
            ("t_env", n(293.15)),
        ],
    );
    let held1 = b.add("th_temperature", "Held1", 100.0, 120.0, &[("T", Value::Param("t_back1".into()))]);
    let held2 = b.add("th_temperature", "Held2", 900.0, 120.0, &[("T", Value::Param("t_back2".into()))]);
    b.con(enc, "s1", p1, "front");
    b.con(enc, "s2", p2, "front");
    b.con(held1, "node", p1, "held");
    b.con(held2, "node", p2, "held");
    b.note(500.0, 20.0, "q = sigma (T1^4 - T2^4) / (1/e1 + 1/e2 - 1): about 439 W/m2 between the plates, 0.11 K drop across each plate.");
    b.p.cases.cases = vec![Case { name: "Plate 1 hot".into(), active: true }, Case { name: "Plate 1 cold".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "t_back1".into(), unit: "K".into(), description: "held temperature of the outer face of plate 1".into(), values: vec![400.0, 300.0] },
        CaseParam { name: "t_back2".into(), unit: "K".into(), description: "held temperature of the outer face of plate 2".into(), values: vec![300.0, 400.0] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 200.0;
    s.dt = 4.0;
    s.out_dt = 20.0;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.tol = 1e-3;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
