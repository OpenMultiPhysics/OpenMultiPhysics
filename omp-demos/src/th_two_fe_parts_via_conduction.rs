#![allow(unused_imports)]
use super::*;
use omp_core::fe::ElemShape;
use omp_core::model::{Case, CaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// A hot and a cold FE block joined only by a Conduction of the heat network: two thermal FE parts on one network.
/// Closed form: the pair settles at the energy-weighted mean (C_A T_A + C_B T_B) / (C_A + C_B) (366.67 K, or 333.33 K
/// with the roles of hot and cold swapped) with the time constant 1 / (G (1/C_A + 1/C_B)) = 648 s.
pub fn build() -> Project {
    let mut b = B::new(
        "Two FE blocks joined through a Conduction - hot part to cold part on one heat network (cases)",
        "Two aluminium blocks (rho = 2700 kg/m^3, c_p = 900 J/(kg K), k = 200 W/(m K), multiphysics thermal parts, Hexa 8): a thick one 100 x 100 x 40 mm \
(heat capacity C_A = rho c_p V = 972 J/K) and a thin one 100 x 100 x 20 mm (C_B = 486 J/K), joined only by a Conduction of G = 0.5 W/K between their painted top faces \
(Transient, implicit Euler, 10 s steps). Case 'Thick part hot': the thick block starts at 400 K and the thin one at 300 K; case 'Thin part hot' swaps the two (300 K / 400 K). \
Analytic check: the parts exchange G (T_A - T_B), so the energy C_A T_A + C_B T_B stays constant and both settle at T_f = (972 x 400 + 486 x 300) / 1458 = 366.67 K \
(case 'Thin part hot': (972 x 300 + 486 x 400) / 1458 = 333.33 K) with the time constant tau = 1 / (G (1/C_A + 1/C_B)) = 648 s (the run covers eleven of them). \
The heat the hot block loses equals the heat the cold block gains, C_A (T_A,0 - T_A) = C_B (T_B - T_B,0), up to the open energy debt of the last staggered step. \
The conduction inside the blocks (resistance L / (k A) = 0.02 K/W against 1 / G = 2 K/W) is negligible, so the lumped law is accurate. Each step's staggered FE-to-FE energy debt is repaid on the opposite face in the next step, so both blocks settle at the closed-form energy-weighted mean and conserve energy across step sizes.",
    );
    let block = |b: &mut B, name: &str, h: f64, t0: &str, x: f32, y: f32| -> u32 {
        let p = b.add(
            "fe_solid",
            name,
            x,
            y,
            &[("physics", ch("Thermal (multiphysics)")), ("element", ch("Hexa 8 (corotational)")), ("rho", n(2700.0)), ("k", n(200.0)), ("cp", n(900.0)), ("T0", Value::Param(t0.into()))],
        );
        b.set_geom_mesh(p, solid_box_asset([0.0; 3], [0.1, 0.1, h], vec![plane_iface("top", [0.0, 0.0, h], [0.0, 0.0, 1.0])], 0.02), ElemShape::Hex8, 0.02, 0.02, 1.3);
        p
    };
    let a = block(&mut b, "PartA", 0.04, "t_a", 160.0, 120.0);
    let link = b.add("th_conduction", "Link", 380.0, 120.0, &[("mode", ch("Thermal conductance")), ("g", n(0.5))]);
    let c = block(&mut b, "PartB", 0.02, "t_b", 600.0, 120.0);
    b.con(link, "a", a, "top");
    b.con(link, "b", c, "top");
    b.note(380.0, 20.0, "T_f = 366.67 K, tau = 648 s: the heat PartA loses is the heat PartB gains.");
    b.p.cases.cases = vec![Case { name: "Thick part hot".into(), active: true }, Case { name: "Thin part hot".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "t_a".into(), unit: "K".into(), description: "initial temperature of the thick block".into(), values: vec![400.0, 300.0] },
        CaseParam { name: "t_b".into(), unit: "K".into(), description: "initial temperature of the thin block".into(), values: vec![300.0, 400.0] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 7000.0;
    s.dt = 10.0;
    s.out_dt = 100.0;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.tol = 1e-3;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
