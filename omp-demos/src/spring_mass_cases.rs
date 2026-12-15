#![allow(unused_imports)]
use super::*;
use omp_core::fe::{Selector, Shape};
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

pub fn build() -> Project {
    let mut b = B::new(
        "Spring-mass oscillator",
        "A 10 kg mass on a vertical prismatic guide hangs on a spring-damper. The spring stiffness is the case parameter [k]; run all three cases and overlay the results. Checks (m = 10 kg, c = 20 N s/m, released at the spring's free length): the mass settles about the static drop m g / k = 49.1 / 19.6 / 6.5 mm and rings with period 2 pi / (sqrt(k / m) sqrt(1 - zeta^2)) = 0.445 / 0.281 / 0.162 s for k = 2000 / 5000 / 15000 N/m (run: 0.445 / 0.280 / 0.160 s).",
    );
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let m = b.add("body", "Mass", 420.0, 120.0, &[("mass", n(10.0)), ("pos", v3(0.0, 0.0, -0.5))]);
    b.set_geom(m, box_asset("Mass", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let sp = b.add(
        "tsda",
        "Suspension",
        260.0,
        160.0,
        &[("pa", v3(0.0, 0.0, 0.0)), ("pb", v3(0.0, 0.0, -0.5)), ("k", Value::Param("k".into())), ("c", Value::Param("c".into())), ("l0", n(0.5))],
    );
    let pr = b.add("prismatic", "Guide", 260.0, 320.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let fz = b.add("force", "Bump", 600.0, 160.0, &[("dir", v3(0.0, 0.0, 500.0)), ("fn", f(FnSpec::Pulse { t_on: 0.5, t_off: 0.55, value: 1.0 }))]);
    b.con(sp, "A", gnd, "frame");
    b.con(sp, "B", m, "frame");
    b.con(pr, "A", m, "frame");
    b.con(pr, "B", gnd, "frame");
    b.con(fz, "to", m, "frame");
    b.p.cases.cases = vec![
        omp_core::model::Case { name: "soft".into(), active: true },
        omp_core::model::Case { name: "medium".into(), active: true },
        omp_core::model::Case { name: "stiff".into(), active: true },
    ];
    b.p.cases.params = vec![
        omp_core::model::CaseParam { name: "k".into(), unit: "N/m".into(), description: "spring stiffness".into(), values: vec![2000.0, 5000.0, 15000.0] },
        omp_core::model::CaseParam { name: "c".into(), unit: "N·s/m".into(), description: "damping".into(), values: vec![20.0, 20.0, 20.0] },
    ];
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}
