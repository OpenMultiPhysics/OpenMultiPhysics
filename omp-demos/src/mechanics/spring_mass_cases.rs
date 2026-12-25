use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Cast weight with two bores for the guide rods and the lug of the spring.
fn mass_asset() -> GeometryAsset {
    let z_cyl = |x: f64, z0: f64, z1: f64, r: f64| GeomOp::Cylinder {
        a: pv3([x, 0.0, z0]),
        b: pv3([x, 0.0, z1]),
        radius: pnum(r),
    };
    let block = GeomOp::Box { center: pv3([0.0, 0.0, -0.01]), size: pv3([0.22, 0.14, 0.16]), rot_deg: pv3([0.0; 3]) };
    cad_csg(
        "Mass",
        vec![
            ("Block", Union, block),
            ("Spring lug", Union, z_cyl(0.0, 0.06, 0.095, 0.025)),
            ("Left bore", Subtract, z_cyl(-0.075, -0.12, 0.12, 0.0165)),
            ("Right bore", Subtract, z_cyl(0.075, -0.12, 0.12, 0.0165)),
        ],
    )
}

/// Two guide rods between a base plate and the top beam that carries the spring; the origin is the spring anchor.
fn frame_asset() -> GeometryAsset {
    let rod = |x: f64| GeomOp::Cylinder { a: pv3([x, 0.0, -0.81]), b: pv3([x, 0.0, 0.01]), radius: pnum(0.015) };
    let plate = |z: f64, sx: f64, sy: f64| GeomOp::Box {
        center: pv3([0.0, 0.0, z]),
        size: pv3([sx, sy, 0.03]),
        rot_deg: pv3([0.0; 3]),
    };
    cad_union(
        "Frame",
        vec![
            ("Top beam", plate(0.015, 0.24, 0.08)),
            ("Base plate", plate(-0.82, 0.34, 0.24)),
            ("Left rod", rod(-0.075)),
            ("Right rod", rod(0.075)),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Spring-mass oscillator",
        "A 10 kg mass on a vertical prismatic guide hangs on a spring-damper. The spring stiffness is the case parameter [k]; run all three cases and overlay the results. Checks (m = 10 kg, c = 20 N s/m, released at the spring's free length): the mass settles about the static drop m g / k = 49.1 / 19.6 / 6.5 mm and rings with period 2 pi / (sqrt(k / m) sqrt(1 - zeta^2)) = 0.445 / 0.281 / 0.162 s for k = 2000 / 5000 / 15000 N/m (run: 0.445 / 0.280 / 0.160 s). The weight slides on two guide rods under the beam that carries the spring.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let m = b.add(
        "body",
        "Mass",
        420.0,
        120.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(10.0)),
            ("inertia", v3(0.8 / 12.0, 0.8 / 12.0, 0.8 / 12.0)),
            ("pos", v3(0.0, 0.0, -0.5)),
        ],
    );
    b.set_geom(m, mass_asset());
    let sp = b.add(
        "tsda",
        "Suspension",
        260.0,
        160.0,
        &[
            ("pa", v3(0.0, 0.0, 0.0)),
            ("pb", v3(0.0, 0.0, -0.5)),
            ("k", Value::Param("k".into())),
            ("c", Value::Param("c".into())),
            ("l0", n(0.5)),
        ],
    );
    let pr =
        b.add("prismatic", "Guide", 260.0, 320.0, &[("loc_mode", ch("Relative to A")), ("axis", v3(0.0, 0.0, 1.0))]);
    let fz = b.add(
        "force",
        "Bump",
        600.0,
        160.0,
        &[("dir", v3(0.0, 0.0, 500.0)), ("fn", f(FnSpec::Pulse { t_on: 0.5, t_off: 0.55, value: 1.0 }))],
    );
    b.con(sp, "A", gnd, "frame");
    b.con(sp, "B", m, "frame");
    b.con(pr, "A", m, "frame");
    b.con(pr, "B", gnd, "frame");
    b.con(fz, "to", m, "frame");
    let frame = b.add("body", "Frame", 80.0, 160.0, &[("fixed", yes())]);
    b.p.comp_mut(frame).unwrap().material = Some("steel_s355".into());
    b.set_geom(frame, frame_asset());
    b.p.cases.cases = vec![
        omp_core::model::Case::new("soft"),
        omp_core::model::Case::new("medium"),
        omp_core::model::Case::new("stiff"),
    ];
    b.p.cases.params = vec![
        omp_core::model::CaseParam {
            name: "k".into(),
            unit: "N/m".into(),
            description: "spring stiffness".into(),
            values: vec![2000.0, 5000.0, 15000.0],
        },
        omp_core::model::CaseParam {
            name: "c".into(),
            unit: "N·s/m".into(),
            description: "damping".into(),
            values: vec![20.0, 20.0, 20.0],
        },
    ];
    let s = &mut b.p.study;
    s.integrator = omp_core::model::Integrator::Hht;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    b.p
}
