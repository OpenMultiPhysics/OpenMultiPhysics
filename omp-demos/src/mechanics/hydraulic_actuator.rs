use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// The 500 kg load: four steel plates on a platform with the clevis for the cylinder rod at the origin and two guide
/// sleeves.
fn load_asset() -> GeometryAsset {
    let bx =
        |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let cyl = |x: f64, z0: f64, z1: f64, r: f64| GeomOp::Cylinder {
        a: pv3([x, 0.0, z0]),
        b: pv3([x, 0.0, z1]),
        radius: pnum(r),
    };
    let pin = GeomOp::Cylinder { a: pv3([0.0, -0.06, 0.0]), b: pv3([0.0, 0.06, 0.0]), radius: pnum(0.018) };
    let mut shapes = vec![
        ("Clevis cheek front", Union, bx([0.0, -0.045, -0.005], [0.08, 0.02, 0.06])),
        ("Clevis cheek rear", Union, bx([0.0, 0.045, -0.005], [0.08, 0.02, 0.06])),
        ("Clevis pin", Union, pin),
        ("Platform", Union, bx([0.0, 0.0, 0.04], [0.56, 0.45, 0.04])),
        ("Center post", Union, cyl(0.0, 0.05, 0.37, 0.035)),
    ];
    for (k, name) in ["Weight plate 1", "Weight plate 2", "Weight plate 3", "Weight plate 4"].into_iter().enumerate() {
        shapes.push((name, Union, bx([0.0, 0.0, 0.098 + 0.075 * k as f64], [0.45, 0.45, 0.07])));
    }
    for (x, sleeve, bore) in
        [(-0.26, "Guide sleeve left", "Sleeve bore left"), (0.26, "Guide sleeve right", "Sleeve bore right")]
    {
        shapes.push((sleeve, Union, cyl(x, 0.02, 0.18, 0.034)));
        shapes.push((bore, Subtract, cyl(x, 0.0, 0.2, 0.02)));
    }
    cad_csg("Mass", shapes)
}

pub fn build() -> Project {
    let mut b = B::new(
        "Hydraulic actuator",
        "After demo_MBS_hydraulic_actuator: a ChHydraulicActuator2 (pump, tank, valve, cylinder) lifts a 500 kg mass along a vertical guide following a valve command history. The initial load f0 = m·g sets the initial chamber pressures, so the mass rests until the valve opens; it then rises by 9.5 cm.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 320.0, &[]);
    // the load only moves along z; its inertia is that of a 0.2 m cube
    let params = [
        ("mass_mode", ch("Given mass, COM and inertia")),
        ("mass", n(500.0)),
        ("inertia", v3(10.0 / 3.0, 10.0 / 3.0, 10.0 / 3.0)),
        ("pos", v3(0.0, 0.0, 0.5)),
    ];
    let m = b.add("body", "Mass", 420.0, 120.0, &params);
    b.set_geom(m, load_asset());
    let pr = b.add("prismatic", "Guide", 260.0, 120.0, &[("pos", v3(0.0, 0.0, 0.5)), ("axis", v3(0.0, 0.0, 1.0))]);
    let act = b.add(
        "hydraulic_actuator",
        "Cylinder",
        260.0,
        320.0,
        &[
            ("pa", v3(0.0, 0.0, 0.0)),
            ("pb", v3(0.0, 0.0, 0.5)),
            ("f0", n(4905.0)),
            (
                "input",
                f(FnSpec::Table {
                    pts: vec![[0.0, 0.0], [0.5, 0.0], [1.0, 0.5], [3.0, 0.5], [3.5, -0.5], [5.0, -0.5], [5.5, 0.0]],
                }),
            ),
        ],
    );
    b.con(pr, "A", m, "frame");
    b.con(pr, "B", gnd, "frame");
    b.con(act, "A", gnd, "frame");
    b.con(act, "B", m, "frame");
    let s = &mut b.p.study;
    s.t_end = 6.0;
    s.dt = 1e-3;
    s.out_dt = 0.02;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 50;
    s.tol = 1e-4;
    b.p
}
