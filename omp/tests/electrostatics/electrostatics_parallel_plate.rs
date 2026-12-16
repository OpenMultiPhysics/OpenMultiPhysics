//! Electrostatics between two plane electrodes (scalar Tetra 4_P field, static): the potential of
//! a dielectric slab with V on one face and 0 on the opposite one is linear, φ(x) = V·(1 − x/d),
//! which linear tetrahedra reproduce exactly: φ = V/2 on the mid plane, V/4 at x = 3d/4.

use crate::common::*;

#[test]
fn electrostatics_parallel_plate() {
    let (d, v) = (0.1f64, 21.0f64);
    let mut bld = B::new("capacitor", "");
    let bl = bld.add(
        "fe_solid",
        "Dielectric",
        300.0,
        100.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("size", n(0.0125)),
            ("min_size", n(0.0125)),
        ],
    );
    bld.set_fe(
        bl,
        solid_box(
            [0.0; 3],
            [d, 0.05, 0.05],
            vec![
                plane_area("plus", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("zero", [d, 0.0, 0.0], [1.0, 0.0, 0.0]),
                box_area("mid", [0.5 * d - 1e-4, -1.0, -1.0], [0.5 * d + 1e-4, 1.0, 1.0]),
                box_area("quarter", [0.75 * d - 1e-4, -1.0, -1.0], [0.75 * d + 1e-4, 1.0, 1.0]),
            ],
        ),
    );
    let v1 = bld.add("voltage_bc", "Plus", 100.0, 100.0, &[("V", n(v))]);
    bld.con(v1, "surface", bl, "plus");
    let v0 = bld.add("voltage_bc", "Ground", 500.0, 100.0, &[("V", n(0.0))]);
    bld.con(v0, "surface", bl, "zero");
    let mut p = bld.p;
    p.study.kind = StudyKind::Static;
    p.study.static_nonlinear = false;
    p.study.gravity = [0.0; 3];
    let r = run(&p, 0);
    for (area, exact) in [("mid", 0.5 * v), ("quarter", 0.25 * v)] {
        for stat in ["min", "max"] {
            let got = last(&r, "Dielectric", &format!("{area} electric potential {stat}"));
            assert!((got - exact).abs() < 1e-3 * v, "{area} {stat}: {got} V vs {exact} V");
        }
    }
}
