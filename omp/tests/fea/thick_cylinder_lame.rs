//! Thick-walled cylinder under internal pressure p with open ends (Lamé): radial displacement of the
//! bore u(ri) = (p·ri/E)·((ro² + ri²)/(ro² − ri²) + ν).
//!
//! Runs both solid meshers on the same quarter-ring geometry (h = 5 mm, symmetry rollers on x = 0,
//! y = 0 and z = 0 leaving radial growth and uniform axial strain free, internal pressure on the
//! curved bore):
//! * `Tetra 10 (corotational)`: quadratic tetrahedra with consistent 6-node face loads (1 % tol);
//! * `Hexa 8 (corotational)`: linear hexahedra from the boundary-layer mesher, 10 elements through
//!   the wall with 4-node face loads (3 % tol).
//!
//! Source: Timoshenko & Goodier, *Theory of Elasticity*, §26 (Lamé thick-walled cylinder).

use crate::common::*;

// The bore is painted with a brush of radius 1 mm: the boundary nodes of the bore lie on r = ri and
// the selection takes the faces of the surface patch the brush lies on, so it is exactly the bore.
#[test]
fn thick_cylinder_lame() {
    let (ri, ro, l, e, nu, pr) = (0.05f64, 0.1f64, 0.03f64, 2e11f64, 0.3f64, 1e8f64);
    let ring = |r: f64, z: f64, n: usize| {
        (0..n).map(move |k| {
            let t = std::f64::consts::TAU * k as f64 / n as f64;
            [r * t.cos(), r * t.sin(), z]
        })
    };
    let bore: Vec<[f64; 3]> = (0..=60).flat_map(|j| ring(ri, l * j as f64 / 60.0, 360)).collect();
    // the bore node nearest to 45° at mid-length (away from the symmetry planes and the end faces;
    // a node at θ = 45° ± Δθ reads (ux + uy)·cos 45° = u·cos Δθ, Δθ ≤ h/(2·ri) = 0.05: 0.13 %)
    let c45 = std::f64::consts::FRAC_1_SQRT_2;
    let exact = pr * ri / e * ((ro * ro + ri * ri) / (ro * ro - ri * ri) + nu);

    for &(element, u_tol) in &[("Tetra 10 (corotational)", 0.01), ("Hexa 8 (corotational)", 0.03)] {
        let mut bld = B::new("cylinder", "");
        let cy = bld.add(
            "fe_solid",
            "Cylinder",
            300.0,
            100.0,
            &[
                ("element", ch(element)),
                ("size", n(0.005)),
                ("min_size", n(0.005)),
                ("E", n(e)),
                ("nu", n(nu)),
                ("rho", n(7800.0)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            cy,
            fe::FePart {
                dim: PartDim::Solid,
                features: vec![
                    u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, l], r: ro }),
                    s(Shape::Cylinder { a: [0.0, 0.0, -0.01], b: [0.0, 0.0, l + 0.01], r: ri }),
                    // quarter model: cut away x < 0 and y < 0 so the symmetry planes are flat faces of the mesh
                    s(Shape::Box { center: [-0.5, 0.0, l / 2.0], size: [1.0, 2.0, 1.0], rot: [0.0; 3] }),
                    s(Shape::Box { center: [0.0, -0.5, l / 2.0], size: [2.0, 1.0, 1.0], rot: [0.0; 3] }),
                ],
                plane: Plane::default(),
                areas: vec![
                    fe::Area {
                        name: "bore".into(),
                        sel: vec![fe::Selector::Paint { pts: bore.clone(), radius: 0.001 }],
                        surface_only: true,
                    },
                    fe::Area {
                        name: "probe".into(),
                        sel: vec![fe::Selector::Nearest { point: [ri * c45, ri * c45, l / 2.0] }],
                        surface_only: true,
                    },
                    // a short ring (the Lamé solution with open ends does not depend on the length) keeps the direct solve small
                    plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                    plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                    plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                ],
            },
        );
        for (k, (area, mask)) in [("x0", "cx"), ("y0", "cy"), ("z0", "cz")].iter().enumerate() {
            let prm: Vec<(&str, Value)> =
                ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(c == mask))).collect();
            let sp = bld.add("fixed_support", &format!("Roller {area}"), 100.0, 100.0 + 80.0 * k as f32, &prm);
            bld.con(sp, "to", cy, area);
        }
        let p = bld.add("pressure", "Inner pressure", 500.0, 100.0, &[("p", n(pr)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
        bld.con(p, "surface", cy, "bore");
        let mut prj = bld.p;
        static_study(&mut prj);
        prj.study.static_nonlinear = false;
        let r = run(&prj, 0);
        let (ux, uy) = (last(&r, "Cylinder", "probe displacement x"), last(&r, "Cylinder", "probe displacement y"));
        // radial displacement at 45°
        let got = (ux + uy) * c45;
        let fx = last(&r, "Inner pressure", "resultant force x");
        println!(
            "{element}: pressure resultant {fx:.5e} N vs p·ri·l {:.5e} N ({:+.3} %); u(ri) at 45° {got:.5e} m vs Lamé {exact:.5e} m ({:+.3} %)",
            pr * ri * l,
            100.0 * (fx / (pr * ri * l) - 1.0),
            100.0 * (got / exact - 1.0)
        );
        assert!(
            rel(fx, pr * ri * l) < 1e-4,
            "{element}: pressure resultant {fx:.4e} N vs p·ri·l = {:.4e} N",
            pr * ri * l
        );
        assert!(rel(got, exact) < u_tol, "{element}: u(ri) = {got:.5e} vs Lamé {exact:.5e} m (tol {u_tol})");
    }
}
