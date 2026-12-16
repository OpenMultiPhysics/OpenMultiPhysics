//! Ellipsoids (prolate and oblate, 3 cm and 30 cm, several start orientations, off the floor center)
//! released touching a contact floor (SMC) roll onto their flat side and come to rest.
//!
//! - While in contact the center height follows the support function of the ellipsoid:
//!   z = h(R) = |S·Rᵀ·e_z| with S = diag(a, b, c), less the small Hertz penetration.
//! - At rest the center is at the smallest semi-axis above the floor and the contact force is
//!   m·g with m = ρ·4/3·π·a·b·c.
//!
//! The Bullet ellipsoid (formerly a unit multi-sphere with non-uniform scaling, whose support
//! mapping returned S·n instead of S²·n/|S·n|) missed up to 2.4 mm of penetration of a 3 cm
//! ellipsoid tilted 45° and put the contact point up to 1 cm off; with the single-precision GJK
//! threshold for repeated support points (1 cm) the contact distance of small curved shapes off the
//! center of a large floor was off by millimeters. Spinning ellipsoids then gained energy, hopped
//! and fell through the floor.

use crate::common::*;
use omp::geom::v3_num;

fn ellipsoid_asset(name: &str, center: [f64; 3], semi: [f64; 3]) -> GeometryAsset {
    GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Ellipsoid { center: v3_num(center), semi: v3_num(semi) })],
        ..Default::default()
    }
}

/// Center height of an ellipsoid with semi-axes `s` and unit quaternion `q` above its lowest point.
fn support_height(s: [f64; 3], q: [f64; 4]) -> f64 {
    let [w, x, y, z] = q;
    // third row of the rotation matrix: world z of the body axes
    let r2 = [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)];
    ((r2[0] * s[0]).powi(2) + (r2[1] * s[1]).powi(2) + (r2[2] * s[2]).powi(2)).sqrt()
}

#[test]
fn ellipsoid_floor_contact() {
    let pi = std::f64::consts::PI;
    let (rho, g) = (1000.0, 9.81);
    let mut fails = vec![];
    for scale in [1.0, 10.0] {
        for (kind, unit) in
            [("prolate", [0.03, 0.03, 0.06]), ("oblate", [0.06, 0.06, 0.03]), ("triaxial", [0.02, 0.03, 0.05])]
        {
            // A start rotated about one axis only is planar: the motion stays in the plane normal to that
            // axis (exactly, with the exact ellipsoid collision shape) and the ellipsoid rolls onto the
            // smallest semi-axis of its cross-section there, which for the triaxial body (0.02, 0.03, 0.05)
            // rotated about x is 0.03 m, an equilibrium that is unstable against rotation about the other
            // axes. The starts must therefore be generic, so that the body ends on its flattest side.
            for rot in [[30.0, 10.0, 5.0], [20.0, 50.0, 0.0]] {
                let s = unit.map(|x| x * scale);
                let smin = s.iter().cloned().fold(f64::INFINITY, f64::min);
                let m = rho * 4.0 / 3.0 * pi * s[0] * s[1] * s[2];
                let q = omp::assemble::euler_quat(rot);
                let z0 = support_height(s, q);
                // contact stiffness ∝ size keeps the Hertz penetration a fixed fraction of the size
                let young = 2e7 * scale;
                // rotational damping to ground (no stiffness) about critical for the rocking motion
                let imax = m * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] - smin * smin) / 5.0;
                let cr = 2.0 * imax * (g / smin).sqrt();
                let mut bld = B::new("ellipsoid on floor", "");
                bld.add(
                    "floor",
                    "Floor",
                    0.0,
                    0.0,
                    &[("friction", n(0.5)), ("restitution", n(0.0)), ("young", n(young))],
                );
                let body = bld.add(
                    "body",
                    "E",
                    200.0,
                    0.0,
                    &[
                        ("density", n(rho)),
                        ("pos", v3(0.4 * scale, -0.3 * scale, z0)),
                        ("rot", v3(rot[0], rot[1], rot[2])),
                        ("collide", b(true)),
                        ("friction", n(0.5)),
                        ("restitution", n(0.0)),
                        ("young", n(young)),
                    ],
                );
                bld.set_geom(body, ellipsoid_asset("E", [0.0; 3], s));
                let damper = bld.add(
                    "bushing",
                    "Damper",
                    200.0,
                    200.0,
                    &[
                        ("kt", v3(0.0, 0.0, 0.0)),
                        ("ct", v3(0.0, 0.0, 0.0)),
                        ("kr", v3(0.0, 0.0, 0.0)),
                        ("cr", v3(cr, cr, cr)),
                    ],
                );
                bld.con(damper, "A", body, "frame");
                let mut p = bld.p;
                p.study.t_end = 2.5 * scale.sqrt();
                p.study.dt = 1e-4 * scale.sqrt();
                p.study.out_dt = 1e-3 * scale.sqrt();
                let r = run(&p, 0);
                let z = channel(&r, "E", "position z");
                let nc = channel(&r, "E", "number of contacts");
                let qs: Vec<[f64; 4]> = {
                    let c: Vec<Vec<f64>> = ["quaternion w", "quaternion x", "quaternion y", "quaternion z"]
                        .iter()
                        .map(|k| channel(&r, "E", k))
                        .collect();
                    (0..z.len()).map(|i| [c[0][i], c[1][i], c[2][i], c[3][i]]).collect()
                };
                // center height vs support function while in contact
                let worst = (0..z.len())
                    .filter(|&i| nc[i] > 0.0)
                    .map(|i| (support_height(s, qs[i]) - z[i]).abs())
                    .fold(0.0, f64::max);
                // rest: last 10 % of the run
                let i0 = z.len() * 9 / 10;
                let mean = |v: &[f64]| v[i0..].iter().sum::<f64>() / (v.len() - i0) as f64;
                let z_rest = mean(&z);
                let f_body = mean(&channel(&r, "E", "contact force z"));
                let f_floor = mean(&channel(&r, "Floor", "contact force z"));
                let tag = format!("{kind} ×{scale}, rot {rot:?}");
                if worst > 0.01 * smin {
                    fails.push(format!("{tag}: center height off the support function by {worst:.3e} m while in contact (limit {:.1e})", 0.01 * smin));
                }
                if (z_rest - smin).abs() > 0.006 * smin {
                    fails.push(format!("{tag}: rest height {z_rest:.5} m vs smallest semi-axis {smin}"));
                }
                if rel(f_body, m * g) > 0.02 || rel(-f_floor, m * g) > 0.02 {
                    fails.push(format!(
                        "{tag}: contact force {f_body:.4} N on the body, {f_floor:.4} N on the floor vs m·g = {:.4} N",
                        m * g
                    ));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
