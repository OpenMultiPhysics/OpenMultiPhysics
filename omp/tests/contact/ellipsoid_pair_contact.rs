//! Ellipsoid–ellipsoid, ellipsoid–sphere and ellipsoid–cylinder contact (SMC and NSC, 3 cm and 30 cm
//! shapes): bodies pressed together along known directions come to rest at the analytic center
//! distance, and the contact force is equal and opposite on the two bodies and equal to the load.
//!
//! Reference geometry. The distance a body B has to be moved along a fixed axis e to touch a fixed
//! body A follows from the support functions h(n) = |S·Rᵀ·n| (S = diag of the semi-axes, R the body
//! rotation): d = min over unit n of (h_A(n) + h_B(−n)) / (n·e), the minimum being the separating
//! plane. Cases chosen so that the contact normal is known by symmetry:
//! - co-axial along a principal axis (stack of flat ellipsoids, B on the pole of A, or tip to tip along
//!   x): d = c_A + c_B (0.03 + 0.02 = 0.05 m, resp. 0.05 + 0.04 = 0.09 m at 3 cm size), whatever the
//!   rotation of the bodies about that axis;
//! - A and B identical and mirrored about the contact plane, R_B = R_z(180°)·R_A (an ellipsoid is
//!   centrally symmetric, so the mirror image of R_A is R_z(π)·R_A): the contact point lies on the
//!   mirror plane with normal e = z, d = 2·h(z) = 2·|S·R_Aᵀ·e_z| (0.0820 m for semi-axes
//!   (0.02, 0.03, 0.05) rotated by (20°, 35°, 50°); minimum over n checked numerically, n = e_z);
//! - an ellipsoid lying flat on a fixed sphere of radius R or across a fixed cylinder (axis y, radius
//!   R): center at R + c, c = semi-axis along z, stable when 1/c > 1/R + 1/ρ for the radii of curvature
//!   ρ = a²/c and b²/c of the lower pole (R = 0.1 m with c = 0.03 m, a = b = 0.06 m: 33 > 10 + 8.3; R =
//!   0.15 m with (0.06, 0.04, 0.03): 33 > 6.7 + 8.3 across, and 1/c > c/b² along the cylinder).
//!
//! Bodies B are guided along the contact axis by a prismatic joint where a free body would not stay in
//! the symmetric position (a body resting on a convex curved surface is stable only while friction holds
//! it; with the guide the contact normal stays along the axis), with an extra force at the center of
//! mass (scaled with the volume) so that the load differs from the weight. The contact force on B (mean
//! of the second half of the run) is m·g + load; the force on the fixed body A is its negative.
//!
//! Tolerances.
//! - SMC: rest distance d − δ with the Hertz penetration of Chrono's isotropic SMC law,
//!   F = 4/3·E_eff·√R_eff·δ^1.5, E_eff = E/(2(1 − ν²)) (ν = 0.3, same material on both bodies),
//!   using Chrono's shape-based effective radius of curvature 1/R_eff = 1/R_A + 1/R_B: sphere and
//!   cylinder side r, ellipsoid Gaussian curvature radius R = a·b·c/(a²nₓ² + b²n_y² + c²n_z²) =
//!   a·b·c/h² with n the contact normal in the body frame and h = |S·Rᵀ·n| the support height.
//!   Note: Chrono's SMC contact law uses this scalar isotropic R_eff = √(R₁·R₂) rather than the
//!   anisotropic elliptic Hertz integral (Johnson 1985, §4.2), which differs by an eccentricity
//!   factor F₁(e) of a few percent for general non-spherical contacts; this test checks Chrono's
//!   isotropic R_eff Hertz law directly.
//!   Allowed: 5 % of δ plus 1e-5·s_min (matching `ellipsoid_multicore_contact`, where s_min is the
//!   smallest semi-axis of B; GJK collision distance agrees to ~1e-5·s_min). Contact force: 0.5 %.
//! - NSC: no penetration, |z − d| ≤ 5e-4·d. The NSC contact force is the constraint multiplier
//!   divided by the step (PSOR, stabilization terms), noisy by a few %: 5 % on the mean of the second
//!   half of the run.
//! - The force on A is the negative of the force on B to 1e-3.
//!
//! The cases with a relative rotation of the two ellipsoids (yawed stack, mirrored tilted pairs, tips
//! rotated about their axis) test the collision detection between two ellipsoid shapes: the distance
//! must not depend on the orientation (an earlier GJK defect put rotated pairs 1–10 mm too close). The
//! SMC penetration then agrees with the Hertz value of the shape-based effective radius to 1e-9 m.

use crate::common::*;
use omp::geom::v3_num;
use omp::model::{ContactMethod, LinearSolver};

fn ellipsoid_asset(name: &str, center: [f64; 3], semi: [f64; 3]) -> GeometryAsset {
    GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Ellipsoid { center: v3_num(center), semi: v3_num(semi) })],
        ..Default::default()
    }
}

const RHO: f64 = 1000.0;
const G: f64 = 9.81;

fn vol(s: [f64; 3]) -> f64 {
    4.0 / 3.0 * std::f64::consts::PI * s[0] * s[1] * s[2]
}

/// Center height of an ellipsoid with semi-axes `s` and unit quaternion `q` above its lowest point.
fn support_height(s: [f64; 3], q: [f64; 4]) -> f64 {
    let [w, x, y, z] = q;
    // third row of the rotation matrix: world z of the body axes
    let r2 = [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)];
    ((r2[0] * s[0]).powi(2) + (r2[1] * s[1]).powi(2) + (r2[2] * s[2]).powi(2)).sqrt()
}

/// Radius of curvature a·b·c/h² of an ellipsoid (semi-axes `s`, quaternion `q`) at the point whose outward
/// normal is the world axis `axis` (0 = x, 2 = z); h = |S·Rᵀ·e_axis| is the support height in that direction.
fn ellipsoid_radius(s: [f64; 3], q: [f64; 4], axis: usize) -> f64 {
    let [w, x, y, z] = q;
    // rows of the rotation matrix: body-frame components of the world axes
    let row = match axis {
        0 => [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        1 => [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        _ => [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    };
    let h2 = (row[0] * s[0]).powi(2) + (row[1] * s[1]).powi(2) + (row[2] * s[2]).powi(2);
    s[0] * s[1] * s[2] / h2
}

/// Hertz penetration of the Chrono SMC contact law at normal force `force` (one contact point) for the
/// effective radius of curvature `r_eff`.
fn hertz(force: f64, young: f64, r_eff: f64) -> f64 {
    let e_eff = young / (2.0 * (1.0 - 0.3 * 0.3));
    (3.0 * force / (4.0 * e_eff * r_eff.sqrt())).powf(2.0 / 3.0)
}

/// Mean of `v` from index `i0` on.
fn mean_from(v: &[f64], i0: usize) -> f64 {
    v[i0..].iter().sum::<f64>() / (v.len() - i0) as f64
}

#[derive(Clone, Copy)]
enum Support {
    /// fixed ellipsoid: semi-axes, Euler angles in degrees
    Ellipsoid([f64; 3], [f64; 3]),
    /// fixed sphere: radius
    Sphere(f64),
    /// fixed cylinder with its axis along y: radius, length
    CylinderY(f64, f64),
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    support: Support,
    /// body B: semi-axes, Euler angles (degrees), center when touching at unit size (m)
    semi: [f64; 3],
    rot: [f64; 3],
    start: [f64; 3],
    /// contact axis of the prismatic guide of B (None: B is free)
    guide: Option<[f64; 3]>,
    /// extra force on B pressing it against A at unit size (N, along −guide; scales with size³)
    load: f64,
    gravity: bool,
    friction: f64,
    t_end: f64,
    /// center distance B above A along the contact axis at unit size (m)
    d: f64,
    /// contact axis: 0 = x, 2 = z
    axis: usize,
}

fn cases() -> Vec<Case> {
    let flat_a = Support::Ellipsoid([0.06, 0.06, 0.03], [0.0; 3]);
    let tri = [0.02, 0.03, 0.05];
    let mirrored = |rot: [f64; 3]| -> Case {
        let d = 2.0 * support_height(tri, omp::assemble::euler_quat(rot));
        Case {
            name: "mirrored tilted pair, guided",
            support: Support::Ellipsoid(tri, rot),
            semi: tri,
            rot: [rot[0], rot[1], rot[2] + 180.0],
            start: [0.0, 0.0, d + 0.1 * 0.02],
            guide: Some([0.0, 0.0, 1.0]),
            load: 0.5,
            gravity: true,
            friction: 0.3,
            t_end: 1.0,
            d,
            axis: 2,
        }
    };
    vec![
        Case {
            name: "co-axial stack, free",
            support: flat_a,
            semi: [0.05, 0.04, 0.02],
            rot: [0.0; 3],
            start: [0.0, 0.0, 0.054],
            guide: None,
            load: 0.0,
            gravity: true,
            friction: 0.3,
            t_end: 1.5,
            d: 0.05,
            axis: 2,
        },
        Case {
            name: "co-axial stack, B yawed 30 deg, guided",
            support: flat_a,
            semi: [0.05, 0.04, 0.02],
            rot: [0.0, 0.0, 30.0],
            start: [0.0, 0.0, 0.054],
            guide: Some([0.0, 0.0, 1.0]),
            load: 0.0,
            gravity: true,
            friction: 0.3,
            t_end: 1.5,
            d: 0.05,
            axis: 2,
        },
        mirrored([20.0, 35.0, 50.0]),
        mirrored([30.0, 30.0, 30.0]),
        Case {
            name: "tip to tip along x, both rotated 40 deg about x, guided",
            support: Support::Ellipsoid([0.05, 0.02, 0.03], [40.0, 0.0, 0.0]),
            semi: [0.04, 0.025, 0.02],
            rot: [40.0, 0.0, 0.0],
            start: [0.092, 0.0, 0.0],
            guide: Some([1.0, 0.0, 0.0]),
            load: 5.0,
            gravity: false,
            friction: 0.3,
            t_end: 1.0,
            d: 0.09,
            axis: 0,
        },
        Case {
            name: "flat ellipsoid on a fixed sphere",
            support: Support::Sphere(0.1),
            semi: [0.06, 0.06, 0.03],
            rot: [0.0; 3],
            start: [0.0, 0.0, 0.1315],
            guide: None,
            load: 0.0,
            gravity: true,
            friction: 0.5,
            t_end: 1.5,
            d: 0.13,
            axis: 2,
        },
        Case {
            name: "ellipsoid lying across a fixed cylinder",
            support: Support::CylinderY(0.15, 1.2),
            semi: [0.06, 0.04, 0.03],
            rot: [0.0; 3],
            start: [0.0, 0.0, 0.1815],
            guide: None,
            load: 0.0,
            gravity: true,
            friction: 0.5,
            t_end: 1.5,
            d: 0.18,
            axis: 2,
        },
    ]
}

/// Builds and runs `case` at size factor `scale` (1: 3 cm shapes, 10: 30 cm shapes); returns the
/// failed checks.
fn check(case: &Case, scale: f64, nsc: bool) -> Vec<String> {
    let young = 2e7 * scale;
    let sc = |v: [f64; 3]| [v[0] * scale, v[1] * scale, v[2] * scale];
    let mut bld = B::new("ellipsoid pair", "");
    let (fric, rest) = (case.friction, 0.0);
    let a = match case.support {
        Support::Ellipsoid(s, rot) => {
            let s = sc(s);
            let id = bld.add(
                "body",
                "A",
                100.0,
                0.0,
                &[
                    ("rot", v3(rot[0], rot[1], rot[2])),
                    ("pos", v3(0.0, 0.0, 0.0)),
                    ("fixed", b(true)),
                    ("density", n(RHO)),
                    ("collide", b(true)),
                    ("friction", n(fric)),
                    ("restitution", n(rest)),
                    ("young", n(young)),
                ],
            );
            bld.set_geom(id, ellipsoid_asset("A", [0.0; 3], s));
            id
        }
        Support::Sphere(r) => {
            let id = bld.add(
                "body",
                "A",
                100.0,
                0.0,
                &[
                    ("pos", v3(0.0, 0.0, 0.0)),
                    ("fixed", b(true)),
                    ("density", n(RHO)),
                    ("collide", b(true)),
                    ("friction", n(fric)),
                    ("restitution", n(rest)),
                    ("young", n(young)),
                ],
            );
            bld.set_geom(id, sphere_asset("A", [0.0; 3], r * scale));
            id
        }
        Support::CylinderY(r, len) => {
            let id = bld.add(
                "body",
                "A",
                100.0,
                0.0,
                &[
                    ("pos", v3(0.0, 0.0, 0.0)),
                    ("fixed", b(true)),
                    ("density", n(RHO)),
                    ("collide", b(true)),
                    ("friction", n(fric)),
                    ("restitution", n(rest)),
                    ("young", n(young)),
                ],
            );
            bld.set_geom(id, cyl_asset("A", [0.0, -0.5 * len * scale, 0.0], [0.0, 0.5 * len * scale, 0.0], r * scale));
            id
        }
    };
    let _ = a;
    let sb = sc(case.semi);
    let pb = sc(case.start);
    let body = bld.add(
        "body",
        "B",
        300.0,
        0.0,
        &[
            ("rot", v3(case.rot[0], case.rot[1], case.rot[2])),
            ("pos", v3(pb[0], pb[1], pb[2])),
            ("density", n(RHO)),
            ("collide", b(true)),
            ("friction", n(fric)),
            ("restitution", n(rest)),
            ("young", n(young)),
        ],
    );
    bld.set_geom(body, ellipsoid_asset("B", [0.0; 3], sb));
    if let Some(g) = case.guide {
        let rail = bld.add(
            "prismatic",
            "Guide",
            200.0,
            100.0,
            &[("pos", v3(pb[0], pb[1], pb[2])), ("axis", v3(g[0], g[1], g[2])), ("axis_mode", ch("Absolute"))],
        );
        bld.con(rail, "A", body, "frame");
        if case.load > 0.0 {
            let fl = case.load * scale.powi(3);
            let push = bld.add(
                "force",
                "Load",
                300.0,
                100.0,
                &[
                    ("dir", v3(-fl * g[0], -fl * g[1], -fl * g[2])),
                    ("fn", f(FnSpec::Const { v: 1.0 })),
                    ("point", v3(pb[0], pb[1], pb[2])),
                ],
            );
            bld.con(push, "to", body, "frame");
        }
    }
    let mut p = bld.p;
    if !case.gravity {
        p.study.gravity = [0.0; 3];
    }
    if nsc {
        p.study.contact_method = ContactMethod::Nsc;
        p.study.solver = Some(LinearSolver::Psor);
    }
    p.study.t_end = case.t_end * scale.sqrt();
    p.study.dt = 1e-4 * scale.sqrt();
    p.study.out_dt = 1e-3 * scale.sqrt();
    let r = run(&p, 0);

    let axis = ["x", "y", "z"][case.axis];
    let pos = channel(&r, "B", &format!("position {axis}"));
    let nn = pos.len();
    let rest_pos = mean_from(&pos, nn * 9 / 10);
    let f_b = mean_from(&channel(&r, "B", &format!("contact force {axis}")), nn / 2);
    let f_a = mean_from(&channel(&r, "A", &format!("contact force {axis}")), nn / 2);
    let m = RHO * vol(sb);
    let weight = if case.gravity && case.axis == 2 { m * G } else { 0.0 };
    let f_exp = weight + case.load * scale.powi(3);
    let d = case.d * scale;
    let (z_exp, z_tol) = if nsc {
        (d, 5e-4 * d)
    } else {
        // radii of curvature at the contact point: the contact normal is the contact axis for all cases
        let r_a = match case.support {
            Support::Ellipsoid(sa, rot) => ellipsoid_radius(sc(sa), omp::assemble::euler_quat(rot), case.axis),
            Support::Sphere(r) => r * scale,
            Support::CylinderY(r, _) => r * scale,
        };
        let r_b = ellipsoid_radius(sb, omp::assemble::euler_quat(case.rot), case.axis);
        let dh = hertz(f_exp, young, 1.0 / (1.0 / r_a + 1.0 / r_b));
        let smin = sb.iter().copied().fold(f64::INFINITY, f64::min);
        (d - dh, 0.05 * dh + 1e-5 * smin)
    };
    let f_tol = if nsc { 0.05 } else { 0.005 };
    let tag = format!("{} ({}, size x{scale})", case.name, if nsc { "NSC" } else { "SMC" });
    eprintln!(
        "{tag}: center distance {rest_pos:.6} m (expected {z_exp:.6}), force on B {f_b:.4} N (expected {f_exp:.4}), on A {f_a:.4} N"
    );
    let mut fails = vec![];
    if (rest_pos - z_exp).abs() > z_tol {
        fails.push(format!("{tag}: center distance {rest_pos:.6} m vs analytic {d:.6} m (expected with penetration {z_exp:.6} m, tolerance {z_tol:.1e} m, off by {:+.2e} m)", rest_pos - z_exp));
    }
    if (f_b - f_exp).abs() > f_tol * f_exp {
        fails.push(format!(
            "{tag}: contact force on B {f_b:.4} N vs m·g + load = {f_exp:.4} N (tolerance {:.1} %)",
            100.0 * f_tol
        ));
    }
    if (f_a + f_b).abs() > 1e-3 * f_b.abs() {
        fails.push(format!("{tag}: contact force on A {f_a:.4} N is not the negative of the force on B {f_b:.4} N"));
    }
    fails
}

#[test]
fn ellipsoid_pair_contact() {
    let mut fails = vec![];
    for scale in [1.0, 10.0] {
        for nsc in [false, true] {
            for case in cases() {
                fails.extend(check(&case, scale, nsc));
            }
        }
    }
    assert!(fails.is_empty(), "{} of the checks failed:\n{}", fails.len(), fails.join("\n"));
}
