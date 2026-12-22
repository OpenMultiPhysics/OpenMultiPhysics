//! Ellipsoids on a contact floor with the Chrono::Multicore system (`study.multicore = On`, its own
//! narrowphase and iterative solver): the checks of `ellipsoid_floor_contact` that do not need the
//! rotational damper (a bushing is not available on Chrono::Multicore).
//!
//! - Rest: a prolate, an oblate and a triaxial ellipsoid (3 cm and 30 cm) placed flat on the floor with a
//!   small gap come to rest with the center at the smallest semi-axis, less the Hertz penetration for SMC
//!   (Chrono's law F = 4/3·E_eff·√R_eff·δ^1.5, E_eff = E/(2(1 − ν²)), ν = 0.3, with the effective radius
//!   of curvature of the contact: the floor face is flat, so R_eff is that of the ellipsoid, a·b·c/h² with
//!   h = |S·Rᵀ·e_z| the support height; this is what the standard Bullet system uses and what a sphere
//!   on a floor gives with R_eff = r), and the contact force is m·g, m = ρ·4/3·π·a·b·c, equal and opposite
//!   on the floor.
//! - Tilted starts (SMC, rolling and rocking without damping): the energy never exceeds its initial
//!   value (the ellipsoid used to gain energy, hop and tunnel through the floor) and the center does not
//!   sink more than 5 % of the smallest semi-axis below its rest height.
//!
//! Tolerances: rest height within 5 % of δ_Hertz + 1e-5·(smallest semi-axis) (SMC; Chrono::Multicore's
//! narrowphase computes the exact ellipsoid Gaussian curvature radius a·b·c / |a ⊙ n|² = a·b·c / h²),
//! 5e-4 of the smallest semi-axis for NSC (no penetration: the collision distance accuracy of the
//! narrowphase); force 0.5 % (SMC) and 5 % (NSC, the multiplier of the iterative APGD solver); energy
//! gain 1 % of m·g·(smallest semi-axis).
//!
//! Runs 16 simulations of 15 000 to 25 000 steps each (about 4 minutes in a release build), so it is skipped under
//! `OMP_SKIP_SLOW`.
//!
//! Skipped when the build has no Chrono::Multicore (`OMP_HAVE_MULTICORE`), unless
//! `OMP_REQUIRE_MULTICORE=1` is set (which fails fast), like `multicore_settling`.

use crate::common::*;
use omp::geom::v3_num;
use omp::model::{ContactMethod, LinearSolver, MulticoreMode};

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

fn support_height(s: [f64; 3], q: [f64; 4]) -> f64 {
    let [w, x, y, z] = q;
    let r2 = [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)];
    ((r2[0] * s[0]).powi(2) + (r2[1] * s[1]).powi(2) + (r2[2] * s[2]).powi(2)).sqrt()
}

/// Radius of curvature a·b·c/h² of an ellipsoid (semi-axes `s`, quaternion `q`) at the point whose outward
/// normal is the world z axis, h = |S·Rᵀ·e_z| the support height.
fn ellipsoid_radius_z(s: [f64; 3], q: [f64; 4]) -> f64 {
    let h = support_height(s, q);
    s[0] * s[1] * s[2] / (h * h)
}

/// Hertz penetration of the Chrono SMC contact law at normal force `force` (one contact point) for the
/// effective radius of curvature `r_eff`.
fn hertz(force: f64, young: f64, r_eff: f64) -> f64 {
    let e_eff = young / (2.0 * (1.0 - 0.3 * 0.3));
    (3.0 * force / (4.0 * e_eff * r_eff.sqrt())).powf(2.0 / 3.0)
}

fn mean_from(v: &[f64], i0: usize) -> f64 {
    v[i0..].iter().sum::<f64>() / (v.len() - i0) as f64
}

/// Floor and one ellipsoid of semi-axes `semi` (unit size) at size factor `scale`, Euler angles `rot`
/// (degrees), on Chrono::Multicore. The ellipsoid starts 10 % of its rest height above the floor (flat
/// starts) or just touching (`tilted`).
fn model(semi: [f64; 3], rot: [f64; 3], scale: f64, nsc: bool, tilted: bool, t_end: f64) -> (Project, [f64; 3]) {
    let s = [semi[0] * scale, semi[1] * scale, semi[2] * scale];
    let young = 2e7 * scale;
    let z0 = support_height(s, omp::assemble::euler_quat(rot)) * if tilted { 1.0 } else { 1.1 };
    let mut bld = B::new("ellipsoid on floor, multicore", "");
    let fl = bld.add("floor", "Floor", 0.0, 0.0, &[("friction", n(0.5)), ("restitution", n(0.0)), ("young", n(young))]);
    bld.set_geom(fl, box_asset("Floor", [0.0, 0.0, -0.1], [10.0 * scale, 10.0 * scale, 0.2], [0.0; 3]));
    let body = bld.add(
        "body",
        "E",
        200.0,
        0.0,
        &[
            ("density", n(RHO)),
            ("pos", v3(0.4 * scale, -0.3 * scale, z0)),
            ("rot", v3(rot[0], rot[1], rot[2])),
            ("collide", b(true)),
            ("friction", n(0.5)),
            ("restitution", n(0.0)),
            ("young", n(young)),
        ],
    );
    bld.set_geom(body, ellipsoid_asset("E", [0.0; 3], s));
    let mut p = bld.p;
    p.study.multicore = MulticoreMode::On;
    if nsc {
        p.study.contact_method = ContactMethod::Nsc;
        p.study.solver = Some(LinearSolver::Apgd);
    }
    p.study.t_end = t_end * scale.sqrt();
    p.study.dt = 1e-4 * scale.sqrt();
    p.study.out_dt = 1e-3 * scale.sqrt();
    (p, s)
}

#[test]
fn ellipsoid_multicore_contact() {
    if crate::common::skip_if_slow("16 multicore runs of 15 000 to 25 000 steps") {
        return;
    }
    if !crate::common::require_or_skip("OMP_REQUIRE_MULTICORE", omp::chrono::multicore_available(), "Chrono::Multicore")
    {
        return;
    }
    let pi = std::f64::consts::PI;
    let mut fails = vec![];

    // ---- rest height and contact force, ellipsoids placed flat
    // (semi-axes at unit size, rotation that puts the smallest semi-axis vertical)
    let flat = [
        ("oblate", [0.06, 0.06, 0.03], [0.0, 0.0, 0.0]),
        ("triaxial", [0.02, 0.03, 0.05], [0.0, 90.0, 0.0]),
        ("prolate, lying", [0.03, 0.03, 0.06], [90.0, 0.0, 0.0]),
    ];
    for scale in [1.0, 10.0] {
        for nsc in [false, true] {
            for (kind, semi, rot) in flat {
                let (p, s) = model(semi, rot, scale, nsc, false, 1.5);
                assert!(omp::assemble::use_multicore(&p), "the model must run on Chrono::Multicore");
                let r = run(&p, 0);
                assert!(r.log.iter().any(|l| l.contains("Chrono::Multicore")), "{:?}", r.log);
                let smin = s.iter().cloned().fold(f64::INFINITY, f64::min);
                let m = RHO * 4.0 / 3.0 * pi * s[0] * s[1] * s[2];
                let z = channel(&r, "E", "position z");
                let nn = z.len();
                let z_rest = mean_from(&z, nn * 9 / 10);
                let f_body = mean_from(&channel(&r, "E", "contact force z"), nn / 2);
                let f_floor = mean_from(&channel(&r, "Floor", "contact force z"), nn / 2);
                let (z_exp, z_tol) = if nsc {
                    (smin, 5e-4 * smin)
                } else {
                    let dh = hertz(m * G, 2e7 * scale, ellipsoid_radius_z(s, omp::assemble::euler_quat(rot)));
                    (smin - dh, 0.05 * dh + 1e-5 * smin)
                };
                let f_tol = if nsc { 0.05 } else { 0.005 };
                let tag = format!("{kind} ×{scale} {}", if nsc { "NSC" } else { "SMC" });
                eprintln!(
                    "{tag}: rest height {z_rest:.6} (expected {z_exp:.6}), contact force {f_body:.4} on the body, {f_floor:.4} on the floor (m·g = {:.4} N)",
                    m * G
                );
                if (z_rest - z_exp).abs() > z_tol {
                    fails.push(format!("{tag}: rest height {z_rest:.6} m vs {z_exp:.6} m (smallest semi-axis {smin} m, tolerance {z_tol:.1e} m)"));
                }
                if (f_body - m * G).abs() > f_tol * m * G || (-f_floor - m * G).abs() > f_tol * m * G {
                    fails.push(format!(
                        "{tag}: contact force {f_body:.4} N on the body, {f_floor:.4} N on the floor vs m·g = {:.4} N",
                        m * G
                    ));
                }
            }
        }
    }

    // ---- tilted starts: no energy gain, no tunneling
    for scale in [1.0, 10.0] {
        for (kind, semi, rot) in
            [("oblate", [0.06, 0.06, 0.03], [30.0, 0.0, 0.0]), ("triaxial", [0.02, 0.03, 0.05], [20.0, 50.0, 0.0])]
        {
            let (p, s) = model(semi, rot, scale, false, true, 2.5);
            let r = run(&p, 0);
            let smin = s.iter().cloned().fold(f64::INFINITY, f64::min);
            let m = RHO * 4.0 / 3.0 * pi * s[0] * s[1] * s[2];
            let ke = channel(&r, "E", "kinetic energy");
            let pe = channel(&r, "E", "potential energy (gravity)");
            let e0 = ke[0] + pe[0];
            let gain = ke.iter().zip(&pe).map(|(k, v)| k + v - e0).fold(f64::NEG_INFINITY, f64::max);
            let zmin = channel(&r, "E", "position z").iter().cloned().fold(f64::INFINITY, f64::min);
            let tag = format!("tilted {kind} ×{scale} SMC");
            eprintln!(
                "{tag}: largest energy gain {gain:.3e} J (m·g·smin = {:.3e} J), lowest center {zmin:.5} m (smallest semi-axis {smin} m)",
                m * G * smin
            );
            if gain > 0.01 * m * G * smin {
                fails.push(format!("{tag}: the energy grew by {gain:.3e} J (limit {:.3e} J)", 0.01 * m * G * smin));
            }
            if zmin < 0.95 * smin {
                fails.push(format!("{tag}: the center sank to {zmin:.5} m, the smallest semi-axis is {smin} m"));
            }
        }
    }
    assert!(fails.is_empty(), "{} of the checks failed:\n{}", fails.len(), fails.join("\n"));
}
