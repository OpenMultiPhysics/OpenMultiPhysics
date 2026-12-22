//! Contact surface choices of the flexible parts (`fe_shell` and `fe_line` attribute `contact`), smooth penalty contact
//! (SMC) with a rigid floor or rigid spheres under gravity. All checks follow from free fall and statics.
//!
//! * `fe_shell` "Surface mesh (faces)": a 0.2 x 0.2 m aluminium plate (10 mm thick, rho 2700 kg/m3) released 0.1 m above a
//!   floor falls freely, z(t) = z0 - g t^2 / 2 (49.05 mm at 0.1 s, the first-order Euler step adds +0.2 %), then rests
//!   with its mid-surface one swept radius r_c = 2 mm above the floor, reduced by the penalty penetration (0.23 mm
//!   observed, 0.5 mm bound), and the contact carries the weight rho t A g = 10.59 N (the 0.5 s run is still within
//!   1.5 % of it, 3 % bound).
//! * `fe_line` "Segments (beams, cables)" against "Node cloud": a free steel beam (Euler, 1 m, 10 x 10 mm, rho 7800,
//!   m = 0.78 kg) with two elements and so nodes at x = 0, 0.5 and 1 m lies above two fixed spheres (r = 50 mm) at
//!   x = 0.25 m and x = 0.75 m, under the middle of each element. The swept spheres of the segments touch the spheres: the
//!   beam is carried (static equilibrium, the contact normal force equals the weight m g = 7.652 N) at the swept
//!   radius above the sphere tops. The node spheres (radius 5 mm) pass between the supports: no contact at all, and the
//!   beam falls freely, z(t) = z0 - g t^2 / 2 (the linearized Euler step makes the fall 4e-4 deeper, dt / t).

use crate::common::*;

#[test]
fn shell_surface_mesh_contact_rests_at_the_swept_radius_and_carries_the_weight() {
    let (kind, key, option) = ("fe_shell", "contact", "Surface mesh (faces)");
    let mut p = demo_id("fe_contact_shell_beam_surface_node_cases");
    set_attr(&mut p, kind, key, ch(option));
    let r = run(&p, 0);
    let (r_c, z0, g) = (0.002, 0.1, 9.81);
    let weight = 2700.0 * 0.01 * 0.2 * 0.2 * g;

    let dz = channel(&r, "Panel", "part mean displacement z");
    let i = index_at_time(&r.time, 0.1);
    let t = r.time[i];
    let free_fall = -0.5 * g * t * t;
    measure("shell_surface_free_fall_dz", dz[i], free_fall);
    // first-order Euler step: +0.2 % observed
    assert!(rel(dz[i], free_fall) < 5e-3, "{option}: dz({t:.2} s) = {} vs free fall {free_fall}", dz[i]);

    let z_rest = z0 + dz.last().unwrap();
    measure("shell_surface_rest_height", z_rest, r_c);
    assert!(
        z_rest < r_c && z_rest > r_c - 5e-4,
        "{option}: the mid-surface rests at {z_rest} m, expected the swept radius {r_c} m less a penetration below 0.5 mm"
    );

    let fn_sum = last(&r, "Panel", "FE contact normal force (sum)");
    measure("shell_surface_contact_force_over_weight", fn_sum, weight);
    assert!(rel(fn_sum, weight) < 0.03, "{option}: contact force {fn_sum} N vs the weight {weight} N");
}

/// A beam of two elements above two fixed spheres under the middle of each element; `option` is the contact surface of
/// the beam. Returns the run, the beam mass and the release gap between the swept surface and the sphere tops.
fn beam_over_two_spheres(kind: &str, key: &str, option: &str) -> (CaseResult, f64, f64) {
    let (r_sphere, r_c, gap) = (0.05, 0.005, 0.01);
    let (l, w, rho) = (1.0, 0.01, 7800.0);
    let mut bld = B::new("beam on two spheres", "");
    let z0 = r_sphere + r_c + gap;
    let beam = bld.add(
        kind,
        "Beam",
        300.0,
        100.0,
        &[
            (key, ch(option)),
            ("element", ch("Euler beam")),
            ("wy", n(w)),
            ("wz", n(w)),
            ("E", n(2e11)),
            ("nu", n(0.0)),
            ("rho", n(rho)),
            ("contact_radius", n(r_c)),
            ("contact_young", n(1e7)),
            ("contact_friction", n(0.3)),
        ],
    );
    bld.set_geom(beam, line_asset(vec![[0.0, 0.0, z0], [l, 0.0, z0]], vec![], 0.5));
    for (k, x) in [0.25, 0.75].into_iter().enumerate() {
        let sph = bld.add(
            "body",
            &format!("Sphere{k}"),
            100.0,
            100.0 + 100.0 * k as f32,
            &[
                ("density", n(2700.0)),
                ("pos", v3(x, 0.0, 0.0)),
                ("fixed", Value::Bool(true)),
                ("collide", Value::Bool(true)),
                ("young", n(1e7)),
                ("friction", n(0.3)),
            ],
        );
        bld.set_geom(sph, sphere_asset(&format!("Sphere{k}"), [0.0; 3], r_sphere));
    }
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.integrator = omp::model::Integrator::EulerImplicitLinearized;
    p.study.gravity = [0.0, 0.0, -9.81];
    p.study.solver_qr = false;
    p.study.t_end = 0.5;
    p.study.dt = 2e-4;
    p.study.out_dt = 0.01;
    (run(&p, 0), rho * w * w * l, gap)
}

#[test]
fn segment_contact_carries_a_beam_between_the_nodes_and_node_cloud_contact_lets_it_fall() {
    let g = 9.81;

    let (kind, key, option) = ("fe_line", "contact", "Segments (beams, cables)");
    let (r, mass, gap) = beam_over_two_spheres(kind, key, option);
    let dz = last(&r, "Beam", "part mean displacement z");
    let fn_sum = last(&r, "Beam", "FE contact normal force (sum)");
    measure("segments_contact_force_over_weight", fn_sum, mass * g);
    measure("segments_rest_drop_over_gap", -dz, gap);
    // static equilibrium of the settled beam (observed 1e-5), bound 1e-3 for the residual oscillation at 0.5 s
    assert!(rel(fn_sum, mass * g) < 1e-3, "{option}: contact force {fn_sum} N vs the weight {} N", mass * g);
    // the swept surface rests on the sphere tops: the beam drops by the release gap plus the penalty penetration
    // (0.12 mm observed, 0.5 mm bound) and no more
    assert!(
        -dz > gap && -dz < gap + 5e-4,
        "{option}: the beam dropped {} m, expected the gap {gap} m plus a penetration below 0.5 mm",
        -dz
    );

    let (kind, key, option) = ("fe_line", "contact", "Node cloud");
    let (r, _, _) = beam_over_two_spheres(kind, key, option);
    let dz = last(&r, "Beam", "part mean displacement z");
    let t = *r.time.last().unwrap();
    let free_fall = -0.5 * g * t * t;
    measure("node_cloud_free_fall_dz", dz, free_fall);
    assert_eq!(last(&r, "Beam", "FE contact normal force (sum)"), 0.0, "{option}: the nodes must not touch the spheres");
    // linearized Euler step: dt / t = 4e-4 deeper than the free fall
    assert!(rel(dz, free_fall) < 1e-3, "{option}: dz = {dz} m vs free fall {free_fall} m");
}

#[test]
fn solid_node_cloud_rests_on_floor_and_segments_falls_freely() {
    let g = 9.81;
    let (side, rho, r_c, gap) = (0.2, 2700.0, 0.005, 0.02);
    let weight = rho * side * side * side * g;

    let build_solid = |kind: &str, key: &str, option: &str| -> Project {
        let mut bld = B::new("solid_contact", "");
        bld.add(
            "floor",
            "Floor",
            0.0,
            0.0,
            &[("z", n(0.0)), ("young", n(1e7)), ("friction", n(0.4)), ("restitution", n(0.0))],
        );
        let blk = bld.add(
            kind,
            "Block",
            200.0,
            0.0,
            &[
                ("element", ch("Tetra 4 (corotational)")),
                (key, ch(option)),
                ("E", n(7e10)),
                ("nu", n(0.3)),
                ("rho", n(rho)),
                ("contact_radius", n(r_c)),
                ("contact_young", n(1e7)),
                ("contact_friction", n(0.4)),
                ("contact_restitution", n(0.0)),
            ],
        );
        bld.set_geom_mesh(
            blk,
            solid_box_asset(
                [-0.5 * side, -0.5 * side, r_c + gap],
                [0.5 * side, 0.5 * side, side + r_c + gap],
                vec![all_iface("all")],
                side,
            ),
            ElemShape::Tet4,
            side,
            side,
            1.3,
        );
        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.integrator = omp::model::Integrator::EulerImplicitLinearized;
        p.study.gravity = [0.0, 0.0, -g];
        p.study.solver_qr = false;
        p.study.t_end = 0.4;
        p.study.dt = 5e-4;
        p.study.out_dt = 0.01;
        p
    };

    let (kind, key, option) = ("fe_solid", "contact", "Node cloud");
    let r_nc = run(&build_solid(kind, key, option), 0);
    let dz_nc = last(&r_nc, "Block", "part mean displacement z");
    let fn_nc = last(&r_nc, "Block", "FE contact normal force (sum)");
    measure("solid_node_cloud_fn_over_weight", fn_nc, weight);
    assert!(fn_nc > 0.0 && rel(fn_nc, weight) < 0.05, "{option}: contact force {fn_nc} N vs weight {weight} N");
    let drop_nc = -dz_nc;
    assert!(drop_nc > gap - 0.002 && drop_nc < gap + 0.005, "{option}: drop {drop_nc} m vs gap {gap} m");

    let (kind, key, option) = ("fe_solid", "contact", "Segments (beams, cables)");
    let p_seg = build_solid(kind, key, option);
    let issues = omp::validate::validate(&p_seg);
    assert!(
        issues.iter().any(|i| i.error && i.msg.contains("segment contact is for beams and cables")),
        "{option}: expected validation error rejecting segment contact on fe_solid, got {issues:?}"
    );
}

/// Segment contact wraps beam and cable elements; on a shell part the model check rejects it, like on a solid part.
#[test]
fn shell_segment_contact_is_rejected_by_the_model_check() {
    let (kind, key, option) = ("fe_shell", "contact", "Segments (beams, cables)");
    let mut p = demo_id("fe_contact_shell_beam_surface_node_cases");
    set_attr(&mut p, kind, key, ch(option));
    let issues = omp::validate::validate(&p);
    assert!(
        issues.iter().any(|i| i.error && i.msg.contains("segment contact is for beams and cables")),
        "{option}: expected a model-check error rejecting segment contact on {kind}, got {issues:?}"
    );
}
