//! Hertz contact of an elastic cylinder (R = 10 mm) on an elastic block, plane strain, mortar
//! contact with the primal-dual active set method (symmetric half model).
//!
//! Analytic (Johnson 1985, "Contact Mechanics", §4.2, Eq. 4.43–4.45): for a load P per
//! unit length on a cylinder of radius R pressed on a half-space,
//!   a = √(4 P R / (π E*)),  p0 = 2 P / (π a),  p(x) = p0 √(1 − x²/a²),
//!   1/E* = (1 − ν1²)/E1 + (1 − ν2²)/E2.
//! The FE load P is the contact force of the half model times two. Checks: peak pressure p0 within
//! 3 %, contact half-width a within one slave element plus 3 %, and the pressure profile within
//! 0.05 p0 inside |x| < 0.8 a. (Prototype: P = 4.26 MN/m, p0 error +0.20 %, last contact node at
//! 0.619 mm vs a = 0.686 mm (inside one slave element), profile error 0.019 p0, 11 PDAS iterations.)

use crate::common::assert_abs_below;
use omp::pde::solid::contact::{ContactMode, ContactOptions, LmBasis, Mortar2d, solve_contact};
use omp::pde::solid::mat::{PlaneKind, iso_plane};
use omp::pde::solid::mesh2d::{BlendOptions, ElemKind, Mesh2d, graded};
use omp::pde::solid::solid2d::{Solid2d, fix_nodes};
use std::f64::consts::PI;

#[test]
fn solid_hertz_cylinder_contact() {
    let (r, e, nu) = (0.01f64, 210.0e9f64, 0.3f64);
    // quarter disc x ≥ 0, centre (0, R), bottom point (0, 0); fine near the contact point
    let ts = graded(0.0, 1.0, 60, 1.06);
    let mut rhos: Vec<f64> = graded(1.0, 0.0, 35, 1.12);
    rhos.reverse();
    let centre = [0.0, r];
    let inner = move |_t: f64| centre;
    let outer = move |t: f64| {
        let th = -PI / 2.0 + t * PI / 2.0;
        [r * th.cos(), r + r * th.sin()]
    };
    let mut mesh = Mesh2d::blended(
        &inner,
        &outer,
        &ts,
        &rhos,
        ElemKind::Q4,
        BlendOptions { collapse_inner: true, ..Default::default() },
    );
    let ne_cyl = mesh.elems.len();
    let xs = graded(0.0, 4.0 * r, 60, 1.08);
    let mut ys = graded(0.0, -4.0 * r, 60, 1.08);
    ys.reverse();
    let block = Mesh2d::tensor(&xs, &ys, ElemKind::Q4);
    mesh.append(&block);
    let on_arc = |p: [f64; 2]| ((p[0]).hypot(p[1] - r) - r).abs() < 1e-9 * r;
    let slave_edges: Vec<_> = mesh.edges_where(on_arc).into_iter().filter(|ed| ed.elem < ne_cyl).collect();
    let master_edges: Vec<_> =
        mesh.edges_where(|p| p[1].abs() < 1e-14).into_iter().filter(|ed| ed.elem >= ne_cyl).collect();
    let slave = mesh.edge_chain(&slave_edges).unwrap();
    let master = mesh.edge_chain(&master_edges).unwrap();
    let solid = Solid2d::new(mesh, vec![iso_plane(e, nu, PlaneKind::Strain)], 1.0);
    let m = &solid.mesh;
    let mortar = Mortar2d::new(&m.nodes, &slave, &master, LmBasis::Standard, 1.0, 4, 0.2 * r).unwrap();

    let delta = 1.0e-4; // imposed approach of the cylinder centre line (m)
    let cyl_nodes: Vec<usize> = {
        let mut used = vec![false; m.n_nodes()];
        for e in &m.elems[..ne_cyl] {
            for &n in e {
                used[n] = true;
            }
        }
        (0..m.n_nodes()).filter(|&i| used[i]).collect()
    };
    let mut fixed = Vec::new();
    for &n in &cyl_nodes {
        let p = m.nodes[n];
        if (p[1] - r).abs() < 1e-12 {
            fixed.push((2 * n + 1, -delta));
        }
        if p[0].abs() < 1e-12 {
            fixed.push((2 * n, 0.0));
        }
    }
    for n in m.nodes_where(|p| p[1] <= 0.0 + 1e-14) {
        if cyl_nodes.binary_search(&n).is_ok() {
            continue;
        }
        let p = m.nodes[n];
        if p[0].abs() < 1e-12 {
            fixed.push((2 * n, 0.0));
        }
        if (p[1] + 4.0 * r).abs() < 1e-12 {
            fixed.extend(fix_nodes(&[n], Some(1), 0.0));
        }
    }
    fixed.sort_by_key(|f| f.0);
    fixed.dedup_by_key(|f| f.0);
    let k = solid.stiffness();
    let f = vec![0.0; solid.ndof()];
    let st = solve_contact(
        solid.ndof(),
        &k,
        &f,
        &fixed,
        &mortar,
        ContactMode::Frictionless,
        None,
        ContactOptions::default(),
    )
    .unwrap();

    let p_total = 2.0 * st.normal_force(&mortar);
    let e_star = 1.0 / (2.0 * (1.0 - nu * nu) / e);
    let a = (4.0 * p_total * r / (PI * e_star)).sqrt();
    let p0 = 2.0 * p_total / (PI * a);
    let p0_fe = st.lambda_n.iter().cloned().fold(0.0f64, f64::max);
    let xs_slave: Vec<f64> = slave.iter().map(|&n| m.nodes[n][0]).collect();
    let a_fe = (0..slave.len()).filter(|&j| st.active[j]).map(|j| xs_slave[j]).fold(0.0f64, f64::max);
    let h_el = (0..slave.len() - 1)
        .filter(|&j| xs_slave[j] <= a)
        .map(|j| (xs_slave[j + 1] - xs_slave[j]).abs())
        .fold(0.0f64, f64::max);
    let mut prof = 0.0f64;
    for j in 0..slave.len() {
        let x = xs_slave[j];
        if x < 0.8 * a {
            prof = prof.max((st.lambda_n[j] - p0 * (1.0 - x * x / (a * a)).sqrt()).abs() / p0);
        }
    }
    println!(
        "P = {p_total:.4e} N/m, a = {:.4} mm (FE {:.4} mm), p0 = {:.4e} Pa (FE {:.4e}, err {:+.2} %), profile err {prof:.3} p0, PDAS {} it",
        a * 1e3,
        a_fe * 1e3,
        p0,
        p0_fe,
        100.0 * (p0_fe / p0 - 1.0),
        st.iterations
    );
    assert_abs_below(p0_fe / p0, 1.0, 0.03, "peak pressure");
    assert!((a_fe - a).abs() < h_el + 0.03 * a, "contact half-width {a_fe} vs {a}");
    assert!(prof < 0.05, "pressure profile");
}


// Merged from pde/solid_component_hertz_contact.rs
mod merged_solid_component_hertz_contact {
    // End-to-end run of the `solid_hertz_contact` example (component `solid_contact_2d`, Static): a
    // steel roller pressed into a steel plate by a prescribed approach, mortar contact (primal-dual
    // active set), plane strain, symmetric half model.
    //
    // Expected (Johnson 1985, Eq. 4.45: a = √(4 P R / (π E*)), p0 = 2 P / (π a), evaluated at the
    // computed load; prototype of the same run): p0 within +0.20 % of Hertz. The half-width taken at
    // the last active node (0.619 mm vs 0.686 mm) undershoots, since p ∝ √(a² − x²) is below the
    // active threshold over the last element. Asserted: p0 within 1 %, half-width within 15 %.

    use crate::common::run_case;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn solid_component_hertz_contact() {
        let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_hertz_contact").expect("example");
        let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
        assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
        let m = |name: &str| -> f64 {
            r.metrics.iter().find(|x| x.0 == "Roller on plate" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
        };
        let dev = m("peak pressure deviation from Hertz");
        let da = m("contact half-width (last active node)") / m("Hertz half-width a") - 1.0;
        println!("p0 deviation {dev:+.4}, half-width deviation {da:+.4}");
        assert!(m("contact force per unit thickness") > 0.0);
        assert!(dev.abs() < 0.01 && da.abs() < 0.15);
        assert!(r.curves.iter().any(|c| c.name == "contact pressure"));
        let fr = r
            .pde_fields
            .iter()
            .find(|x| x.comp == "Roller on plate" && x.field == "von Mises stress")
            .expect("field");
        assert!(fr.frames[0].values.iter().all(|v| v.is_finite()));
    }
}
