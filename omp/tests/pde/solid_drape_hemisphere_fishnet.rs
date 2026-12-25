//! Kinematic fishnet draping of a woven fabric on a hemisphere (R = 0.1 m, 60 × 160 facet rings),
//! seed at the pole, warp along x, cell length d = R/16.
//!
//! Reference: the Chebyshev-net continuum, in which the shear angle depends only on s = K u v
//! (K = 1/R², u, v = thread arc lengths from the seed) through (s f′)′ = cos f, f(0) = 0, f′(0) = 1
//! (Chebyshev 1878; see `drape::sphere_fishnet_shear`). Checks:
//! * the generators are great circles: zero shear on them, nodes on the sphere;
//! * symmetry γ(i, j) = γ(j, i) and equal quadrants (to 1e-6 rad);
//! * nodal shear within 0.5° of f(K u v) for all draped first-quadrant nodes with K u v ≤ 1.2
//!   (u = i · 2R asin(d / 2R)); the shear grows monotonically along the diagonal;
//! * per-element fibre angles: an element on the warp generator has warp angle 0° and weft 90°, and
//!   the draped CLT stiffness of a [0/90] fabric layup at the most sheared element differs from the
//!   flat one (A12 increases with shear).
//! (Prototype: 1737 draped nodes, max |γ − f| = 0.07° over 379 nodes with K u v ≤ 1.2, diagonal shear
//! 48° at the last draped node, A12 of [0/90/90/0] AS4 grows 9× at γ = 48°.)

use crate::common::assert_abs_below;
use omp::comp::{LaminateLayup, PlyLayer, PlyMaterial, compute_abd};
use omp::pde::solid::drape::{DrapeOptions, TriSurface, drape, draped_abd, map_to_elements, sphere_fishnet_shear};

#[test]
fn solid_drape_hemisphere_fishnet() {
    let r = 0.1f64;
    let surf = TriSurface::hemisphere(r, 60, 160);
    let d = r / 16.0;
    let net =
        drape(&surf, &DrapeOptions { seed: [0.0, 0.0, r], warp_dir: [1.0, 0.0, 0.0], cell: d, max_cells: 30 }).unwrap();
    let n = net.n as i64;
    let arc = 2.0 * r * (d / (2.0 * r)).asin();
    let k = 1.0 / (r * r);
    let mut max_err = 0.0f64;
    let mut cnt = 0usize;
    for i in 1..=n {
        for j in 1..=n {
            let Some(g) = net.shear(i, j) else { continue };
            // interior nodes only (central differences)
            if net.node(i + 1, j).is_none() || net.node(i, j + 1).is_none() {
                continue;
            }
            let s = k * (i as f64 * arc) * (j as f64 * arc);
            if s > 1.2 {
                continue;
            }
            max_err = max_err.max((g - sphere_fishnet_shear(s)).abs());
            cnt += 1;
            let gs = net.shear(j, i).unwrap_or(f64::NAN);
            assert!((g - gs).abs() < 1e-6, "symmetry at ({i},{j})");
            let gq = net.shear(-i, j).unwrap_or(f64::NAN);
            assert_abs_below(g.abs(), gq.abs(), 1e-6, &format!("quadrant symmetry at ({i},{j})"));
        }
    }
    for i in 1..n {
        if let Some(p) = net.node(i, 0) {
            assert!((p[0].hypot(p[2]) - r).abs() < 1e-3 * r && p[1].abs() < 1e-9, "generator on the great circle");
            if let Some(g) = net.shear(i, 0) {
                assert!(g.abs() < 1e-6, "no shear on the generator");
            }
        }
    }
    let mut diag = Vec::new();
    for i in 1..=n {
        match net.shear(i, i) {
            Some(g) => diag.push(g),
            None => break,
        }
    }
    println!(
        "{} draped nodes, {cnt} compared: max |γ − f(Kuv)| = {:.3}°, diagonal shear up to {:.1}° ({} nodes)",
        net.n_draped(),
        max_err.to_degrees(),
        diag.last().copied().unwrap_or(0.0).to_degrees(),
        diag.len()
    );
    assert!(cnt > 50 && max_err.to_degrees() < 0.5, "shear vs Chebyshev-net continuum");
    assert!(diag.windows(2).all(|w| w[1] > w[0]), "monotonic diagonal shear");

    let els = map_to_elements(&net, &surf, [1.0, 0.0, 0.0]);
    // element nearest to the warp generator at x ≈ 0.4 R
    let target = [0.4 * r, 0.0, (r * r - 0.16 * r * r).sqrt()];
    let (_, t_gen, _) = surf.closest(target);
    let eg = els[t_gen];
    println!(
        "generator element: warp {:.2}°, weft {:.2}°, shear {:.2}°",
        eg.warp_angle_deg, eg.weft_angle_deg, eg.shear_deg
    );
    assert!(eg.draped && eg.warp_angle_deg.abs() < 2.0 && (eg.weft_angle_deg - 90.0).abs() < 2.0);
    let worst = els
        .iter()
        .filter(|e| e.draped)
        .cloned()
        .fold(els[t_gen], |a, b| if b.shear_deg.abs() > a.shear_deg.abs() { b } else { a });
    let ply = |a: f64| PlyLayer { thickness: 0.25e-3, angle_deg: a, material: PlyMaterial::carbon_epoxy_as4_3501_6() };
    let layup = LaminateLayup { layers: vec![ply(0.0), ply(90.0), ply(90.0), ply(0.0)], symmetric: false, offset: 0.0 };
    let flat = compute_abd(&layup).unwrap();
    let draped = draped_abd(&layup, &worst, true).unwrap();
    println!(
        "most sheared element γ = {:.1}°: A12 flat {:.4e} → draped {:.4e} N/m, h {:.3} → {:.3} mm",
        worst.shear_deg,
        flat.a[0][1],
        draped.a[0][1],
        flat.total_thickness * 1e3,
        draped.total_thickness * 1e3
    );
    assert!(
        worst.shear_deg.abs() > 20.0 && draped.a[0][1] > flat.a[0][1] && draped.total_thickness > flat.total_thickness
    );
}


// Merged from pde/solid_component_drape_hemisphere.rs
mod merged_solid_component_drape_hemisphere {
    // End-to-end run of the `solid_drape_hemisphere` example (component `solid_drape`, Static): pin-
    // jointed (fishnet) kinematic draping of a woven ply over a hemisphere of radius 100 mm from the
    // pole, shear angle per node, and the [0/90]s ABD of the flat and of the most sheared element.
    //
    // Expected (prototype of the same run): the net agrees with the closed-form Chebyshev net on the
    // sphere within 0.07° where K u v ≤ 1.2; the full hemisphere is covered with a maximum shear of
    // 48.3° at the diagonals of the rim; with the thickness correction t = t0 / cos γ the most sheared
    // element is 1.505 times thicker and its in-plane coupling A12 grows from 2.8e6 to 25.1e6 N/m.
    // Asserted: Chebyshev 0.2°, coverage 1, max shear 40–55°, t ratio = 1 / cos γ within 1 %.

    use crate::common::assert_abs_below;
    use crate::common::run_case;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn solid_component_drape_hemisphere() {
        let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_drape_hemisphere").expect("example");
        let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
        assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
        let m = |name: &str| -> f64 {
            r.metrics.iter().find(|x| x.0 == "Dome ply" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
        };
        let cheb = m("max |γ − γ_Chebyshev| (K u v ≤ 1.2)");
        let g = m("most sheared element: shear").to_radians();
        let tr = m("laminate thickness draped (most sheared)") / m("laminate thickness flat");
        println!(
            "Chebyshev {cheb:.3}° over {} nodes, max shear {:.2}°, t ratio {tr:.4} vs {:.4}",
            m("nodes compared with the Chebyshev net"),
            m("max shear angle"),
            1.0 / g.cos()
        );
        assert!(cheb < 0.2 && m("nodes compared with the Chebyshev net") > 100.0);
        assert_abs_below(m("covered surface fraction"), 1.0, 1e-9, "covered surface fraction");
        assert!((40.0..55.0).contains(&m("max shear angle")));
        assert_abs_below(tr * g.cos(), 1.0, 0.01, "tr * g.cos()");
        assert!(m("A12 draped (most sheared)") > m("A12 flat"));
        let fr = r.pde_fields.iter().find(|x| x.comp == "Dome ply" && x.field == "shear angle γ").expect("field");
        assert!(fr.frames[0].values.iter().any(|v| v.is_finite()));
    }
}
