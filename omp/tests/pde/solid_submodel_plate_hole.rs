//! Submodeling of the stress concentration at a hole in a tension plate.
//!
//! Quarter of a square plate 200 × 200 mm with a central hole of radius r = 10 mm under σ = 100 MPa
//! along x, plane stress Q8. Three models: a coarse global O-grid (16 × 10 elements), a fine global
//! model (48 × 36) and a submodel of the annulus r ≤ ρ ≤ 3r (48 × 24) whose cut boundary ρ = 3r takes
//! the displacements interpolated from the coarse global solution. The peak stress σxx at (0, r) of the
//! submodel must agree with the fine global model within 0.5 % and be at least 5 times closer to it
//! than the coarse model; the fine model must agree with the finite-width stress concentration factor
//! of Heywood (1952), K_t,net = 2 + (1 − d/W)³, K_t,gross = K_t,net / (1 − d/W) = 3.03 (d/W = 0.1),
//! within 3 % (the plate is square, not long, which raises K_t slightly).
//! (Prototype: coarse +2.69 %, submodel −0.10 %, fine vs Heywood +1.79 %; a submodel driven by the fine
//! global solution reproduces it to 0.01 %, which checks the interpolation itself.)

use crate::common::assert_abs_below;
use omp::pde::solid::mat::{PlaneKind, iso_plane};
use omp::pde::solid::mesh2d::{BlendOptions, ElemKind, Mesh2d, graded, polyline_point, uniform};
use omp::pde::solid::solid2d::{Solid2d, fix_nodes, solve_dirichlet};
use omp::pde::solid::submodel::cut_boundary_dirichlet;
use std::f64::consts::FRAC_PI_2;

fn plate(nt: usize, nr: usize, w: f64, r: f64) -> Solid2d {
    let inner = move |t: f64| [r * (FRAC_PI_2 * t).cos(), r * (FRAC_PI_2 * t).sin()];
    let poly = [[w, 0.0], [w, w], [0.0, w]];
    let outer = move |t: f64| polyline_point(&poly, t);
    let mesh = Mesh2d::blended(
        &inner,
        &outer,
        &uniform(0.0, 1.0, nt),
        &graded(0.0, 1.0, nr, 1.12),
        ElemKind::Q8,
        BlendOptions::default(),
    );
    Solid2d::new(mesh, vec![iso_plane(200.0e9, 0.3, PlaneKind::Stress)], 1.0)
}

fn symmetry(s: &Solid2d) -> Vec<(usize, f64)> {
    let mut f = fix_nodes(&s.mesh.nodes_where(|p| p[0].abs() < 1e-12), Some(0), 0.0);
    f.extend(fix_nodes(&s.mesh.nodes_where(|p| p[1].abs() < 1e-12), Some(1), 0.0));
    f
}

fn solve_plate(s: &Solid2d, w: f64, sigma: f64) -> Vec<f64> {
    let f = s.edge_load(&s.mesh.edges_where(|p| (p[0] - w).abs() < 1e-12), &|_, _| [sigma, 0.0]);
    solve_dirichlet(s.ndof(), &s.stiffness(), &f, &symmetry(s), true).unwrap()
}

fn peak(s: &Solid2d, u: &[f64], r: f64) -> f64 {
    let st = s.nodal_stress(u);
    let n = s.mesh.nodes_where(|p| p[0].abs() < 1e-12 && (p[1] - r).abs() < 1e-12)[0];
    st[n][0]
}

#[test]
fn solid_submodel_plate_hole() {
    let (w, r, sigma) = (0.1f64, 0.01f64, 100.0e6f64);
    let coarse = plate(16, 10, w, r);
    let uc = solve_plate(&coarse, w, sigma);
    let fine = plate(48, 36, w, r);
    let uf = solve_plate(&fine, w, sigma);
    let (pc, pf) = (peak(&coarse, &uc, r), peak(&fine, &uf, r));

    let rs = 3.0 * r;
    let inner = move |t: f64| [r * (FRAC_PI_2 * t).cos(), r * (FRAC_PI_2 * t).sin()];
    let outer = move |t: f64| [rs * (FRAC_PI_2 * t).cos(), rs * (FRAC_PI_2 * t).sin()];
    let mesh = Mesh2d::blended(
        &inner,
        &outer,
        &uniform(0.0, 1.0, 48),
        &graded(0.0, 1.0, 24, 1.08),
        ElemKind::Q8,
        BlendOptions::default(),
    );
    let sub = Solid2d::new(mesh, vec![iso_plane(200.0e9, 0.3, PlaneKind::Stress)], 1.0);
    let cut = sub.mesh.nodes_where(|p| (p[0].hypot(p[1]) - rs).abs() < 1e-9);
    let mut fixed = cut_boundary_dirichlet(&coarse.mesh, &uc, &sub.mesh.nodes, &cut, 1e-6 * w).unwrap();
    for (d, v) in symmetry(&sub) {
        if !fixed.iter().any(|f| f.0 == d) {
            fixed.push((d, v));
        }
    }
    let us = solve_dirichlet(sub.ndof(), &sub.stiffness(), &vec![0.0; sub.ndof()], &fixed, true).unwrap();
    let ps = peak(&sub, &us, r);
    let kt = (2.0 + 0.9f64.powi(3)) / 0.9;
    println!(
        "σxx(0, r): coarse {:.4e} ({:+.2} % vs fine), fine {:.4e} (K_t {:.4}, Heywood {kt:.4}, {:+.2} %), submodel {:.4e} ({:+.2} % vs fine)",
        pc,
        100.0 * (pc / pf - 1.0),
        pf,
        pf / sigma,
        100.0 * (pf / sigma / kt - 1.0),
        ps,
        100.0 * (ps / pf - 1.0)
    );
    assert_abs_below(ps / pf, 1.0, 0.005, "submodel vs fine global");
    assert!((ps / pf - 1.0).abs() < 0.2 * (pc / pf - 1.0).abs(), "submodel must improve on the coarse model");
    assert_abs_below(pf / sigma / kt, 1.0, 0.03, "fine global vs Heywood");
}


// Merged from pde/solid_component_plate_hole_submodel.rs
mod merged_solid_component_plate_hole_submodel {
    // End-to-end run of the `solid_plate_hole_submodel` example (component `solid_elastic_2d`, Static):
    // model check, Q8 quarter plate with a hole under remote tension, global solve, submodel on a
    // refined patch around the hole driven by the global displacements, metrics, curves and fields.
    //
    // Expected (Heywood finite-width K_t = 3.032 for d/W = 0.1; prototype of the same run): K_t =
    // 3.169 globally (+4.5 %, coarse ring at the hole) and 3.083 in the submodel (+1.7 %). Asserted:
    // global within 6 %, submodel within 2.5 % and closer to Heywood than the global model.

    use crate::common::run_case;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn solid_component_plate_hole_submodel() {
        let d = omp::demos::demos().into_iter().find(|d| d.id == "solid_plate_hole_submodel").expect("example");
        let r = run_case(&(d.build)(), 0, &AtomicBool::new(false), &mut |_| {});
        assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
        let m = |name: &str| -> f64 {
            r.metrics.iter().find(|x| x.0 == "Plate" && x.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
        };
        let (eg, es) = (m("K_t deviation from Heywood (global)"), m("K_t deviation from Heywood (submodel)"));
        println!("K_t global {:.4} ({eg:+.4}), submodel {:.4} ({es:+.4})", m("K_t (global)"), m("K_t (submodel)"));
        assert!(eg.abs() < 0.06 && es.abs() < 0.025 && es.abs() < eg.abs());
        for f in ["stress σ_xx", "von Mises stress", "submodel stress σ_xx", "submodel von Mises stress"] {
            let fr =
                r.pde_fields.iter().find(|x| x.comp == "Plate" && x.field == f).unwrap_or_else(|| panic!("field {f}"));
            assert!(fr.frames.len() == 1 && fr.frames[0].values.iter().all(|v| v.is_finite()));
        }
        assert!(r.curves.iter().any(|c| c.name == "σ_xx on the hole edge (submodel)"));
    }
}
