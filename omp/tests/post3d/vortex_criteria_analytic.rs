//! Q-criterion and lambda-2 against closed forms.
//!
//! * Solid-body rotation u = omega x r (omega = 3 1/s about z), G = [[0,-w,0],[w,0,0],[0,0,0]]:
//!   Q = w^2 = 9, lambda2 = -w^2 = -9, on a jittered tet mesh (P1 gradients are exact: 1e-10).
//! * Simple shear u = (g y, 0, 0): Q = 0 and lambda2 = 0 (rotation and strain balance).
//! * Irrotational vortex u_theta = Gamma / (2 pi r), Gamma = 2 pi: Q = -1/r^4 and lambda2 = +1/r^4
//!   at r = 1 (strain only), on a grid with central differences (3 %).
//! * Burgers vortex u_r = -a r / 2, u_z = a z, u_theta = Gamma / (2 pi r) (1 - exp(-r^2 / rc^2)) with
//!   Gamma / (2 pi) = 1, rc = 0.5, a = 2: on the axis omega0 = 1 / rc^2 = 4, Q = omega0^2 - 3 a^2 / 4 = 13
//!   and lambda2 = a^2/4 - omega0^2 = -15; Q > 0 in the core (r <= rc / 2) and Q < 0 outside (r >= 1).

use omp::post3d::TetMesh;
use omp::post3d::grid::Grid3;
use omp::post3d::vortex::{VortexField, lambda2, q_criterion};

#[test]
fn solid_body_rotation_and_shear_on_a_tet_mesh() {
    let m = TetMesh::box_mesh([4, 4, 4], [-1.0; 3], [1.0; 3], 0.2, 3, false);
    let w = 3.0;
    let ux: Vec<f64> = m.nodes.iter().map(|p| -w * p[1]).collect();
    let uy: Vec<f64> = m.nodes.iter().map(|p| w * p[0]).collect();
    let uz = vec![0.0; m.n_nodes()];
    let el = VortexField::on_tet_elements(&m, [&ux, &uy, &uz]);
    assert!(el.q.iter().all(|q| (q - w * w).abs() < 1e-10), "Q elements");
    assert!(el.lambda2.iter().all(|l| (l + w * w).abs() < 1e-10), "lambda2 elements");
    let s = el.summary(0.0);
    assert_eq!(s.n_core, m.n_tets());
    assert!((s.core_volume - 8.0).abs() < 1e-10, "core volume {}", s.core_volume);
    assert!((s.vorticity_max - 2.0 * w).abs() < 1e-10);
    let nd = VortexField::on_domain(&m, [&ux, &uy, &uz], None);
    assert!(nd.q.iter().all(|q| (q - w * w).abs() < 1e-9), "Q nodes");

    // simple shear
    let g = 5.0;
    let sx: Vec<f64> = m.nodes.iter().map(|p| g * p[1]).collect();
    let z = vec![0.0; m.n_nodes()];
    let sh = VortexField::on_tet_elements(&m, [&sx, &z, &z]);
    assert!(sh.q.iter().all(|q| q.abs() < 1e-10), "shear Q");
    assert!(sh.lambda2.iter().all(|l| l.abs() < 1e-9), "shear lambda2");
    assert_eq!(sh.summary(0.0).n_core, 0);

    // direct tensor formulas
    let rot = [0.0, -w, 0.0, w, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert!((q_criterion(&rot) - 9.0).abs() < 1e-14 && (lambda2(&rot) + 9.0).abs() < 1e-12);
}

fn grid_with(
    n: [usize; 3],
    lo: [f64; 3],
    size: [f64; 3],
    u: impl Fn([f64; 3]) -> [f64; 3],
) -> (Grid3, Vec<f64>, Vec<f64>, Vec<f64>) {
    let g = Grid3::new(n, lo, size);
    let mut ux = Vec::new();
    let mut uy = Vec::new();
    let mut uz = Vec::new();
    for c in 0..g.n_cells() {
        let v = u(g.center(c));
        ux.push(v[0]);
        uy.push(v[1]);
        uz.push(v[2]);
    }
    (g, ux, uy, uz)
}

#[test]
fn irrotational_vortex_has_negative_q_and_positive_lambda2() {
    let (g, ux, uy, uz) = grid_with([81, 81, 3], [-2.0, -2.0, -0.1], [4.0, 4.0, 0.2], |p| {
        let r2 = p[0] * p[0] + p[1] * p[1];
        if r2 < 1e-12 { [0.0; 3] } else { [-p[1] / r2, p[0] / r2, 0.0] }
    });
    let vf = VortexField::on_domain(&g, [&ux, &uy, &uz], None);
    // cell near (1, 0, 0): analytic r = 1
    let mut checked = 0;
    for c in 0..g.n_cells() {
        let p = g.center(c);
        let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
        if (0.95..1.05).contains(&r) && p[2].abs() < 0.1 && p[0] > 0.0 && p[1].abs() < 0.05 {
            let want = 1.0 / r.powi(4);
            assert!((vf.q[c] + want).abs() < 0.03 * want, "Q {} vs {}", vf.q[c], -want);
            assert!((vf.lambda2[c] - want).abs() < 0.03 * want, "lambda2 {} vs {}", vf.lambda2[c], want);
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn burgers_vortex_core_matches_analytic_q_and_lambda2() {
    let (a, rc2) = (2.0, 0.25);
    let (g, ux, uy, uz) = grid_with([61, 61, 21], [-1.5, -1.5, -0.5], [3.0, 3.0, 1.0], |p| {
        let r2 = p[0] * p[0] + p[1] * p[1];
        let w = if r2 < 1e-300 { 1.0 / rc2 } else { -(-r2 / rc2).exp_m1() / r2 };
        [-a * p[0] / 2.0 - w * p[1], -a * p[1] / 2.0 + w * p[0], a * p[2]]
    });
    let vf = VortexField::on_domain(&g, [&ux, &uy, &uz], None);
    // the cell at the vortex axis and mid height (i = j = 30, k = 10)
    let c0 = g.idx(30, 30, 10);
    let p0 = g.center(c0);
    assert!(p0[0].abs() < 1e-12 && p0[1].abs() < 1e-12 && p0[2].abs() < 1e-12);
    let (q0, l0) = (13.0, -15.0);
    assert!((vf.q[c0] - q0).abs() < 0.03 * q0, "Q on the axis {} vs {q0}", vf.q[c0]);
    assert!((vf.lambda2[c0] - l0).abs() < 0.03 * l0.abs(), "lambda2 on the axis {} vs {l0}", vf.lambda2[c0]);
    for c in 0..g.n_cells() {
        let p = g.center(c);
        let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
        if r <= 0.25 && p[2].abs() < 0.3 {
            assert!(vf.q[c] > 0.0 && vf.lambda2[c] < 0.0, "core cell r={r}: Q {} lambda2 {}", vf.q[c], vf.lambda2[c]);
        }
        if (1.0..=1.3).contains(&r) && p[2].abs() < 0.3 {
            assert!(vf.q[c] < 0.0, "outer cell r={r}: Q {}", vf.q[c]);
        }
    }
    let s = vf.summary(0.0);
    assert!(s.n_core > 0 && s.core_volume < 0.5 * s.total_volume);
}
