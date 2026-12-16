//! Workflow: temperatures of a coarse thermal mesh mapped onto a finer, differently split
//! structural mesh and turned into equivalent nodal thermal loads.
//!
//! Reference: steel bar L = 0.2 m, T(x) = T0 + (T1 - T0) x / L + q x (L - x) / (2 k) with
//! T0 = 400 K, T1 = 300 K, q = 2e5 W/m3, k = 50 W/(m K): mean T = 350 + q L^2 / (12 k) = 363.33 K.
//! The conservative maps preserve the thermal mean to round-off, the consistent map reproduces the
//! linear part exactly and the quadratic part to O(h^2) (|T''| h^2 / 8 ~ 0.3 K), the thermal loads
//! f_a = V_e E alpha dT / (1 - 2 nu) grad(phi_a) sum to zero (equilibrium), and a uniformly heated
//! body has no load at interior nodes.

use crate::util::*;
use omp::post3d::TetMesh;
use omp::post3d::workflow::{demo_report_text, thermal_load_vector, thermal_to_structural_demo};

#[test]
fn mapped_temperatures_and_thermal_loads() {
    let d = thermal_to_structural_demo().unwrap();
    assert!(d.n_struct_nodes > d.n_thermal_nodes);
    assert!(rel(d.mean_t_l2, d.mean_t_thermal) < 1e-12, "L2 mean {} vs {}", d.mean_t_l2, d.mean_t_thermal);
    assert!(rel(d.mean_t_lumped, d.mean_t_thermal) < 1e-12, "lumped mean {}", d.mean_t_lumped);
    // Continuous mean is 350 + q·L²/(12·k) = 363.3333 K; on the 8-cell P1 thermal mesh (h = 0.025 m,
    // |T''| = q/k = 4000 K/m²), piecewise-linear interpolation shifts the discrete mean by
    // -|T''|·h²/12 = -0.2083 K to 363.125 K (exact value on the jittered mesh: 363.1233 K).
    let mean_cont = 350.0 + 2.0e5 * 0.2_f64.powi(2) / (12.0 * 50.0);
    let mean_p1 = mean_cont - (2.0e5 / 50.0) * (0.2 / 8.0_f64).powi(2) / 12.0;
    assert!((d.mean_t_thermal - mean_p1).abs() < 0.01, "P1 thermal mean {} vs {mean_p1}", d.mean_t_thermal);
    assert!((d.mean_t_thermal - mean_cont).abs() < 0.25, "continuous mean {} vs {mean_cont}", d.mean_t_thermal);
    assert!(d.max_err_consistent_linear < 1e-10, "linear field {:e}", d.max_err_consistent_linear);
    assert!(d.max_err_consistent > 1e-6 && d.max_err_consistent < 0.4, "quadratic field {:e}", d.max_err_consistent);
    assert!(d.load_max > 0.0 && d.load_sum < 1e-6 * d.load_max, "load sum {:e} (max {:e})", d.load_sum, d.load_max);
    let want = 12.0e-6 * (363.333 - 293.15) * 0.2;
    assert!(rel(d.free_elongation, want) < 0.01, "free elongation {} vs {want}", d.free_elongation);
    assert!(demo_report_text(&d).contains("thermal mesh"));
}

#[test]
fn uniform_heating_loads_only_the_boundary() {
    let m = TetMesh::box_mesh([4, 4, 4], [0.0; 3], [1.0; 3], 0.2, 5, false);
    let temp = vec![350.0; m.n_nodes()];
    let f = thermal_load_vector(&m, &temp, 300.0, 1.2e-5, 2.1e11, 0.3);
    let bnodes: std::collections::HashSet<u32> = m.boundary_tris().iter().flatten().copied().collect();
    let scale = f.iter().map(|v| v[0].abs() + v[1].abs() + v[2].abs()).fold(0.0, f64::max);
    assert!(scale > 1.0);
    for (i, v) in f.iter().enumerate() {
        if !bnodes.contains(&(i as u32)) {
            assert!(v.iter().all(|c| c.abs() < 1e-9 * scale), "interior node {i}: {v:?}");
        }
    }
    let sum: [f64; 3] = f.iter().fold([0.0; 3], |s, v| [s[0] + v[0], s[1] + v[1], s[2] + v[2]]);
    assert!(sum.iter().all(|c| c.abs() < 1e-9 * scale), "sum {sum:?}");
    // the resultant on the x = 1 face equals E alpha dT / (1 - 2 nu) * area (outward traction)
    let want = 2.1e11 * 1.2e-5 * 50.0 / (1.0 - 0.6) * 1.0;
    let fx: f64 = m.nodes.iter().zip(&f).filter(|(p, _)| p[0] > 1.0 - 1e-12).map(|(_, v)| v[0]).sum();
    assert!(rel(fx, want) < 1e-9, "face resultant {fx} vs {want}");
}
