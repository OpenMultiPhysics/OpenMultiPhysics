//! WBM validation: imported mesh builds a hybrid model.
//!
//! The imported gearbox surface has one vibrating patch (uniform normal velocity `vn = 1e-3 m/s`) and rigid patches
//! elsewhere, radiating into free space through the hybrid FE / wave-based coupling. Checks:
//! 1. the linear system is solved (`||A x - b|| / ||b|| < 1e-6`, as in `every_example_solves`);
//! 2. acoustic energy balance: in a lossless fluid the time-averaged power injected by the vibrating patch,
//!    `W_surf = 1/2 Re sum_f A_f p_f conj(vn)` (nodal pressures averaged over each voxel face of the patch), equals the
//!    power carried to infinity, `W_far = radiated_power()` (integral of `|p_inf|^2 / (2 rho c)` over the sphere of
//!    directions, obtained from the wave-based far field). The two are computed from different parts of the solution
//!    (finite-element surface pressure vs wave-based far field), so their agreement tests the coupling, not the
//!    linear solve. The tolerance is the discretisation error of the 8-node hexahedral mesh at 24 cells across the
//!    model and of the low-order wave basis (`n = 1.5`) and is stated with the measured ratio of the run.

mod common;
use common::*;

#[test]
fn imported_mesh_builds_a_hybrid_model() {
    let m = examples::model_from_mesh("models/gearbox.obj").unwrap();
    let prep = Arc::new(m.prepare().unwrap());
    let mesh = prep.fe.as_ref().unwrap().clone();
    assert_eq!(mesh.patch_names.len(), 5);
    let sol = solver::solve(prep, &Settings::new(300.0, 1.5)).unwrap();
    assert!(sol.eval(V3::new(1.0, 0.0, 0.0)).unwrap().p.norm() > 0.0);
    assert!(sol.stats.residual < 1e-6, "linear system residual {}", sol.stats.residual);

    // 2. energy balance between the vibrating patch (patch 0, vn = 1e-3 m/s) and the far field
    assert_eq!(sol.fe_values.len(), mesh.nodes.len(), "FE nodal values are expected one per mesh node");
    let vn = 1.0e-3;
    let mut w_surf = 0.0;
    let mut area = 0.0;
    for f in mesh.bfaces.iter().filter(|f| f.patch == 0) {
        let [a, b, c, d] = f.nodes.map(|i| mesh.nodes[i]);
        let af = 0.5 * (c - a).cross(d - b).norm();
        let pf = f.nodes.iter().map(|&i| sol.fe_values[i]).sum::<num_complex::Complex64>() / 4.0;
        w_surf += 0.5 * af * pf.re * vn;
        area += af;
    }
    assert!(area > 0.0, "the vibrating patch has no faces");
    let w_far = sol.radiated_power().expect("exterior problem must provide the radiated power");
    assert!(w_surf > 0.0, "expected positive net acoustic power injected by vibrating patch, got {w_surf:.4e} W");
    let ratio = w_surf / w_far;
    eprintln!(
        "OMP-MEASURE imported_mesh_builds_a_hybrid_model power_ratio value={ratio:.6e} ref=1.0 dev={:+.4e} (W_surf = {w_surf:.4e} W, W_far = {w_far:.4e} W, patch area {area:.4e} m^2)",
        ratio - 1.0
    );
    assert!(
        (ratio - 1.0).abs() < 0.15,
        "surface power {w_surf:.4e} W vs far-field power {w_far:.4e} W (ratio {ratio:.3})"
    );
}
