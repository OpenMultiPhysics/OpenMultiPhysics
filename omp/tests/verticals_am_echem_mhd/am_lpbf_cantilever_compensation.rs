//! LPBF inherent-strain FEM: analytical cantilever beam bending under asymmetric inherent strain
//! $w_{\text{tip}} = -\frac{3 \varepsilon^*_x L^2}{4 H}$ (Euler–Bernoulli) and geometric
//! pre-distortion compensation convergence.

use omp::am::{InherentStrain, Lpbf2dSolver, Lpbf3dMesh, Lpbf3dSolver, LpbfMaterial};
use omp::pde::solid::{ElemKind, Mesh2d, PlaneKind, mesh2d::uniform};

#[test]
fn lpbf_cantilever_bending_and_predistortion_compensation() {
    // 2D Plane-stress cantilever: L = 0.10 m, H = 0.01 m, b = 0.01 m, upper half has eps*_x = -0.002
    let (l, h, b) = (0.10, 0.01, 0.01);
    let (nx, ny) = (40, 8);
    let xs = uniform(0.0, l, nx);
    let ys = uniform(0.0, h, ny);
    let mesh = Mesh2d::tensor(&xs, &ys, ElemKind::Q8);
    let ne = mesh.elems.len();

    let eps_top = -0.002;
    let mut elem_layer = Vec::with_capacity(ne);
    let mut elem_strain = Vec::with_capacity(ne);
    for e in 0..ne {
        let cy: f64 = mesh.elems[e].iter().map(|&n| mesh.nodes[n][1]).sum::<f64>()
            / mesh.elems[e].len() as f64;
        // Single equivalent thermo-mechanical snapshot across layers for exact analytic comparison
        elem_layer.push(0);
        if cy > 0.5 * h {
            elem_strain.push(InherentStrain::new(eps_top, 0.0, 0.0));
        } else {
            elem_strain.push(InherentStrain::default());
        }
    }

    let mut solver = Lpbf2dSolver::new(
        mesh,
        LpbfMaterial::inconel_718(),
        PlaneKind::Stress,
        b,
        elem_layer,
        elem_strain,
    );
    for (i, &[x, _]) in solver.mesh.nodes.iter().enumerate() {
        if x < 1e-9 {
            solver.base_fixed[2 * i] = true;
            solver.base_fixed[2 * i + 1] = true;
        }
    }

    let res = solver.solve().expect("LPBF 2D solve");
    // Locate mid-height tip node at x = L, y = H/2
    let tip_idx = solver
        .mesh
        .nodes
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let da = (a[0] - l).hypot(a[1] - 0.5 * h);
            let db = (b[0] - l).hypot(b[1] - 0.5 * h);
            da.partial_cmp(&db).unwrap()
        })
        .unwrap()
        .0;
    let w_fem = res.u_released[2 * tip_idx + 1];
    // Euler-Bernoulli curvature: kappa = -1.5 * eps_top / H => w_tip = 0.5 * kappa * L^2 = 1.5 mm
    let w_analytic = 0.5 * (-1.5 * eps_top / h) * l * l;
    let rel_err = (w_fem - w_analytic).abs() / w_analytic;
    assert!(
        rel_err < 0.015,
        "Q8 cantilever tip deflection {w_fem:.6e} m vs Euler-Bernoulli {w_analytic:.6e} m (rel_err={rel_err:.4})"
    );

    // Pre-distortion compensation must drop shape error by > 1000x within 4 iterations
    let (_comp_nodes, hist) = solver
        .compensate_geometry(5, 1.0, 1e-8)
        .expect("compensation");
    assert!(
        hist.last().unwrap().max_error_m < 1e-3 * hist[0].max_error_m,
        "pre-distortion error {} did not converge from {}",
        hist.last().unwrap().max_error_m,
        hist[0].max_error_m
    );

    // 3D Hex8 element-birth + support-release check
    let mesh3d = Lpbf3dMesh::structured_box(0.06, 0.01, 0.012, 12, 2, 4);
    let ne3 = mesh3d.elems.len();
    let mut layer3 = Vec::with_capacity(ne3);
    let mut strain3 = Vec::with_capacity(ne3);
    for e in 0..ne3 {
        let cz: f64 = mesh3d.elems[e].iter().map(|&n| mesh3d.nodes[n][2]).sum::<f64>() / 8.0;
        let k = (cz / 0.003).floor() as usize;
        layer3.push(k.min(3));
        strain3.push(InherentStrain::new(-0.0015, -0.0015, 0.0));
    }
    let mut s3 = Lpbf3dSolver::new(mesh3d, LpbfMaterial::ti6al4v(), layer3, strain3);
    for (i, &[x, _, z]) in s3.mesh.nodes.iter().enumerate() {
        if x < 1e-9 {
            s3.base_fixed[3 * i] = true;
            s3.base_fixed[3 * i + 1] = true;
            s3.base_fixed[3 * i + 2] = true;
        } else if z < 1e-9 && x > 0.02 {
            s3.support_fixed[3 * i + 2] = true;
        }
    }
    let r3 = s3.solve().expect("LPBF 3D solve");
    assert!(r3.max_displacement_m > 1e-5, "3D springback displacement should be nonzero after support release");
}
