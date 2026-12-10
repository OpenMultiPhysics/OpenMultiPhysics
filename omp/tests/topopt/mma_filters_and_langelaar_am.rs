//! Multi-constraint MMA KKT convergence, unstructured Helmholtz PDE filter, and manufacturing filters.
//!
//! 1. **Multi-constraint `MmaSolver` (`m = 2` active nonlinear constraints):**
//!    Minimizes $f_0(x_1, x_2, x_3) = x_1 + 2 x_2 + 3 x_3$ over $[0.2, 5.0]^3$ subject to:
//!    $$g_1(x) = \frac{1}{x_1} + \frac{2}{x_2} - \frac{22}{15} \le 0, \qquad
//!      g_2(x) = \frac{2}{x_2} + \frac{3}{x_3} - \frac{23}{10} \le 0.$$
//!    Because $f_0$ is linear and $g_1, g_2$ are strictly convex on $(0, \infty)^3$, KKT
//!    stationarity $1 - \lambda_1/x_1^2 = 0$, $2 - 2(\lambda_1+\lambda_2)/x_2^2 = 0$,
//!    $3 - 3\lambda_2/x_3^2 = 0$ with $g_1 = g_2 = 0$ yields the unique global optimum:
//!    $$x^* = (1.5,\; 2.5,\; 2.0), \qquad \lambda^* = (2.25,\; 4.0), \qquad f_0^* = 12.5.$$
//! 2. **`UnstructuredHelmholtzFilter` (Lazarov & Sigmund 2011):**
//!    On both 2D `Tri3` and 3D `Tet4` meshes, verifies exact constant-field preservation
//!    $\|H(c\mathbf{1}) - c\mathbf{1}\|_\infty < 10^{-12}$ (homogeneous Neumann BC + partition of
//!    unity) and exact discrete adjoint dot-product identity
//!    $|\langle H(u), v\rangle - \langle u, H^T(v)\rangle| < 10^{-12}$.
//! 3. **2D/3D `LangelaarAmFilter` & `DrawDirectionFilter`:**
//!    Verifies physical overhang suppression of floating blocks, preservation of self-supporting
//!    columns, monotonic casting draw projection, and exact reverse-mode adjoints against centered
//!    finite differences ($h = 10^{-6}$, relative error $< 10^{-6}$).
//!
//! # References
//! * K. Svanberg, "The method of moving asymptotes—a new method for structural optimization",
//!   *Int. J. Numer. Meth. Eng.* 24(2):359–373, 1987.
//! * B. S. Lazarov, O. Sigmund, "Filters in topology optimization based on Helmholtz-type
//!   differential equations", *Int. J. Numer. Meth. Eng.* 86(6):765–781, 2011.
//! * M. Langelaar, "Topology optimization of 3D self-supporting structures for additive
//!   manufacturing", *Addit. Manuf.* 12:60–70, 2016; *SMO* 55(3):871–883, 2017.
//! * A. R. Gersborg, C. S. Andreasen, "An explicit parameterization for casting constraints in
//!   gradient driven topology optimization", *SMO* 44(6):875–881, 2011.

use omp::fe::{ElemShape, Mesh};
use omp::topopt::{
    BuildDirection, DrawDirectionFilter, DrawMode, LangelaarAmFilter, MmaConfig, MmaSolver,
    UnstructuredHelmholtzFilter,
};

fn build_tri3_grid(nx: usize, ny: usize) -> Mesh {
    let dx = 1.0 / nx as f64;
    let dy = 1.0 / ny as f64;
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            nodes.push([i as f64 * dx, j as f64 * dy, 0.0]);
        }
    }
    let nid = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut elems = Vec::with_capacity(2 * nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            elems.push(vec![nid(i, j), nid(i + 1, j), nid(i + 1, j + 1)]);
            elems.push(vec![nid(i, j), nid(i + 1, j + 1), nid(i, j + 1)]);
        }
    }
    let mut m = Mesh {
        nodes,
        elems,
        shape: ElemShape::Tri3,
        ..Default::default()
    };
    m.finalize();
    m
}

fn build_tet4_cube_grid(nx: usize, ny: usize, nz: usize) -> Mesh {
    let dx = 1.0 / nx as f64;
    let dy = 1.0 / ny as f64;
    let dz = 1.0 / nz as f64;
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    for i in 0..=nx {
        for j in 0..=ny {
            for k in 0..=nz {
                nodes.push([i as f64 * dx, j as f64 * dy, k as f64 * dz]);
            }
        }
    }
    let vid = |i: usize, j: usize, k: usize| ((i * (ny + 1) + j) * (nz + 1) + k) as u32;
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut elems = Vec::with_capacity(6 * nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                for pm in perms {
                    let mut cur = [i, j, k];
                    let v0 = vid(i, j, k);
                    cur[pm[0]] += 1;
                    let v1 = vid(cur[0], cur[1], cur[2]);
                    cur[pm[1]] += 1;
                    let v2 = vid(cur[0], cur[1], cur[2]);
                    cur[pm[2]] += 1;
                    let v3 = vid(cur[0], cur[1], cur[2]);
                    // Ensure positive orientation via signed det; swap v2/v3 if negative.
                    let a = nodes[v0 as usize];
                    let b = nodes[v1 as usize];
                    let c = nodes[v2 as usize];
                    let d = nodes[v3 as usize];
                    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                    let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
                    let det = ab[0] * (ac[1] * ad[2] - ac[2] * ad[1])
                        - ab[1] * (ac[0] * ad[2] - ac[2] * ad[0])
                        + ab[2] * (ac[0] * ad[1] - ac[1] * ad[0]);
                    if det > 0.0 {
                        elems.push(vec![v0, v1, v2, v3]);
                    } else {
                        elems.push(vec![v0, v1, v3, v2]);
                    }
                }
            }
        }
    }
    let mut m = Mesh {
        nodes,
        elems,
        shape: ElemShape::Tet4,
        ..Default::default()
    };
    m.finalize();
    m
}

#[test]
fn mma_multi_constraint_kkt_optimum() {
    let cfg = MmaConfig::with_bounds(vec![0.2, 0.2, 0.2], vec![5.0, 5.0, 5.0], 2)
        .expect("MmaConfig valid");
    let mut solver = MmaSolver::new(cfg).expect("MmaSolver init");

    let b1 = 22.0 / 15.0;
    let b2 = 23.0 / 10.0;
    let x_star = [1.5_f64, 2.5, 2.0];
    let f0_star = 12.5_f64;

    let mut x = vec![3.5, 1.0, 4.0];
    for _ in 0..80 {
        let f0 = x[0] + 2.0 * x[1] + 3.0 * x[2];
        let df0 = vec![1.0, 2.0, 3.0];
        let g = vec![
            1.0 / x[0] + 2.0 / x[1] - b1,
            2.0 / x[1] + 3.0 / x[2] - b2,
        ];
        let dg = vec![
            vec![-1.0 / (x[0] * x[0]), -2.0 / (x[1] * x[1]), 0.0],
            vec![0.0, -2.0 / (x[1] * x[1]), -3.0 / (x[2] * x[2])],
        ];
        let x_next = solver.step(&x, f0, &df0, &g, &dg).expect("MMA step");
        let dx = x_next
            .iter()
            .zip(&x)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        x = x_next;
        if dx < 1e-10 {
            break;
        }
    }

    let f0_end = x[0] + 2.0 * x[1] + 3.0 * x[2];
    let g1_end = 1.0 / x[0] + 2.0 / x[1] - b1;
    let g2_end = 2.0 / x[1] + 3.0 / x[2] - b2;

    for j in 0..3 {
        assert!(
            (x[j] - x_star[j]).abs() < 1e-4,
            "MMA x[{j}] = {:.8} vs exact KKT {:.8}",
            x[j],
            x_star[j]
        );
    }
    assert!(
        (f0_end - f0_star).abs() < 1e-4,
        "MMA f0 = {:.8} vs exact {:.8}",
        f0_end,
        f0_star
    );
    assert!(
        g1_end.abs() < 1e-5 && g2_end.abs() < 1e-5,
        "active constraints not tight: g1={g1_end:.3e}, g2={g2_end:.3e}"
    );
    // Both Lagrange multipliers must be strictly positive near (2.25, 4.0).
    let lam = solver.last_dual();
    assert!(
        (lam[0] - 2.25).abs() < 1e-2 && (lam[1] - 4.0).abs() < 1e-2,
        "MMA dual multipliers {:?} deviate from exact KKT (2.25, 4.0)",
        lam
    );
}

#[test]
fn helmholtz_filter_constant_preservation_and_adjoint_identity() {
    let mesh_2d = build_tri3_grid(7, 5);
    let mesh_3d = build_tet4_cube_grid(3, 3, 3);

    for (label, mesh, r_min) in [
        ("2D Tri3", &mesh_2d, 0.30_f64),
        ("3D Tet4", &mesh_3d, 0.45_f64),
    ] {
        let filt = UnstructuredHelmholtzFilter::new(mesh, r_min).expect("Helmholtz filter init");
        let ne = filt.n_elems();

        // 1. Constant field preservation: H(c * 1) == c * 1 to machine precision.
        let c_val = 0.63_f64;
        let const_in = vec![c_val; ne];
        let const_out = filt.forward(&const_in);
        let max_const_err = const_out
            .iter()
            .map(|&v| (v - c_val).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_const_err < 1e-12,
            "{label} Helmholtz constant preservation error {max_const_err:.3e} >= 1e-12"
        );

        // 2. Exact adjoint dot-product identity: <H(u), v> == <u, H^T(v)>.
        let u: Vec<f64> = (0..ne)
            .map(|i| 0.1 + 0.8 * ((0.73 * i as f64 + 0.3).sin().abs()))
            .collect();
        let v: Vec<f64> = (0..ne)
            .map(|i| (1.17 * i as f64 - 0.5).cos() + 0.4 * (0.29 * i as f64).sin())
            .collect();
        let hu = filt.forward(&u);
        let htv = filt.backward(&v);
        let lhs: f64 = hu.iter().zip(&v).map(|(a, b)| a * b).sum();
        let rhs: f64 = u.iter().zip(&htv).map(|(a, b)| a * b).sum();
        let rel_err = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            rel_err < 1e-12,
            "{label} Helmholtz adjoint dot-product mismatch: lhs={lhs:.15e}, rhs={rhs:.15e}, rel={rel_err:.3e}"
        );

        // 3. Smoothing strictly reduces variance of a non-constant field.
        let mean_u = u.iter().sum::<f64>() / ne as f64;
        let var_u: f64 = u.iter().map(|&x| (x - mean_u).powi(2)).sum::<f64>() / ne as f64;
        let mean_hu = hu.iter().sum::<f64>() / ne as f64;
        let var_hu: f64 = hu.iter().map(|&x| (x - mean_hu).powi(2)).sum::<f64>() / ne as f64;
        assert!(
            var_hu < var_u,
            "{label} Helmholtz filter must reduce variance: var_in={var_u:.4e}, var_out={var_hu:.4e}"
        );
    }
}

#[test]
fn langelaar_am_and_draw_direction_filters_physics_and_adjoints() {
    let h = 1e-6_f64;

    // 1. 2D Langelaar AM overhang filter: physical behavior + exact reverse-mode adjoint.
    let am2 = LangelaarAmFilter::new_2d(6, 5, BuildDirection::PosY).expect("2D Langelaar init");
    let n2 = am2.n_elems();
    // Floating unsupported block at top layer (iy = 4, ix = 2..4) with void below must vanish.
    let mut floating = vec![0.0_f64; n2];
    floating[2 * 5 + 4] = 1.0;
    floating[3 * 5 + 4] = 1.0;
    let xi_float = am2.forward(&floating);
    assert!(
        xi_float[2 * 5 + 4] < 0.05 && xi_float[3 * 5 + 4] < 0.05,
        "2D Langelaar must suppress unsupported floating overhang: {:.4}, {:.4}",
        xi_float[2 * 5 + 4],
        xi_float[3 * 5 + 4]
    );
    // Vertical solid column anchored at baseplate (iy = 0..5, ix = 2) must stay printable.
    let mut column = vec![0.0_f64; n2];
    for iy in 0..5 {
        column[2 * 5 + iy] = 1.0;
    }
    let xi_col = am2.forward(&column);
    assert!(
        xi_col[2 * 5 + 4] > 0.90,
        "2D Langelaar must preserve baseplate-supported column: {:.4}",
        xi_col[2 * 5 + 4]
    );

    let rho2: Vec<f64> = (0..n2)
        .map(|i| 0.15 + 0.70 * ((0.61 * i as f64 + 0.2).sin().abs()))
        .collect();
    let w2: Vec<f64> = (0..n2)
        .map(|i| 0.5 + (0.91 * i as f64 - 0.3).cos())
        .collect();
    let g2 = am2.backward(&rho2, &w2);
    // Normalize small gradient entries (|g| ~ 1e-5 * max|g|) against a 1e-3 * max|g| floor so
    // f64 cancellation in (J(rho + h) - J(rho - h)) / (2h) on J ~ 5.3 does not masquerade as an
    // adjoint error while every significant sensitivity is checked to strict < 1e-6 relative.
    let g2_scale = g2.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    for k in 0..n2 {
        let mut rp = rho2.clone();
        let mut rm = rho2.clone();
        rp[k] += h;
        rm[k] -= h;
        let jp: f64 = am2.forward(&rp).iter().zip(&w2).map(|(a, b)| a * b).sum();
        let jm: f64 = am2.forward(&rm).iter().zip(&w2).map(|(a, b)| a * b).sum();
        let fd = (jp - jm) / (2.0 * h);
        let denom = fd.abs().max(g2[k].abs()).max(1e-3 * g2_scale).max(1e-9);
        let rel = (g2[k] - fd).abs() / denom;
        assert!(
            rel < 1e-6,
            "2D Langelaar adjoint mismatch at elem {k}: adj={:.8e}, fd={:.8e}, rel={rel:.2e}",
            g2[k],
            fd
        );
    }

    // 2. 3D Langelaar AM overhang filter: exact reverse-mode adjoint.
    let am3 = LangelaarAmFilter::new_3d(4, 4, 4, BuildDirection::PosZ).expect("3D Langelaar init");
    let n3 = am3.n_elems();
    let rho3: Vec<f64> = (0..n3)
        .map(|i| 0.18 + 0.68 * ((0.47 * i as f64 + 0.35).sin().abs()))
        .collect();
    let w3: Vec<f64> = (0..n3)
        .map(|i| 0.3 + (0.83 * i as f64 + 0.7).cos())
        .collect();
    let g3 = am3.backward(&rho3, &w3);
    let g3_scale = g3.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    for k in (0..n3).step_by(3) {
        let mut rp = rho3.clone();
        let mut rm = rho3.clone();
        rp[k] += h;
        rm[k] -= h;
        let jp: f64 = am3.forward(&rp).iter().zip(&w3).map(|(a, b)| a * b).sum();
        let jm: f64 = am3.forward(&rm).iter().zip(&w3).map(|(a, b)| a * b).sum();
        let fd = (jp - jm) / (2.0 * h);
        let denom = fd.abs().max(g3[k].abs()).max(1e-3 * g3_scale).max(1e-9);
        let rel = (g3[k] - fd).abs() / denom;
        assert!(
            rel < 1e-6,
            "3D Langelaar adjoint mismatch at elem {k}: adj={:.8e}, fd={:.8e}, rel={rel:.2e}",
            g3[k],
            fd
        );
    }

    // 3. 2D and 3D DrawDirectionFilter (Extrusion, CastingSingle, CastingSplit) exact adjoints.
    let draw_cases: Vec<(&str, DrawDirectionFilter, Vec<f64>, Vec<f64>)> = vec![
        (
            "2D CastingSingle",
            DrawDirectionFilter::new_2d(5, 5, BuildDirection::PosY, DrawMode::CastingSingle)
                .unwrap()
                .with_eps(1e-6)
                .unwrap(),
            (0..25)
                .map(|i| 0.15 + 0.70 * ((0.53 * i as f64 + 0.17).sin().abs()))
                .collect(),
            (0..25).map(|i| 0.4 + (0.77 * i as f64).cos()).collect(),
        ),
        (
            "2D CastingSplit",
            DrawDirectionFilter::new_2d(
                5,
                6,
                BuildDirection::PosY,
                DrawMode::CastingSplit { parting_layer: 3 },
            )
            .unwrap()
            .with_eps(1e-6)
            .unwrap(),
            (0..30)
                .map(|i| 0.15 + 0.70 * ((0.41 * i as f64 + 0.29).sin().abs()))
                .collect(),
            (0..30).map(|i| 0.6 + (0.63 * i as f64).sin()).collect(),
        ),
        (
            "3D Extrusion",
            DrawDirectionFilter::new_3d(3, 3, 4, BuildDirection::PosZ, DrawMode::Extrusion)
                .unwrap(),
            (0..36)
                .map(|i| 0.15 + 0.70 * ((0.33 * i as f64 + 0.41).sin().abs()))
                .collect(),
            (0..36).map(|i| 0.2 + (0.89 * i as f64).cos()).collect(),
        ),
        (
            "3D CastingSplit",
            DrawDirectionFilter::new_3d(
                3,
                3,
                4,
                BuildDirection::PosZ,
                DrawMode::CastingSplit { parting_layer: 2 },
            )
            .unwrap()
            .with_eps(1e-6)
            .unwrap(),
            (0..36)
                .map(|i| 0.15 + 0.70 * ((0.59 * i as f64 + 0.11).sin().abs()))
                .collect(),
            (0..36).map(|i| 0.5 + (0.71 * i as f64).cos()).collect(),
        ),
    ];

    for (label, filt, rho, w) in draw_cases {
        let grad = filt.backward(&rho, &w);
        let max_g = grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1e-9);
        for k in 0..rho.len() {
            let mut rp = rho.clone();
            let mut rm = rho.clone();
            rp[k] += h;
            rm[k] -= h;
            let jp: f64 = filt.forward(&rp).iter().zip(&w).map(|(a, b)| a * b).sum();
            let jm: f64 = filt.forward(&rm).iter().zip(&w).map(|(a, b)| a * b).sum();
            let fd = (jp - jm) / (2.0 * h);
            let rel = (grad[k] - fd).abs() / fd.abs().max(grad[k].abs()).max(1e-3 * max_g);
            assert!(
                rel < 1e-6,
                "{label} adjoint mismatch at elem {k}: adj={:.8e}, fd={:.8e}, rel={rel:.2e}",
                grad[k],
                fd
            );
        }
    }
}
