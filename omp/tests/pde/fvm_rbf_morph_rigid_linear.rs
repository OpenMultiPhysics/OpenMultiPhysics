//! Finite-volume mesh morphing (`omp::pde::fvm::morph`): Wendland C² RBF interpolation with a linear
//! polynomial reproduces any affine boundary motion exactly in the volume (de Boer, van der Schoot &
//! Bijl 2007, Comput. Struct. 85:784; the polynomial side conditions make an affine field the unique
//! interpolant). Checked on a 2D quad mesh and a 3D hexahedral mesh with a rigid rotation plus
//! translation (cell volumes unchanged to round-off) and a linear stretch (volume ratio = det A),
//! with and without greedy centre reduction (Rendall & Allen 2009), plus a local wall bump: the
//! greedy fit meets its tolerance with fewer centres than boundary nodes and the morphed mesh stays
//! valid, and `rebuild` reproduces the moved geometry with the same patches.

use crate::common::assert_abs_below;
use omp::pde::fvm::mesh::{V3, graded, structured_2d, structured_3d};
use omp::pde::fvm::morph::{RbfMorph, boundary_nodes, morph_points, patch_nodes, quality, rebuild};

fn affine(a: [[f64; 3]; 3], t: V3, x: V3) -> V3 {
    // displacement (A − I) x + t
    let ax = [0, 1, 2].map(|i| a[i][0] * x[0] + a[i][1] * x[1] + a[i][2] * x[2]);
    [ax[0] - x[0] + t[0], ax[1] - x[1] + t[1], ax[2] - x[2] + t[2]]
}

#[test]
fn fvm_rbf_morph_rigid_linear() {
    let e = 1e-9;
    // ---------------------------------------------------------------- 2D
    let xs = graded(12, 1.0, 2.0);
    let ys = graded(8, 0.6, 1.0);
    let mesh = structured_2d(&xs, &ys, 0.1, &|_, _| true)
        .build(
            &|c: V3, _n: V3| {
                if c[1] < e {
                    "bottom".into()
                } else if c[1] > 0.6 - e {
                    "top".into()
                } else {
                    "side".into()
                }
            },
            &[],
        )
        .unwrap();
    let bn = boundary_nodes(&mesh);
    let th = 20f64.to_radians();
    let (c, s) = (th.cos(), th.sin());
    let cases: [([[f64; 3]; 3], V3, f64); 2] = [
        ([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], [0.05, -0.02, 0.0], 1.0),
        ([[1.2, 0.1, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0], 1.08),
    ];
    for (a, t, det) in cases {
        let disp: Vec<V3> = bn.iter().map(|&i| affine(a, t, mesh.points[i])).collect();
        for greedy in [None, Some(1e-12)] {
            let (pts, m) = morph_points(&mesh, &bn, &disp, 0.35, greedy, 400).unwrap();
            let mut err = 0.0f64;
            for (i, p) in pts.iter().enumerate() {
                let ex = affine(a, t, mesh.points[i]);
                for k in 0..2 {
                    err = err.max((p[k] - mesh.points[i][k] - ex[k]).abs());
                }
            }
            let q = quality(&mesh, &pts);
            println!(
                "2D det {det}: greedy {greedy:?} centres {} / {}, max error {err:.2e}, volume ratio {:.12}..{:.12}",
                m.centres.len(),
                bn.len(),
                q.min_volume_ratio,
                q.max_volume_ratio
            );
            assert!(err < 1e-12, "affine motion not reproduced: {err}");
            assert_eq!(q.inverted, 0);
            assert!((q.min_volume_ratio - det).abs() < 1e-10 && (q.max_volume_ratio - det).abs() < 1e-10);
            if greedy.is_some() {
                assert!(m.centres.len() < bn.len(), "greedy reduction kept all centres");
            }
        }
    }
    // local bump of the bottom wall, greedy reduction, rebuild
    let bot = patch_nodes(&mesh, &["bottom"]);
    let disp: Vec<V3> = bn
        .iter()
        .map(|&i| {
            let x = mesh.points[i];
            if bot.contains(&i) && x[0] > 0.3 && x[0] < 0.7 {
                [0.0, 0.04 * (std::f64::consts::PI * (x[0] - 0.3) / 0.4).sin().powi(2), 0.0]
            } else {
                [0.0; 3]
            }
        })
        .collect();
    let tol = 1e-4; // 0.25 % of the 40 mm bump height
    let (pts, m) = morph_points(&mesh, &bn, &disp, 0.4, Some(tol), 400).unwrap();
    let full = RbfMorph::fit(&bn.iter().map(|&i| mesh.points[i]).collect::<Vec<_>>(), &disp, 0.4, 2).unwrap();
    let mut berr = 0.0f64;
    for (k, &i) in bn.iter().enumerate() {
        let d = m.eval(mesh.points[i]);
        berr = berr.max(((d[0] - disp[k][0]).powi(2) + (d[1] - disp[k][1]).powi(2)).sqrt());
    }
    let q = quality(&mesh, &pts);
    println!(
        "bump: {} of {} centres (full fit {}), boundary error {berr:.2e}, quality {q:?}",
        m.centres.len(),
        bn.len(),
        full.centres.len()
    );
    assert!(berr <= tol * 1.0001);
    assert!(m.centres.len() < bn.len());
    assert!(q.acceptable(3.0, 45.0), "{q:?}");
    let (m2, map) = rebuild(&mesh, &pts).unwrap();
    assert_eq!(m2.n_cells(), mesh.n_cells());
    assert_eq!(m2.patches.len(), mesh.patches.len());
    for (p, p0) in m2.patches.iter().zip(&mesh.patches) {
        assert_eq!((p.name.as_str(), p.size), (p0.name.as_str(), p0.size));
    }
    assert!(map.iter().enumerate().all(|(i, &j)| i == j), "2D rebuild must keep the face order");
    let vol: f64 = m2.volume();
    let v0: f64 = mesh.volume();
    let bump_area = 0.04 * 0.4 / 2.0 * 0.1; // ∫ 0.04 sin² over 0.4 m, times the depth
    // the wall is piecewise linear between the coarse nodes: the swept area matches to a few percent
    assert!((v0 - vol - bump_area).abs() < 0.15 * bump_area, "volume change {} vs {}", v0 - vol, bump_area);
    // ---------------------------------------------------------------- 3D
    let g = graded(4, 1.0, 1.0);
    let mesh3 = structured_3d(&g, &g, &g, false).build(&|_c: V3, _n: V3| "wall".into(), &[]).unwrap();
    let bn3 = boundary_nodes(&mesh3);
    let (a, b) = (15f64.to_radians(), 10f64.to_radians());
    let rz = [[a.cos(), -a.sin(), 0.0], [a.sin(), a.cos(), 0.0], [0.0, 0.0, 1.0]];
    let rx = [[1.0, 0.0, 0.0], [0.0, b.cos(), -b.sin()], [0.0, b.sin(), b.cos()]];
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| rz[i][k] * rx[k][j]).sum();
        }
    }
    let disp3: Vec<V3> = bn3.iter().map(|&i| affine(r, [0.1, 0.2, -0.1], mesh3.points[i])).collect();
    let (pts3, m3) = morph_points(&mesh3, &bn3, &disp3, 0.6, Some(1e-12), 400).unwrap();
    let mut err = 0.0f64;
    for (i, p) in pts3.iter().enumerate() {
        let ex = affine(r, [0.1, 0.2, -0.1], mesh3.points[i]);
        for k in 0..3 {
            err = err.max((p[k] - mesh3.points[i][k] - ex[k]).abs());
        }
    }
    let q3 = quality(&mesh3, &pts3);
    println!("3D rigid: {} centres, error {err:.2e}, {q3:?}", m3.centres.len());
    assert!(err < 1e-12);
    assert!((q3.min_volume_ratio - 1.0).abs() < 1e-10 && (q3.max_volume_ratio - 1.0).abs() < 1e-10);
    let (m3b, _) = rebuild(&mesh3, &pts3).unwrap();
    assert_abs_below(m3b.volume(), 1.0, 1e-10, "m3b.volume()");
}
