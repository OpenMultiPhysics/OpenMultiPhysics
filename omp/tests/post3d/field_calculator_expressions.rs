//! Field calculator: operator precedence, gradient / divergence / curl of linear fields (exact on
//! tet meshes), invariants, Q and lambda-2 from `grad(u)`, component access, the Laplacian of a
//! quadratic on a grid, and error messages.
//!
//! Reference fields: s = 1 + 2x - 3y + z/2, u = (-3y + z, 3x, 2z):
//! grad s = (2, -3, 1/2), div u = 2, curl u = (0, 1, 6), G = grad u = [[0,-3,1],[3,0,0],[0,0,2]],
//! Q = -tr(G^2)/2 = 7 and lambda2 in (-9.4, -8.9) (S^2 + Omega^2 = [[-9,0,1],[0,-9,1.5],[1,1.5,4]]:
//! two eigenvalues near -9 split by the coupling to the third, one near 4).

use crate::util::*;
use omp::post3d::TetMesh;
use omp::post3d::field_calc::{Field, FieldSet, evaluate, stats};
use omp::post3d::grid::Grid3;

fn set(m: &TetMesh) -> FieldSet<'_> {
    let mut s = FieldSet::new(m);
    s.add_scalar("s", nodal(m, |p| 1.0 + 2.0 * p[0] - 3.0 * p[1] + 0.5 * p[2])).unwrap();
    s.add_vector("u", m.nodes.iter().map(|p| [-3.0 * p[1] + p[2], 3.0 * p[0], 2.0 * p[2]]).collect()).unwrap();
    s.add_tensor(
        "sig",
        m.nodes
            .iter()
            .map(|p| {
                let sx = 1e8 * (1.0 + p[0]);
                [sx, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            })
            .collect(),
    )
    .unwrap();
    s
}

fn scalar(r: Field) -> Vec<f64> {
    match r {
        Field::S(v) => v,
        other => panic!("expected a scalar, got {}", other.kind()),
    }
}

fn all_close(v: &[f64], want: f64, tol: f64) -> bool {
    v.iter().all(|x| (x - want).abs() <= tol * want.abs().max(1.0))
}

#[test]
fn precedence_and_operators() {
    let m = mesh_a();
    let s = set(&m);
    for (expr, want) in [
        ("2+3*4^2/8-1", 7.0),
        ("-2^2", -4.0),
        ("2^3^2", 512.0),
        ("(1+2)*3", 9.0),
        ("max(1, 4) - min(3, 2)", 2.0),
        ("if(gt(2,1), 10, 20)", 10.0),
        ("atan2(1,1)*4/pi", 1.0),
        ("1e-3*2000", 2.0),
    ] {
        let v = scalar(evaluate(expr, &s).unwrap());
        assert!(all_close(&v, want, 1e-12), "{expr} = {} (want {want})", v[0]);
    }
    let x = scalar(evaluate("x + 2*y - z", &s).unwrap());
    for (i, p) in m.nodes.iter().enumerate() {
        assert!((x[i] - (p[0] + 2.0 * p[1] - p[2])).abs() < 1e-14);
    }
    // component access
    let ux = scalar(evaluate("u.x", &s).unwrap());
    assert!((ux[3] - (-3.0 * m.nodes[3][1] + m.nodes[3][2])).abs() < 1e-14);
    assert!(all_close(&scalar(evaluate("sig.xx - 1e8*(1+x)", &s).unwrap()), 0.0, 1e-6));
}

#[test]
fn differential_operators_are_exact_for_linear_fields() {
    let m = mesh_a();
    let s = set(&m);
    let g = evaluate("grad(s)", &s).unwrap();
    let Field::V(g) = g else { panic!("grad of a scalar is a vector") };
    assert!(g.iter().all(|v| (v[0] - 2.0).abs() < 1e-10 && (v[1] + 3.0).abs() < 1e-10 && (v[2] - 0.5).abs() < 1e-10));
    assert!(all_close(&scalar(evaluate("mag(grad(s))^2", &s).unwrap()), 13.25, 1e-10));
    assert!(all_close(&scalar(evaluate("div(u)", &s).unwrap()), 2.0, 1e-10));
    let Field::V(c) = evaluate("curl(u)", &s).unwrap() else { panic!("curl is a vector") };
    assert!(c.iter().all(|v| v[0].abs() < 1e-10 && (v[1] - 1.0).abs() < 1e-10 && (v[2] - 6.0).abs() < 1e-10));
    assert!(all_close(&scalar(evaluate("mag(curl(u)) - sqrt(37)", &s).unwrap()), 0.0, 1e-10));
    assert!(all_close(&scalar(evaluate("dot(grad(s), u) - (2*u.x - 3*u.y + 0.5*u.z)", &s).unwrap()), 0.0, 1e-9));
    // T*V: (grad u) u
    let lhs = scalar(evaluate("(grad(u)*u).z", &s).unwrap());
    let rhs = scalar(evaluate("2*u.z", &s).unwrap());
    assert!(lhs.iter().zip(&rhs).all(|(a, b)| (a - b).abs() < 1e-9));
    // cross product, divergence of a curl is zero
    assert!(all_close(&scalar(evaluate("mag(cross(u, u))", &s).unwrap()), 0.0, 1e-12));
}

#[test]
fn invariants_q_and_lambda2() {
    let m = mesh_a();
    let s = set(&m);
    assert!(all_close(&scalar(evaluate("qcrit(grad(u))", &s).unwrap()), 7.0, 1e-9));
    let l2 = scalar(evaluate("lambda2(grad(u))", &s).unwrap());
    assert!(l2.iter().all(|l| *l > -9.4 && *l < -8.9), "lambda2 {}", l2[0]);
    // the returned value is an eigenvalue of M = S^2 + Omega^2: det(M - l I) = 0
    let mm = [[-9.0, 0.0, 1.0], [0.0, -9.0, 1.5], [1.0, 1.5, 4.0]];
    let l = l2[0];
    let a =
        [[mm[0][0] - l, mm[0][1], mm[0][2]], [mm[1][0], mm[1][1] - l, mm[1][2]], [mm[2][0], mm[2][1], mm[2][2] - l]];
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    assert!(det.abs() < 1e-8, "det {det}");
    // uniaxial stress: von Mises = principal = |sigma|, I2 = I3 = 0
    let sx = scalar(evaluate("sig.xx", &s).unwrap());
    let vm = scalar(evaluate("vonmises(sig)", &s).unwrap());
    let e1 = scalar(evaluate("eig1(sig)", &s).unwrap());
    let e3 = scalar(evaluate("eig3(sig)", &s).unwrap());
    for i in 0..sx.len() {
        assert!(
            (vm[i] - sx[i]).abs() < 1e-6 * sx[i] && (e1[i] - sx[i]).abs() < 1e-6 * sx[i] && e3[i].abs() < 1e-6 * sx[i]
        );
    }
    assert!(all_close(&scalar(evaluate("i2(sig)", &s).unwrap()), 0.0, 1e-6));
    let st = stats(&evaluate("qcrit(grad(u))", &s).unwrap(), &m.lumped_mass());
    assert!((st.mean - 7.0).abs() < 1e-9 && st.count == m.n_nodes());
}

#[test]
fn laplacian_on_a_grid_and_errors() {
    let g = Grid3::new([9, 7, 8], [0.0; 3], [1.0, 1.0, 1.0]);
    let mut fs = FieldSet::new(&g);
    fs.add_scalar(
        "f",
        (0..g.n_cells())
            .map(|c| {
                let p = g.center(c);
                p[0] * p[0] + p[1] * p[1] + p[2] * p[2]
            })
            .collect(),
    )
    .unwrap();
    assert!(all_close(&scalar(evaluate("laplacian(f)", &fs).unwrap()), 6.0, 1e-9));
    assert!(all_close(&scalar(evaluate("div(grad(f)) - laplacian(f)", &fs).unwrap()), 0.0, 1e-9));

    let m = mesh_a();
    let s = set(&m);
    let msg = |e: &str| evaluate(e, &s).err().unwrap_or_else(|| panic!("'{e}' should fail"));
    assert!(msg("nope + 1").contains("unknown field 'nope'"));
    assert!(msg("u * u").contains("cannot apply"));
    assert!(msg("s + u").contains("cannot apply"));
    assert!(msg("div(s)").contains("div needs"));
    assert!(msg("grad(").len() > 3);
    assert!(msg("sqrt(1, 2)").contains("takes 1"));
    assert!(msg("u.q").contains("components"));
    assert!(msg("1 + ").contains("end of expression"));
    assert!(msg("foo(1)").contains("unknown function"));
    // wrong-size field is rejected when added
    let mut bad = FieldSet::new(&m);
    assert!(bad.add_scalar("a", vec![1.0; 3]).is_err());
}
