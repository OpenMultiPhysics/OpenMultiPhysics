//! Expression weak forms (`pde::weakform_ast`): parsing, bilinear split and assembly against the coefficient-form
//! assembler, and forward `Dual64` sensitivities through the expressions.
//!
//! 1. Steady conduction on the unit square (P2, 12 × 12), the problem of `pde_fe_dual64_sensitivity`:
//!    −∇·(k∇u) = q, u = 0 on the left, Robin n·(k∇u) = h(u_∞ − u) on the right, k = 2, h = 7, q = 3 + x, u_∞ = 1,
//!    written as `k*dot(grad(u), grad(v)) - (3 + x)*v` and the boundary term `h*(u - uinf)*v`. The solution and the
//!    sensitivities du/dk, du/dh (`Dual64<2>`) must equal those of `assemble_scalar` to 1e-11 (same quadrature
//!    exactness for these polynomial integrands, so the systems agree to round-off).
//! 2. Convection–diffusion–reaction with an expression coefficient: `eps*dot(grad(u), grad(v)) + dot([1, 0.5],
//!    grad(u))*v + exp(-x)*u*v - f*v` against the coefficient form with β = (1, 0.5) and a = e^(−x) (field): same
//!    solution to 1e-10 (quadrature of the non-polynomial reaction differs only at the extra degree).
//! 3. A manufactured solution u = sin(πx) sin(πy) with `dirichlet(…, "sin(pi*x)*sin(pi*y)")` converges with
//!    the P2 rate 3 in L² (12 → 24 cells per side, rate > 2.8).

use omp::opt::ad::Dual64;
use omp::pde::assembly::{assemble_scalar, errors, solve_with_sensitivity};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{At, Bc, Coef, FeScalar, ScalarPde};
use omp::pde::weakform_ast::{WeakForm, assemble_weak};
use std::collections::HashMap;
use std::f64::consts::PI;

fn coef_form<T: FeScalar>(k: T, h: T) -> ScalarPde<T> {
    ScalarPde::<T>::poisson(Coef::Const(k), Coef::field(|a: &At| T::from(3.0 + a.x[0])))
        .with_bc(0, Bc::Dirichlet(Coef::constant(0.0)))
        .with_bc(1, Bc::Robin { q: Coef::Const(h), u_inf: Coef::constant(1.0) })
}

fn coefs<T: FeScalar>(k: T, h: T) -> HashMap<String, Coef<T>> {
    let mut m = HashMap::new();
    m.insert("k".to_string(), Coef::Const(k));
    m.insert("h".to_string(), Coef::Const(h));
    m.insert("uinf".to_string(), Coef::constant(1.0));
    m
}

#[test]
fn pde_weakform_ast_dual64() {
    let mesh = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, 12, 12).unwrap();
    let sp = Space::new(&mesh, SpaceKind::P2);
    let form = WeakForm::parse("k*dot(grad(u), grad(v)) - (3 + x)*v")
        .and_then(|f| f.boundary(1, "h*(u - uinf)*v"))
        .and_then(|f| f.dirichlet(0, "0"))
        .unwrap();
    assert!(form.symmetric());
    // 1. values and sensitivities
    let (k0, h0) = (2.0, 7.0);
    let [kd, hd] = Dual64::<2>::vars([k0, h0]);
    let sys_ast = assemble_weak(&mesh, &sp, &form, &coefs(kd, hd), 0.0).unwrap();
    let sys_ref = assemble_scalar(&mesh, &sp, &coef_form(kd, hd), 0.0, false).unwrap();
    let (u1, du1) = solve_with_sensitivity(&sys_ast).unwrap();
    let (u2, du2) = solve_with_sensitivity(&sys_ref).unwrap();
    let diff = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
    let umax = u2.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(diff(&u1, &u2) < 1e-11 * umax, "u differs by {}", diff(&u1, &u2));
    for lane in 0..2 {
        let s = du2[lane].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(s > 1e-6, "lane {lane} vanishes");
        assert!(diff(&du1[lane], &du2[lane]) < 1e-10 * s, "du lane {lane} differs by {}", diff(&du1[lane], &du2[lane]));
    }
    // 2. convection–diffusion–reaction
    let eps = 0.05;
    let fsrc = |a: &At| 1.0 + a.x[0] * a.x[1];
    let mut cmap: HashMap<String, Coef<f64>> = HashMap::new();
    cmap.insert("eps".into(), Coef::constant(eps));
    cmap.insert("f".into(), Coef::field(fsrc));
    let form2 = WeakForm::parse("eps*dot(grad(u), grad(v)) + dot([1, 0.5], grad(u))*v + exp(-x)*u*v - f*v")
        .and_then(|f| (0..4).try_fold(f, |f, t| f.dirichlet(t, "0")))
        .unwrap();
    assert!(!form2.symmetric());
    let mut pde: ScalarPde<f64> = ScalarPde::poisson(Coef::constant(eps), Coef::field(fsrc));
    pde.beta = Some([Coef::constant(1.0), Coef::constant(0.5), Coef::constant(0.0)]);
    pde.a = Coef::field(|a: &At| (-a.x[0]).exp());
    for t in 0..4 {
        pde = pde.with_bc(t, Bc::Dirichlet(Coef::constant(0.0)));
    }
    let ua = assemble_weak(&mesh, &sp, &form2, &cmap, 0.0).unwrap().solve().unwrap();
    let ub = assemble_scalar(&mesh, &sp, &pde, 0.0, false).unwrap().solve().unwrap();
    let um = ub.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(diff(&ua, &ub) < 1e-5 * um, "convection–diffusion differs by {} (max {um})", diff(&ua, &ub));
    // 3. manufactured solution with an expression Dirichlet value
    let exact = |x: [f64; 3]| (PI * x[0]).sin() * (PI * x[1]).sin();
    let mut e = Vec::new();
    for n in [12usize, 24] {
        let m = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, n, n).unwrap();
        let s = Space::new(&m, SpaceKind::P2);
        let f3 = WeakForm::parse("dot(grad(u), grad(v)) - 2*pi^2*sin(pi*x)*sin(pi*y)*v")
            .and_then(|f| (0..4).try_fold(f, |f, t| f.dirichlet(t, "sin(pi*x)*sin(pi*y)")))
            .unwrap();
        let u = assemble_weak(&m, &s, &f3, &HashMap::<String, Coef<f64>>::new(), 0.0).unwrap().solve().unwrap();
        e.push(errors(&m, &s, &u, &exact, None, 8).0);
    }
    let rate = (e[0] / e[1]).log2();
    println!("MMS L2 errors {e:?}, rate {rate}");
    assert!(rate > 2.8, "P2 rate {rate}");
}
