//! `pde_field_2d` discretization and weak-form options, on the two examples that use them.
//!
//! * `pde_sipg_plate_laplace` (scheme "SIPG discontinuous Galerkin", broken P2, η = 3): steel plate 0.4 m × 0.2 m,
//!   k = 15 W/(m·K), three edges at 300 K, top edge 300 + 50 sin(πx/0.4) K. Separation of variables (Incropera et
//!   al. 2007, §4.2): T(0.2, 0.1) = 300 + 50 sinh(π/4)/sinh(π/2) = 318.8735 K; heat inflow through the top
//!   100 k coth(π/2) = 1635.497 W per metre of depth. Independent implementation of the same SIPG scheme on
//!   this plate: P2, h = 0.02 m: centre error 2e-4 K, top flux 7e-5 relative; P1 errors 0.044 K (h = 0.02 m) and
//!   0.0088 K (h = 0.01 m), observed order 2.3. Tolerances: 0.01 K and 0.2 %; the SIPG boundary fluxes are locally
//!   conservative, so the four inflows sum to zero to round-off (bound 1e-9 relative), and the continuous-Galerkin
//!   solution on the same mesh agrees within 0.01 K. P1 halving h must reduce the centre error by more than 3
//!   (design order 2: factor 4).
//! * `pde_weak_form_anisotropic` (physics "Weak form (expression)", `7*ux*vx + 0.7*uy*vy`, P2, h = 0.01 m):
//!   T(0.2, 0.05) = 313.3306 K with λ = (π/L)√(k_x/k_y) = 24.836 1/m, bottom inflow −k_y ΔT λ/sinh(λH) · 2L/π =
//!   −37.199 W. Tolerances 0.01 K and 0.5 % (P2 error at this h is ~1e-5 K; the bottom corners carry zero flux, so
//!   the nodal fluxes are not biased there).
//! * The weak form `15*dot(grad(u), grad(v))` on the plate must reproduce the coefficient form (Heat conduction,
//!   c = 15) to 1e-9 K (same discrete system), and the model check must reject a nonlinear form (`u*u*v`) and an
//!   unknown coefficient name, and the SIPG scheme in a Transient study.

use crate::common::assert_abs_below;
use crate::common::run_case;
use omp::model::{StudyKind, Value};
use omp::run::CaseResult;
use std::sync::atomic::AtomicBool;

fn example(id: &str) -> omp::model::Project {
    let d = omp::demos::demos().into_iter().find(|d| d.id == id).unwrap_or_else(|| panic!("example {id}"));
    (d.build)()
}

fn set(p: &mut omp::model::Project, comp: &str, kv: &[(&str, Value)]) {
    let c = p.components.iter_mut().find(|c| c.name == comp).expect("component");
    for (k, v) in kv {
        c.params.insert((*k).into(), v.clone());
    }
}

fn run(p: &omp::model::Project) -> CaseResult {
    let r = run_case(p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{:?}\n{}", r.error, r.log.join("\n"));
    r
}

fn metric(r: &CaseResult, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.1 == name)
        .map(|m| m.2)
        .unwrap_or_else(|| panic!("metric '{name}' missing: {:?}", r.metrics.iter().map(|m| &m.1).collect::<Vec<_>>()))
}

#[test]
fn pde_field2d_sipg_and_weak_form() {
    // ---- SIPG example
    let t_exact = 300.0 + 50.0 * (std::f64::consts::FRAC_PI_4).sinh() / (std::f64::consts::FRAC_PI_2).sinh();
    let q_top = 100.0 * 15.0 / (std::f64::consts::FRAC_PI_2).tanh();
    let sipg = example("pde_sipg_plate_laplace");
    let r = run(&sipg);
    let t = metric(&r, "T probe");
    let q = metric(&r, "heat inflow top");
    let sum: f64 = ["left", "right", "bottom", "top"].iter().map(|g| metric(&r, &format!("heat inflow {g}"))).sum();
    let bal = metric(&r, "balance error (relative)");
    println!(
        "SIPG P2: T = {t:.5} K (exact {t_exact:.5}), top inflow {q:.3} W (exact {q_top:.3}), Σ inflow {sum:.3e} W, balance {bal:.2e}"
    );
    assert_abs_below(t, t_exact, 0.01, "SIPG T probe");
    assert_abs_below(q / q_top, 1.0, 2e-3, &format!("SIPG top inflow {q}"));
    assert!(sum.abs() < 1e-9 * q_top && bal < 1e-9, "SIPG conservation: Σ {sum}, balance {bal}");
    assert_eq!(metric(&r, "DOFs") as usize, 20 * 10 * 2 * 6, "broken P2 unknowns");
    assert!(
        r.pde_fields.first().is_some_and(|f| f.nodes.len() == 2400 && f.frames[0].values.len() == 2400),
        "dG display field"
    );

    let mut cg = sipg.clone();
    set(&mut cg, "Plate", &[("scheme", Value::Choice("Continuous Galerkin".into()))]);
    let t_cg = metric(&run(&cg), "T probe");
    assert_abs_below(t_cg, t, 0.01, "CG vs SIPG");

    // P1 convergence of the SIPG scheme
    let mut err = Vec::new();
    for h in [0.02, 0.01] {
        let mut p1 = sipg.clone();
        set(&mut p1, "Plate", &[("element", Value::Choice("P1 (Tri3)".into())), ("h", Value::Num(h))]);
        err.push((metric(&run(&p1), "T probe") - t_exact).abs());
    }
    println!(
        "SIPG P1 centre errors {:.3e} (h = 0.02 m), {:.3e} (h = 0.01 m): ratio {:.2}",
        err[0],
        err[1],
        err[0] / err[1]
    );
    assert!(err[0] / err[1] > 3.0, "SIPG P1 convergence {err:?}");

    // ---- weak-form example
    let lam = std::f64::consts::PI / 0.4 * 10f64.sqrt();
    let t_w = 300.0 + 50.0 * (lam * 0.05).sinh() / (lam * 0.1).sinh();
    let q_bot = -0.7 * 50.0 * lam / (lam * 0.1).sinh() * 0.8 / std::f64::consts::PI;
    let r = run(&example("pde_weak_form_anisotropic"));
    let u = metric(&r, "u probe");
    let qb = metric(&r, "inflow bottom");
    println!("weak form: T = {u:.5} K (exact {t_w:.5}), bottom inflow {qb:.4} W (exact {q_bot:.4})");
    assert_abs_below(u, t_w, 0.01, "weak-form probe");
    assert_abs_below(qb / q_bot, 1.0, 5e-3, &format!("weak-form bottom inflow {qb}"));

    // weak form = coefficient form on the same mesh
    let mut w = cg.clone();
    set(
        &mut w,
        "Plate",
        &[
            ("physics", Value::Choice("Weak form (expression)".into())),
            ("weak_form", Value::Text("15*dot(grad(u), grad(v))".into())),
        ],
    );
    let u_w = metric(&run(&w), "u probe");
    assert_abs_below(u_w, t_cg, 1e-9, "weak form vs coefficient form");

    // model check
    for (form, what) in [("u*u*v", "nonlinear"), ("k*dot(grad(u), grad(v))", "unknown name")] {
        let mut bad = w.clone();
        set(&mut bad, "Plate", &[("weak_form", Value::Text(form.into()))]);
        let issues = omp::validate::validate(&bad);
        assert!(issues.iter().any(|i| i.error), "{what}: '{form}' passed the model check");
        assert!(run_case(&bad, 0, &AtomicBool::new(false), &mut |_| {}).error.is_some(), "{what}: '{form}' ran");
    }
    let mut tr = sipg.clone();
    tr.study.kind = StudyKind::Transient;
    assert!(
        omp::validate::validate(&tr).iter().any(|i| i.error && i.msg.contains("SIPG")),
        "SIPG in a Transient study"
    );
}
