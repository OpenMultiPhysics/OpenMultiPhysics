//! `pde_field_2d` linear solver attribute: the coaxial-cable example (Electrostatics, P2 on an
//! isoparametric annulus, Static) solved with the sparse direct solver, CG + Ruge–Stüben AMG and
//! CG + smoothed-aggregation AMG must give the same potential and electrode charge, CG + Jacobi
//! (GPU auto, here on the CPU below the size threshold) must agree to 1e-7 V, and the
//! aluminium-slab cooling example (Heat conduction, Transient BDF2) solved with CG + RS-AMG must
//! still match the analytic series solution.
//!
//! Expected: Jackson (1999) §1.13: V(0.9 mm) = 0.41446 V, C' = 2π ε₀ ε_r / ln(r_o/r_i) =
//! 105.74 pF/m. The Krylov solves stop at a relative residual of 1e-10, so they agree with the direct
//! solution to about 1e-9 relative (condition number of the P2 stiffness ~1e4 on this mesh).
//! Independent implementation of the same algorithm: RS-AMG-PCG on the P2 Laplacian of the
//! unit square needs 9 iterations at 225, 961 and 3969 DOFs (rtol 1e-10), 6–8 with a BDF2 mass
//! shift; asserted bound 25 iterations. Carslaw & Jaeger (1959) §6.3: slab centre 323.486 K at
//! 10 s and 303.404 K at 20 s, tolerance 0.02 K as in `pde_fe_component_heat_transient`.

use crate::common::assert_abs_below;
use crate::common::run_case;
use omp::model::Value;
use std::sync::atomic::AtomicBool;

fn with_solver(id: &str, comp: &str, solver: &str) -> omp::run::CaseResult {
    let d = omp::demos::demos().into_iter().find(|d| d.id == id).unwrap_or_else(|| panic!("example {id}"));
    let mut p = (d.build)();
    let c = p.components.iter_mut().find(|c| c.name == comp).expect("component");
    c.params.insert("linear_solver".into(), Value::Choice(solver.into()));
    let r = run_case(&p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(r.error.is_none(), "{solver}: {:?}\n{}", r.error, r.log.join("\n"));
    r
}

fn metric(r: &omp::run::CaseResult, name: &str) -> Option<f64> {
    r.metrics.iter().find(|m| m.1 == name).map(|m| m.2)
}

#[test]
fn pde_field2d_linear_solver_choice() {
    let direct = with_solver("pde_coax_electrostatics", "Coax", "Direct (sparse LU)");
    let v_ref = metric(&direct, "V probe").expect("V probe");
    let q_ref = metric(&direct, "charge inner").expect("charge inner");
    assert_abs_below(v_ref, 0.41446, 1e-4, "direct V probe");
    assert!(metric(&direct, "linear solver iterations").is_none());
    for solver in ["CG + RS-AMG", "CG + SA-AMG"] {
        let r = with_solver("pde_coax_electrostatics", "Coax", solver);
        let v = metric(&r, "V probe").unwrap();
        let q = metric(&r, "charge inner").unwrap();
        let its = metric(&r, "linear solver iterations").unwrap_or(0.0);
        println!("{solver}: V = {v:.9} V (direct {v_ref:.9}), Q = {q:.6e} C (direct {q_ref:.6e}), {its} iterations");
        assert_abs_below(v, v_ref, 1e-8, &format!("{solver}: V"));
        assert!(((q - q_ref) / q_ref).abs() < 1e-7, "{solver}: Q {q} vs {q_ref}");
        assert!(its >= 1.0 && its <= 25.0, "{solver}: {its} iterations (bound 25)");
    }
    // Jacobi-CG (GPU auto: this 1.6e4-DOF system stays below the GPU threshold and runs on the CPU)
    let r = with_solver("pde_coax_electrostatics", "Coax", "CG + Jacobi (GPU auto)");
    let v = metric(&r, "V probe").unwrap();
    let its = metric(&r, "linear solver iterations").unwrap_or(0.0);
    println!("CG + Jacobi: V = {v:.9} V, {its} iterations");
    assert_abs_below(v, v_ref, 1e-7, "Jacobi-CG: V");
    assert!(its > 25.0, "Jacobi-CG should need more iterations than AMG-CG ({its})");
    // Auto keeps the direct solver below 150 000 DOFs: identical to the old default
    let auto = with_solver("pde_coax_electrostatics", "Coax", "Auto");
    assert!(metric(&auto, "linear solver iterations").is_none());
    assert_abs_below(metric(&auto, "V probe").unwrap(), v_ref, 1e-12, "V probe (auto solver) vs v_ref");

    let r = with_solver("pde_heat_slab_cooling", "Bar", "CG + RS-AMG");
    let k = r.channels.iter().position(|c| c.comp == "Bar" && c.name == "T probe").expect("T probe");
    for (time, exact) in [(10.0, 323.486), (20.0, 303.404)] {
        let i = r.time.iter().position(|&x| (x - time).abs() < 1e-6).unwrap_or_else(|| panic!("no sample at {time} s"));
        let v = r.data[k][i];
        println!("RS-AMG transient: T centre at {time} s = {v:.4} K (exact {exact})");
        assert_abs_below(v, exact, 0.02, "v vs exact");
    }
    assert!(r.log.iter().any(|l| l.contains("Krylov iterations")), "transient log lacks the iteration count");
}
