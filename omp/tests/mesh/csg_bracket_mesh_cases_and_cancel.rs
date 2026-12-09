//! CSG bracket parametric element-choice sweep (`ChoiceCaseParam`) and early cancellation:
//!
//! 1. **Static equilibrium across Tet4 and Hex8 element formulations**: `csg_bracket` carries a
//!    gravity-free bolt load $\mathbf{F} = (500, 0, -2000)\text{ N}$ reacted at a single clamped
//!    bore (`Support1`). By Newton's first law, the resultant reaction force magnitude is
//!    $$|R| = \sqrt{F_x^2 + F_z^2} = \sqrt{500^2 + 2000^2} = 2061.552813\text{ N}$$
//!    independently of element formulation (`Tetra 4 (corotational)` vs `Hexa 8 (corotational)`).
//!    Both linear static solves close nodal force equilibrium within $< 0.1\%$.
//! 2. **Cancellation**: invoking `run_case` on `csg_bracket` with a pre-set `AtomicBool(true)`
//!    cancel flag terminates promptly with `Some(omp::run::STOPPED)`.

use crate::common::*;
use omp::model::{Case, ChoiceCaseParam};

#[test]
fn csg_bracket_choice_param_tet4_and_hex8_equilibrium() {
    let mut p = demo_id("csg_bracket");
    p.cases.cases = vec![
        Case { name: "Tet4".into(), active: true },
        Case { name: "Hex8".into(), active: true },
    ];
    p.cases.choice_params.push(ChoiceCaseParam {
        name: "elem_type".into(),
        description: "Bracket FE solid element formulation".into(),
        options: vec![
            "Tetra 4 (corotational)".into(),
            "Hexa 8 (corotational)".into(),
        ],
        values: vec![
            "Tetra 4 (corotational)".into(),
            "Hexa 8 (corotational)".into(),
        ],
    });
    let bracket = p
        .components
        .iter_mut()
        .find(|c| c.name == "Bracket")
        .expect("Bracket component in csg_bracket");
    bracket
        .params
        .insert("element".into(), Value::Param("elem_type".into()));

    let exact_reaction = 500.0_f64.hypot(2000.0); // 2061.5528128 N

    let r_tet = run_case(&p, 0, &AtomicBool::new(false), &mut |_| {});
    assert!(
        r_tet.error.is_none(),
        "Case 0 (Tetra 4) failed: {:?}",
        r_tet.error
    );
    let f_tet = last(&r_tet, "Support1", "reaction |F|");
    assert!(
        rel(f_tet, exact_reaction) < 1e-3,
        "Case 0 (Tetra 4) Support1 | reaction |F|: got {f_tet:.6} N vs exact {exact_reaction:.6} N (rel err {:.4}%)",
        rel(f_tet, exact_reaction) * 100.0
    );

    let r_hex = run_case(&p, 1, &AtomicBool::new(false), &mut |_| {});
    assert!(
        r_hex.error.is_none(),
        "Case 1 (Hexa 8) failed: {:?}",
        r_hex.error
    );
    let f_hex = last(&r_hex, "Support1", "reaction |F|");
    assert!(
        rel(f_hex, exact_reaction) < 1e-3,
        "Case 1 (Hexa 8) Support1 | reaction |F|: got {f_hex:.6} N vs exact {exact_reaction:.6} N (rel err {:.4}%)",
        rel(f_hex, exact_reaction) * 100.0
    );

    // Confirm the two cases actually assembled distinct Tet4 and Hex8 discretizations.
    assert_ne!(
        r_tet.n_coords, r_hex.n_coords,
        "Tet4 and Hex8 cases should produce distinct FE DOF counts: both had {:?}",
        r_tet.n_coords
    );
}

#[test]
fn csg_bracket_cancel_stops_promptly() {
    let p = demo_id("csg_bracket");
    let cancel = AtomicBool::new(true);
    let t0 = Instant::now();
    let res = run_case(&p, 0, &cancel, &mut |_| {});
    let elapsed = t0.elapsed().as_secs_f64();

    assert_eq!(
        res.error.as_deref(),
        Some(omp::run::STOPPED),
        "expected STOPPED error on pre-cancelled run, got {:?}",
        res.error
    );
    assert!(
        elapsed < 1.0,
        "pre-cancelled csg_bracket should return promptly, took {elapsed:.3} s"
    );
}
