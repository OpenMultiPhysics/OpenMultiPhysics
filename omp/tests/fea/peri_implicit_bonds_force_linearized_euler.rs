//! Implicit bond-based peridynamics (ChMatterPeriBBimplicit) runs on the linearized Euler integrator whatever the study
//! asks for. Its compliant bond constraints assume one linear solve per step with c = 1/h (the formulas of a compliant
//! NSC contact); the Newton integrators (Euler implicit, HHT, Newmark) iterate on multiplier increments and leave the
//! bonds rigid at convergence, which gave a wrong response (HHT: off by about 7.7e6).
//!
//! `needs_linearized_euler` is the rule the run and the model check apply: it must name the bond-based implicit
//! material for the `peri_implicit` example with HHT selected, and stay silent for the explicit bond-based example
//! (`peri_elastic`), which has no such constraint. The example itself, with its own integrator, runs: that run is
//! checked against the free-fall velocity of the sphere before it reaches the slab (2e-3, the tolerance of the example's
//! own expected-value table) and for zero broken bonds.

use crate::common::*;
use omp::assemble::needs_linearized_euler;

#[test]
fn peri_implicit_bonds_force_linearized_euler() {
    for integrator in [Integrator::Hht, Integrator::Newmark, Integrator::EulerImplicit] {
        let mut p = demo_id("peri_implicit");
        p.study.integrator = integrator;
        let why = needs_linearized_euler(&p);
        assert!(why.map(|w| w.contains("peridynamic")).unwrap_or(false), "peri_implicit with {integrator:?}: {why:?}");
        let mut q = demo_id("peri_elastic");
        q.study.integrator = integrator;
        if integrator == Integrator::EulerImplicit {
            assert!(
                needs_linearized_euler(&q).map(|w| w.contains("peridynamic")).unwrap_or(false),
                "peri_elastic with EulerImplicit should trigger matrix-free peridynamics guard: {:?}",
                needs_linearized_euler(&q)
            );
        } else {
            assert!(
                needs_linearized_euler(&q).is_none(),
                "peri_elastic with {integrator:?}: {:?}",
                needs_linearized_euler(&q)
            );
        }
    }
    // The run itself: the Newton integrators leave the compliant bonds rigid, which gave a wrong response (HHT: off by
    // about 7.7e6), so the example must give the free-fall response whatever integrator the study selects. Before the
    // sphere reaches the slab (t = 0.08 s) no bond is loaded and the sphere falls freely: v_z(t) = v0 - g t exactly
    // for the linearized Euler step (constant acceleration), with v0 = -8.0 m/s launch speed of the example.
    for integrator in [Integrator::Hht, Integrator::Newmark] {
        let mut p = demo_id("peri_implicit");
        p.study.integrator = integrator;
        p.study.t_end = p.study.t_end.min(0.02);
        let r = run(&p, 0);
        assert!(
            r.data.iter().flatten().count() > 0 && r.time.len() > 1,
            "the implicit peridynamic example gave no output with {integrator:?}"
        );
        assert!(
            r.data.iter().flatten().all(|v| v.is_finite()),
            "the implicit peridynamic example gives non-finite results with {integrator:?}"
        );
        let t_end = *r.time.last().unwrap();
        let vz = last(&r, "Sphere", "velocity z");
        let vz_exact = -8.0 + p.study.gravity[2] * t_end;
        measure(&format!("sphere_vz_{integrator:?}"), vz, vz_exact);
        let broken = last(&r, "Slab", "broken bonds");
        assert_abs_below(broken, 0.0, 1e-9, &format!("{integrator:?}: bonds broke before the sphere reached the slab"));
        assert_rel_below(vz, vz_exact, 2e-3, &format!("{integrator:?}: sphere v_z({t_end}) vs free fall"));
    }
}
