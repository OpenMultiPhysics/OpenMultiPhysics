//! Coupling sub-steps of an injector spraying into an engine cylinder (example hyd_injector_cylinder with a 0.1 ms
//! pilot and a 50 µs study step): the pilot spans only two study steps, so with one exchange per step the needle lift
//! is sampled twice and the injected mass is badly under-resolved; N coupling sub-steps sample it N times per step.
//!
//! The line is quasi-steady, so the nozzle flow is algebraic in the lift and the injected mass is a quadrature of
//! ṁ(x(t)) with the end point of every substep. For the pilot (30 µs ramps to 60 µm, 40 µs plateau, aligned with the
//! study steps) a Python quadrature of A_eff(x(t)) gives the errors −41 %, −3.2 %, −0.18 % and −0.01 % at
//! N = 1, 4, 16 and 64 (second order: the pulse is symmetric). The reference is N = 256. Tolerances: N = 4 below
//! 6 %, N = 16 below 0.5 %, N = 64 below 0.1 % (the back pressure varies a little over the pilot), and the error
//! falls by more than 4 per factor 4 in N.
//! Mass balance for every N: the cylinder is closed after IVC (24.4 ms), its mass gain from 35 ms to the end equals
//! the injected mass within 0.5 % (the cylinder gets the mean rate of every study step).
//! Needs Cantera (nDodecane_Reitz.yaml species).

use crate::common::*;

fn pilot(n_couple: i64) -> (f64, f64) {
    let mut p = demo_id("hyd_injector_cylinder");
    let inj = p.components.iter_mut().find(|c| c.name == "Injector").expect("Injector");
    inj.params.insert(
        "lift".into(),
        f(FnSpec::Table {
            pts: vec![[0.0, 0.0], [0.039, 0.0], [0.03903, 60.0], [0.03907, 60.0], [0.0391, 0.0], [1.0, 0.0]],
        }),
    );
    inj.params.insert("n_couple".into(), i(n_couple));
    p.study.dt = 5e-5;
    p.study.out_dt = 1e-4;
    p.study.t_end = 0.042;
    let r = run(&p, 0);
    let a = r.time.iter().position(|&t| t >= 0.035).unwrap();
    let m_cyl = channel(&r, "Cylinder", "mass");
    let injected = channel(&r, "Injector", "injected mass");
    let b = injected.len() - 1;
    let mi = injected[b] - injected[a];
    let dm = (m_cyl[b] - m_cyl[a]) * 1e6;
    assert!(mi > 0.0, "N = {n_couple}: no pilot injected");
    assert!(rel(dm, mi) < 0.005, "N = {n_couple}: cylinder mass gain {dm} mg vs injected {mi} mg");
    (mi, dm)
}

#[test]
fn injector_pilot_substeps() {
    let (m_ref, _) = pilot(256);
    let err: Vec<f64> = [1, 4, 16, 64].iter().map(|&n| (pilot(n).0 - m_ref).abs() / m_ref).collect();
    assert!(err[0] > 0.2, "one exchange per step should under-resolve the pilot (error {})", err[0]);
    assert!(err[1] < 0.06, "N = 4: error {}", err[1]);
    assert!(err[2] < 0.005, "N = 16: error {}", err[2]);
    assert!(err[3] < 0.001, "N = 64: error {}", err[3]);
    for k in 0..2 {
        assert!(err[k] > 4.0 * err[k + 1], "convergence in N: errors {err:?}");
    }
}
