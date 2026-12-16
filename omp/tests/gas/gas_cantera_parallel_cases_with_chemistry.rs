//! Several Cantera cases at the same time (the application's and `omp-cli`'s `run_cases`) do not crash and give the
//! right chemistry: four constant-volume H2–air ignitions (stoichiometric, 10 bar, T0 = 1100, 1150, 1200, 1250 K as the
//! case parameter [T0], Cantera detailed kinetics, 3 ms) run in parallel. Before the fix every case created its
//! reactor through Cantera's unprotected global factory registry at the same time, which races (heap corruption).
//!
//! Reference: the adiabatic constant-volume (UV) equilibrium of each initial mixture (element-potential equilibrium
//! at the initial internal energy and density, the method of `gas_cv_ignition`), which the burned gas reaches after the
//! ignition (all four ignite well within 3 ms). Tolerance 2 %, as in `gas_cv_ignition` (the run ends at 3 ms and the
//! recombination is still completing); the final temperature rises with T0.

use crate::common::*;
use omp::gas::chem::Chem;
use omp::run::{RunMsg, run_cases};

#[test]
fn parallel_cantera_cases_reach_their_uv_equilibrium() {
    if !crate::require_cantera() {
        return;
    }
    let mut p = demo_id("gas_cv_ignition");
    let t0s = [1100.0, 1150.0, 1200.0, 1250.0];
    for c in p.components.iter_mut() {
        if c.name == "Reactor" {
            c.params.insert("T0".into(), Value::Param("T0".into()));
        }
    }
    p.cases.cases = (0..t0s.len()).map(|i| omp::model::Case { name: format!("T0 {}", t0s[i]), active: true }).collect();
    p.cases.params = vec![omp::model::CaseParam {
        name: "T0".into(),
        unit: "K".into(),
        description: "initial temperature".into(),
        values: t0s.to_vec(),
    }];

    let cases: Vec<usize> = (0..t0s.len()).collect();
    let cancel = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut done: Vec<CaseResult> = vec![];
    std::thread::scope(|s| {
        let (p, cases, cancel) = (&p, &cases, &cancel);
        s.spawn(move || run_cases(p, cases, cancel, &tx, false));
        for m in rx {
            if let RunMsg::Done(r) = m {
                done.push(*r);
            }
        }
    });
    assert_eq!(done.len(), t0s.len(), "every case finishes");
    done.sort_by_key(|r| r.case);

    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let mut chem = Chem::new(mech.clone(), true).unwrap();
    let y0 = mech.fuel_air("H2", "O2:1, N2:3.76", 1.0).unwrap();
    let mix = mech.mix(&y0);
    let mut finals = vec![];
    for (r, t0) in done.iter().zip(t0s) {
        assert!(r.error.is_none(), "case {}: {:?}", r.case, r.error);
        let tf = last(r, "Reactor", "temperature");
        let rho = 1e6 / (mix.r * t0);
        let e0 = mix.e(t0);
        let mut ye = y0.clone();
        chem.equilibrate_uv(t0, rho, &mut ye).unwrap();
        let t_eq = mech.mix(&ye).t_from_e(e0, 2800.0);
        assert!(rel(tf, t_eq) < 0.02, "T0 = {t0} K: final temperature {tf} K vs UV equilibrium {t_eq} K");
        finals.push(tf);
    }
    assert!(finals.windows(2).all(|w| w[1] > w[0]), "final temperature must rise with the initial one: {finals:?}");
}
