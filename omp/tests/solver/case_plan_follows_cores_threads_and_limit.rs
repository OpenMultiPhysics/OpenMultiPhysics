//! The plan that decides how many transient cases run at once follows the cores, the study's thread count and the
//! user limit (`CasePlan`).
//!
//! For a model without CFD, 8 cores: 3 cases get 2 threads each, 20 cases get 8 workers with 1 thread; the user limit 1
//! gives one worker (and the case keeps all cores); a fixed thread count of the study (4) gives cores / threads = 2
//! workers with no change of the count. Plain integer arithmetic, no tolerance.

use crate::common::*;
use omp::run::CasePlan;

#[test]
fn case_plan_follows_cores_threads_and_limit() {
    let mut p = demo_id("spring_mass_cases");
    p.study.threads = 0;
    let plan = CasePlan::new(&p, 3, 8, None);
    assert_eq!((plan.workers, plan.threads), (3, Some(2)));
    assert_eq!(plan.thread_budget(), 2);
    let plan = CasePlan::new(&p, 20, 8, None);
    assert_eq!((plan.workers, plan.threads), (8, Some(1)));
    // the user limit; a case that runs alone keeps all cores
    let plan = CasePlan::new(&p, 3, 8, Some(1));
    assert_eq!((plan.workers, plan.threads), (1, None));
    assert_eq!(plan.thread_budget(), 8);
    // a fixed thread count of the study: cores / threads cases at a time, no change of the count
    p.study.threads = 4;
    let plan = CasePlan::new(&p, 5, 8, None);
    assert_eq!((plan.workers, plan.threads), (2, None));
}
