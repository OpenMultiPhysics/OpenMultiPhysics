//! The plan that decides how many transient cases of a model with CFD domains run at once follows the compute devices
//! (`CasePlan::with_devices`).
//!
//! A CFD model runs its cases one after the other with no or one device, and at the same time with two (as many as the
//! devices hold lattices: huge devices hold all, tiny ones one each). The user limit stays in charge, and a domain that
//! names its device keeps the old behaviour (nothing to spread). Plain integer arithmetic on a device list given to the
//! plan, no tolerance and no compute device needed.

use crate::common::*;
use omp::run::CasePlan;

#[test]
fn case_plan_spreads_cfd_cases_over_devices() {
    let p = demo_id("cfd_cylinder_2d");
    // no device list or one device: one case after the other, as before
    for devices in [vec![], vec![(0, 16384u64)]] {
        let plan = CasePlan::with_devices(&p, 4, 8, None, &devices);
        assert_eq!(plan.workers, 1, "{devices:?}");
        assert!(plan.cfd_serial && plan.devices.is_empty());
    }
    // two big devices hold the lattices of all cases at once
    let plan = CasePlan::with_devices(&p, 4, 8, None, &[(0, 16384), (1, 16384)]);
    assert_eq!(plan.workers, 4);
    assert_eq!(plan.devices.iter().map(|d| d.0).collect::<Vec<_>>(), vec![0, 1]);
    assert!(!plan.cfd_serial);
    // devices that hold one lattice each: two cases at a time
    let plan = CasePlan::with_devices(&p, 4, 8, None, &[(0, 1), (1, 1)]);
    assert_eq!(plan.workers, 2);
    // the user limit stays in charge
    let plan = CasePlan::with_devices(&p, 4, 8, Some(1), &[(0, 16384), (1, 16384)]);
    assert_eq!(plan.workers, 1);
    assert!(plan.devices.is_empty(), "a case that runs alone keeps the helper's choice of the fastest device");
    // a domain that names its device: nothing to spread
    let mut named = p.clone();
    for c in named.components.iter_mut().filter(|c| c.kind == "cfd_domain") {
        c.params.insert("device".into(), Value::Int(0));
    }
    let plan = CasePlan::with_devices(&named, 4, 8, None, &[(0, 16384), (1, 16384)]);
    assert_eq!(plan.workers, 1);
    assert!(plan.cfd_serial);
}
