//! all demos run.

use crate::common::*;

#[test]
fn all_demos_run() {
    for d in demos() {
        let p = (d.build)();
        if std::env::var("OMP_SKIP_SLOW").is_ok() && (d.topic == "Vehicle" || d.topic.starts_with("Acoustics")) {
            continue;
        }
        // CFD examples need the FluidX3D helper and an OpenCL device (GPU) and run for minutes: opt in with OMP_RUN_CFD=1
        if (d.id.starts_with("cfd_") || p.components.iter().any(|c| c.kind == "cfd_domain")) && std::env::var("OMP_RUN_CFD").is_err() {
            continue;
        }
        for (i, c) in p.cases.cases.iter().enumerate() {
            if !c.active {
                continue;
            }
            let r = run(&p, i);
            match p.study.kind {
                StudyKind::Modal => assert!(!r.modes.is_empty(), "{}", d.name),
                StudyKind::Frequency => assert!(!r.spectra.is_empty(), "{}", d.name),
                // chemistry property sweeps return x-y curves instead of a time history
                _ => assert!(r.time.len() >= 2 || !r.curves.is_empty(), "{}", d.name),
            }
            for cv in &r.curves {
                assert!(cv.y.iter().all(|v| v.is_finite()), "{}: curve {}:{} not finite", d.name, cv.comp, cv.name);
            }
            for (k, ch) in r.channels.iter().enumerate() {
                assert!(r.data[k].iter().all(|v| v.is_finite()), "{}: {}:{} not finite", d.name, ch.comp, ch.name);
            }
        }
    }
}
