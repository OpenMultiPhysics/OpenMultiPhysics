//! all demos run.

use crate::common::*;

#[test]
fn all_demos_run() {
    let mut skipped_slow = 0usize;
    let mut skipped_cfd = 0usize;
    for d in demos() {
        let p = (d.build)();
        if std::env::var("OMP_SKIP_SLOW").is_ok() && (d.topic == "Vehicle" || d.topic.starts_with("Acoustics")) {
            skipped_slow += 1;
            continue;
        }
        // CFD examples need `omp-lbm` and a compute device (GPU) and run for minutes: opt in with OMP_RUN_CFD=1
        if (d.id.starts_with("cfd_") || p.components.iter().any(|c| c.kind == "cfd_domain"))
            && std::env::var("OMP_RUN_CFD").is_err()
        {
            skipped_cfd += 1;
            continue;
        }
        for (i, c) in p.cases.cases.iter().enumerate() {
            if !c.active {
                continue;
            }
            let r = run(&p, i);
            match p.study.kind {
                StudyKind::Modal => assert!(!r.modes.is_empty() || !r.curves.is_empty(), "{}", d.name),
                StudyKind::Frequency => assert!(!r.spectra.is_empty() || !r.curves.is_empty(), "{}", d.name),
                StudyKind::Static => {
                    assert!(!r.time.is_empty() || !r.curves.is_empty() || !r.metrics.is_empty(), "{}", d.name)
                }
                // chemistry property sweeps and static/optimization studies return x-y curves or metrics instead of a time history
                _ => assert!(r.time.len() >= 2 || !r.curves.is_empty() || !r.metrics.is_empty(), "{}", d.name),
            }
            for (comp, name, val, _) in &r.metrics {
                assert!(val.is_finite(), "{}: metric {comp}:{name} not finite", d.name);
            }
            for cv in &r.curves {
                assert!(cv.y.iter().all(|v| v.is_finite()), "{}: curve {}:{} not finite", d.name, cv.comp, cv.name);
            }
            for (k, ch) in r.channels.iter().enumerate() {
                assert!(r.data[k].iter().all(|v| v.is_finite()), "{}: {}:{} not finite", d.name, ch.comp, ch.name);
            }
        }
    }
    if skipped_slow > 0 || skipped_cfd > 0 {
        eprintln!(
            "skipped: {skipped_slow} slow Vehicle/Acoustics demos (OMP_SKIP_SLOW), {skipped_cfd} GPU CFD demos (set OMP_RUN_CFD=1 to run)"
        );
    }
}
