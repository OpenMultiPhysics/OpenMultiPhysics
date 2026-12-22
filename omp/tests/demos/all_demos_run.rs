//! all demos run.

use crate::common::*;

#[test]
fn all_demos_run() {
    let mut skipped_slow = 0usize;
    let mut skipped_cfd = 0usize;
    for d in demos() {
        let p = (d.build)();
        if env_flag("OMP_SKIP_SLOW") && (d.topic == "Vehicle" || d.topic.starts_with("Acoustics")) {
            skipped_slow += 1;
            continue;
        }
        // CFD examples need `omp-lbm` and a compute device (GPU) and run for minutes: opt in with OMP_RUN_CFD=1
        if (d.id.starts_with("cfd_") || p.components.iter().any(|c| c.kind == "cfd_domain"))
            && !env_flag("OMP_RUN_CFD")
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
            assert!(r.time.iter().all(|v| v.is_finite()), "{}: time vector not finite", d.name);
            for (comp, name, val, _) in &r.metrics {
                assert!(val.is_finite(), "{}: metric {comp}:{name} not finite", d.name);
            }
            for cv in &r.curves {
                assert!(cv.x.iter().all(|v| v.is_finite()), "{}: curve {}:{} x not finite", d.name, cv.comp, cv.name);
                assert!(cv.y.iter().all(|v| v.is_finite()), "{}: curve {}:{} y not finite", d.name, cv.comp, cv.name);
            }
            for sp in &r.spectra {
                assert!(
                    sp.freq.iter().all(|v| v.is_finite()),
                    "{}: spectrum {}:{} freq not finite",
                    d.name,
                    sp.comp,
                    sp.name
                );
                assert!(
                    sp.data.iter().all(|v| v.is_finite()),
                    "{}: spectrum {}:{} data not finite",
                    d.name,
                    sp.comp,
                    sp.name
                );
            }
            for (mi, m) in r.modes.iter().enumerate() {
                assert!(m.freq.is_finite(), "{}: mode {mi} freq not finite", d.name);
                assert!(m.damping.is_finite(), "{}: mode {mi} damping not finite", d.name);
                assert!(m.eff_mass.iter().all(|v| v.is_finite()), "{}: mode {mi} eff_mass not finite", d.name);
                for fr in &m.frames {
                    assert!(
                        fr.bodies.iter().flatten().all(|v| v.is_finite()),
                        "{}: mode {mi} body pose not finite",
                        d.name
                    );
                    assert!(
                        fr.nodes.iter().flatten().all(|v| v.is_finite()),
                        "{}: mode {mi} node displacement not finite",
                        d.name
                    );
                }
            }
            for (k, ch) in r.channels.iter().enumerate() {
                assert!(r.data[k].iter().all(|v| v.is_finite()), "{}: {}:{} not finite", d.name, ch.comp, ch.name);
            }
            assert!(
                energy_efficiency_violation(&r).is_none(),
                "{}: energy efficiency violation: {:?}",
                d.name,
                energy_efficiency_violation(&r)
            );
        }
    }
    if skipped_slow > 0 || skipped_cfd > 0 {
        // recorded like every other skip (stderr line and OMP_SKIP_LOG), so a run shows what it left out
        skip_note(&format!(
            "{skipped_slow} slow Vehicle/Acoustics demos (OMP_SKIP_SLOW), {skipped_cfd} GPU CFD demos (set OMP_RUN_CFD=1 to run)"
        ));
    }
}
