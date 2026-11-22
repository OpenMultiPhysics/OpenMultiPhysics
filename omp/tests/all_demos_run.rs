//! all demos run.

mod common;
use common::*;

#[test]
fn all_demos_run() {
    for d in demos() {
        let p = (d.build)();
        if std::env::var("OMP_SKIP_SLOW").is_ok() && (d.topic == "Vehicle" || d.topic.starts_with("Acoustics")) {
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
                _ => assert!(r.time.len() >= 2, "{}", d.name),
            }
            for (k, ch) in r.channels.iter().enumerate() {
                assert!(r.data[k].iter().all(|v| v.is_finite()), "{}: {}:{} not finite", d.name, ch.comp, ch.name);
            }
        }
    }
}
