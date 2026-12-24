//! Expected values of the example library, enforced.
//!
//! The table `omp::demos::expected::expected()` names, for many examples, a result channel, a statistic of it
//! (final value, extremum, mean over a window, period, crossing time, ...), the analytic or published value and the
//! tolerance. This test runs every listed example case once (entries of one case share the run), evaluates each
//! statistic and fails with the list of every miss. It also fails when an example id, a case, a component or a channel
//! of the table no longer exists, so an example cannot drift away from the value its description states.
//!
//! Entries that need an optional part follow the skip / require helpers of `common`: Cantera (`OMP_REQUIRE_CANTERA=1`
//! turns a missing library into a failure), the CFD helper and device (`OMP_REQUIRE_LBM`), and long runs are skipped
//! when `OMP_SKIP_SLOW` is set. `OMP_EXPECTED_ONLY=<text>` restricts a run to the ids that contain the text.

use crate::common::*;
use omp::demos::expected::{Expected, Need, Tol, expected};
use std::collections::{BTreeMap, BTreeSet};

/// Whether the part an entry needs is present (records a skip or fails when it is not and the matching switch is set).
fn available(need: Need) -> bool {
    match need {
        Need::None => true,
        Need::Cantera => require_or_skip("OMP_REQUIRE_CANTERA", omp::gas::cantera::available(), "Cantera"),
        Need::Lbm => require_lbm(),
        Need::Slow => {
            if std::env::var("OMP_SKIP_SLOW").is_ok() {
                skip_note("slow example skipped (OMP_SKIP_SLOW)");
                false
            } else {
                true
            }
        }
    }
}

#[test]
fn demo_expected_values() {
    let all = expected();
    assert!(!all.is_empty(), "the expected-value table is empty");
    let only = std::env::var("OMP_EXPECTED_ONLY").ok();

    // group by example so that every referenced case runs once and cross-case entries share the runs
    let mut by_id: BTreeMap<&str, Vec<&Expected>> = BTreeMap::new();
    for e in &all {
        if only.as_deref().is_some_and(|o| !e.id.contains(o)) {
            continue;
        }
        by_id.entry(e.id).or_default().push(e);
    }

    let registry = demos();
    let (mut checked, mut skipped) = (0usize, 0usize);
    let mut misses: Vec<String> = Vec::new();
    for (id, raw_entries) in &by_id {
        let Some(d) = registry.iter().find(|d| d.id == *id) else {
            misses.push(format!("{id}: no example with this id (renamed or removed?)"));
            continue;
        };
        let active: Vec<&Expected> = raw_entries.iter().copied().filter(|e| available(e.need)).collect();
        skipped += raw_entries.len() - active.len();
        if active.is_empty() {
            continue;
        }
        let p = (d.build)();
        let n_cases = p.cases.cases.len().max(1);

        let mut needed_cases: BTreeSet<usize> = BTreeSet::new();
        for e in &active {
            for c in e.referenced_cases() {
                needed_cases.insert(c);
            }
        }

        let mut results: BTreeMap<usize, omp::run::CaseResult> = BTreeMap::new();
        for case in needed_cases {
            if case >= n_cases {
                misses.push(format!("{id}: case {case} does not exist ({} cases)", p.cases.cases.len()));
                continue;
            }
            let t0 = Instant::now();
            let r = run_case(&p, case, &AtomicBool::new(false), &mut |_| {});
            if let Some(err) = &r.error {
                misses.push(format!("{id}[{case}]: run failed: {err}"));
                continue;
            }
            // the statistics reject non-finite samples of the channel they read; a NaN anywhere else in the result
            // of a listed example is a miss as well
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                assert_run_finite(&format!("{id}[{case}]"), &r)
            })) {
                let why = payload.downcast_ref::<String>().cloned().unwrap_or_else(|| "non-finite result".into());
                misses.push(why);
                continue;
            }
            let wall = t0.elapsed().as_secs_f64();
            let all_slow = active.iter().filter(|e| e.referenced_cases().contains(&case)).all(|e| e.need == Need::Slow);
            if wall > 120.0 && !all_slow {
                misses.push(format!("{id}[{case}]: took {wall:.0} s; mark its entries Need::Slow"));
            }
            results.insert(case, r);
        }

        for e in active {
            if !e.referenced_cases().iter().all(|c| results.contains_key(c)) {
                continue;
            }
            checked += 1;
            match e.evaluate_cases(&results) {
                Err(why) => misses.push(format!("{id}[{}] {}:{} {:?}: {why}", e.case, e.comp, e.channel, e.stat)),
                Ok(got) => {
                    let meets = e.tol.accepts(got, e.value);
                    if omp::telemetry::active() {
                        let (tol_val, tol_kind) = match e.tol {
                            Tol::Rel(r) => (r, "rel"),
                            Tol::Abs(a) => (a, "abs"),
                        };
                        omp::telemetry::record_comparison(
                            &format!("{id}[{}] {}:{}", e.case, e.comp, e.channel),
                            got,
                            e.value,
                            tol_val,
                            tol_kind,
                            meets,
                        );
                    }
                    if !meets {
                        misses.push(format!(
                            "{id}[{}] {}:{} {:?}: got {got:.6e}, expected {:.6e} ({:?}) from {}",
                            e.case, e.comp, e.channel, e.stat, e.value, e.tol, e.source
                        ));
                    }
                }
            }
        }
    }
    eprintln!("expected values: {checked} checked, {skipped} skipped, {} missed", misses.len());
    // a run in which nothing was evaluated must not count as a pass (a filter that matches no id, or every entry gated)
    assert!(checked > 0, "no expected value was evaluated ({skipped} skipped, OMP_EXPECTED_ONLY = {only:?})");
    assert!(misses.is_empty(), "{} expected value(s) missed:\n{}", misses.len(), misses.join("\n"));
}
