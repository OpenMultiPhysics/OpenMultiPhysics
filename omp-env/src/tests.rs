use super::*;
use std::sync::{Arc, Mutex};

fn collector() -> (Arc<Mutex<Vec<String>>>, impl Fn(&str) + Send + Sync + 'static) {
    let log = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = log.clone();
    (log, move |m: &str| sink.lock().unwrap().push(m.to_string()))
}

fn var(name: &str) -> &'static Var {
    find(name).unwrap_or_else(|| panic!("{name} is not an entry"))
}

#[test]
fn names_are_unique_sorted_and_well_formed() {
    for w in VARS.windows(2) {
        assert!(w[0].name < w[1].name, "{} must come before {} (sorted, unique)", w[0].name, w[1].name);
    }
    for e in VARS {
        let ok = (e.name.starts_with("OMP_") || e.name.starts_with("WBM_"))
            && e.name.len() > 4
            && e.name.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
        assert!(ok, "{} does not match ^(OMP|WBM)_[A-Z0-9_]+$", e.name);
        assert!(!e.purpose.is_empty(), "{} has no purpose", e.name);
        assert!(!e.group.is_empty(), "{} has no group", e.name);
    }
}

#[test]
fn no_entry_has_the_name_of_an_openmp_standard_variable() {
    for std_name in EXTERNAL_STANDARD {
        assert!(find(std_name).is_none(), "{std_name} is an OpenMP standard name and cannot be an entry");
    }
    let mut sorted = EXTERNAL_STANDARD.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted, EXTERNAL_STANDARD.to_vec(), "the OpenMP list is sorted and unique");
}

#[test]
fn aliases_point_at_entries_and_are_not_entries() {
    let mut names = std::collections::BTreeSet::new();
    for a in ALIASES {
        assert!(find(a.canonical).is_some(), "alias {} points at {}, which is not an entry", a.name, a.canonical);
        assert!(find(a.name).is_none(), "alias {} is also an entry", a.name);
        assert_ne!(a.name, a.canonical);
        assert!(names.insert(a.name), "alias {} is listed twice", a.name);
        assert!(find_alias(a.canonical).is_none(), "{} is an alias and a target (chain)", a.canonical);
    }
    for w in ALIASES.windows(2) {
        assert!(w[0].name < w[1].name, "aliases are sorted by name: {} / {}", w[0].name, w[1].name);
    }
    for e in VARS {
        if let Some(f) = e.fallback {
            assert!(find(f).is_some(), "{} falls back to {f}, which is not an entry", e.name);
        }
    }
}

#[test]
fn secrets_are_never_public_and_internal_names_have_no_documentation() {
    for e in VARS {
        if e.is_secret() {
            assert!(!e.public_value, "{} is a secret and cannot be a public value", e.name);
            assert!(e.default.is_empty(), "{} is a secret and has a default", e.name);
        }
        if e.scope == Scope::Internal {
            assert_eq!(e.doc, Doc::None, "{} is internal and must have no documentation", e.name);
        }
        if e.doc == Doc::Manual {
            assert_eq!(e.scope, Scope::Run, "{} is in the manual but is not a run-scope variable", e.name);
        }
        if e.public_value {
            assert!(
                !matches!(e.kind, Kind::Path | Kind::Secret | Kind::Url),
                "{} would put a path or a secret in reports",
                e.name
            );
        }
    }
    for name in [
        "OMP_ATTEST_KEY",
        "OMP_MCP_TOKEN",
        "OMP_SERVER_TOKEN",
        "OMP_REMOTE_TOKEN",
        "OMP_WORKER_TOKEN",
        "OMP_PKG_OCI_TOKEN",
        "OMP_PKG_OCI_PASSWORD",
        "OMP_LLM_API_KEY",
    ] {
        assert!(var(name).is_secret(), "{name} must be a secret");
    }
}

#[test]
fn the_table_is_one_entry_per_line() {
    let src = include_str!("table.rs");
    let entries = src.lines().filter(|l| l.starts_with("    v(\"")).count();
    assert_eq!(entries, VARS.len(), "every entry is one line starting with `    v(\"`");
    let aliases = src.lines().filter(|l| l.starts_with("    alias(\"")).count();
    assert_eq!(aliases, ALIASES.len(), "every alias is one line starting with `    alias(\"`");
    for l in src.lines().filter(|l| l.starts_with("    v(\"") || l.starts_with("    alias(\"")) {
        assert!(l.ends_with("),"), "entry line does not end with `),`: {l}");
    }
}

#[test]
fn child_scrub_list_is_the_one_of_the_spawn_sites() {
    let mut scrubbed: Vec<&str> = VARS.iter().filter(|e| e.scrub_child).map(|e| e.name).collect();
    scrubbed.sort_unstable();
    assert_eq!(scrubbed, ["OMP_GPU_MODE", "OMP_MULTICALL"]);
}

#[test]
fn an_old_name_is_ignored_and_warns_once() {
    let (log, warn) = collector();
    let r = Reader::from_pairs(&[("OMP_CERTIFY_KEY", "k")], warn);
    let v = var("OMP_ATTEST_KEY");
    assert_eq!(r.get(v), None, "the value of an old name is never used");
    assert_eq!(r.get(v), None);
    assert!(!r.is_set(v));
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 1, "one warning per process and old name, got {log:?}");
    assert_eq!(log[0], "omp: OMP_CERTIFY_KEY is an old name and its value is ignored; use OMP_ATTEST_KEY");
}

#[test]
fn the_canonical_name_is_used_and_the_old_name_still_warns() {
    let (log, warn) = collector();
    let r = Reader::from_pairs(&[("OMP_ATTEST_KEY", "new"), ("OMP_CERTIFY_KEY", "old")], warn);
    assert_eq!(r.get(var("OMP_ATTEST_KEY")).as_deref(), Some("new"));
    assert_eq!(log.lock().unwrap().len(), 1);
}

#[test]
fn each_old_name_warns_separately_and_nothing_warns_without_one() {
    let (log, warn) = collector();
    let r = Reader::from_pairs(&[("WBM_TIMING", "1"), ("OMP_WBM_SELFTEST", "1")], warn);
    assert!(!r.is_set(var("OMP_WBM_TIMING")));
    assert!(r.is_set(var("OMP_WBM_SELFTEST")));
    assert!(!r.is_set(var("OMP_NO_MKL")));
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 1, "{log:?}");
    assert!(log[0].contains("WBM_TIMING") && log[0].contains("OMP_WBM_TIMING"));
}

#[test]
fn an_alias_warning_names_the_current_variable() {
    for a in ALIASES {
        let w = a.warning();
        assert!(w.starts_with("omp: ") && w.contains(a.name) && w.ends_with(a.canonical), "{w}");
        assert!(w.contains("ignored"));
    }
}

#[test]
fn by_name_functions_agree_with_the_table() {
    // an entry that nothing sets in a test run; whatever its state, the by-name functions must agree with the process
    let name = "OMP_ATTEST_KEY";
    let os = std::env::var_os(name);
    assert_eq!(super::var(name).name, name);
    assert_eq!(present(name), os.is_some());
    assert_eq!(value_os(name), os);
    assert_eq!(value(name), os.map(|v| v.to_string_lossy().into_owned()));
}

#[test]
#[should_panic(expected = "is not an entry of the omp-env table")]
fn by_name_functions_refuse_a_name_that_is_not_an_entry() {
    let _ = present("OMP_NO_SUCH_VARIABLE_IN_THE_ENVIRONMENT");
}

#[test]
fn flag_parses_the_documented_spellings() {
    let reader = |val: &str| Reader::from_pairs(&[("OMP_ALLOW_CAD_SCRIPTS", val)], |_| {});
    let v = var("OMP_ALLOW_CAD_SCRIPTS");
    for on in ["1", "true", "TRUE", "yes", "On", " 1 "] {
        assert!(reader(on).flag(v), "{on:?} is on");
        assert!(parse_flag(Some(on)));
    }
    for off in ["0", "false", "no", "off", "", "2", "enabled"] {
        assert!(!reader(off).flag(v), "{off:?} is off");
        assert!(!parse_flag(Some(off)));
    }
    assert!(!parse_flag(None));
    // a presence variable is on for any value
    let p = Reader::from_pairs(&[("OMP_AUTORUN", "0")], |_| {});
    assert!(p.is_set(var("OMP_AUTORUN")));
}

#[test]
fn path_treats_an_empty_value_as_unset() {
    let r = Reader::from_pairs(&[("OMP_CONFIG_DIR", ""), ("OMP_FMU_DIR", "/x/y")], |_| {});
    assert_eq!(r.path(var("OMP_CONFIG_DIR")), None);
    assert_eq!(r.path(var("OMP_FMU_DIR")), Some(std::path::PathBuf::from("/x/y")));
}

#[test]
fn secrets_never_appear_in_the_snapshot() {
    let r = Reader::from_pairs(
        &[("OMP_MCP_TOKEN", "hunter2-secret"), ("OMP_CERTIFY_KEY", "old-secret-key")],
        |_| {},
    );
    assert_eq!(r.get(var("OMP_MCP_TOKEN")).as_deref(), Some("hunter2-secret"), "the caller still gets the value");
    assert_eq!(r.get(var("OMP_ATTEST_KEY")), None, "an old name is ignored");
    let text = format!("{:?}", r.snapshot());
    assert!(!text.contains("hunter2") && !text.contains("secret-key"), "snapshot leaks a value: {text}");
    let rec = r.snapshot().into_iter().find(|x| x.name == "OMP_ATTEST_KEY").unwrap();
    assert!(!rec.present && rec.old_name_set && rec.count == 1);
}

#[test]
fn scan_finds_an_unknown_name_and_suggests_the_right_one() {
    let names = [
        "OMP_PDE_GPU_PRECSION",
        "OMP_RENDERER",
        "PATH",
        "OMP_NUM_THREADS",
        "OMP_TOTALLY_UNRELATED_NAME",
        "WBM_SPARSE",
        "OMP_REQUIRE_CANTERA",
    ];
    let scan = scan_names(names, &[]);
    let unknown: Vec<(&str, Option<&str>)> =
        scan.unknown.iter().map(|u| (u.name.as_str(), u.suggestion.as_deref())).collect();
    assert_eq!(
        unknown,
        [("OMP_PDE_GPU_PRECSION", Some("OMP_PDE_GPU_PRECISION")), ("OMP_TOTALLY_UNRELATED_NAME", None)]
    );
    assert_eq!(
        scan.unknown[0].message(),
        "OMP_PDE_GPU_PRECSION is not a known variable; did you mean OMP_PDE_GPU_PRECISION?"
    );
    assert_eq!(scan.external_standard, ["OMP_NUM_THREADS"], "an OpenMP standard name is never unknown");
    let set: Vec<&str> = scan.set.iter().map(|v| v.name).collect();
    assert_eq!(set, ["OMP_RENDERER", "OMP_REQUIRE_CANTERA", "WBM_SPARSE"]);
    assert!(scan.old_names_in_use.is_empty());
}

#[test]
fn scan_lists_old_names_as_ignored_and_not_as_set() {
    let scan = scan_names(["OMP_THREADS_OVERRIDE", "WBM_RENDERER"], &[]);
    assert!(scan.unknown.is_empty());
    assert!(scan.set.is_empty(), "an ignored name is not a set variable");
    let old: Vec<(&str, &str)> = scan.old_names_in_use.iter().map(|o| (o.name.as_str(), o.replacement)).collect();
    assert_eq!(old, [("OMP_THREADS_OVERRIDE", "OMP_THREADS"), ("WBM_RENDERER", "OMP_RENDERER")]);
    assert_eq!(
        scan.old_names_in_use[0].message(),
        "OMP_THREADS_OVERRIDE is an old name and its value is ignored; use OMP_THREADS"
    );
}

#[test]
fn scan_accepts_derived_names_and_offers_them_as_suggestions() {
    let extra = vec!["OMP_REQUIRE_SPARSE_REAL".to_string()];
    let ok = scan_names(["OMP_REQUIRE_SPARSE_REAL"], &extra);
    assert!(ok.unknown.is_empty());
    let typo = scan_names(["OMP_REQUIRE_SPARSE_REEL"], &extra);
    assert_eq!(typo.unknown[0].suggestion.as_deref(), Some("OMP_REQUIRE_SPARSE_REAL"));
}

#[test]
fn distance_counts_single_edits() {
    assert_eq!(scan::distance("ABC", "ABC"), 0);
    assert_eq!(scan::distance("ABC", "ABD"), 1);
    assert_eq!(scan::distance("ABC", "ABCD"), 1);
    assert_eq!(scan::distance("ABC", "AC"), 1);
    assert_eq!(scan::distance("", "AB"), 2);
}

#[test]
fn known_names_cover_entries_aliases_and_the_standard() {
    assert!(is_known("OMP_RENDERER") && is_known("WBM_RENDERER") && is_known("OMP_NUM_THREADS"));
    assert!(!is_known("OMP_RENDERERS"));
}

#[test]
fn build_scripts_watch_the_name_and_every_alias() {
    let lines = build::rerun_lines(var("OMP_NO_MKL"));
    assert_eq!(
        lines,
        [
            "cargo:rerun-if-env-changed=OMP_NO_MKL",
            "cargo:rerun-if-env-changed=OMP_SPARSE_NO_MKL",
            "cargo:rerun-if-env-changed=WBM_NO_MKL"
        ]
    );
}

#[test]
fn the_scope_labels_round_trip() {
    for s in Scope::ALL {
        assert_eq!(Scope::parse(s.label()), Some(s));
    }
    assert_eq!(Scope::parse("nonsense"), None);
}

#[test]
fn a_name_that_is_not_read_yet_is_the_target_of_old_names_or_of_a_fallback() {
    let planned: Vec<&Var> = VARS.iter().filter(|v| v.planned).collect();
    assert!(!planned.is_empty());
    for v in planned {
        let has_old_name = v.aliases().next().is_some();
        let is_fallback = VARS.iter().any(|o| o.fallback == Some(v.name));
        // an internal name is handed over by our own build, so nobody is told to set it
        let internal = v.scope == Scope::Internal;
        assert!(has_old_name || is_fallback || internal, "{} is marked as not read yet, but nothing stands in for it today", v.name);
    }
}

#[test]
fn the_start_up_check_warns_about_run_time_old_names_only() {
    let (seen, sink) = collector();
    let r = Reader::from_pairs(&[("OMP_THREADS_OVERRIDE", "2"), ("WBM_NO_MKL", "1"), ("OMP_THREADS", "4")], sink);
    r.warn_old_names();
    r.warn_old_names();
    let _ = r.get(var("OMP_THREADS"));
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1, "one warning, for the run-time name only, given once: {seen:?}");
    assert_eq!(seen[0], "omp: OMP_THREADS_OVERRIDE is an old name and its value is ignored; use OMP_THREADS");
}
