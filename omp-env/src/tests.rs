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
        if !a.removed.is_empty() {
            assert!(version_at_least(a.removed, a.since), "alias {} is removed before it is deprecated", a.name);
        }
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
fn an_alias_read_warns_once_and_works_as_before() {
    let (log, warn) = collector();
    let r = Reader::from_pairs(&[("WBM_SPARSE", "faer")], "0.8.0", warn);
    let v = var("OMP_LINALG_BACKEND");
    let found = r.lookup(v).expect("the old name still works");
    assert_eq!((found.value.as_str(), found.read_as, found.via_alias), ("faer", "WBM_SPARSE", true));
    assert_eq!(r.get(v).as_deref(), Some("faer"));
    assert_eq!(r.get(v).as_deref(), Some("faer"));
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 1, "one warning per process, got {log:?}");
    assert!(log[0].contains("WBM_SPARSE is deprecated since 0.8 and will be ignored from 0.10; use OMP_LINALG_BACKEND"));
}

#[test]
fn an_alias_is_silent_before_its_release() {
    let (log, warn) = collector();
    let r = Reader::from_pairs(&[("OMP_THREADS_OVERRIDE", "6")], "0.7.1", warn);
    assert_eq!(r.int(var("OMP_THREADS")), Some(6));
    assert!(log.lock().unwrap().is_empty(), "no warning before the deprecation release");
}

#[test]
fn the_canonical_name_wins_when_an_alias_differs() {
    let (log, warn) = collector();
    let r = Reader::from_pairs(
        &[("OMP_LINALG_BACKEND", "mkl"), ("OMP_PDE_BACKEND", "faer"), ("WBM_SPARSE", "mkl")],
        "0.8.0",
        warn,
    );
    let v = var("OMP_LINALG_BACKEND");
    let found = r.lookup(v).unwrap();
    assert_eq!((found.value.as_str(), found.via_alias), ("mkl", false));
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 1, "only the alias with a different value is reported: {log:?}");
    assert!(log[0].contains("OMP_PDE_BACKEND") && log[0].contains("OMP_LINALG_BACKEND is used"));
}

#[test]
fn flag_parses_the_documented_spellings() {
    let reader = |val: &str| Reader::from_pairs(&[("OMP_ALLOW_CAD_SCRIPTS", val)], "0.7.1", |_| {});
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
    let p = Reader::from_pairs(&[("OMP_AUTORUN", "0")], "0.7.1", |_| {});
    assert!(p.is_set(var("OMP_AUTORUN")));
}

#[test]
fn path_treats_an_empty_value_as_unset() {
    let r = Reader::from_pairs(&[("OMP_CONFIG_DIR", ""), ("OMP_FMU_DIR", "/x/y")], "0.7.1", |_| {});
    assert_eq!(r.path(var("OMP_CONFIG_DIR")), None);
    assert_eq!(r.path(var("OMP_FMU_DIR")), Some(std::path::PathBuf::from("/x/y")));
}

#[test]
fn secrets_never_appear_in_the_snapshot() {
    let r = Reader::from_pairs(
        &[("OMP_MCP_TOKEN", "hunter2-secret"), ("OMP_CERTIFY_KEY", "old-secret-key")],
        "0.8.0",
        |_| {},
    );
    assert_eq!(r.get(var("OMP_MCP_TOKEN")).as_deref(), Some("hunter2-secret"), "the caller still gets the value");
    assert_eq!(r.get(var("OMP_ATTEST_KEY")).as_deref(), Some("old-secret-key"));
    let text = format!("{:?}", r.snapshot());
    assert!(!text.contains("hunter2") && !text.contains("secret-key"), "snapshot leaks a value: {text}");
    let rec = r.snapshot().into_iter().find(|x| x.name == "OMP_ATTEST_KEY").unwrap();
    assert!(rec.present && rec.via_alias && rec.read_as == "OMP_CERTIFY_KEY" && rec.count == 1);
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
    let scan = scan_names(names, "0.8.0", &[]);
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
    assert_eq!(set, ["OMP_LINALG_BACKEND", "OMP_RENDERER", "OMP_REQUIRE_CANTERA", "OMP_THREADS"]);
    let old: Vec<&str> = scan.deprecated_in_use.iter().map(|d| d.name.as_str()).collect();
    assert_eq!(old, ["OMP_NUM_THREADS", "WBM_SPARSE"]);
    let d = &scan.deprecated_in_use[1];
    assert_eq!((d.replacement, d.active), ("OMP_LINALG_BACKEND", true));
    assert!(d.message().contains("deprecated since 0.8, ignored from 0.10"));
}

#[test]
fn scan_before_the_release_lists_old_names_without_calling_them_deprecated() {
    let scan = scan_names(["OMP_THREADS_OVERRIDE"], "0.7.1", &[]);
    assert!(scan.unknown.is_empty());
    assert!(!scan.deprecated_in_use[0].active);
    assert!(scan.deprecated_in_use[0].message().contains("will be deprecated in 0.8"));
}

#[test]
fn scan_accepts_derived_names_and_offers_them_as_suggestions() {
    let extra = vec!["OMP_REQUIRE_SPARSE_REAL".to_string()];
    let ok = scan_names(["OMP_REQUIRE_SPARSE_REAL"], "0.8.0", &extra);
    assert!(ok.unknown.is_empty());
    let typo = scan_names(["OMP_REQUIRE_SPARSE_REEL"], "0.8.0", &extra);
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
fn versions_compare_by_major_and_minor() {
    assert!(version_at_least("0.8.0", "0.8"));
    assert!(version_at_least("0.10.1", "0.8"));
    assert!(!version_at_least("0.7.9", "0.8"));
    assert!(version_at_least("v1.0", "0.10"));
    assert!(!version_at_least("garbage", "0.1"));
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

