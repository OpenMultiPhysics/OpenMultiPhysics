//! Static coverage ratchet for every non-default dropdown (`Choice` / `DynChoice`) attribute option
//! in `omp::library::library()`.
//!
//! An option `(kind, key, option)` counts as exercised when either:
//! 1. An example model in `omp::demos::expected::expected()` (or explicitly named via `demo_id("...")`
//!    in a non-perturbation test under `omp/tests/`) sets `key` on a component of `kind` to `option`
//!    (directly via `Value::Choice` or through a `ChoiceCaseParam`), or
//! 2. A non-perturbation test source file under `omp/tests/` (excluding `perturbation/`, `common/`,
//!    `main.rs`, and this file) either:
//!    - invokes `assert_choice_matrix!(...)` with literal `(kind, key, options...)` entries (multi-line
//!      tables of any length are recognized directly by balanced-delimiter parsing), or
//!    - contains the three string literals `kind`, `key` and `option` close together: within
//!      [`LITERAL_WINDOW`] consecutive source lines (comments excluded). A table row such as
//!      `("ctl_osc", "preset", "Planar 2R", expected)` on one line, or one `add(kind, name, ..,
//!      &[(key, Choice(option))])` call whose literals sit within a few lines, therefore counts,
//!      while a file that merely mentions the three literals in unrelated places does not. The
//!      literals must be written out in the test; going through a library constant
//!      (`ch(SOME_OPTIONS[3])`) does not count.
//!
//! Ratchet: non-default options that were not yet exercised when this check was introduced are listed
//! in `KNOWN_UNCOVERED_CHOICES` below (sorted lexicographically). The test fails if:
//! - any non-default choice option is neither exercised nor listed in `KNOWN_UNCOVERED_CHOICES`
//!   (a new dropdown option must ship with a test or an expected-value example); options that were
//!   credited by an earlier, looser form of rule 2 and lose their credit under the line window are
//!   flagged `lost credit under rule 2` in the failure message,
//! - any entry in `KNOWN_UNCOVERED_CHOICES` is now exercised (delete it so the allow-list only shrinks),
//! - any entry in `KNOWN_UNCOVERED_CHOICES` is duplicated, unsorted, no longer in the library, or has
//!   become the attribute's default.

use omp::demos::demos;
use omp::demos::expected::expected;
use omp::library::library;
use omp::model::{Component, Project, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Number of consecutive source lines in which the `kind`, `key` and `option` literals of rule 2 must all appear.
const LITERAL_WINDOW: usize = 4;

/// Non-default `(component_kind, param_key, option_label)` triples not yet exercised when this
/// ratchet was added. Entries may only be removed as tests and expected-value examples cover them.
const KNOWN_UNCOVERED_CHOICES: &[(&str, &str, &str)] = &[];

/// Replaces `// ...` line comments and `/* ... */` block comments with spaces, preserving newlines and
/// leaving string literals intact so line windows stay aligned with the original source.
fn strip_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            out.push(b' ');
            out.push(b' ');
            i += 2;
            while i < n && bytes[i] != b'\n' {
                out.push(b' ');
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            out.push(b' ');
            out.push(b' ');
            i += 2;
            while i < n {
                if bytes[i] == b'*' && i + 1 < n && bytes[i + 1] == b'/' {
                    out.push(b' ');
                    out.push(b' ');
                    i += 2;
                    break;
                }
                out.push(if bytes[i] == b'\n' { b'\n' } else { b' ' });
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'\'' && i + 2 < n && bytes[i + 1] == b'"' && bytes[i + 2] == b'\'' {
            out.extend_from_slice(&bytes[i..i + 3]);
            i += 3;
            continue;
        }
        if bytes[i] == b'"' {
            out.push(bytes[i]);
            i += 1;
            let mut escaped = false;
            while i < n {
                let b = bytes[i];
                out.push(b);
                i += 1;
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    break;
                }
            }
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).expect("strip_comments preserves valid UTF-8")
}

/// True when comment-stripped Rust source invokes a solver execution entry point.
fn invokes_solver(stripped: &str) -> bool {
    let has_call = |callee: &str| {
        let mut from = 0;
        while let Some(rel_idx) = stripped[from..].find(callee) {
            let idx = from + rel_idx;
            let prev_ok = idx == 0
                || !stripped.as_bytes()[idx - 1].is_ascii_alphanumeric()
                    && stripped.as_bytes()[idx - 1] != b'_';
            if prev_ok {
                return true;
            }
            from = idx + callee.len();
        }
        false
    };
    has_call("run(")
        || has_call("run_case(")
        || has_call("run_study(")
        || has_call("run_standalone(")
        || has_call("spin_down(")
}

/// Extracts single-line, unescaped double-quoted string literals in source order from comment-stripped Rust source text.
fn extract_quoted_literals_ordered(src: &str) -> Vec<&str> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if bytes[i] == b'\'' && i + 2 < n && bytes[i + 1] == b'"' && bytes[i + 2] == b'\'' {
            i += 3;
            continue;
        }
        if bytes[i] == b'"' {
            let start = i + 1;
            i += 1;
            let mut escaped = false;
            let mut has_escape = false;
            let mut closed = false;
            while i < n {
                let b = bytes[i];
                if escaped {
                    escaped = false;
                    i += 1;
                    continue;
                }
                if b == b'\\' {
                    escaped = true;
                    has_escape = true;
                    i += 1;
                    continue;
                }
                if b == b'\n' {
                    break;
                }
                if b == b'"' {
                    closed = true;
                    break;
                }
                i += 1;
            }
            if closed && !has_escape {
                out.push(&src[start..i]);
            }
            if i < n {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    out
}

/// Extracts single-line, unescaped double-quoted string literals from comment-stripped Rust source text.
fn extract_quoted_literals(src: &str) -> BTreeSet<&str> {
    extract_quoted_literals_ordered(src).into_iter().collect()
}

/// Extracts the balanced argument bodies of every `assert_choice_matrix!(...)` / `[...]` / `{...}`
/// invocation from comment-stripped Rust source (ignoring line count and formatting).
fn extract_choice_matrix_bodies(src: &str) -> Vec<&str> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let needle = b"assert_choice_matrix";
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if i + needle.len() <= n && &bytes[i..i + needle.len()] == needle {
            let prev_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if prev_ok {
                let mut j = i + needle.len();
                while j < n && matches!(bytes[j], b' ' | b'\t' | b'\n' | b'\r') {
                    j += 1;
                }
                if j < n && bytes[j] == b'!' {
                    j += 1;
                    while j < n && matches!(bytes[j], b' ' | b'\t' | b'\n' | b'\r') {
                        j += 1;
                    }
                    if j < n && matches!(bytes[j], b'(' | b'[' | b'{') {
                        let open = bytes[j];
                        let close = match open {
                            b'(' => b')',
                            b'[' => b']',
                            _ => b'}',
                        };
                        let body_start = j + 1;
                        let mut depth = 1usize;
                        let mut k = body_start;
                        while k < n && depth > 0 {
                            let b = bytes[k];
                            if b == b'\'' && k + 2 < n && bytes[k + 1] == b'"' && bytes[k + 2] == b'\'' {
                                k += 3;
                                continue;
                            }
                            if b == b'"' {
                                k += 1;
                                let mut escaped = false;
                                while k < n {
                                    let sb = bytes[k];
                                    k += 1;
                                    if escaped {
                                        escaped = false;
                                    } else if sb == b'\\' {
                                        escaped = true;
                                    } else if sb == b'"' {
                                        break;
                                    }
                                }
                                continue;
                            }
                            if b == open {
                                depth += 1;
                            } else if b == close {
                                depth -= 1;
                            }
                            k += 1;
                        }
                        if depth == 0 {
                            out.push(&src[body_start..k - 1]);
                            i = k;
                            continue;
                        }
                    }
                }
            }
        }
        i += 1;
    }
    out
}

/// Credits `(kind, key, option)` triples declared inside an `assert_choice_matrix!(...)` body.
/// Supports both single-`(kind, key)` matrices (`assert_choice_matrix!("kind", "key", ["opt1", ...])`)
/// and multi-entry tables where each `(kind, key, option)` appears in the macro body.
fn record_choice_matrix_body(
    body: &str,
    all_kinds: &BTreeSet<&str>,
    universe_by_kind: &BTreeMap<&str, Vec<(&str, &str)>>,
    out: &mut BTreeSet<(String, String, String)>,
) {
    let ordered = extract_quoted_literals_ordered(body);
    if ordered.len() >= 3
        && let Some(&k) = all_kinds.get(ordered[0])
        && let Some(pairs) = universe_by_kind.get(k)
        && pairs.iter().any(|&(pk, _)| pk == ordered[1])
    {
        let key = ordered[1];
        let body_set: BTreeSet<&str> = ordered[2..].iter().copied().collect();
        for &(pk, opt) in pairs {
            if pk == key && body_set.contains(opt) {
                out.insert((k.to_string(), key.to_string(), opt.to_string()));
            }
        }
        return;
    }
    let body_set: BTreeSet<&str> = ordered.into_iter().collect();
    for &k in body_set.iter().filter(|w| all_kinds.contains(**w)) {
        if let Some(pairs) = universe_by_kind.get(k) {
            for &(key, opt) in pairs {
                if body_set.contains(key) && body_set.contains(opt) {
                    out.insert((k.to_string(), key.to_string(), opt.to_string()));
                }
            }
        }
    }
}

/// Extracts example identifiers passed as string literals to `demo_id("...")` from comment-stripped source.
fn extract_demo_ids(src: &str) -> BTreeSet<&str> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let needle = b"demo_id";
    let mut out = BTreeSet::new();
    let mut i = 0;
    while i < n {
        if i + needle.len() <= n && &bytes[i..i + needle.len()] == needle {
            let prev_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if prev_ok {
                let mut j = i + needle.len();
                while j < n && matches!(bytes[j], b' ' | b'\t' | b'\n' | b'\r') {
                    j += 1;
                }
                if j < n && bytes[j] == b'(' {
                    j += 1;
                    while j < n && matches!(bytes[j], b' ' | b'\t' | b'\n' | b'\r') {
                        j += 1;
                    }
                    if j < n && bytes[j] == b'"' {
                        let start = j + 1;
                        j += 1;
                        while j < n && !matches!(bytes[j], b'"' | b'\\' | b'\n') {
                            j += 1;
                        }
                        if j < n && bytes[j] == b'"' {
                            out.insert(&src[start..j]);
                            i = j + 1;
                            continue;
                        }
                    }
                }
            }
        }
        i += 1;
    }
    out
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_rs_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name != "main.rs" && name != "every_choice_option_is_exercised_or_listed.rs" {
                out.push(p);
            }
        }
    }
}

fn record_project_choices(
    proj: &Project,
    universe: &BTreeSet<(String, String, String)>,
    exercised: &mut BTreeSet<(String, String, String)>,
    kinds_out: &mut BTreeSet<String>,
) {
    let mut choice_params: BTreeMap<&str, &[String]> = BTreeMap::new();
    for cp in &proj.cases.choice_params {
        choice_params.insert(cp.name.as_str(), cp.values.as_slice());
    }
    let mut visit = |c: &Component| {
        kinds_out.insert(c.kind.clone());
        for (pk, pv) in &c.params {
            match pv {
                Value::Choice(opt) => {
                    let key = (c.kind.clone(), pk.clone(), opt.clone());
                    if universe.contains(&key) {
                        exercised.insert(key);
                    }
                }
                Value::Param(pname) => {
                    if let Some(vals) = choice_params.get(pname.as_str()) {
                        for opt in *vals {
                            let key = (c.kind.clone(), pk.clone(), opt.clone());
                            if universe.contains(&key) {
                                exercised.insert(key);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    };
    for c in &proj.components {
        visit(c);
    }
    for sub in &proj.subs {
        for c in &sub.components {
            visit(c);
        }
    }
}

#[test]
fn every_choice_option_is_exercised_or_listed() {
    // 1. Collect every non-default (kind, param_key, option) across the entire component library.
    let lib = library();
    let mut universe: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut universe_by_kind: BTreeMap<&str, Vec<(&str, &str)>> = BTreeMap::new();
    let mut all_kinds: BTreeSet<&str> = BTreeSet::new();
    for d in lib {
        all_kinds.insert(d.kind);
        for p in &d.params {
            let Some(opts) = p.kind.choice_options() else { continue };
            let default_opt = match &p.default {
                Value::Choice(s) => s.as_str(),
                _ => opts.first().copied().unwrap_or(""),
            };
            for opt in opts {
                if opt != default_opt {
                    universe.insert((d.kind.to_string(), p.key.to_string(), opt.to_string()));
                    universe_by_kind.entry(d.kind).or_default().push((p.key, opt));
                }
            }
        }
    }

    // 2. Scan non-perturbation integration test files under omp/tests/.
    let tests_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut test_files = Vec::new();
    let mut top_entries: Vec<PathBuf> =
        fs::read_dir(&tests_root).expect("read omp/tests").flatten().map(|e| e.path()).collect();
    top_entries.sort();
    for p in top_entries {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name == "perturbation" || name == "common" {
            continue;
        }
        if p.is_dir() {
            collect_rs_files(&p, &mut test_files);
        } else if p.extension().is_some_and(|e| e == "rs")
            && name != "main.rs"
            && name != "every_choice_option_is_exercised_or_listed.rs"
        {
            test_files.push(p);
        }
    }

    let mut file_sources: Vec<(String, BTreeSet<String>, bool)> = Vec::with_capacity(test_files.len());
    let mut all_demo_ids: BTreeSet<String> = expected().into_iter().map(|e| e.id.to_string()).collect();
    for path in &test_files {
        let raw = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let src = strip_comments(&raw);
        let dids: BTreeSet<String> = extract_demo_ids(&src).into_iter().map(str::to_string).collect();
        for did in &dids {
            all_demo_ids.insert(did.clone());
        }
        let runs_solver = invokes_solver(&src);
        file_sources.push((src, dids, runs_solver));
    }

    // 3. Build every expected-value example and every example explicitly loaded by a test via demo_id().
    let mut exercised: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut demo_kinds: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for d in demos() {
        if !all_demo_ids.contains(d.id) {
            continue;
        }
        let proj = (d.build)();
        let mut kinds_set = BTreeSet::new();
        record_project_choices(&proj, &universe, &mut exercised, &mut kinds_set);
        demo_kinds.insert(d.id.to_string(), kinds_set);
    }

    // 4. Credit options set directly in non-perturbation test files (rule 2): the three literals must lie within
    // LITERAL_WINDOW consecutive lines. `loose` is the previous, whole-file form of the rule (kind literal or demo_id
    // model of the kind, plus key and option literals anywhere in the file); it is computed only to report which
    // options lose their credit under the line window.
    let credited_by_examples = exercised.len();
    let mut loose: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut credited_by_window: BTreeSet<(String, String, String)> = BTreeSet::new();
    for (src, dids, runs_solver) in &file_sources {
        if !runs_solver {
            continue;
        }
        let lits = extract_quoted_literals(src);
        let mut kinds_in_file: BTreeSet<&str> = BTreeSet::new();
        for &k in &all_kinds {
            if lits.contains(k) {
                kinds_in_file.insert(k);
            }
        }
        for did in dids {
            if let Some(dks) = demo_kinds.get(did) {
                for dk in dks {
                    if let Some(&k_ref) = all_kinds.get(dk.as_str()) {
                        kinds_in_file.insert(k_ref);
                    }
                }
            }
        }
        for k in kinds_in_file {
            if let Some(pairs) = universe_by_kind.get(k) {
                for &(key, opt) in pairs {
                    if lits.contains(key) && lits.contains(opt) {
                        loose.insert((k.to_string(), key.to_string(), opt.to_string()));
                    }
                }
            }
        }

        // Declarative macro rule: `assert_choice_matrix!(...)` bodies of any line length.
        for body in extract_choice_matrix_bodies(src) {
            record_choice_matrix_body(body, &all_kinds, &universe_by_kind, &mut credited_by_window);
        }

        // Line-window rule: union of the literals of LITERAL_WINDOW consecutive lines.
        let line_lits: Vec<BTreeSet<&str>> = src.lines().map(extract_quoted_literals).collect();
        for start in 0..line_lits.len() {
            let end = (start + LITERAL_WINDOW).min(line_lits.len());
            let mut window: BTreeSet<&str> = BTreeSet::new();
            for l in &line_lits[start..end] {
                window.extend(l.iter().copied());
            }
            for &k in window.iter().filter(|w| all_kinds.contains(**w)) {
                if let Some(pairs) = universe_by_kind.get(k) {
                    for &(key, opt) in pairs {
                        if window.contains(key) && window.contains(opt) {
                            credited_by_window.insert((k.to_string(), key.to_string(), opt.to_string()));
                        }
                    }
                }
            }
        }
    }
    for t in &credited_by_window {
        exercised.insert(t.clone());
    }
    let lost: BTreeSet<(String, String, String)> = loose.iter().filter(|t| !exercised.contains(*t)).cloned().collect();

    eprintln!(
        "choice options credited: {credited_by_examples} by example models, {} more by kind/key/option literals within \
         {LITERAL_WINDOW} lines in test files; {} options only had the older whole-file credit and lose it now",
        exercised.len() - credited_by_examples,
        lost.len()
    );
    for (k, key, opt) in &lost {
        eprintln!("LOST-CREDIT-RULE2 ({k:?}, {key:?}, {opt:?})");
    }

    // 5. Enforce the ratchet on KNOWN_UNCOVERED_CHOICES.
    let mut known: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut fails: Vec<String> = Vec::new();
    let mut prev: Option<(&str, &str, &str)> = None;
    for &(k, key, opt) in KNOWN_UNCOVERED_CHOICES {
        if let Some(p) = prev
            && (k, key, opt) <= p
        {
            fails.push(format!("KNOWN_UNCOVERED_CHOICES is not strictly sorted at ({k:?}, {key:?}, {opt:?})"));
        }
        prev = Some((k, key, opt));
        let triple = (k.to_string(), key.to_string(), opt.to_string());
        if !known.insert(triple.clone()) {
            fails.push(format!("duplicate entry in KNOWN_UNCOVERED_CHOICES: ({k:?}, {key:?}, {opt:?})"));
        } else if !universe.contains(&triple) {
            fails.push(format!(
                "stale entry not in library non-default choices (remove): ({k:?}, {key:?}, {opt:?}),"
            ));
        } else if exercised.contains(&triple) {
            fails.push(format!(
                "option is now exercised (remove from KNOWN_UNCOVERED_CHOICES to shrink ratchet): ({k:?}, {key:?}, {opt:?}),"
            ));
        }
    }

    for triple in &universe {
        if !exercised.contains(triple) && !known.contains(triple) {
            if lost.contains(triple) {
                fails.push(format!(
                    "lost credit under rule 2 (the kind, key and option literals are not within {LITERAL_WINDOW} lines of \
                     each other in any test file; put them on one line / table row, or add the option to \
                     KNOWN_UNCOVERED_CHOICES): ({:?}, {:?}, {:?}),",
                    triple.0, triple.1, triple.2
                ));
            } else {
                fails.push(format!(
                    "new uncovered non-default choice option (add a test or expected-value example): ({:?}, {:?}, {:?}),",
                    triple.0, triple.1, triple.2
                ));
            }
        }
    }

    assert!(
        fails.is_empty(),
        "{} choice-option coverage ratchet failure(s) (universe={}, exercised={}, allowlisted={}):\n{}",
        fails.len(),
        universe.len(),
        exercised.len(),
        KNOWN_UNCOVERED_CHOICES.len(),
        fails.join("\n")
    );
}
