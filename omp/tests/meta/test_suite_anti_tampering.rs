//! Repository-wide static anti-tampering and reference-provenance audit across all integration
//! tests under `omp/tests/` and all unit tests (`#[cfg(test)]`) under `omp-core/src/` and `omp/src/`.
//!
//! Catches:
//! 1. `#[ignore]` attributes outside `omp/tests/perturbation/` (and the manifest regenerator).
//! 2. Tautological assertions (`assert!(true)`, `assert_eq!(x, x)`, `close(x, x, ...)`,
//!    `assert_rel_close(x, x, ...)`, `assert_rel_below(x, x, ...)`, `assert_abs_below(x, x, ...)`).
//! 3. Disabled assertion blocks (`#[cfg(any())]`, `if false {`).
//! 4. Hollowed-out test files (missing `#[test]` or zero assertions / validated delegates).
//! 5. Missing `//!` reference provenance header in physics validation modules.
//! 6. Relative tolerances above the 0.25 ceiling (outside a tiny, strictly shrinking allowlist).
//! 7. Inline reference-annotation mismatches (`// ref_val: <num>` or `// exact_ref: <num>` disagreeing
//!    with the asserted expected literal on the next assertion line).
//! 8. Output-fitted tampering comments and private-file leaks (`_references/`, `todo_*.md`, etc.).

use crate::manifest::{
    collect_integration_test_files, count_assertions, count_test_attrs, extract_numeric_checks, is_ident_byte,
    parse_numeric_literal, split_balanced_call_args, strip_rust_comments, walk_rs_files, workspace_root,
};
use std::fs;

/// Non-test support helper modules inside `omp/tests/<module>/`.
const SUPPORT_HELPER_FILES: &[&str] = &[
    "core/checkpoint_support.rs",
    "daq/builders.rs",
    "fmi/support.rs",
    "platform/cli_support.rs",
    "post3d/util.rs",
    "render/util.rs",
    "stream/plants.rs",
    "vehicle/options_rig.rs",
];

/// Physics validation test modules whose files must carry a `//!` header documenting the governing
/// formula, conservation law, textbook, standard, or peer-reviewed reference.
const PHYSICS_MODULES: &[&str] = &[
    "acoustics",
    "cfd",
    "circuit",
    "contact",
    "continuum",
    "control",
    "electrostatics",
    "fea",
    "fluids",
    "gas",
    "hydraulics",
    "life",
    "magnetics",
    "mechanics",
    "opt",
    "pcb",
    "pde",
    "refrig",
    "rom",
    "solver",
    "thermal",
    "topopt",
    "valvetrain",
    "vehicle",
];

/// Strict default ceiling on literal relative tolerances in `assert_rel_close` / `assert_rel_below`.
const REL_TOL_CEILING: f64 = 0.25;

/// Shrinking allowlist of existing coarse-mesh / cross-solver / count assertions whose literal
/// relative tolerance sits in `(0.25, 0.50]`. Entries are sorted by `(rel_path, max_tol)` and may
/// only shrink or be removed as solver accuracy improves.
const ALLOW_COARSE_REL_TOL: &[(&str, f64)] = &[
    ("cfd/options_cfd.rs", 0.50),
    ("cross_solver/converter_losses.rs", 0.26),
    ("cross_solver/runaway_spread.rs", 0.28),
    ("cross_solver/simscale_thermal.rs", 0.30),
    ("cross_solver/simscale_wave2_multiphysics.rs", 0.35),
    ("thermal/biomed_dep_bioheat_bioreactor.rs", 0.35),
];

/// Validated test delegates whose assertions live inside `omp/tests/common/` or `cli_support`.
const ASSERTION_DELEGATES: &[&str] = &[
    "rolling_sphere::check",
    "block_drop::drop_blocks",
    "model_check::expect",
    ".fails(",
    ".succeeds(",
];

const FORBIDDEN_TAMPER_PHRASES: &[&str] = &[
    "relaxed to pass",
    "loosened to pass",
    "widened to pass",
    "adjusted to match solver",
    "fudged to pass",
];

const PRIVATE_LEAK_MARKERS: &[&str] = &[
    "_references/",
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
];

fn has_ignore_attr(stripped: &str) -> bool {
    let mut rest = stripped;
    while let Some(pos) = rest.find("#[") {
        let after = &rest[pos + 2..];
        let Some(end) = after.find(']') else { break };
        let body = after[..end].trim();
        if body == "ignore" || body.starts_with("ignore ") || body.starts_with("ignore=") || body.starts_with("ignore(") {
            return true;
        }
        rest = &after[end + 1..];
    }
    false
}

fn find_disabled_blocks(stripped: &str) -> Vec<&'static str> {
    let mut hits = Vec::new();
    let compact: String = stripped.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.contains("#[cfg(any())]") {
        hits.push("#[cfg(any())]");
    }
    let mut rest = stripped;
    while let Some(pos) = rest.find("if false") {
        let prev_ok = pos == 0 || !is_ident_byte(rest.as_bytes()[pos - 1]);
        let after = rest[pos + 8..].trim_start();
        if prev_ok && after.starts_with('{') {
            hits.push("if false { ... }");
            break;
        }
        rest = &rest[pos + 8..];
    }
    hits
}

fn find_tautologies(stripped: &str) -> Vec<String> {
    let mut out = Vec::new();
    // 1. assert!(true) / assert!(true, ...)
    let mut rest = stripped;
    while let Some(pos) = rest.find("assert!") {
        let after = &rest[pos + 7..];
        let trimmed = after.trim_start();
        if trimmed.starts_with('(') {
            if let Some((args, _)) = split_balanced_call_args(trimmed, 0)
                && args.first().map(|a| a.trim()) == Some("true")
            {
                out.push("assert!(true)".into());
            }
        }
        rest = after;
    }

    // 2. assert_eq!(expr, expr) where both sides are identical identifiers/paths (not containing `(`)
    let mut rest = stripped;
    while let Some(pos) = rest.find("assert_eq!") {
        let after = &rest[pos + 10..];
        let trimmed = after.trim_start();
        if trimmed.starts_with('(') {
            if let Some((args, _)) = split_balanced_call_args(trimmed, 0)
                && args.len() >= 2
            {
                let a = args[0].trim();
                let b = args[1].trim();
                if !a.is_empty() && a == b && !a.contains('(') {
                    out.push(format!("assert_eq!({a}, {b})"));
                }
            }
        }
        rest = after;
    }

    // 3. close(x, x, ...) / assert_rel_close(x, x, ...) / assert_rel_below(x, x, ...) / assert_abs_below(x, x, ...)
    for c in extract_numeric_checks(stripped) {
        if !c.got_expr.is_empty() && c.got_expr == c.expected_expr && !c.got_expr.contains('(') {
            out.push(format!("{}({}, {}, ...)", c.helper, c.got_expr, c.expected_expr));
        }
    }
    out
}

/// Checks explicit machine-readable reference annotations (`// ref_val: <num>` or `// exact_ref: <num>`)
/// immediately preceding a numeric assertion line (`close` / `assert_rel_*` / `assert_abs_below`).
fn find_inline_ref_mismatches(src: &str) -> Vec<String> {
    let stripped = strip_rust_comments(src);
    let checks = extract_numeric_checks(&stripped);
    if checks.is_empty() {
        return Vec::new();
    }
    let lines: Vec<&str> = src.lines().collect();
    let mut mismatches = Vec::new();
    for c in checks {
        let Some(asserted) = c.expected_val else { continue };
        // Scan up to 2 preceding comment lines (and the assertion line's trailing comment).
        let start_line = c.line.saturating_sub(3);
        let end_line = c.line.min(lines.len());
        for ln in &lines[start_line..end_line] {
            let Some((_, comment)) = ln.split_once("//") else { continue };
            for tag in ["ref_val:", "ref_val =", "exact_ref:", "exact_ref ="] {
                if let Some(idx) = comment.find(tag) {
                    let tail = comment[idx + tag.len()..].trim();
                    let tok = tail.split(|ch: char| ch.is_whitespace() || ch == ',' || ch == ';' || ch == ')').next().unwrap_or("");
                    if let Some(ref_num) = parse_numeric_literal(tok) {
                        let scale = ref_num.abs().max(1e-12);
                        if (asserted - ref_num).abs() / scale > 1e-4 {
                            mismatches.push(format!(
                                "line {}: {} asserts expected={} but inline `{tag}` cites {}",
                                c.line, c.helper, asserted, ref_num
                            ));
                        }
                    }
                }
            }
        }
    }
    mismatches
}

fn check_private_leaks(src: &str) -> Vec<String> {
    let mut hits = Vec::new();
    for m in PRIVATE_LEAK_MARKERS {
        if src.contains(m) {
            hits.push((*m).to_string());
        }
    }
    let mut rest = src;
    while let Some(pos) = rest.find("todo_") {
        let after = &rest[pos..];
        let tok = after.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.')).next().unwrap_or("");
        if tok.ends_with(".md") {
            hits.push(tok.to_string());
            break;
        }
        rest = &after[5..];
    }
    hits
}

/// Runs all static anti-tampering checks on a single integration test file.
fn audit_test_file(rel: &str, src: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let stripped = strip_rust_comments(src);
    let module = rel.split('/').next().unwrap_or("");
    let is_perturbation = module == "perturbation";
    let is_helper = SUPPORT_HELPER_FILES.contains(&rel);

    if !is_perturbation && has_ignore_attr(&stripped) {
        issues.push(format!("omp/tests/{rel}: #[ignore] is prohibited outside omp/tests/perturbation/"));
    }
    for d in find_disabled_blocks(&stripped) {
        issues.push(format!("omp/tests/{rel}: disabled assertion block '{d}' is prohibited"));
    }
    for t in find_tautologies(&stripped) {
        issues.push(format!("omp/tests/{rel}: tautological assertion '{t}'"));
    }
    for m in find_inline_ref_mismatches(src) {
        issues.push(format!("omp/tests/{rel}: {m}"));
    }
    for leak in check_private_leaks(src) {
        issues.push(format!("omp/tests/{rel}: references private file '{leak}'"));
    }
    let src_lo = src.to_ascii_lowercase();
    for phrase in FORBIDDEN_TAMPER_PHRASES {
        if src_lo.contains(phrase) {
            issues.push(format!("omp/tests/{rel}: contains forbidden tampering phrase '{phrase}'"));
        }
    }

    if !is_helper {
        if count_test_attrs(&stripped) == 0 {
            issues.push(format!("omp/tests/{rel}: contains no #[test] function"));
        }
        let n_assert = count_assertions(&stripped);
        let uses_model_check = stripped.contains("model_check::")
            && (stripped.contains("expect(") || stripped.contains("expect_absent("));
        let has_delegate = uses_model_check || ASSERTION_DELEGATES.iter().any(|d| stripped.contains(d));
        if n_assert == 0 && !has_delegate {
            issues.push(format!("omp/tests/{rel}: contains zero assertions or validated delegates"));
        }
    }

    if PHYSICS_MODULES.contains(&module) && !is_helper {
        let header: String = src.lines().take(25).filter(|l| l.trim_start().starts_with("//!")).collect::<Vec<_>>().join("\n");
        if header.trim().len() < 30 {
            issues.push(format!(
                "omp/tests/{rel}: physics test lacks a `//!` header documenting its governing reference or analytic check"
            ));
        }
    }

    let allowed_ceiling = ALLOW_COARSE_REL_TOL
        .iter()
        .find(|&&(p, _)| p == rel)
        .map(|&(_, tol)| tol)
        .unwrap_or(REL_TOL_CEILING);
    for c in extract_numeric_checks(&stripped) {
        if matches!(c.helper.as_str(), "assert_rel_close" | "assert_rel_below")
            && let Some(tol) = c.tol_val
            && tol > allowed_ceiling * (1.0 + 1e-12)
        {
            issues.push(format!(
                "omp/tests/{rel}:{}: {} uses literal relative tolerance {tol:.3e} > ceiling {allowed_ceiling:.2}",
                c.line, c.helper
            ));
        }
    }

    issues
}

#[test]
fn all_integration_tests_pass_anti_tampering_and_provenance_audit() {
    let files = collect_integration_test_files();
    assert!(files.len() >= 1000, "unexpectedly low test file count: {}", files.len());

    let mut issues = Vec::new();
    let mut allowlist_hits = vec![false; ALLOW_COARSE_REL_TOL.len()];

    for (rel, path) in &files {
        let src = fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        issues.extend(audit_test_file(rel, &src));

        if let Some(idx) = ALLOW_COARSE_REL_TOL.iter().position(|&(p, _)| p == rel.as_str()) {
            let stripped = strip_rust_comments(&src);
            if extract_numeric_checks(&stripped).iter().any(|c| {
                matches!(c.helper.as_str(), "assert_rel_close" | "assert_rel_below")
                    && c.tol_val.is_some_and(|t| t > REL_TOL_CEILING)
            }) {
                allowlist_hits[idx] = true;
            }
        }
    }

    // Ratchet: allowlist entries must stay sorted and shrink whenever a test is tightened.
    for w in ALLOW_COARSE_REL_TOL.windows(2) {
        assert!(w[0].0 < w[1].0, "ALLOW_COARSE_REL_TOL is not sorted: {} >= {}", w[0].0, w[1].0);
    }
    for (idx, &(rel, _)) in ALLOW_COARSE_REL_TOL.iter().enumerate() {
        if !allowlist_hits[idx] {
            issues.push(format!(
                "ALLOW_COARSE_REL_TOL entry '{rel}' no longer needs > {REL_TOL_CEILING} — remove it from the allowlist"
            ));
        }
    }

    assert!(
        issues.is_empty(),
        "test-suite anti-tampering audit found {} issue(s):\n{}",
        issues.len(),
        issues.iter().take(40).cloned().collect::<Vec<_>>().join("\n"),
    );
}

#[test]
fn unit_tests_in_core_and_app_have_no_ignored_or_tautological_checks() {
    let root = workspace_root();
    let mut issues = Vec::new();
    for dir in [root.join("omp-core/src"), root.join("omp/src")] {
        walk_rs_files(&dir, &mut |path| {
            let Ok(src) = fs::read_to_string(path) else { return };
            let Some(idx) = src.find("#[cfg(test)]") else { return };
            let test_part = &src[idx..];
            let stripped = strip_rust_comments(test_part);
            let rel = path.strip_prefix(&root).unwrap_or(path).to_string_lossy().replace('\\', "/");
            if has_ignore_attr(&stripped) {
                issues.push(format!("{rel}: #[ignore] inside #[cfg(test)]"));
            }
            for d in find_disabled_blocks(&stripped) {
                issues.push(format!("{rel}: disabled block '{d}' inside #[cfg(test)]"));
            }
            for t in find_tautologies(&stripped) {
                issues.push(format!("{rel}: tautological assertion '{t}' inside #[cfg(test)]"));
            }
            for leak in check_private_leaks(test_part) {
                issues.push(format!("{rel}: references private file '{leak}' inside #[cfg(test)]"));
            }
        });
    }
    assert!(
        issues.is_empty(),
        "unit-test integrity audit found {} issue(s):\n{}",
        issues.len(),
        issues.join("\n"),
    );
}

#[test]
fn anti_tampering_self_test_catches_all_sabotage_patterns() {
    let ign = concat!("#[", "ignore]");
    let sabotaged = format!(
        r#"
        #[test]
        {ign}
        fn fake_physics_check() {{
            // exact_ref: 425.0
            assert_rel_close(got, 412.0, 0.45, "widened to pass");
            assert!(true);
            assert_eq!(got, got);
            if false {{ close(got, got, 1e-3, "dead"); }}
        }}
    "#
    );
    let errs = audit_test_file("thermal/sabotaged_case.rs", &sabotaged);
    assert!(errs.iter().any(|e| e.contains("#[ignore]")), "missed #[ignore]: {errs:?}");
    assert!(errs.iter().any(|e| e.contains("if false")), "missed if false: {errs:?}");
    assert!(errs.iter().any(|e| e.contains("assert!(true)")), "missed assert!(true): {errs:?}");
    assert!(errs.iter().any(|e| e.contains("assert_eq!(got, got)")), "missed self-eq: {errs:?}");
    assert!(errs.iter().any(|e| e.contains("close(got, got")), "missed close(x, x): {errs:?}");
    assert!(errs.iter().any(|e| e.contains("exact_ref:")), "missed inline ref mismatch: {errs:?}");
    assert!(errs.iter().any(|e| e.contains("widened to pass")), "missed tamper phrase: {errs:?}");
    assert!(errs.iter().any(|e| e.contains("lacks a `//!` header")), "missed doc provenance: {errs:?}");
    assert!(errs.iter().any(|e| e.contains("ceiling 0.25")), "missed rel-tol ceiling: {errs:?}");
}
