//! Shared reference-manifest builder, Rust assertion scanner, SHA-256 hasher, and tamper detector
//! for the `meta` test suite.
//!
//! The canonical manifest lives at `omp/tests/meta/reference_manifest.json` and pins:
//! - Every `omp::demos::expected::expected()` entry's `(value, tol_kind, tol)`.
//! - Every `omp::scorecard::benchmarks()` entry's `(tol_pct, formula_sha256)`.
//! - Every `omp/tests/cross_solver/data/*.json` dataset's SHA-256 content digest.
//! - Every integration test file under `omp/tests/` (excluding `common/`, `meta/`, `main.rs`):
//!   `#[test]` function count, total assertion count, and every numeric literal `(helper, expected, tol)`
//!   extracted from `close`, `assert_abs_below`, `assert_rel_close`, and `assert_rel_below` calls.
//!
//! When a legitimate change adds new tests, tightens tolerances, or intentionally corrects a
//! documented reference, regenerate the manifest and inspect its diff in code review:
//! ```text
//! OMP_UPDATE_REFERENCE_MANIFEST=1 cargo test --release -p omp --test meta -- regenerate_reference_manifest --ignored --nocapture
//! ```

use omp::demos::expected::{Stat, Tol, expected};
use omp::scorecard::benchmarks;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const MANIFEST_VERSION: u32 = 1;

/// Workspace root directory (parent of `omp/`).
pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("omp crate lives directly inside workspace root")
        .to_path_buf()
}

/// `omp/tests/` directory.
pub fn tests_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests")
}

/// Path to `omp/tests/meta/reference_manifest.json`.
pub fn manifest_path() -> PathBuf {
    tests_root().join("meta").join("reference_manifest.json")
}

/// Pure-Rust FIPS 180-4 SHA-256 digest formatted as 64 lower-case hex characters.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

/// Replaces `// ...` and `/* ... */` comments with spaces while keeping newlines and string/char
/// literals intact (handles nested Rust block comments and raw strings `r#"..."#`).
pub fn strip_rust_comments(src: &str) -> String {
    let b = src.as_bytes();
    let n = b.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        // Line comment
        if b[i] == b'/' && i + 1 < n && b[i + 1] == b'/' {
            out.push(b' ');
            out.push(b' ');
            i += 2;
            while i < n && b[i] != b'\n' {
                out.push(b' ');
                i += 1;
            }
            continue;
        }
        // Block comment (nested in Rust)
        if b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
            let mut depth = 1usize;
            out.push(b' ');
            out.push(b' ');
            i += 2;
            while i < n && depth > 0 {
                if b[i] == b'/' && i + 1 < n && b[i + 1] == b'*' {
                    depth += 1;
                    out.push(b' ');
                    out.push(b' ');
                    i += 2;
                } else if b[i] == b'*' && i + 1 < n && b[i + 1] == b'/' {
                    depth -= 1;
                    out.push(b' ');
                    out.push(b' ');
                    i += 2;
                } else {
                    out.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                    i += 1;
                }
            }
            continue;
        }
        // Raw string literal: r"...", r#"..."#, br#"..."#
        if (b[i] == b'r' || (b[i] == b'b' && i + 1 < n && b[i + 1] == b'r'))
            && (i == 0 || !is_ident_byte(b[i - 1]))
        {
            let start = i;
            let mut j = if b[i] == b'b' { i + 2 } else { i + 1 };
            let mut hashes = 0usize;
            while j < n && b[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < n && b[j] == b'"' {
                j += 1;
                out.extend_from_slice(&b[start..j]);
                while j < n {
                    let ch = b[j];
                    out.push(ch);
                    j += 1;
                    if ch == b'"' {
                        let mut matched = 0usize;
                        while matched < hashes && j + matched < n && b[j + matched] == b'#' {
                            matched += 1;
                        }
                        if matched == hashes {
                            out.extend_from_slice(&b[j..j + hashes]);
                            j += hashes;
                            break;
                        }
                    }
                }
                i = j;
                continue;
            }
        }
        // Char literal containing quote: '"' or '\''
        if b[i] == b'\'' {
            if i + 2 < n && b[i + 1] != b'\\' && b[i + 2] == b'\'' {
                out.extend_from_slice(&b[i..i + 3]);
                i += 3;
                continue;
            }
            if i + 3 < n && b[i + 1] == b'\\' && b[i + 3] == b'\'' {
                out.extend_from_slice(&b[i..i + 4]);
                i += 4;
                continue;
            }
        }
        // Regular string literal
        if b[i] == b'"' {
            out.push(b'"');
            i += 1;
            let mut esc = false;
            while i < n {
                let ch = b[i];
                out.push(ch);
                i += 1;
                if esc {
                    esc = false;
                } else if ch == b'\\' {
                    esc = true;
                } else if ch == b'"' {
                    break;
                }
            }
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8(out).expect("strip_rust_comments preserves valid UTF-8")
}

#[inline]
pub fn is_ident_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Extracted numeric assertion call from comment-stripped Rust source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExtractedNumericCheck {
    pub helper: String,
    pub line: usize,
    pub got_expr: String,
    pub expected_expr: String,
    pub expected_val: Option<f64>,
    pub tol_expr: String,
    pub tol_val: Option<f64>,
}

/// Compact pinned representation of a single numeric check in `reference_manifest.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinnedCheck {
    pub helper: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tol: Option<f64>,
}

/// Parses a plain numeric Rust float/int literal (optional leading `-`/`+`, underscores, and `f64`/`f32` suffix).
pub fn parse_numeric_literal(expr: &str) -> Option<f64> {
    let mut s = expr.trim();
    if s.is_empty() {
        return None;
    }
    // Strip enclosing single pair of parens like `(-1.0)`
    while s.starts_with('(') && s.ends_with(')') {
        let inner = &s[1..s.len() - 1];
        if inner.bytes().fold(0i32, |d, c| match c {
            b'(' => d + 1,
            b')' => d - 1,
            _ => d,
        }) == 0
        {
            s = inner.trim();
        } else {
            break;
        }
    }
    for suf in ["_f64", "f64", "_f32", "f32"] {
        if let Some(stripped) = s.strip_suffix(suf) {
            s = stripped;
            break;
        }
    }
    let cleaned = s.replace('_', "");
    if cleaned.is_empty() {
        return None;
    }
    let bytes = cleaned.as_bytes();
    let start = usize::from(bytes[0] == b'+' || bytes[0] == b'-');
    if start >= bytes.len() || !bytes[start].is_ascii_digit() {
        return None;
    }
    cleaned.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Extracts all calls to `close`, `assert_abs_below`, `assert_rel_close`, and `assert_rel_below`
/// from comment-stripped Rust source text.
pub fn extract_numeric_checks(stripped: &str) -> Vec<ExtractedNumericCheck> {
    const HELPERS: [&str; 4] = ["close", "assert_abs_below", "assert_rel_close", "assert_rel_below"];
    let bytes = stripped.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut line = 1usize;

    while i < n {
        if bytes[i] == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        // Skip string literals so helper names inside messages are ignored.
        if bytes[i] == b'"' {
            i += 1;
            let mut esc = false;
            while i < n {
                if bytes[i] == b'\n' {
                    line += 1;
                }
                if esc {
                    esc = false;
                } else if bytes[i] == b'\\' {
                    esc = true;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < n && is_ident_byte(bytes[i]) {
                i += 1;
            }
            let ident = &stripped[start..i];
            let prev_is_method = start > 0 && (bytes[start - 1] == b'.');
            let prev_is_fn_def = start >= 3 && stripped[..start].trim_end().ends_with("fn");
            if !prev_is_method && !prev_is_fn_def && HELPERS.contains(&ident) {
                let mut k = i;
                while k < n && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < n && bytes[k] == b'(' {
                    if let Some((args, _end)) = split_balanced_call_args(stripped, k) {
                        if args.len() >= 3 {
                            let got_expr = args[0].trim().to_string();
                            let expected_expr = args[1].trim().to_string();
                            let tol_expr = args[2].trim().to_string();
                            out.push(ExtractedNumericCheck {
                                helper: ident.to_string(),
                                line,
                                got_expr,
                                expected_val: parse_numeric_literal(&expected_expr),
                                expected_expr,
                                tol_val: parse_numeric_literal(&tol_expr),
                                tol_expr,
                            });
                        }
                    }
                }
            }
            continue;
        }
        i += 1;
    }
    out
}

/// Splits top-level comma-separated arguments inside `(...)` starting at `open_paren`.
pub fn split_balanced_call_args(src: &str, open_paren: usize) -> Option<(Vec<String>, usize)> {
    let b = src.as_bytes();
    if open_paren >= b.len() || b[open_paren] != b'(' {
        return None;
    }
    let mut args = Vec::new();
    let mut depth = 1usize;
    let mut i = open_paren + 1;
    let mut arg_start = i;
    while i < b.len() && depth > 0 {
        match b[i] {
            b'"' => {
                i += 1;
                let mut esc = false;
                while i < b.len() {
                    if esc {
                        esc = false;
                    } else if b[i] == b'\\' {
                        esc = true;
                    } else if b[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            b'\'' if i + 2 < b.len() && b[i + 1] != b'\\' && b[i + 2] == b'\'' => {
                i += 3;
                continue;
            }
            b'\'' if i + 3 < b.len() && b[i + 1] == b'\\' && b[i + 3] == b'\'' => {
                i += 4;
                continue;
            }
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    let tail = src[arg_start..i].trim();
                    if !tail.is_empty() || !args.is_empty() {
                        args.push(tail.to_string());
                    }
                    return Some((args, i + 1));
                }
            }
            b',' if depth == 1 => {
                args.push(src[arg_start..i].trim().to_string());
                arg_start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Counts `#[test]` attributes in comment-stripped Rust source.
pub fn count_test_attrs(stripped: &str) -> usize {
    let mut count = 0usize;
    let mut rest = stripped;
    while let Some(pos) = rest.find("#[") {
        let after = &rest[pos + 2..];
        let Some(end) = after.find(']') else { break };
        let body = after[..end].trim();
        let is_test = body == "test"
            || body.ends_with("::test")
            || body.starts_with("test(")
            || body.starts_with("tokio::test");
        if is_test {
            count += 1;
        }
        rest = &after[end + 1..];
    }
    count
}

/// Counts real assertion invocations in comment-stripped Rust source.
pub fn count_assertions(stripped: &str) -> usize {
    const CALLS: [&str; 12] = [
        "assert!",
        "assert_eq!",
        "assert_ne!",
        "close(",
        "assert_abs_below(",
        "assert_rel_close(",
        "assert_rel_below(",
        "assert_run_finite(",
        "assert_finite(",
        "assert_close(",
        "assert_approx",
        "assert_within",
    ];
    let bytes = stripped.as_bytes();
    let n = bytes.len();
    let mut total = 0usize;
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'"' {
            i += 1;
            let mut esc = false;
            while i < n {
                if esc {
                    esc = false;
                } else if bytes[i] == b'\\' {
                    esc = true;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        let mut matched = false;
        if bytes[i].is_ascii() && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let tail = &bytes[i..];
            for pat in CALLS {
                if tail.starts_with(pat.as_bytes()) {
                    let prev_dot = i > 0 && bytes[i - 1] == b'.';
                    let prev_fn = i >= 3 && stripped[..i].trim_end().ends_with("fn");
                    if !prev_dot && !prev_fn {
                        total += 1;
                        i += pat.len();
                        matched = true;
                        break;
                    }
                }
            }
        }
        if !matched {
            i += 1;
        }
    }
    total
}

/// Lists all integration test `.rs` files under `omp/tests/` (excluding `common/`, `meta/`, and
/// module `main.rs` registries), sorted lexicographically by workspace-relative path.
pub fn collect_integration_test_files() -> Vec<(String, PathBuf)> {
    let root = tests_root();
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(&root) else { return out };
    for mod_ent in rd.flatten() {
        let mod_path = mod_ent.path();
        if !mod_path.is_dir() {
            continue;
        }
        let Some(mod_name) = mod_path.file_name().and_then(|s| s.to_str()) else { continue };
        if matches!(mod_name, "common" | "meta") {
            continue;
        }
        walk_rs_files(&mod_path, &mut |p| {
            if p.file_name().and_then(|s| s.to_str()) == Some("main.rs") {
                return;
            }
            let rel = p
                .strip_prefix(&root)
                .unwrap_or(p)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, p.to_path_buf()));
        });
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

pub fn walk_rs_files(dir: &Path, visit: &mut impl FnMut(&Path)) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            walk_rs_files(&p, visit);
        } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
            visit(&p);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinnedExpected {
    pub value: f64,
    pub tol_kind: String,
    pub tol: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinnedScorecard {
    pub tol_pct: f64,
    pub formula_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinnedTestFile {
    pub test_fns: usize,
    pub assertions: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<PinnedCheck>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReferenceManifest {
    pub version: u32,
    pub expected_entries: BTreeMap<String, PinnedExpected>,
    pub scorecard_benchmarks: BTreeMap<String, PinnedScorecard>,
    pub cross_solver_datasets: BTreeMap<String, String>,
    pub integration_tests: BTreeMap<String, PinnedTestFile>,
}

fn stat_key(s: &Stat) -> String {
    format!("{s:?}")
}

/// Computes the canonical [`ReferenceManifest`] from the current workspace tree and compiled tables.
pub fn compute_current_manifest() -> ReferenceManifest {
    // 1. Expected-value table (omp-demos/src/expected/*.rs)
    let mut expected_entries = BTreeMap::new();
    let mut seen_counts: BTreeMap<String, usize> = BTreeMap::new();
    for e in expected() {
        let base_key = format!("{}[{}]|{}|{}|{}|{:?}", e.id, e.case, e.comp, e.channel, stat_key(&e.stat), e.series);
        let occ = seen_counts.entry(base_key.clone()).or_insert(0);
        let key = if *occ == 0 { base_key } else { format!("{base_key}#{occ}") };
        *occ += 1;
        let (tol_kind, tol) = match e.tol {
            Tol::Rel(r) => ("rel".to_string(), r),
            Tol::Abs(a) => ("abs".to_string(), a),
        };
        expected_entries.insert(key, PinnedExpected { value: e.value, tol_kind, tol });
    }

    // 2. Built-in verification scorecard (omp-core/src/scorecard.rs)
    let mut scorecard_benchmarks = BTreeMap::new();
    for b in benchmarks() {
        scorecard_benchmarks.insert(
            b.id.to_string(),
            PinnedScorecard {
                tol_pct: b.tol_pct,
                formula_sha256: sha256_hex(format!("{}|{}|{}", b.quantity, b.unit, b.formula).as_bytes()),
            },
        );
    }

    // 3. Cross-solver JSON reference datasets (omp/tests/cross_solver/data/*.json)
    let mut cross_solver_datasets = BTreeMap::new();
    let data_dir = tests_root().join("cross_solver").join("data");
    if let Ok(rd) = fs::read_dir(&data_dir) {
        let mut paths: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        paths.sort();
        for p in paths {
            if let (Some(stem), Ok(raw)) = (p.file_stem().and_then(|s| s.to_str()), fs::read(&p)) {
                // Normalize CRLF -> LF so hashes are identical across Linux, macOS, and Windows.
                let norm: Vec<u8> = raw.into_iter().filter(|&b| b != b'\r').collect();
                cross_solver_datasets.insert(stem.to_string(), sha256_hex(&norm));
            }
        }
    }

    // 4. All integration test files under omp/tests/
    let mut integration_tests = BTreeMap::new();
    for (rel, path) in collect_integration_test_files() {
        let src = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read test file {}: {e}", path.display()));
        integration_tests.insert(rel, summarize_test_source(&src));
    }

    ReferenceManifest {
        version: MANIFEST_VERSION,
        expected_entries,
        scorecard_benchmarks,
        cross_solver_datasets,
        integration_tests,
    }
}

/// Builds the manifest summary for one Rust test source file.
pub fn summarize_test_source(src: &str) -> PinnedTestFile {
    let stripped = strip_rust_comments(src);
    let test_fns = count_test_attrs(&stripped);
    let assertions = count_assertions(&stripped);
    let checks = extract_numeric_checks(&stripped)
        .into_iter()
        .filter(|c| c.expected_val.is_some() || c.tol_val.is_some())
        .map(|c| PinnedCheck { helper: c.helper, expected: c.expected_val, tol: c.tol_val })
        .collect();
    PinnedTestFile { test_fns, assertions, checks }
}

/// Compares a `current` manifest against the `pinned` baseline and reports every tampering or drift
/// finding. Tightening a tolerance strictly downward is reported separately only when the caller
/// asks for strict sync; tampering (widened tolerances, modified reference targets, removed tests,
/// dropped assertions, altered cross-solver JSON hashes) is ALWAYS a hard error.
pub fn diff_manifests(pinned: &ReferenceManifest, current: &ReferenceManifest) -> Vec<String> {
    let mut issues = Vec::new();
    if pinned.version != current.version {
        issues.push(format!("manifest version mismatch: pinned {}, current {}", pinned.version, current.version));
    }

    // 1. Expected-value table checks
    for (k, p) in &pinned.expected_entries {
        match current.expected_entries.get(k) {
            None => issues.push(format!("expected table entry REMOVED: {k}")),
            Some(c) => {
                if p.value.to_bits() != c.value.to_bits() {
                    issues.push(format!(
                        "expected table reference value CHANGED for {k}: pinned {:.12e}, now {:.12e}",
                        p.value, c.value
                    ));
                }
                if p.tol_kind != c.tol_kind {
                    issues.push(format!(
                        "expected table tolerance kind CHANGED for {k}: pinned {}, now {}",
                        p.tol_kind, c.tol_kind
                    ));
                } else if c.tol > p.tol * (1.0 + 1e-12) {
                    issues.push(format!(
                        "expected table tolerance WIDENED for {k}: pinned {}({:.3e}), now {}({:.3e})",
                        p.tol_kind, p.tol, c.tol_kind, c.tol
                    ));
                }
            }
        }
    }
    for k in current.expected_entries.keys() {
        if !pinned.expected_entries.contains_key(k) {
            issues.push(format!(
                "new expected table entry UNPINNED: {k} (run manifest updater after verifying against reference)"
            ));
        }
    }

    // 2. Scorecard benchmark checks
    for (id, p) in &pinned.scorecard_benchmarks {
        match current.scorecard_benchmarks.get(id) {
            None => issues.push(format!("scorecard benchmark REMOVED: {id}")),
            Some(c) => {
                if c.tol_pct > p.tol_pct * (1.0 + 1e-12) {
                    issues.push(format!(
                        "scorecard benchmark '{id}' tolerance WIDENED: pinned {:.4e}%, now {:.4e}%",
                        p.tol_pct, c.tol_pct
                    ));
                }
                if c.formula_sha256 != p.formula_sha256 {
                    issues.push(format!(
                        "scorecard benchmark '{id}' quantity/unit/formula CHANGED (review reference derivation)"
                    ));
                }
            }
        }
    }
    for id in current.scorecard_benchmarks.keys() {
        if !pinned.scorecard_benchmarks.contains_key(id) {
            issues.push(format!("new scorecard benchmark UNPINNED: {id}"));
        }
    }

    // 3. Cross-solver JSON reference datasets
    for (stem, p_hash) in &pinned.cross_solver_datasets {
        match current.cross_solver_datasets.get(stem) {
            None => issues.push(format!("cross-solver reference dataset REMOVED: {stem}.json")),
            Some(c_hash) if c_hash != p_hash => {
                issues.push(format!(
                    "cross-solver reference dataset MODIFIED: {stem}.json (sha256 {p_hash} -> {c_hash})"
                ));
            }
            _ => {}
        }
    }
    for stem in current.cross_solver_datasets.keys() {
        if !pinned.cross_solver_datasets.contains_key(stem) {
            issues.push(format!("new cross-solver reference dataset UNPINNED: {stem}.json"));
        }
    }

    // 4. Integration test files
    for (rel, p) in &pinned.integration_tests {
        match current.integration_tests.get(rel) {
            None => issues.push(format!("integration test file REMOVED: omp/tests/{rel}")),
            Some(c) => {
                if c.test_fns < p.test_fns {
                    issues.push(format!(
                        "omp/tests/{rel}: #[test] function count DROPPED ({} -> {})",
                        p.test_fns, c.test_fns
                    ));
                }
                if c.assertions < p.assertions {
                    issues.push(format!(
                        "omp/tests/{rel}: assertion count DROPPED ({} -> {})",
                        p.assertions, c.assertions
                    ));
                }
                diff_pinned_checks(rel, &p.checks, &c.checks, &mut issues);
            }
        }
    }
    for rel in current.integration_tests.keys() {
        if !pinned.integration_tests.contains_key(rel) {
            issues.push(format!(
                "new integration test file UNPINNED: omp/tests/{rel} (run manifest updater after verifying references)"
            ));
        }
    }

    issues
}

/// Checks per-file numeric checks `(helper, expected, tol)` against their pinned baseline.
/// Tightening a tolerance (`c.tol < p.tol`) is allowed; widening a tolerance, changing a pinned
/// `expected` literal, or removing numeric checks is reported as tampering.
fn diff_pinned_checks(rel: &str, pinned: &[PinnedCheck], current: &[PinnedCheck], issues: &mut Vec<String>) {
    if pinned.is_empty() {
        return;
    }
    if current.len() < pinned.len() {
        issues.push(format!(
            "omp/tests/{rel}: numeric assertion check count DROPPED ({} -> {})",
            pinned.len(),
            current.len()
        ));
    }
    // Compare aligned prefix when lengths match or current grew by appending; if reordered, fall back
    // to multiset matching by (helper, expected) so moving a test inside a file does not false-fail
    // while still catching any modified expected value or widened tolerance.
    if pinned.len() == current.len() {
        let mut exact_order_issues = Vec::new();
        for (idx, (p, c)) in pinned.iter().zip(current.iter()).enumerate() {
            if p.helper != c.helper {
                exact_order_issues.push(format!(
                    "omp/tests/{rel} check #{idx}: helper changed ({} -> {})",
                    p.helper, c.helper
                ));
                continue;
            }
            if p.expected.map(f64::to_bits) != c.expected.map(f64::to_bits) {
                exact_order_issues.push(format!(
                    "omp/tests/{rel} check #{idx} ({}): expected reference CHANGED ({:?} -> {:?})",
                    p.helper, p.expected, c.expected
                ));
            }
            if let (Some(pt), Some(ct)) = (p.tol, c.tol)
                && ct > pt * (1.0 + 1e-12)
            {
                exact_order_issues.push(format!(
                    "omp/tests/{rel} check #{idx} ({}): tolerance WIDENED ({pt:.3e} -> {ct:.3e})",
                    p.helper
                ));
            }
        }
        if exact_order_issues.is_empty() {
            return;
        }
        // If only reordered (every pinned check has an exact or strictly tighter match in `current`),
        // accept the reorder; otherwise emit the exact diff.
        if !checks_are_reordered_subset(pinned, current) {
            issues.extend(exact_order_issues);
        }
    } else if !checks_are_reordered_subset(pinned, current) {
        // Report which specific pinned checks no longer have an untampered match.
        let mut used = BTreeSet::new();
        for (idx, p) in pinned.iter().enumerate() {
            let found = current.iter().enumerate().position(|(j, c)| {
                !used.contains(&j) && check_compatible(p, c)
            });
            match found {
                Some(j) => {
                    used.insert(j);
                }
                None => {
                    issues.push(format!(
                        "omp/tests/{rel} check #{idx} ({} expected={:?} tol={:?}): missing, reference altered, or tolerance widened",
                        p.helper, p.expected, p.tol
                    ));
                }
            }
        }
    }
}

fn check_compatible(pinned: &PinnedCheck, current: &PinnedCheck) -> bool {
    if pinned.helper != current.helper {
        return false;
    }
    if pinned.expected.map(f64::to_bits) != current.expected.map(f64::to_bits) {
        return false;
    }
    match (pinned.tol, current.tol) {
        (Some(pt), Some(ct)) => ct <= pt * (1.0 + 1e-12),
        (Some(_), None) => false, // literal tolerance replaced by an unpinned variable!
        (None, _) => true,
    }
}

fn checks_are_reordered_subset(pinned: &[PinnedCheck], current: &[PinnedCheck]) -> bool {
    let mut used = vec![false; current.len()];
    for p in pinned {
        if let Some(j) = current.iter().enumerate().position(|(j, c)| !used[j] && check_compatible(p, c)) {
            used[j] = true;
        } else {
            return false;
        }
    }
    true
}

/// Maintainer helper to regenerate `omp/tests/meta/reference_manifest.json` after verifying new
/// tests or corrected references. Marked `#[ignore]` and guarded by `OMP_UPDATE_REFERENCE_MANIFEST=1`
/// so normal `cargo test` runs never mutate the manifest.
#[test]
#[ignore = "maintainer tool: run with OMP_UPDATE_REFERENCE_MANIFEST=1 to refresh reference_manifest.json"]
fn regenerate_reference_manifest() {
    assert_eq!(
        std::env::var("OMP_UPDATE_REFERENCE_MANIFEST").as_deref(),
        Ok("1"),
        "set OMP_UPDATE_REFERENCE_MANIFEST=1 to overwrite omp/tests/meta/reference_manifest.json"
    );
    let m = compute_current_manifest();
    let json = serde_json::to_string_pretty(&m).expect("serialize reference manifest") + "\n";
    let path = manifest_path();
    fs::write(&path, json).unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
    eprintln!(
        "wrote {} ({} expected entries, {} scorecard benchmarks, {} cross-solver datasets, {} test files)",
        path.display(),
        m.expected_entries.len(),
        m.scorecard_benchmarks.len(),
        m.cross_solver_datasets.len(),
        m.integration_tests.len(),
    );
}
