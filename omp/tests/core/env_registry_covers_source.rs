//! Every `OMP_*` / `WBM_*` name that the source tree mentions as an environment variable is an entry (or an old name) of the
//! registry in `omp-env`, so a new variable cannot be added without a line in the table, and a typo in a name is found.
//!
//! What is walked: the workspace crates, `scripts/`, `.github/` and the bridge sources, by file type:
//! * `.rs`: the names inside string literals of code lines (comment lines are skipped, so a doc comment may speak of a name
//!   that does not exist yet);
//! * `.cpp`, `.h`, `.c`: the argument of `getenv("...")` only (the C++ macros `OMP_JOINT_*`, `OMP_HAVE_*`, ... are not
//!   variables);
//! * `.sh`, `.py`, `.ps1`, `.yml`, `.yaml`: every name outside comment lines, except CMake definitions (`-DOMP_...`).
//!
//! What is skipped on purpose: `chrono/`, `cantera/`, `solidcraft/` (other projects), `omp-env/` (the table itself), build
//! and output folders, hidden folders other than `.github`, names that end in `_` (prefixes of generated names such as `OMP_CAD_PARAM_<name>`), `OMP_REQUIRE_<id>` (derived
//! from the capability ids by `require_var`), the OpenMP standard names and the CMake variables listed in `NOT_ENV`.

use std::path::{Path, PathBuf};

/// Names that look like variables but are CMake variables or preprocessor definitions that the build passes on.
const NOT_ENV: &[&str] = &[
    "OMP_CANTERA_LIB",
    "OMP_CANTERA_LINK",
    "OMP_HAVE_FMI",
    "OMP_HAVE_FSI_TDPF",
    "OMP_HAVE_MULTICORE",
    "OMP_HAVE_OCC",
    "OMP_HAVE_PARDISOMKL",
    "OMP_HAVE_SENSOR",
];

const SKIP_DIRS: &[&str] = &[
    "target",
    "build",
    "dist",
    "node_modules",
    "venv",
    "site-packages",
    "chrono",
    "cantera",
    "solidcraft",
    "omp-env",
    "TEST_OUTPUT",
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("workspace root").to_path_buf()
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let path = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            if SKIP_DIRS.contains(&name.as_str()) || (name.starts_with('.') && name != ".github") {
                continue;
            }
            walk(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// The `OMP_` / `WBM_` names in `text` (a run of upper case letters, digits and `_` that starts at a word boundary).
fn names_in(text: &str) -> Vec<String> {
    let b = text.as_bytes();
    let is_word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let at_start = i == 0 || !is_word(b[i - 1]);
        // compared as bytes: `i` may be inside a multi-byte character of the text
        if at_start && (b[i..].starts_with(b"OMP_") || b[i..].starts_with(b"WBM_")) {
            let mut j = i;
            while j < b.len() && (b[j].is_ascii_uppercase() || b[j].is_ascii_digit() || b[j] == b'_') {
                j += 1;
            }
            // a lower case letter right after the run means a word such as `OMP_foo`, not a variable name
            if j == b.len() || !b[j].is_ascii_alphabetic() {
                let skip_define = b[..i].ends_with(b"-D") || b[..i].ends_with(b"-D ");
                if j - i > 4 && !skip_define {
                    out.push(text[i..j].to_string());
                }
            }
            i = j.max(i + 1);
        } else {
            i += 1;
        }
    }
    out
}

/// The text inside the double quotes of one line of Rust, escapes skipped.
fn string_literals(line: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    let mut escaped = false;
    for c in line.chars() {
        if inside {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                inside = false;
                out.push(' ');
            } else {
                out.push(c);
            }
        } else if c == '"' {
            inside = true;
        }
    }
    out
}

/// The text that `getenv("...")` takes on one line of C or C++.
fn getenv_arguments(line: &str) -> String {
    let mut out = String::new();
    let mut rest = line;
    while let Some(p) = rest.find("getenv(") {
        let after = rest[p + 7..].trim_start();
        if let Some(body) = after.strip_prefix('"') {
            if let Some(end) = body.find('"') {
                out.push_str(&body[..end]);
                out.push(' ');
            }
        }
        rest = &rest[p + 7..];
    }
    out
}

fn known(name: &str) -> bool {
    omp_env::is_known(name)
        || name.ends_with('_')
        || name.starts_with("OMP_REQUIRE_")
        || NOT_ENV.contains(&name)
}

#[test]
fn every_variable_name_in_the_source_is_in_the_registry() {
    let root = root();
    let mut files = Vec::new();
    for d in [
        "omp", "omp-core", "omp-demos", "omp-render", "omp-ui", "omp-shim", "omp-ipc", "omp-gpu", "omp-fmu",
        "omp-cubecl-rt", "omp-sparse-accel", "wbm", "lbm", "mpm", "vbd", "cad", "pyomp", "web", "scripts", ".github",
    ] {
        walk(&root.join(d), &mut files);
    }
    files.sort();
    let mut unknown: Vec<String> = Vec::new();
    let mut scanned = 0usize;
    for f in &files {
        let ext = f.extension().and_then(|e| e.to_str()).unwrap_or("");
        if !matches!(ext, "rs" | "cpp" | "h" | "c" | "sh" | "py" | "ps1" | "yml" | "yaml") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(f) else { continue };
        scanned += 1;
        for (n, line) in text.lines().enumerate() {
            let t = line.trim_start();
            let relevant = match ext {
                "rs" if t.starts_with("//") => String::new(),
                "rs" => string_literals(line),
                "cpp" | "h" | "c" => getenv_arguments(line),
                _ if t.starts_with('#') => String::new(),
                _ => line.to_string(),
            };
            for name in names_in(&relevant) {
                if !known(&name) {
                    let rel = f.strip_prefix(&root).unwrap_or(f).display();
                    let hint = omp_env::suggest(&name, &[]).map(|s| format!(" (did you mean {s}?)")).unwrap_or_default();
                    unknown.push(format!("{rel}:{}: {name}{hint}", n + 1));
                }
            }
        }
    }
    assert!(scanned > 500, "the walk found only {scanned} source files; is the workspace layout different?");
    assert!(
        unknown.is_empty(),
        "environment variable names that are not in omp-env/src/table.rs (add an entry, or an alias for an old name):\n{}",
        unknown.join("\n")
    );
}

#[test]
fn the_openmp_standard_list_is_the_same_in_both_places() {
    assert_eq!(omp::capabilities::OPENMP_STANDARD_VARS, omp_env::EXTERNAL_STANDARD);
}

#[test]
fn the_names_whose_values_may_be_reported_are_marked_in_the_table() {
    use std::collections::BTreeSet;
    // an OpenMP standard name (OMP_NUM_THREADS) is not an entry; an old name is never listed (its value is ignored)
    let listed: BTreeSet<&str> = omp::capabilities::PUBLIC_VALUE_VARS
        .iter()
        .filter(|n| !omp_env::EXTERNAL_STANDARD.contains(*n))
        .map(|n| {
            assert!(omp_env::find_alias(n).is_none(), "{n} is an old name and cannot be a public value");
            omp_env::find(n).unwrap_or_else(|| panic!("{n} is in PUBLIC_VALUE_VARS but not in the registry")).name
        })
        .collect();
    let marked: BTreeSet<&str> = omp_env::VARS.iter().filter(|v| v.public_value).map(|v| v.name).collect();
    assert_eq!(listed, marked, "PUBLIC_VALUE_VARS and the public_value entries of the table must name the same variables");
}
