//! Comparing an environment with the table: which names are set, which are unknown (with the nearest known name), which
//! old names are in use.

use crate::{ALIASES, EXTERNAL_STANDARD, VARS, Var, find, find_alias};
use std::collections::BTreeSet;

/// Only names with these prefixes are checked: the variables of other programs are none of our business.
pub const PREFIXES: [&str; 2] = ["OMP_", "WBM_"];

/// A set name that is not in the table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unknown {
    pub name: String,
    /// the nearest known name (at most two edits away)
    pub suggestion: Option<String>,
}

/// A set name that is an old name of another variable: it is ignored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OldName {
    pub name: String,
    /// the variable to use
    pub replacement: &'static str,
}

/// The result of a scan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EnvScan {
    /// the entries that are set under their own name, sorted
    pub set: Vec<&'static Var>,
    pub unknown: Vec<Unknown>,
    /// old names that are set; their values are ignored
    pub old_names_in_use: Vec<OldName>,
    /// OpenMP standard names that are set (never reported as unknown)
    pub external_standard: Vec<String>,
}

/// Edit distance (insert, delete, replace) of two names.
pub fn distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != cb);
            cur.push(sub.min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

/// The nearest known name (entries, aliases and `extra`) within two edits; ties go to the first in sorted order.
pub fn suggest(name: &str, extra: &[String]) -> Option<String> {
    let upper = name.to_ascii_uppercase();
    let mut best: Option<(usize, String)> = None;
    let candidates = VARS
        .iter()
        .map(|v| v.name.to_string())
        .chain(ALIASES.iter().map(|a| a.name.to_string()))
        .chain(extra.iter().cloned());
    for c in candidates {
        let d = distance(&upper, &c);
        if d <= 2 && d > 0 && best.as_ref().is_none_or(|(bd, bn)| d < *bd || (d == *bd && c < *bn)) {
            best = Some((d, c));
        }
    }
    best.map(|(_, n)| n)
}

fn checked(name: &str) -> bool {
    PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Scans a list of variable names. `extra_known` are names derived at run time that are valid although they are not
/// entries (for example `OMP_REQUIRE_<capability id>`); they are never unknown and are offered as suggestions.
pub fn scan_names<I, S>(names: I, extra_known: &[String]) -> EnvScan
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut scan = EnvScan::default();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut set: BTreeSet<&'static str> = BTreeSet::new();
    for n in names {
        let name = n.as_ref();
        if !checked(name) || !seen.insert(name.to_string()) {
            continue;
        }
        let external = EXTERNAL_STANDARD.contains(&name);
        if external {
            scan.external_standard.push(name.to_string());
        }
        if let Some(v) = find(name) {
            set.insert(v.name);
        } else if let Some(a) = find_alias(name) {
            scan.old_names_in_use.push(OldName { name: name.to_string(), replacement: a.canonical });
        } else if external || extra_known.iter().any(|k| k == name) {
            // an OpenMP standard name, or a name derived at run time: valid
        } else {
            scan.unknown.push(Unknown { name: name.to_string(), suggestion: suggest(name, extra_known) });
        }
    }
    scan.set = set.into_iter().filter_map(find).collect();
    scan.unknown.sort_by(|a, b| a.name.cmp(&b.name));
    scan.old_names_in_use.sort_by(|a, b| a.name.cmp(&b.name));
    scan.external_standard.sort();
    scan
}

/// Scans the environment of this process.
pub fn scan_process_env(extra_known: &[String]) -> EnvScan {
    let names: Vec<String> = std::env::vars_os().filter_map(|(k, _)| k.into_string().ok()).collect();
    scan_names(names, extra_known)
}

impl Unknown {
    /// `OMP_X is not a known variable; did you mean OMP_Y?`
    pub fn message(&self) -> String {
        match &self.suggestion {
            Some(s) => format!("{} is not a known variable; did you mean {s}?", self.name),
            None => format!("{} is not a known variable", self.name),
        }
    }
}

impl OldName {
    /// `OMP_OLD is an old name and its value is ignored; use OMP_NEW`
    pub fn message(&self) -> String {
        format!("{} is an old name and its value is ignored; use {}", self.name, self.replacement)
    }
}
