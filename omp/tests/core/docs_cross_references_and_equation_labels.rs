//! Documentation pages (component reference pages and manual sections): every cross reference resolves and every equation
//! label is unique and referenced correctly. Structural check of `omp::docs`, no numerical reference.
//!
//! Markdown dialect of the viewer (`app/markdown.rs`): `[[kind]]` / `[[kind|text]]` link to a component reference page,
//! `[[manual:Title]]` to a manual section, `[[example:id]]` to an example; a display equation carries the label
//! `{#eq:name}` and `(@eq:name)` refers to it on the same page. A link to an unknown kind would render as plain text
//! and a dangling equation reference as a broken number, so both are errors. A component page is its summary, notes and
//! attribute help; a manual page is one section.
//!
//! The scanner is a plain string scanner: it finds `[[` ... `]]` on one line without nested brackets, `{#eq:` ... `}` and
//! `(@eq:` ... `)`.

use omp::docs::{LICENSES, LICENSES_SECTION, component_doc, manual};
use omp::library::{def, library};
use std::collections::HashSet;

/// Targets of `[[...]]` references in `text` (the part before `|`, trimmed).
fn link_targets(text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut rest = text;
    while let Some(i) = rest.find("[[") {
        let after = &rest[i + 2..];
        let Some(j) = after.find("]]") else { break };
        let body = &after[..j];
        if !body.contains('\n') && !body.contains('[') && !body.contains(']') {
            let target = body.split_once('|').map_or(body, |(a, _)| a).trim();
            out.push(target.to_string());
        }
        rest = &after[j + 2..];
    }
    out
}

/// Texts between `open` and the next `close` on the same line, for each occurrence.
fn delimited(text: &str, open: &str, close: char) -> Vec<String> {
    let mut out = vec![];
    let mut rest = text;
    while let Some(i) = rest.find(open) {
        let after = &rest[i + open.len()..];
        let end = after.find(close).filter(|&e| !after[..e].contains('\n'));
        match end {
            Some(e) => {
                out.push(after[..e].to_string());
                rest = &after[e + close.len_utf8()..];
            }
            None => rest = after,
        }
    }
    out
}

/// Problems of one page.
fn check_page(page: &str, text: &str, titles: &HashSet<&str>, demo_ids: &HashSet<&str>, problems: &mut Vec<String>) {
    for t in link_targets(text) {
        if let Some(title) = t.strip_prefix("manual:") {
            if !titles.contains(title.trim()) {
                problems.push(format!("{page}: [[{t}]] names no manual section"));
            }
        } else if let Some(id) = t.strip_prefix("example:") {
            if !demo_ids.contains(id.trim()) {
                problems.push(format!("{page}: [[{t}]] names no example id"));
            }
        } else if def(&t).is_none() {
            problems.push(format!("{page}: [[{t}]] is not a library kind"));
        }
    }
    let labels = delimited(text, "{#eq:", '}');
    let mut seen = HashSet::new();
    for l in &labels {
        if l.is_empty() || l.contains(char::is_whitespace) {
            problems.push(format!("{page}: bad equation label '{{#eq:{l}}}'"));
        } else if !seen.insert(l.clone()) {
            problems.push(format!("{page}: equation label '{l}' is defined twice"));
        }
    }
    for r in delimited(text, "(@eq:", ')') {
        if !seen.contains(&r) {
            problems.push(format!("{page}: (@eq:{r}) refers to no equation label on the page"));
        }
    }
}

fn manual_titles() -> Vec<&'static str> {
    manual().iter().map(|(t, _)| *t).collect()
}

#[test]
fn scanner_finds_references_and_labels() {
    assert_eq!(
        link_targets("a [[body]] b [[manual:Contact|see this]] c [[ example:x ]] [[ no close"),
        vec!["body", "manual:Contact", "example:x"]
    );
    assert_eq!(delimited("$$ a $$ {#eq:one}\n\n$$ b $$ {#eq:two} (@eq:one) (@eq:)", "{#eq:", '}'), vec!["one", "two"]);
    assert_eq!(delimited("see (@eq:one) and (@eq:two)", "(@eq:", ')'), vec!["one", "two"]);
}

#[test]
fn manual_sections_have_unique_titles_and_the_licenses_section_is_kept() {
    let titles = manual_titles();
    let unique: HashSet<&str> = titles.iter().copied().collect();
    assert_eq!(unique.len(), titles.len(), "duplicate manual section titles: {titles:?}");
    assert_eq!(LICENSES_SECTION, "Licenses and acknowledgements", "other pages and the CLI refer to this title");
    let (t, text) = *manual().last().unwrap();
    assert_eq!(t, LICENSES_SECTION, "the licenses section is the last one");
    assert_eq!(text, LICENSES);
    assert!(text.contains("MIT License"), "the notice carries the license text");
}

#[test]
fn manual_pages_have_valid_cross_references_and_equation_labels() {
    let titles: HashSet<&str> = manual_titles().into_iter().collect();
    let demo_ids: HashSet<&str> = omp::demos::demos().iter().map(|d| d.id).collect();
    let mut problems = vec![];
    for (title, text) in manual() {
        if title == LICENSES_SECTION {
            continue; // third-party license texts, not written in the documentation dialect
        }
        check_page(&format!("manual '{title}'"), text, &titles, &demo_ids, &mut problems);
    }
    assert!(problems.is_empty(), "{} problems:\n{}", problems.len(), problems.join("\n"));
}

#[test]
fn component_pages_have_valid_cross_references_and_equation_labels() {
    let titles: HashSet<&str> = manual_titles().into_iter().collect();
    let demo_ids: HashSet<&str> = omp::demos::demos().iter().map(|d| d.id).collect();
    let mut problems = vec![];
    for d in library() {
        let doc = component_doc(d);
        let mut page = format!("{}\n\n{}", doc.summary, doc.notes);
        for (_, _, _, _, help) in &doc.params {
            page.push_str("\n\n");
            page.push_str(help);
        }
        check_page(&format!("component '{}'", d.kind), &page, &titles, &demo_ids, &mut problems);
    }
    assert!(problems.is_empty(), "{} problems:\n{}", problems.len(), problems.join("\n"));
}
