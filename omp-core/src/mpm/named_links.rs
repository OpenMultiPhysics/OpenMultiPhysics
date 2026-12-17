//! Named rigid-body coupling link discovery and validation for continuum and contact domains
//! (MPM, VBD, peridynamics, and hydroelastic contact).
//!
//! These domains couple two-way to rigid bodies named in text attributes (`coupled_bodies`,
//! `bodies`, `body`, `body_a`, `body_b`) rather than through wired mechanical interfaces.
//! Exposing resolved links lets the model map draw dashed named-link indicators, and emitting
//! non-error validator warnings flags typos or missing body names immediately.

use std::collections::HashSet;

use crate::issue::Issue;
use crate::model::{Component, Project, Value};

/// Attribute keys inspected for named rigid-body couplings on a given component kind.
///
/// Each entry is `(param_key, split_list, ignore_ground)`:
/// - `split_list`: split semicolon/comma-separated lists (e.g. `"PadA; PadB"`).
/// - `ignore_ground`: treat empty strings and `"ground"` (case-insensitive) as the static world.
fn body_link_keys(kind: &str) -> &'static [(&'static str, bool, bool)] {
    if kind == "mpm_domain" || kind.starts_with("mpm_") || kind == "vbd_body" || kind.starts_with("vbd_") {
        &[("coupled_bodies", true, false), ("bodies", true, false), ("body", false, false)]
    } else if kind == "peri_solid" || kind.starts_with("peri_") {
        &[("coupled_bodies", true, false), ("bodies", true, false), ("body", false, false)]
    } else if kind == "hydroelastic_contact" || kind.starts_with("hydroelastic_") {
        &[("body_a", false, true), ("body_b", false, true)]
    } else {
        &[]
    }
}

/// Iterates over `(param_key, body_name)` tokens referenced by `comp` via named-body attributes.
fn iter_named_body_tokens(comp: &Component) -> Vec<(&'static str, String)> {
    let mut tokens = Vec::new();
    for &(key, split_list, ignore_ground) in body_link_keys(&comp.kind) {
        let Some(Value::Text(raw)) = comp.params.get(key) else {
            continue;
        };
        if split_list {
            for piece in raw.split([';', ',']) {
                let name = piece.trim();
                if name.is_empty() || (ignore_ground && name.eq_ignore_ascii_case("ground")) {
                    continue;
                }
                tokens.push((key, name.to_string()));
            }
        } else {
            let name = raw.trim();
            if name.is_empty() || (ignore_ground && name.eq_ignore_ascii_case("ground")) {
                continue;
            }
            tokens.push((key, name.to_string()));
        }
    }
    tokens
}

/// Resolves all named rigid-body coupling links for MPM, VBD, peridynamics, and hydroelastic
/// components in `project`.
///
/// Returns deduplicated `(src_comp_id, target_comp_id, label)` tuples in deterministic project
/// component order, where `label` identifies the attribute carrying the named link (e.g.
/// `"coupled_bodies"`, `"body_a"`, `"body_b"`).
pub fn named_body_links(project: &Project) -> Vec<(u32, u32, String)> {
    let mut out = Vec::new();
    let mut seen: HashSet<(u32, u32, String)> = HashSet::new();
    for c in &project.components {
        if body_link_keys(&c.kind).is_empty() {
            continue;
        }
        for (key, name) in iter_named_body_tokens(c) {
            if let Some(target) = project.components.iter().find(|o| o.name == name && o.id != c.id) {
                let entry = (c.id, target.id, key.to_string());
                if seen.insert(entry.clone()) {
                    out.push(entry);
                }
            }
        }
    }
    out
}

/// Emits non-error validator warnings (`Issue { error: false, .. }`) whenever a named rigid body
/// referenced by an MPM, VBD, peridynamics, or hydroelastic component matches no component in
/// `project`.
///
/// Empty attributes and `"ground"` on hydroelastic contacts emit no warnings.
pub fn unmatched_body_link_warnings(project: &Project) -> Vec<Issue> {
    let mut out = Vec::new();
    let mut seen: HashSet<(u32, &'static str, String)> = HashSet::new();
    for c in &project.components {
        if body_link_keys(&c.kind).is_empty() {
            continue;
        }
        for (key, name) in iter_named_body_tokens(c) {
            if !project.components.iter().any(|o| o.name == name) && seen.insert((c.id, key, name.clone())) {
                out.push(Issue {
                    error: false,
                    comp: Some(c.id),
                    conn: None,
                    msg: format!(
                        "named body link '{key}' references '{name}', which matches no component in the project (check spelling or add the body)"
                    ),
                });
            }
        }
    }
    out
}
