//! Names quoted in the user documentation and in the assistant system prompt resolve against the
//! code they describe.
//!
//! The READMEs and the assistant prompt are read by people and by the assistant model to decide
//! which command, example, tool or interface to use. A name that no longer exists sends the reader
//! (or the model) to a failure that the model check cannot report. Reference: the registries
//! themselves, that is the usage text of `omp-cli`, `omp::demos::demos()`, `omp::library::library()`
//! and `omp::mcp::tools::tool_defs()`. There is no numerical tolerance; every comparison is an
//! exact set membership or an exact integer equality.
//!
//! Scope of the checks
//!   1. `omp-cli <subcommand>` in code spans and fenced blocks names a subcommand of the usage text
//!      (the documented deprecated alias `certify` is allowed).
//!   2. The example id that follows run / check / render / export / audio / ... is a registered
//!      example.
//!   3. Quoted interface or attribute names that follow a component kind in the prompt
//!      (`kind 'a' / 'b'`) exist on that kind.
//!   4. Tool-like names in the prompt (verb_object) are registered tools, study keys, kinds or a
//!      short list of words that are not tool names.
//!   5. Kind-prefixed names in the prompt resolve to a kind, an example, a tool or a study key.
//!   6. Counts quoted next to what they count (tools, benchmarks, library components) equal the
//!      registry size.
//!
//! Counts of examples per complexity class are intentionally not asserted: the example list grows
//! with every change set, and the registry is the source of truth for them.

use omp::demos::demos;
use omp::library::{def, library};
use omp::mcp::tools::tool_defs;
use std::collections::BTreeSet;
use std::path::PathBuf;

fn doc(rel: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {}: {e}", p.display()))
}

fn is_id_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Maximal runs of `[A-Za-z0-9_]` that start with a lowercase letter.
fn words(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut cur = String::new();
    for c in text.chars().chain(std::iter::once(' ')) {
        if is_id_char(c) {
            cur.push(c);
        } else {
            if cur.starts_with(|c: char| c.is_ascii_lowercase()) {
                out.insert(cur.clone());
            }
            cur.clear();
        }
    }
    out
}

/// Commands of the `omp-cli` usage text: first word of each line indented by exactly two spaces.
fn cli_usage() -> (String, BTreeSet<String>) {
    let exe = env!("CARGO_BIN_EXE_omp-cli");
    let out = std::process::Command::new(exe).arg("--help").output().expect("omp-cli runs");
    let mut text = String::from_utf8_lossy(&out.stdout).to_string();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    let mut cmds = BTreeSet::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("  ")
            && rest.starts_with(|c: char| c.is_ascii_lowercase())
        {
            let w: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '-').collect();
            cmds.insert(w);
        }
    }
    (text, cmds)
}

/// Text of every inline code span and every fenced block of a markdown file, one entry each.
fn code_segments(md: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut fenced = false;
    for line in md.lines() {
        if line.trim_start().trim_start_matches('>').trim_start().starts_with("```") {
            fenced = !fenced;
            continue;
        }
        if fenced {
            out.push(line.to_string());
        } else {
            for (i, seg) in line.split('`').enumerate() {
                if i % 2 == 1 {
                    out.push(seg.to_string());
                }
            }
        }
    }
    out
}

/// `(subcommand, next positional word)` pairs for every `omp-cli` in the segment.
fn cli_calls(seg: &str) -> Vec<(String, Option<String>)> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(k) = seg[from..].find("omp-cli") {
        let at = from + k;
        from = at + "omp-cli".len();
        let before = seg[..at].chars().next_back();
        let after = seg[from..].chars().next();
        // skip `omp-cli-foo`, `omp-clip`, `x/omp-cli` path pieces and the bare word at the end
        if before.is_some_and(|c| is_id_char(c) || c == '-' || c == '/')
            || after.is_some_and(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            continue;
        }
        let mut toks = seg[from..].split_whitespace().peekable();
        if toks.peek() == Some(&"--") {
            toks.next();
        }
        let Some(cmd) = toks.next() else { continue };
        if !cmd.starts_with(|c: char| c.is_ascii_lowercase()) {
            continue;
        }
        let cmd: String = cmd.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '-').collect();
        // Only the immediate positional token after `<cmd>` can be an example id; tokens after `--flag` are option values.
        let arg =
            toks.next().filter(|t| !t.starts_with('-')).map(|t| t.trim_end_matches(['`', ')', ';', ',']).to_string());
        out.push((cmd, arg));
    }
    out
}

#[test]
fn documented_cli_subcommands_exist_in_usage_text() {
    let (usage, cmds) = cli_usage();
    assert!(cmds.len() >= 20, "usage text lists only {} commands:\n{usage}", cmds.len());
    // documented alias of `attest`, mentioned as deprecated
    let alias = ["certify"];
    let mut missing = Vec::new();
    let mut seen = 0usize;
    for file in ["../README.md", "README.md"] {
        for seg in code_segments(&doc(file)) {
            for (cmd, _) in cli_calls(&seg) {
                seen += 1;
                if !cmds.contains(&cmd) && !alias.contains(&cmd.as_str()) {
                    missing.push(format!(
                        "{file}: `omp-cli {cmd}` (usage commands: {})",
                        cmds.iter().cloned().collect::<Vec<_>>().join(" ")
                    ));
                }
            }
        }
    }
    assert!(seen >= 40, "only {seen} omp-cli invocations found; the extraction is broken");
    assert!(missing.is_empty(), "documented subcommands missing from `omp-cli --help`:\n{}", missing.join("\n"));
}

#[test]
fn documented_example_ids_are_registered() {
    let ids: BTreeSet<String> = demos().iter().map(|d| d.id.to_string()).collect();
    // verbs whose first positional argument is an example id or a model file
    let verbs = [
        "run",
        "check",
        "render",
        "export",
        "audio",
        "export-usd",
        "export-fmu",
        "visuals",
        "psycho",
        "opt",
        "mc",
        "doe",
        "show",
    ];
    let mut missing = Vec::new();
    let mut checked = 0usize;
    for file in ["../README.md", "README.md"] {
        for seg in code_segments(&doc(file)) {
            for (cmd, arg) in cli_calls(&seg) {
                if !verbs.contains(&cmd.as_str()) {
                    continue;
                }
                let Some(arg) = arg else { continue };
                // file names, placeholders and ellipses are not ids
                if arg.is_empty() || !arg.chars().all(is_id_char) || !arg.starts_with(|c: char| c.is_ascii_lowercase())
                {
                    continue;
                }
                checked += 1;
                if !ids.contains(&arg) {
                    missing.push(format!("{file}: `omp-cli {cmd} {arg}`"));
                }
            }
        }
    }
    assert!(checked >= 10, "only {checked} example ids found in the docs; the extraction is broken");
    assert!(
        missing.is_empty(),
        "example ids quoted in the docs are not registered ({} examples exist):\n{}",
        ids.len(),
        missing.join("\n")
    );
}

/// Quoted interface or attribute identifiers chained after a kind: `kind 'a' / 'b'`, `kind ('a', 'b')`.
fn quoted_after(text: &str, at: usize) -> Vec<String> {
    let rest = &text[at..];
    // A quote directly touching the kind name is a closing quote of the kind itself (e.g. `'shaft' / 'housing'`).
    if rest.starts_with('\'') {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut s = rest.trim_start();
    if let Some(r) = s.strip_prefix('(') {
        s = r.trim_start();
    }
    loop {
        let Some(r) = s.strip_prefix('\'') else { break };
        let Some(end) = r.find('\'') else { break };
        let name = &r[..end];
        let is_member_id = !name.is_empty()
            && name.len() <= 40
            && name.starts_with(|c: char| c.is_ascii_lowercase())
            && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
        if !is_member_id {
            break;
        }
        out.push(name.to_string());
        let after = r[end + 1..].trim_start();
        match after.strip_prefix('/').or_else(|| after.strip_prefix(',')) {
            Some(n) => s = n.trim_start(),
            None => break,
        }
    }
    out
}

/// Words of the prompt that look like names of the registries but are not.
const NOT_NAMES: &[&str] = &[
    // phrases and helpers in prose, not tool names
    "add_1d",
    "add_2d",
    "add_3d",
    "add_builtin",
    "add_contact_sensors",
    "add_custom",
    "apply_deck",
    "check_set",
    "connect_to",
    "import_csv",
    "list_builtins",
    "mesh_expr",
    // attribute of cfd_domain (the verb "probe" comes from the probe_line tool)
    "probe_sampling",
    // macro name used inside the prompt source
    "trace_text",
    "cfd_text",
    // field of a component record, interface list of a kind family, attribute of a joint clamp
    "mag_regions",
    "rom_data",
    "fe_part",
    "ref_mass",
];

#[test]
fn prompt_interface_and_attribute_quotes_exist_on_the_kind() {
    let text = doc("src/mcp/prompt.rs");
    let mut missing = Vec::new();
    let mut checked = 0usize;
    for d in library() {
        let kind = d.kind;
        let mut from = 0;
        while let Some(k) = text[from..].find(kind) {
            let at = from + k;
            from = at + kind.len();
            let before = text[..at].chars().next_back();
            let after = text[from..].chars().next();
            if before.is_some_and(|c| is_id_char(c) || c == '\'') || after.is_some_and(|c| is_id_char(c) || c == '\'') {
                continue;
            }
            for name in quoted_after(&text, from) {
                checked += 1;
                let known = d.interfaces.iter().any(|i| i.name == name) || d.params.iter().any(|p| p.key == name);
                if !known {
                    let ifs: Vec<_> = d.interfaces.iter().map(|i| i.name.as_str()).collect();
                    missing.push(format!("{kind} '{name}' (interfaces: {})", ifs.join(", ")));
                }
            }
        }
    }
    assert!(checked >= 20, "only {checked} quoted names found after kinds; the extraction is broken");
    assert!(
        missing.is_empty(),
        "prompt quotes interface or attribute names the kind does not have:\n{}",
        missing.join("\n")
    );
}

#[test]
fn prompt_tool_names_are_registered_tools() {
    let text = doc("src/mcp/prompt.rs");
    let tools: BTreeSet<&str> = tool_defs().iter().map(|t| t.name).collect();
    assert!(tools.len() >= 100, "tool registry unexpectedly small: {}", tools.len());
    let verbs: BTreeSet<&str> = tools.iter().filter_map(|t| t.split('_').next()).collect();
    let kinds: BTreeSet<&str> = library().iter().map(|d| d.kind).collect();
    let study_keys = set_study_keys();
    let mut missing = Vec::new();
    for w in words(&text) {
        let Some((verb, _)) = w.split_once('_') else { continue };
        if !verbs.contains(verb) || w.ends_with('_') {
            continue;
        }
        if tools.contains(w.as_str())
            || kinds.contains(w.as_str())
            || study_keys.contains(&w)
            || NOT_NAMES.contains(&w.as_str())
        {
            continue;
        }
        missing.push(w);
    }
    assert!(
        missing.is_empty(),
        "prompt names tools that are not registered ({} tools exist): {}",
        tools.len(),
        missing.join(", ")
    );
}

/// Property keys of the `set_study` tool schema.
fn set_study_keys() -> BTreeSet<String> {
    let t = tool_defs().iter().find(|t| t.name == "set_study").expect("set_study tool");
    t.schema.get("properties").and_then(|p| p.as_object()).map(|o| o.keys().cloned().collect()).unwrap_or_default()
}

#[test]
fn prompt_kind_prefixed_names_resolve() {
    let text = doc("src/mcp/prompt.rs");
    let kinds: BTreeSet<String> = library().iter().map(|d| d.kind.to_string()).collect();
    let tools: BTreeSet<String> = tool_defs().iter().map(|t| t.name.to_string()).collect();
    let ids: BTreeSet<String> = demos().iter().map(|d| d.id.to_string()).collect();
    let study = set_study_keys();
    // prefixes shared by at least five kinds (el_, th_, gas_, mag_, ...)
    let mut count = std::collections::BTreeMap::<&str, usize>::new();
    for k in &kinds {
        if let Some((p, _)) = k.split_once('_') {
            *count.entry(p).or_default() += 1;
        }
    }
    let prefixes: BTreeSet<&str> = count.into_iter().filter(|(_, n)| *n >= 5).map(|(p, _)| p).collect();
    assert!(prefixes.contains("el") && prefixes.contains("th"), "kind prefixes not found: {prefixes:?}");
    let mut missing = Vec::new();
    for w in words(&text) {
        let Some((p, _)) = w.split_once('_') else { continue };
        // a trailing underscore is a wildcard such as `ctl_life_*`
        if !prefixes.contains(p) || w.ends_with('_') {
            continue;
        }
        if kinds.contains(&w)
            || tools.contains(&w)
            || ids.contains(&w)
            || study.contains(&w)
            || NOT_NAMES.contains(&w.as_str())
        {
            continue;
        }
        missing.push(w);
    }
    assert!(
        missing.is_empty(),
        "kind-like names in the prompt that no kind, example, tool or study key has: {}",
        missing.join(", ")
    );
}

/// Integer written directly before `suffix` (digits only), for each occurrence in `text`.
fn counts_before(text: &str, suffix: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(k) = text[from..].find(suffix) {
        let at = from + k;
        from = at + suffix.len();
        let digits: String =
            text[..at].chars().rev().take_while(|c| c.is_ascii_digit()).collect::<Vec<_>>().into_iter().rev().collect();
        if let Ok(n) = digits.parse::<usize>() {
            let line = text[..at].matches('\n').count() + 1;
            out.push((line, n));
        }
    }
    out
}

#[test]
fn documented_counts_match_registries() {
    let n_tools = tool_defs().len();
    let n_bench = omp::scorecard::benchmarks().len();
    let n_kinds = library().len();
    let (usage, _) = cli_usage();
    let mut wrong = Vec::new();
    let mut found = 0usize;
    for file in ["../README.md", "README.md"] {
        let t = doc(file);
        for (suffix, want, what) in [
            (" tools", n_tools, "tools"),
            ("-case", n_bench, "scorecard cases"),
            (" library components", n_kinds, "library components"),
        ] {
            for (line, n) in counts_before(&t, suffix) {
                // " tools" is also used for unrelated things; only count claims about the MCP server
                let l = t.lines().nth(line - 1).unwrap_or("");
                if suffix == " tools" && !l.contains("omp-mcp") && !l.contains("MCP") {
                    continue;
                }
                if suffix == "-case" && !l.contains("cenario") && !l.contains("corecard") && !l.contains("verification")
                {
                    continue;
                }
                found += 1;
                if n != want {
                    wrong.push(format!("{file}:{line}: says {n} {what}, registry has {want}"));
                }
            }
        }
    }
    for (line, n) in counts_before(&usage, " built-in analytic benchmarks") {
        found += 1;
        if n != n_bench {
            wrong.push(format!(
                "omp-cli usage text line {line}: says {n} built-in analytic benchmarks, scorecard has {n_bench}"
            ));
        }
    }
    assert!(found >= 4, "only {found} documented counts found; the extraction is broken");
    assert!(wrong.is_empty(), "documented counts differ from the registries:\n{}", wrong.join("\n"));
    // the kinds named in `def` and `library` agree
    assert!(library().iter().all(|d| def(d.kind).is_some()), "library() contains a kind that def() cannot find");
}
