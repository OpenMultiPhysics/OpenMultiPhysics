//! Small markdown renderer for the documentation viewer and the example descriptions.
//!
//! Dialect: `#`/`##`/`###` headings; bullets (`- `, `* `, legacy `• `, nested by 2-space indent); numbered lists
//! (`1. `); `**bold**`, `*italic*`, `` `code` ``; inline math `$...$`; display math `$$ ... $$` on its own line,
//! numbered (1), (2)... with an optional label `{#eq:name}` that `(@eq:name)` refers to; links `[text](https://...)`;
//! cross references `[[kind]]`, `[[kind|text]]`, `[[manual:Section title]]`, `[[example:id]]`; tables with a header
//! separator line; paragraphs separated by blank lines. Backticked component kind ids become links to the reference
//! page. Plain text with "\n\n" paragraphs and "• " bullets renders as well.
//!
//! Math is a LaTeX subset converted to Unicode text (Greek letters, super- and subscripts, fractions, roots, accents,
//! common operators). Parsed blocks are cached per text hash, so showing a page costs little per frame.

use eframe::egui::{self, Align, Color32, FontId, RichText, Sense, text::{LayoutJob, TextFormat}, vec2};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Target of a link the user clicked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DocLink {
    /// reference page of a component kind
    Component(String),
    /// manual section by title
    Manual(String),
    /// example model by id
    Example(String),
    Url(String),
}

impl Default for DocLink {
    fn default() -> Self {
        DocLink::Url(String::new())
    }
}

/// Math text runs: (text, vertical position: 0 normal, 1 raised, -1 lowered).
type Runs = Vec<(String, i8)>;

#[derive(Clone)]
enum Span {
    Text { t: String, bold: bool, italic: bool, code: bool },
    Math(Runs),
    Link { label: String, link: DocLink },
    EqRef(String),
}

#[derive(Clone)]
enum Block {
    Heading(u8, Vec<Span>),
    Para(Vec<Span>),
    Item { depth: usize, marker: String, spans: Vec<Span> },
    Table { head: Vec<Vec<Span>>, rows: Vec<Vec<Vec<Span>>> },
    Eq { num: usize, runs: Runs },
    Code(String),
    Rule,
}

/// Search highlight and match-navigation state threaded through one or more [`show_search`] calls on a page.
pub struct SearchHighlight<'a> {
    /// Lowercased search query (empty disables highlighting).
    pub query_lower: &'a str,
    /// Zero-based index of the active match on the current page.
    pub active: usize,
    /// When true, scrolls the active match into view during this frame.
    pub scroll_to_active: bool,
    /// Running count of matches rendered so far on this page.
    pub count: usize,
}

impl<'a> SearchHighlight<'a> {
    pub fn none() -> Self {
        Self { query_lower: "", active: 0, scroll_to_active: false, count: 0 }
    }
}

/// Renders `text` and returns the link the user clicked this frame, if any.
pub fn show(ui: &mut egui::Ui, id_salt: impl Hash + std::fmt::Debug, text: &str) -> Option<DocLink> {
    let mut none = SearchHighlight::none();
    show_search(ui, id_salt, text, &mut none)
}

/// Renders `text` with optional search highlighting and match navigation, returning any clicked link.
pub fn show_search(ui: &mut egui::Ui, id_salt: impl Hash + std::fmt::Debug, text: &str, search: &mut SearchHighlight<'_>) -> Option<DocLink> {
    let blocks = cached(ui.ctx(), text);
    let mut clicked = None;
    ui.push_id(id_salt, |ui| {
        for (bi, b) in blocks.iter().enumerate() {
            render_block(ui, bi, b, &mut clicked, bi == 0, search);
        }
    });
    clicked
}

/// Counts non-overlapping case-insensitive occurrences of `needle_lower` in `haystack`.
pub fn count_ci_matches(haystack: &str, needle_lower: &str) -> usize {
    find_ci_ranges(haystack, needle_lower).len()
}

/// Non-overlapping byte ranges in `haystack` matching `needle_lower` case-insensitively.
/// Always returns valid UTF-8 char boundaries in `haystack`.
fn find_ci_ranges(haystack: &str, needle_lower: &str) -> Vec<(usize, usize)> {
    if needle_lower.is_empty() || haystack.is_empty() {
        return Vec::new();
    }
    if haystack.is_ascii() && needle_lower.is_ascii() {
        let hb = haystack.as_bytes();
        let nb = needle_lower.as_bytes();
        if nb.len() > hb.len() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i + nb.len() <= hb.len() {
            if hb[i..i + nb.len()].eq_ignore_ascii_case(nb) {
                out.push((i, i + nb.len()));
                i += nb.len();
            } else {
                i += 1;
            }
        }
        return out;
    }
    let needle_chars: Vec<char> = needle_lower.chars().collect();
    if needle_chars.is_empty() {
        return Vec::new();
    }
    let mut lower_chars: Vec<(char, usize, usize)> = Vec::with_capacity(haystack.len());
    for (byte_start, ch) in haystack.char_indices() {
        let byte_end = byte_start + ch.len_utf8();
        for lc in ch.to_lowercase() {
            lower_chars.push((lc, byte_start, byte_end));
        }
    }
    if needle_chars.len() > lower_chars.len() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i + needle_chars.len() <= lower_chars.len() {
        if (0..needle_chars.len()).all(|k| lower_chars[i + k].0 == needle_chars[k]) {
            let start = lower_chars[i].1;
            let end = lower_chars[i + needle_chars.len() - 1].2;
            out.push((start, end));
            i += needle_chars.len();
        } else {
            i += 1;
        }
    }
    out
}

/// Headings of a text: (level 1..3, title), for a section index.
#[allow(dead_code)]
pub fn headings(text: &str) -> Vec<(u8, String)> {
    cached_headings(text)
}

#[allow(dead_code)]
fn cached_headings(text: &str) -> Vec<(u8, String)> {
    let mut v = vec![];
    for l in text.lines() {
        let t = l.trim_start();
        let n = t.chars().take_while(|c| *c == '#').count();
        if (1..=3).contains(&n) && t[n..].starts_with(' ') {
            v.push((n as u8, t[n..].trim().to_string()));
        }
    }
    v
}

fn cached(ctx: &egui::Context, text: &str) -> Arc<Vec<Block>> {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut h);
    let key = egui::Id::unique(("omp_markdown_cache", h.finish()));
    if let Some(b) = ctx.data_mut(|d| d.get_temp::<Arc<Vec<Block>>>(key)) {
        return b;
    }
    let b = Arc::new(parse(text));
    ctx.data_mut(|d| d.insert_temp(key, b.clone()));
    b
}

// ---------------------------------------------------------------------------------------------------------------
// block parser
// ---------------------------------------------------------------------------------------------------------------

fn parse(text: &str) -> Vec<Block> {
    let lines: Vec<&str> = text.lines().collect();
    let mut blocks: Vec<Block> = vec![];
    let mut para: Vec<&str> = vec![];
    let mut labels: Vec<(String, usize)> = vec![];
    let mut neq = 0usize;
    // equation label per Eq block (parallel to the Eq blocks in order)
    let mut i = 0;
    fn flush(para: &mut Vec<&str>, blocks: &mut Vec<Block>) {
        if !para.is_empty() {
            let joined = para.join("\n");
            blocks.push(Block::Para(inline(&joined)));
            para.clear();
        }
    }
    while i < lines.len() {
        let raw = lines[i];
        let t = raw.trim();
        if t.is_empty() {
            flush(&mut para, &mut blocks);
            i += 1;
            continue;
        }
        if t.starts_with("```") {
            flush(&mut para, &mut blocks);
            let mut code = String::new();
            i += 1;
            while i < lines.len() && !lines[i].trim().starts_with("```") {
                if !code.is_empty() {
                    code.push('\n');
                }
                code.push_str(lines[i]);
                i += 1;
            }
            i += 1;
            blocks.push(Block::Code(code));
            continue;
        }
        if t.starts_with("$$") {
            flush(&mut para, &mut blocks);
            let mut body = t.to_string();
            // multi-line display math: gather until the closing $$
            while body[2..].find("$$").is_none() && i + 1 < lines.len() {
                i += 1;
                body.push(' ');
                body.push_str(lines[i].trim());
            }
            i += 1;
            let rest = &body[2..];
            if let Some(end) = rest.find("$$") {
                let tex = rest[..end].trim();
                let tail = rest[end + 2..].trim();
                neq += 1;
                if let Some(l) = tail.strip_prefix("{#").and_then(|s| s.strip_suffix('}')) {
                    labels.push((l.trim().to_string(), neq));
                }
                blocks.push(Block::Eq { num: neq, runs: tex_runs(tex) });
            } else {
                para.push(t);
            }
            continue;
        }
        if t.chars().all(|c| c == '-') && t.len() >= 3 || t == "***" {
            flush(&mut para, &mut blocks);
            blocks.push(Block::Rule);
            i += 1;
            continue;
        }
        let hn = t.chars().take_while(|c| *c == '#').count();
        if (1..=3).contains(&hn) && t[hn..].starts_with(' ') {
            flush(&mut para, &mut blocks);
            blocks.push(Block::Heading(hn as u8, inline(t[hn..].trim())));
            i += 1;
            continue;
        }
        if t.starts_with('|') {
            flush(&mut para, &mut blocks);
            let mut rows: Vec<Vec<String>> = vec![];
            while i < lines.len() && lines[i].trim().starts_with('|') {
                rows.push(split_cells(lines[i].trim()));
                i += 1;
            }
            let is_sep = |r: &Vec<String>| !r.is_empty() && r.iter().all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' ')));
            let has_sep = rows.len() >= 2 && is_sep(&rows[1]);
            let head = if has_sep { rows.remove(0) } else { vec![] };
            if has_sep {
                rows.remove(0);
            }
            let body: Vec<Vec<Vec<Span>>> = rows.iter().filter(|r| !is_sep(r)).map(|r| r.iter().map(|c| inline(c)).collect()).collect();
            blocks.push(Block::Table { head: head.iter().map(|c| inline(c)).collect(), rows: body });
            continue;
        }
        let indent = raw.len() - raw.trim_start().len();
        if let Some((marker, rest)) = list_marker(t) {
            flush(&mut para, &mut blocks);
            let mut text = rest.to_string();
            i += 1;
            // continuation lines: indented deeper than the marker, not a new item or block
            while i < lines.len() {
                let n = lines[i];
                let nt = n.trim();
                let ni = n.len() - n.trim_start().len();
                if nt.is_empty() || ni <= indent || list_marker(nt).is_some() || nt.starts_with('#') || nt.starts_with('|') || nt.starts_with("$$") {
                    break;
                }
                text.push(' ');
                text.push_str(nt);
                i += 1;
            }
            blocks.push(Block::Item { depth: indent / 2, marker, spans: inline(&text) });
            continue;
        }
        para.push(t);
        i += 1;
    }
    flush(&mut para, &mut blocks);
    resolve_eq_refs(&mut blocks, &labels);
    blocks
}

fn split_cells(line: &str) -> Vec<String> {
    let inner = line.trim().trim_start_matches('|');
    let inner = inner.strip_suffix('|').unwrap_or(inner);
    inner.split('|').map(|c| c.trim().to_string()).collect()
}

/// "- x", "* x", "• x" or "12. x" -> (marker to show, text).
fn list_marker(t: &str) -> Option<(String, &str)> {
    for p in ["- ", "* ", "• "] {
        if let Some(r) = t.strip_prefix(p) {
            return Some(("•".to_string(), r.trim_start()));
        }
    }
    let d = t.chars().take_while(|c| c.is_ascii_digit()).count();
    if (1..=3).contains(&d) && t[d..].starts_with(". ") {
        return Some((format!("{}.", &t[..d]), t[d + 2..].trim_start()));
    }
    None
}

fn resolve_eq_refs(blocks: &mut [Block], labels: &[(String, usize)]) {
    let fix = |spans: &mut Vec<Span>| {
        for s in spans.iter_mut() {
            if let Span::EqRef(n) = s {
                let t = match labels.iter().find(|(l, _)| l == n) {
                    Some((_, k)) => format!("({k})"),
                    None => "(?)".to_string(),
                };
                *s = Span::Text { t, bold: false, italic: false, code: false };
            }
        }
    };
    for b in blocks.iter_mut() {
        match b {
            Block::Heading(_, s) | Block::Para(s) | Block::Item { spans: s, .. } => fix(s),
            Block::Table { head, rows } => {
                head.iter_mut().for_each(&fix);
                rows.iter_mut().flatten().for_each(&fix);
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// inline parser
// ---------------------------------------------------------------------------------------------------------------

fn inline(s: &str) -> Vec<Span> {
    let c: Vec<char> = s.chars().collect();
    let mut out = vec![];
    inline_into(&c, false, false, &mut out);
    // merge adjacent plain runs of equal style
    let mut merged: Vec<Span> = vec![];
    for sp in out {
        if let (Some(Span::Text { t: pt, bold: pb, italic: pi, code: pc }), Span::Text { t, bold, italic, code }) = (merged.last_mut(), &sp)
            && pb == bold
            && pi == italic
            && pc == code
        {
            pt.push_str(t);
            continue;
        }
        merged.push(sp);
    }
    merged
}

fn find_seq(c: &[char], from: usize, pat: &[char]) -> Option<usize> {
    if pat.is_empty() || c.len() < pat.len() {
        return None;
    }
    (from..=c.len() - pat.len()).find(|&k| c[k..k + pat.len()] == *pat)
}

fn push_text(out: &mut Vec<Span>, buf: &mut String, bold: bool, italic: bool) {
    if !buf.is_empty() {
        out.push(Span::Text { t: std::mem::take(buf), bold, italic, code: false });
    }
}

fn inline_into(c: &[char], bold: bool, italic: bool, out: &mut Vec<Span>) {
    let mut buf = String::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        let prev_alnum = i > 0 && c[i - 1].is_alphanumeric();
        // escapes
        if ch == '\\' && i + 1 < c.len() && matches!(c[i + 1], '*' | '$' | '`' | '[' | ']' | '\\' | '_' | '#' | '|') {
            buf.push(c[i + 1]);
            i += 2;
            continue;
        }
        // bold
        if ch == '*' && c.get(i + 1) == Some(&'*') && c.get(i + 2).is_some_and(|x| !x.is_whitespace()) {
            if let Some(e) = find_seq(c, i + 2, &['*', '*']) {
                push_text(out, &mut buf, bold, italic);
                inline_into(&c[i + 2..e], true, italic, out);
                i = e + 2;
                continue;
            }
        }
        // italic
        if ch == '*' && !prev_alnum && !(i > 0 && c[i - 1] == '_') && c.get(i + 1).is_some_and(|x| x.is_alphanumeric()) {
            let close = (i + 2..c.len()).find(|&k| c[k] == '*' && !c[k - 1].is_whitespace() && c.get(k + 1) != Some(&'*') && !c.get(k + 1).is_some_and(|x| x.is_alphanumeric()));
            if let Some(e) = close {
                push_text(out, &mut buf, bold, italic);
                inline_into(&c[i + 1..e], bold, true, out);
                i = e + 1;
                continue;
            }
        }
        // code, auto-linking component kinds
        if ch == '`' {
            if let Some(e) = (i + 1..c.len()).find(|&k| c[k] == '`') {
                push_text(out, &mut buf, bold, italic);
                let code: String = c[i + 1..e].iter().collect();
                if omp::library::def(&code).is_some() {
                    out.push(Span::Link { label: code.clone(), link: DocLink::Component(code) });
                } else {
                    out.push(Span::Text { t: code, bold, italic, code: true });
                }
                i = e + 1;
                continue;
            }
        }
        // inline math
        if ch == '$' && c.get(i + 1).is_some_and(|x| !x.is_whitespace() && *x != '$') {
            let close = (i + 1..c.len()).find(|&k| c[k] == '$' && c[k - 1] != '\\' && !c[k - 1].is_whitespace());
            if let Some(e) = close {
                push_text(out, &mut buf, bold, italic);
                let tex: String = c[i + 1..e].iter().collect();
                out.push(Span::Math(tex_runs(&tex)));
                i = e + 1;
                continue;
            }
        }
        // [[cross reference]]
        if ch == '[' && c.get(i + 1) == Some(&'[') {
            if let Some(e) = find_seq(c, i + 2, &[']', ']']) {
                let body: String = c[i + 2..e].iter().collect();
                if let Some(sp) = cross_ref(&body) {
                    push_text(out, &mut buf, bold, italic);
                    out.push(sp);
                    i = e + 2;
                    continue;
                }
            }
        }
        // [text](url)
        if ch == '[' {
            if let Some(m) = (i + 1..c.len()).find(|&k| c[k] == ']') {
                if c.get(m + 1) == Some(&'(') {
                    if let Some(e) = (m + 2..c.len()).find(|&k| c[k] == ')') {
                        push_text(out, &mut buf, bold, italic);
                        let label: String = c[i + 1..m].iter().collect();
                        let url: String = c[m + 2..e].iter().collect();
                        out.push(Span::Link { label, link: DocLink::Url(url.trim().to_string()) });
                        i = e + 1;
                        continue;
                    }
                }
            }
        }
        // (@eq:name)
        if ch == '(' && c.get(i + 1) == Some(&'@') {
            if let Some(e) = (i + 2..c.len()).find(|&k| c[k] == ')') {
                let name: String = c[i + 2..e].iter().collect();
                if !name.is_empty() && !name.contains(' ') {
                    push_text(out, &mut buf, bold, italic);
                    out.push(Span::EqRef(name));
                    i = e + 1;
                    continue;
                }
            }
        }
        buf.push(ch);
        i += 1;
    }
    push_text(out, &mut buf, bold, italic);
}

fn cross_ref(body: &str) -> Option<Span> {
    let (target, text) = match body.split_once('|') {
        Some((a, b)) => (a.trim(), Some(b.trim().to_string())),
        None => (body.trim(), None),
    };
    if target.is_empty() {
        return None;
    }
    if let Some(sec) = target.strip_prefix("manual:") {
        let sec = sec.trim();
        return Some(Span::Link { label: text.unwrap_or_else(|| sec.to_string()), link: DocLink::Manual(sec.to_string()) });
    }
    if let Some(id) = target.strip_prefix("example:") {
        let id = id.trim();
        let label = text.unwrap_or_else(|| omp::demos::demos().iter().find(|d| d.id == id).map(|d| d.name.to_string()).unwrap_or_else(|| id.to_string()));
        return Some(Span::Link { label, link: DocLink::Example(id.to_string()) });
    }
    match omp::library::def(target) {
        Some(d) => Some(Span::Link { label: text.unwrap_or_else(|| d.name.to_string()), link: DocLink::Component(target.to_string()) }),
        // unknown kind: show the text without a dead link
        None => Some(Span::Text { t: text.unwrap_or_else(|| target.to_string()), bold: false, italic: false, code: false }),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// LaTeX subset -> Unicode runs
// ---------------------------------------------------------------------------------------------------------------

fn tex_runs(s: &str) -> Runs {
    let c: Vec<char> = s.chars().collect();
    let mut out = Runs::new();
    conv(&c, &mut out, 0);
    out
}

fn emit(out: &mut Runs, t: &str, pos: i8) {
    if t.is_empty() {
        return;
    }
    if let Some(l) = out.last_mut()
        && l.1 == pos
    {
        l.0.push_str(t);
        return;
    }
    out.push((t.to_string(), pos));
}

fn plain(r: &Runs) -> String {
    r.iter().map(|(t, _)| t.as_str()).collect()
}

/// Only glyphs that the default egui fonts contain (Latin-1 superscripts and the signs); the rest is drawn as
/// raised or lowered small text.
fn sup_char(ch: char) -> Option<char> {
    Some(match ch {
        '0' => '⁰',
        '1' => '¹',
        '2' => '²',
        '3' => '³',
        _ => return None,
    })
}

fn sub_char(_ch: char) -> Option<char> {
    None
}

fn symbol(name: &str) -> Option<&'static str> {
    Some(match name {
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" | "varepsilon" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" | "vartheta" => "θ",
        "iota" => "ι",
        "kappa" => "κ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "pi" => "π",
        "rho" | "varrho" => "ρ",
        "sigma" => "σ",
        "tau" => "τ",
        "upsilon" => "υ",
        "phi" | "varphi" => "φ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",
        "Gamma" => "Γ",
        "Delta" => "Δ",
        "Theta" => "Θ",
        "Lambda" => "Λ",
        "Xi" => "Ξ",
        "Pi" => "Π",
        "Sigma" => "Σ",
        "Phi" => "Φ",
        "Psi" => "Ψ",
        "Omega" => "Ω",
        "cdot" => "·",
        "times" => "×",
        "div" => "÷",
        "partial" => "∂",
        "nabla" => "∇",
        "int" => "∫",
        "iint" => "∬",
        "iiint" => "∭",
        "oint" => "∮",
        "sum" => "∑",
        "prod" => "∏",
        "le" | "leq" => "≤",
        "ge" | "geq" => "≥",
        "ne" | "neq" => "≠",
        "approx" => "≈",
        "sim" => "∼",
        "equiv" => "≡",
        "propto" => "∝",
        "ll" => "≪",
        "gg" => "≫",
        "infty" => "∞",
        "pm" => "±",
        "mp" => "∓",
        "to" | "rightarrow" => "→",
        "leftarrow" => "←",
        "Rightarrow" => "⇒",
        "Leftarrow" => "⇐",
        "leftrightarrow" => "↔",
        "in" => "∈",
        "cdots" => "⋯",
        "ldots" | "dots" => "…",
        "degree" => "°",
        "circ" => "∘",
        "otimes" => "⊗",
        "oplus" => "⊕",
        "angle" => "∠",
        "perp" => "⊥",
        "parallel" => "∥",
        "forall" => "∀",
        "exists" => "∃",
        "quad" | "qquad" => "  ",
        "sin" | "cos" | "tan" | "exp" | "ln" | "log" | "min" | "max" | "det" | "sinh" | "cosh" | "tanh" | "arctan" | "lim" | "sup" | "inf" => return None,
        _ => return None,
    })
}

/// Argument of a command or script: a braced group, a command token or a single character. Returns (chars, next index).
fn take_arg(c: &[char], mut i: usize) -> (Vec<char>, usize) {
    while i < c.len() && c[i] == ' ' {
        i += 1;
    }
    if i >= c.len() {
        return (vec![], i);
    }
    match c[i] {
        '{' => {
            let mut depth = 0;
            let mut k = i;
            while k < c.len() {
                match c[k] {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            return (c[i + 1..k].to_vec(), k + 1);
                        }
                    }
                    _ => {}
                }
                k += 1;
            }
            (c[i + 1..].to_vec(), c.len())
        }
        '\\' => {
            let mut k = i + 1;
            while k < c.len() && c[k].is_ascii_alphabetic() {
                k += 1;
            }
            if k == i + 1 && k < c.len() {
                k += 1;
            }
            (c[i..k].to_vec(), k)
        }
        ch => (vec![ch], i + 1),
    }
}

fn arg_runs(a: &[char]) -> Runs {
    let mut r = Runs::new();
    conv(a, &mut r, 0);
    r
}

/// Argument text, in parentheses when it is more than one simple character.
fn grouped(a: &[char]) -> String {
    let p = plain(&arg_runs(a));
    if p.chars().count() > 1 && !p.chars().all(|ch| ch.is_alphanumeric()) { format!("({p})") } else { p }
}

fn script(arg: &[char], up: bool, out: &mut Runs, pos: i8) {
    let p = plain(&arg_runs(arg));
    let mapped: Option<String> = p.chars().map(|ch| if up { sup_char(ch) } else { sub_char(ch) }).collect();
    match mapped {
        Some(m) if !p.is_empty() => emit(out, &m, pos),
        _ => emit(out, &p, if pos != 0 { pos } else if up { 1 } else { -1 }),
    }
}

fn conv(c: &[char], out: &mut Runs, pos: i8) {
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        i += 1;
        match ch {
            '{' | '}' => {}
            '^' | '_' => {
                let (a, ni) = take_arg(c, i);
                i = ni;
                script(&a, ch == '^', out, pos);
            }
            '*' => emit(out, "·", pos),
            '-' => emit(out, "−", pos),
            '\\' => {
                if i >= c.len() {
                    break;
                }
                let n = c[i];
                if !n.is_ascii_alphabetic() {
                    i += 1;
                    match n {
                        ',' | ';' | ':' | ' ' | '\\' => emit(out, " ", pos),
                        '{' | '}' | '%' | '_' | '$' | '&' | '#' => emit(out, &n.to_string(), pos),
                        _ => {}
                    }
                    continue;
                }
                let st = i;
                while i < c.len() && c[i].is_ascii_alphabetic() {
                    i += 1;
                }
                let name: String = c[st..i].iter().collect();
                match name.as_str() {
                    "frac" | "dfrac" | "tfrac" => {
                        let (a, n1) = take_arg(c, i);
                        let (b, n2) = take_arg(c, n1);
                        i = n2;
                        emit(out, &format!("{}/{}", grouped(&a), grouped(&b)), pos);
                    }
                    "sqrt" => {
                        // optional index [n] is dropped
                        if c.get(i) == Some(&'[') {
                            while i < c.len() && c[i] != ']' {
                                i += 1;
                            }
                            i += 1;
                        }
                        let (a, n1) = take_arg(c, i);
                        i = n1;
                        let p = plain(&arg_runs(&a));
                        let t = if p.chars().count() == 1 { format!("√{p}") } else { format!("√({p})") };
                        emit(out, &t, pos);
                    }
                    "dot" | "ddot" | "hat" | "bar" | "vec" | "tilde" => {
                        let (a, n1) = take_arg(c, i);
                        i = n1;
                        let mark = match name.as_str() {
                            "dot" => '\u{307}',
                            "ddot" => '\u{308}',
                            "hat" => '\u{302}',
                            "bar" => '\u{304}',
                            "vec" => '\u{20D7}',
                            _ => '\u{303}',
                        };
                        let p = plain(&arg_runs(&a));
                        let mut chars = p.chars();
                        let mut t = String::new();
                        if let Some(f) = chars.next() {
                            t.push(f);
                            t.push(mark);
                        }
                        t.extend(chars);
                        emit(out, &t, pos);
                    }
                    "text" | "mathrm" | "mathbf" | "mathit" | "operatorname" | "boldsymbol" | "mathcal" | "mathbb" => {
                        let (a, n1) = take_arg(c, i);
                        i = n1;
                        let mut r = Runs::new();
                        conv(&a, &mut r, pos);
                        for (t, p) in r {
                            emit(out, &t, p);
                        }
                    }
                    "left" | "right" | "big" | "Big" | "bigg" | "Bigg" | "displaystyle" => {}
                    n => match symbol(n) {
                        Some(s) => emit(out, s, pos),
                        // function names and unknown commands: the name itself
                        None => emit(out, n, pos),
                    },
                }
            }
            _ => emit(out, &ch.to_string(), pos),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// rendering
// ---------------------------------------------------------------------------------------------------------------

fn body_size(ui: &egui::Ui) -> f32 {
    ui.text_style_height(&egui::TextStyle::Body)
}

fn append_runs(job: &mut LayoutJob, ui: &egui::Ui, runs: &Runs, size: f32, color: Color32) {
    for (t, pos) in runs {
        let fmt = TextFormat {
            font_id: FontId::proportional(if *pos == 0 { size } else { size * 0.72 }),
            color,
            italics: true,
            valign: match pos {
                1 => Align::TOP,
                -1 => Align::BOTTOM,
                _ => Align::Center,
            },
            ..Default::default()
        };
        job.append(t, 0.0, fmt);
    }
    let _ = ui;
}

fn math_color(ui: &egui::Ui) -> Color32 {
    ui.visuals().text_color()
}

fn highlight_colors(ui: &egui::Ui, is_active: bool) -> (Color32, Color32) {
    if ui.visuals().dark_mode {
        if is_active {
            (Color32::from_rgb(220, 130, 24), Color32::from_rgb(18, 18, 18))
        } else {
            (Color32::from_rgb(130, 100, 18), Color32::from_rgb(255, 250, 224))
        }
    } else if is_active {
        (Color32::from_rgb(255, 168, 52), Color32::from_rgb(15, 15, 15))
    } else {
        (Color32::from_rgb(255, 232, 128), Color32::from_rgb(24, 24, 24))
    }
}

fn append_highlighted(
    job: &mut LayoutJob,
    text: &str,
    base: TextFormat,
    ui: &egui::Ui,
    search: &mut SearchHighlight<'_>,
    hit_active: &mut bool,
) {
    if search.query_lower.is_empty() {
        job.append(text, 0.0, base);
        return;
    }
    let ranges = find_ci_ranges(text, search.query_lower);
    if ranges.is_empty() {
        job.append(text, 0.0, base);
        return;
    }
    let mut cursor = 0usize;
    for (start, end) in ranges {
        if start > cursor {
            job.append(&text[cursor..start], 0.0, base.clone());
        }
        let is_active = search.count == search.active;
        search.count += 1;
        if is_active {
            *hit_active = true;
        }
        let (bg, fg) = highlight_colors(ui, is_active);
        let mut hfmt = base.clone();
        hfmt.background = bg;
        hfmt.color = fg;
        job.append(&text[start..end], 0.0, hfmt);
        cursor = end;
    }
    if cursor < text.len() {
        job.append(&text[cursor..], 0.0, base);
    }
}

/// Lays out spans: runs of plain text become single wrapped labels, links separate clickable widgets.
fn show_spans(ui: &mut egui::Ui, spans: &[Span], size: f32, strong: bool, clicked: &mut Option<DocLink>, search: &mut SearchHighlight<'_>) {
    let has_link = spans.iter().any(|s| matches!(s, Span::Link { .. }));
    let text_col = if strong { ui.visuals().strong_text_color() } else { ui.visuals().text_color() };
    let strong_col = ui.visuals().strong_text_color();
    let code_bg = ui.visuals().code_bg_color;
    let build = |ui: &mut egui::Ui, clicked: &mut Option<DocLink>, search: &mut SearchHighlight<'_>| {
        let mut job = LayoutJob::default();
        let mut hit_active = false;
        let flush = |ui: &mut egui::Ui, job: &mut LayoutJob, hit_active: &mut bool, scroll: bool| {
            if !job.is_empty() {
                let r = ui.add(egui::Label::new(std::mem::take(job)));
                if *hit_active && scroll {
                    r.scroll_to_me(Some(Align::Center));
                }
                *hit_active = false;
            }
        };
        for sp in spans {
            match sp {
                Span::Text { t, bold, italic, code } => {
                    let fmt = TextFormat {
                        font_id: if *code { FontId::monospace(size * 0.92) } else { FontId::proportional(size) },
                        color: if *bold || strong { strong_col } else { text_col },
                        italics: *italic,
                        background: if *code { code_bg } else { Color32::TRANSPARENT },
                        ..Default::default()
                    };
                    append_highlighted(&mut job, t, fmt, ui, search, &mut hit_active);
                }
                Span::Math(runs) => append_runs(&mut job, ui, runs, size, math_color(ui)),
                Span::EqRef(n) => job.append(&format!("({n})"), 0.0, TextFormat { font_id: FontId::proportional(size), color: text_col, ..Default::default() }),
                Span::Link { label, link } => {
                    flush(ui, &mut job, &mut hit_active, search.scroll_to_active);
                    let mut link_active = false;
                    let r = if search.query_lower.is_empty() {
                        ui.link(RichText::new(label).size(size))
                    } else {
                        let mut ljob = LayoutJob::default();
                        let lfmt = TextFormat {
                            font_id: FontId::proportional(size),
                            color: ui.visuals().hyperlink_color,
                            ..Default::default()
                        };
                        append_highlighted(&mut ljob, label, lfmt, ui, search, &mut link_active);
                        ui.link(ljob)
                    };
                    if link_active && search.scroll_to_active {
                        r.scroll_to_me(Some(Align::Center));
                    }
                    let r = match link {
                        DocLink::Component(k) => r.on_hover_text(format!("Component reference: {k}")),
                        DocLink::Manual(s) => r.on_hover_text(format!("Manual: {s}")),
                        DocLink::Example(e) => r.on_hover_text(format!("Example: {e}")),
                        DocLink::Url(u) => r.on_hover_text(u.as_str()),
                    };
                    if r.clicked() {
                        *clicked = Some(link.clone());
                    }
                }
            }
        }
        flush(ui, &mut job, &mut hit_active, search.scroll_to_active);
    };
    if has_link {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            build(ui, clicked, search);
        });
    } else {
        build(ui, clicked, search);
    }
}

fn render_block(ui: &mut egui::Ui, bi: usize, b: &Block, clicked: &mut Option<DocLink>, first: bool, search: &mut SearchHighlight<'_>) {
    let size = body_size(ui);
    match b {
        Block::Heading(level, spans) => {
            if !first {
                ui.add_space(if *level == 1 { 12.0 } else { 8.0 });
            }
            let s = match level {
                1 => size * 1.55,
                2 => size * 1.3,
                _ => size * 1.12,
            };
            show_spans(ui, spans, s, true, clicked, search);
            if *level <= 2 {
                ui.separator();
            }
            ui.add_space(2.0);
        }
        Block::Para(spans) => {
            show_spans(ui, spans, size, false, clicked, search);
            ui.add_space(6.0);
        }
        Block::Item { depth, marker, spans } => {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.add_space(8.0 + *depth as f32 * 16.0);
                ui.label(RichText::new(marker).size(size));
                ui.vertical(|ui| show_spans(ui, spans, size, false, clicked, search));
            });
            ui.add_space(2.0);
        }
        Block::Table { head, rows } => {
            egui::Grid::new(("md_table", bi)).striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
                for h in head {
                    show_spans(ui, h, size, true, clicked, search);
                }
                if !head.is_empty() {
                    ui.end_row();
                }
                for r in rows {
                    for cell in r {
                        show_spans(ui, cell, size, false, clicked, search);
                    }
                    ui.end_row();
                }
            });
            ui.add_space(6.0);
        }
        Block::Eq { num, runs } => {
            let w = ui.available_width();
            let mut job = LayoutJob::default();
            append_runs(&mut job, ui, runs, size * 1.15, math_color(ui));
            job.wrap.max_width = (w - 80.0).max(60.0);
            let galley = ui.painter().layout_job(job);
            let (rect, _) = ui.allocate_exact_size(vec2(w, galley.size().y + 8.0), Sense::hover());
            let pos = rect.center() - galley.size() / 2.0;
            ui.painter().galley(pos, galley, math_color(ui));
            ui.painter().text(rect.right_center(), egui::Align2::RIGHT_CENTER, format!("({num})"), FontId::proportional(size), ui.visuals().weak_text_color());
            ui.add_space(4.0);
        }
        Block::Code(code) => {
            egui::Frame::new().fill(ui.visuals().code_bg_color).corner_radius(4.0).inner_margin(6.0).show(ui, |ui| {
                if search.query_lower.is_empty() {
                    ui.add(egui::Label::new(RichText::new(code).monospace().size(size * 0.92)));
                } else {
                    let mut job = LayoutJob::default();
                    let mut hit_active = false;
                    let fmt = TextFormat {
                        font_id: FontId::monospace(size * 0.92),
                        color: ui.visuals().text_color(),
                        ..Default::default()
                    };
                    append_highlighted(&mut job, code, fmt, ui, search, &mut hit_active);
                    let r = ui.add(egui::Label::new(job));
                    if hit_active && search.scroll_to_active {
                        r.scroll_to_me(Some(Align::Center));
                    }
                }
            });
            ui.add_space(6.0);
        }
        Block::Rule => {
            ui.separator();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- helpers (Span and Block carry no Debug / PartialEq) ----

    /// Text of spans as shown: plain text, math without markup, link labels.
    fn flat(spans: &[Span]) -> String {
        spans
            .iter()
            .map(|s| match s {
                Span::Text { t, .. } => t.clone(),
                Span::Math(r) => plain(r),
                Span::Link { label, .. } => label.clone(),
                Span::EqRef(n) => format!("(@{n})"),
            })
            .collect()
    }

    /// The text spans as (text, bold, italic, code).
    fn styled(spans: &[Span]) -> Vec<(String, bool, bool, bool)> {
        spans
            .iter()
            .filter_map(|s| match s {
                Span::Text { t, bold, italic, code } => Some((t.clone(), *bold, *italic, *code)),
                _ => None,
            })
            .collect()
    }

    fn links(spans: &[Span]) -> Vec<(String, DocLink)> {
        spans
            .iter()
            .filter_map(|s| match s {
                Span::Link { label, link } => Some((label.clone(), link.clone())),
                _ => None,
            })
            .collect()
    }

    fn kinds(blocks: &[Block]) -> Vec<&'static str> {
        blocks
            .iter()
            .map(|b| match b {
                Block::Heading(..) => "heading",
                Block::Para(_) => "para",
                Block::Item { .. } => "item",
                Block::Table { .. } => "table",
                Block::Eq { .. } => "eq",
                Block::Code(_) => "code",
                Block::Rule => "rule",
            })
            .collect()
    }

    /// Every span of a block list (table cells included).
    fn all_spans(blocks: &[Block]) -> Vec<&Span> {
        let mut v: Vec<&Span> = vec![];
        for b in blocks {
            match b {
                Block::Heading(_, s) | Block::Para(s) | Block::Item { spans: s, .. } => v.extend(s.iter()),
                Block::Table { head, rows } => {
                    v.extend(head.iter().flatten());
                    v.extend(rows.iter().flatten().flatten());
                }
                _ => {}
            }
        }
        v
    }

    fn para_text(text: &str) -> String {
        match parse(text).as_slice() {
            [Block::Para(s)] => flat(s),
            other => panic!("expected one paragraph for {text:?}, got {:?}", kinds(other)),
        }
    }

    fn runs(tex: &str) -> Vec<(String, i8)> {
        tex_runs(tex)
    }

    // ---- block parser ----

    #[test]
    fn headings_levels_one_to_three_only() {
        let b = parse("# One\n## Two\n### Three\n#### Four\n#NoSpace");
        assert_eq!(kinds(&b), ["heading", "heading", "heading", "para"]);
        let levels: Vec<u8> = b.iter().filter_map(|x| if let Block::Heading(l, _) = x { Some(*l) } else { None }).collect();
        assert_eq!(levels, [1, 2, 3]);
        // four hashes and a missing space are text; single newlines inside a paragraph stay line breaks
        assert_eq!(flat(match &b[3] { Block::Para(s) => s, _ => unreachable!() }), "#### Four\n#NoSpace");
    }

    #[test]
    fn bullets_nest_by_two_space_indent_and_share_one_marker() {
        let b = parse("- a\n  - b\n    * c\n• d\n* e");
        assert_eq!(kinds(&b), ["item"; 5]);
        let got: Vec<(usize, String, String)> = b
            .iter()
            .map(|x| match x {
                Block::Item { depth, marker, spans } => (*depth, marker.clone(), flat(spans)),
                _ => unreachable!(),
            })
            .collect();
        let want = [(0, "a"), (1, "b"), (2, "c"), (0, "d"), (0, "e")];
        for ((d, m, t), (wd, wt)) in got.iter().zip(want) {
            assert_eq!((*d, t.as_str()), (wd, wt));
            assert_eq!(m, "•", "all bullet styles show the same marker");
        }
    }

    #[test]
    fn numbered_lists_keep_their_numbers() {
        let b = parse("1. first\n2. second\n12. twelfth");
        let got: Vec<(String, String)> = b
            .iter()
            .map(|x| match x {
                Block::Item { marker, spans, .. } => (marker.clone(), flat(spans)),
                _ => panic!("expected items"),
            })
            .collect();
        assert_eq!(got, [("1.".to_string(), "first".to_string()), ("2.".to_string(), "second".to_string()), ("12.".to_string(), "twelfth".to_string())]);
        // four digits are not a list marker
        assert_eq!(kinds(&parse("2024. a year")), ["para"]);
    }

    #[test]
    fn indented_continuation_line_joins_the_item() {
        let b = parse("- item text\n  continued here\n- next");
        assert_eq!(kinds(&b), ["item", "item"]);
        match &b[0] {
            Block::Item { spans, .. } => assert_eq!(flat(spans), "item text continued here"),
            _ => unreachable!(),
        }
    }

    #[test]
    fn single_newline_is_a_line_break_and_blank_line_a_new_paragraph() {
        assert_eq!(para_text("line one\nline two"), "line one\nline two");
        let b = parse("first\n\nsecond");
        assert_eq!(kinds(&b), ["para", "para"]);
    }

    #[test]
    fn table_with_header_separator() {
        let b = parse("| Name | Value |\n|---|:---:|\n| a | 1 |\n| b | 2 |");
        assert_eq!(kinds(&b), ["table"]);
        let Block::Table { head, rows } = &b[0] else { unreachable!() };
        let h: Vec<String> = head.iter().map(|c| flat(c)).collect();
        assert_eq!(h, ["Name", "Value"]);
        let r: Vec<Vec<String>> = rows.iter().map(|row| row.iter().map(|c| flat(c)).collect()).collect();
        assert_eq!(r, [["a", "1"], ["b", "2"]]);
    }

    #[test]
    fn table_without_separator_has_no_header() {
        let b = parse("| a | b |\n| c | d |");
        let Block::Table { head, rows } = &b[0] else { panic!("table expected") };
        assert!(head.is_empty());
        assert_eq!(rows.len(), 2);
    }

    #[test]
    fn code_fence_keeps_its_lines_verbatim() {
        let b = parse("before\n```rust\nlet x = 1;\n  **not bold**\n```\nafter");
        assert_eq!(kinds(&b), ["para", "code", "para"]);
        match &b[1] {
            Block::Code(c) => assert_eq!(c, "let x = 1;\n  **not bold**"),
            _ => unreachable!(),
        }
    }

    #[test]
    fn horizontal_rule_and_mixed_document_order() {
        let b = parse("# T\ntext\n---\n- x\n1. y\n$$ a $$\n| h |\n|---|\n| c |\n```\nz\n```");
        assert_eq!(kinds(&b), ["heading", "para", "rule", "item", "item", "eq", "table", "code"]);
    }

    // ---- display math ----

    #[test]
    fn display_equations_are_numbered_and_resolved() {
        let b = parse("$$ E = mc^2 $$ {#eq:emc}\n\n$$ F = ma $$\n\n$$ a = b $$ {#eq:last}\n\nSee (@eq:emc), (@eq:last) and (@eq:nope).");
        assert_eq!(kinds(&b), ["eq", "eq", "eq", "para"]);
        let nums: Vec<usize> = b.iter().filter_map(|x| if let Block::Eq { num, .. } = x { Some(*num) } else { None }).collect();
        assert_eq!(nums, [1, 2, 3]);
        let Block::Para(s) = &b[3] else { unreachable!() };
        assert_eq!(flat(s), "See (1), (3) and (?).", "labels resolve to the number, an unknown label to (?)");
        let Block::Eq { runs, .. } = &b[0] else { unreachable!() };
        assert_eq!(plain(runs), "E = mc²");
    }

    #[test]
    fn eq_refs_resolve_in_headings_items_and_tables() {
        let b = parse("$$ x $$ {#eq:x}\n\n## Eq (@eq:x)\n- item (@eq:x)\n\n| (@eq:x) |\n|---|\n| (@eq:y) |");
        let all = all_spans(&b);
        assert!(!all.iter().any(|s| matches!(s, Span::EqRef(_))), "no unresolved reference is left");
        let text: Vec<String> = b
            .iter()
            .filter_map(|x| match x {
                Block::Heading(_, s) => Some(flat(s)),
                Block::Item { spans, .. } => Some(flat(spans)),
                _ => None,
            })
            .collect();
        assert_eq!(text, ["Eq (1)", "item (1)"]);
        let Block::Table { head, rows } = &b[3] else { panic!("table expected, got {:?}", kinds(&b)) };
        assert_eq!(flat(&head[0]), "(1)");
        assert_eq!(flat(&rows[0][0]), "(?)");
    }

    #[test]
    fn multi_line_display_math_is_joined() {
        let b = parse("$$\na + b\n$$\nafter");
        assert_eq!(kinds(&b), ["eq", "para"]);
        let Block::Eq { runs, .. } = &b[0] else { unreachable!() };
        assert_eq!(plain(runs), "a + b");
    }

    #[test]
    fn unterminated_display_math_is_text() {
        assert_eq!(para_text("$$ x"), "$$ x");
    }

    // ---- inline parser ----

    #[test]
    fn bold_and_italic() {
        assert_eq!(styled(&inline("**bold** text")), [("bold".to_string(), true, false, false), (" text".to_string(), false, false, false)]);
        assert_eq!(styled(&inline("an *emphasis* word")), [("an ".to_string(), false, false, false), ("emphasis".to_string(), false, true, false), (" word".to_string(), false, false, false)]);
        // italic inside bold keeps both styles
        assert_eq!(
            styled(&inline("**a *b* c**")),
            [("a ".to_string(), true, false, false), ("b".to_string(), true, true, false), (" c".to_string(), true, false, false)]
        );
    }

    #[test]
    fn star_without_alphanumeric_opener_stays_literal() {
        // glued to a word before it, followed by a space, or after an underscore
        assert_eq!(flat(&inline("a*b*c")), "a*b*c");
        assert!(inline("a*b*c").iter().all(|s| matches!(s, Span::Text { italic: false, .. })));
        assert_eq!(flat(&inline("5 * 3 = 15")), "5 * 3 = 15");
        assert_eq!(flat(&inline("(kinds el_*)")), "(kinds el_*)");
        assert_eq!(flat(&inline("the el_*foo* family")), "the el_*foo* family");
        assert!(inline("the el_*foo* family").iter().all(|s| matches!(s, Span::Text { italic: false, .. })));
    }

    #[test]
    fn snake_case_is_never_italic() {
        for t in ["snake_case_name", "_leading and trailing_", "a_b_c_d"] {
            let spans = inline(t);
            assert_eq!(flat(&spans), t);
            assert!(spans.iter().all(|s| matches!(s, Span::Text { italic: false, bold: false, .. })), "{t}");
        }
    }

    #[test]
    fn escapes_give_the_plain_character() {
        assert_eq!(flat(&inline(r"\*a\* \$5 \_x\_ \[y\]")), "*a* $5 _x_ [y]");
    }

    #[test]
    fn inline_math_needs_a_non_space_closer() {
        let s = inline("with $x^2$ here");
        assert_eq!(s.len(), 3);
        assert!(matches!(&s[1], Span::Math(r) if plain(r) == "x²"));
        // a lone dollar sign and prices stay literal
        assert_eq!(flat(&inline("costs $5")), "costs $5");
        assert!(inline("costs $5 and $6 total").iter().all(|s| matches!(s, Span::Text { .. })));
        assert_eq!(flat(&inline("costs $5 and $6 total")), "costs $5 and $6 total");
        // "$ x$" does not open (space after the opener)
        assert!(inline("a $ x$ b").iter().all(|s| matches!(s, Span::Text { .. })));
    }

    #[test]
    fn square_brackets_without_a_url_stay_literal() {
        assert_eq!(para_text("speed in [m/s] and table[i] and a[i][j]"), "speed in [m/s] and table[i] and a[i][j]");
        assert!(inline("x [unit] y").iter().all(|s| matches!(s, Span::Text { .. })));
    }

    #[test]
    fn markdown_link_to_a_url() {
        let l = links(&inline("see [the docs](https://example.com/a?b=1 ) now"));
        assert_eq!(l, [("the docs".to_string(), DocLink::Url("https://example.com/a?b=1".to_string()))]);
    }

    #[test]
    fn backticked_kind_links_and_other_code_does_not() {
        let kind = omp::library::library().first().expect("library is not empty").kind;
        let s = inline(&format!("`{kind}` and `not a kind`"));
        let l = links(&s);
        assert_eq!(l, [(kind.to_string(), DocLink::Component(kind.to_string()))]);
        assert!(styled(&s).iter().any(|(t, _, _, code)| t == "not a kind" && *code));
    }

    #[test]
    fn cross_references_to_components_manual_and_examples() {
        let body = omp::library::def("body").expect("body kind");
        assert_eq!(links(&inline("[[body]]")), [(body.name.to_string(), DocLink::Component("body".into()))]);
        assert_eq!(links(&inline("[[body|rigid bodies]]")), [("rigid bodies".to_string(), DocLink::Component("body".into()))]);
        assert_eq!(links(&inline("[[manual:Model map]]")), [("Model map".to_string(), DocLink::Manual("Model map".into()))]);
        assert_eq!(links(&inline("[[manual: Model map |the map]]")), [("the map".to_string(), DocLink::Manual("Model map".into()))]);
        let demo = omp::demos::demos().into_iter().next().expect("there are examples");
        assert_eq!(links(&inline(&format!("[[example:{}]]", demo.id))), [(demo.name.to_string(), DocLink::Example(demo.id.to_string()))]);
        // an example id that does not exist still links, labelled by the id
        assert_eq!(links(&inline("[[example:no_such_example]]")), [("no_such_example".to_string(), DocLink::Example("no_such_example".into()))]);
    }

    #[test]
    fn unknown_kind_reference_is_plain_text() {
        let s = inline("a [[no_such_kind]] b [[no_such_kind|shown]] c");
        assert!(links(&s).is_empty(), "no dead link");
        assert_eq!(flat(&s), "a no_such_kind b shown c");
    }

    #[test]
    fn equation_reference_with_a_space_is_text() {
        assert_eq!(para_text("(@ not a ref) and (@eq:q)"), "(@ not a ref) and (?)");
    }

    // ---- LaTeX subset ----

    #[test]
    fn greek_letters_operators_and_functions() {
        assert_eq!(runs(r"\alpha + \beta"), [("α + β".to_string(), 0)]);
        assert_eq!(plain(&tex_runs(r"a \cdot b \times c")), "a · b × c");
        assert_eq!(plain(&tex_runs(r"x \le y \ge z \ne w")), "x ≤ y ≥ z ≠ w");
        assert_eq!(plain(&tex_runs(r"\partial_t u + \nabla \cdot u")), "∂t u + ∇ · u");
        // function names and unknown commands keep their name
        assert_eq!(plain(&tex_runs(r"\sin x")), "sin x");
        assert_eq!(plain(&tex_runs(r"\unknowncmd")), "unknowncmd");
        // a star and a minus become the math glyphs
        assert_eq!(plain(&tex_runs("a*b-c")), "a·b−c");
        assert_eq!(plain(&tex_runs(r"\mathrm{kg}\,m")), "kg m");
        assert_eq!(plain(&tex_runs(r"\left( x \right)")), "( x )");
    }

    #[test]
    fn fractions_become_a_slash() {
        assert_eq!(plain(&tex_runs(r"\frac{a}{b}")), "a/b");
        assert_eq!(plain(&tex_runs(r"\tfrac{1}{2}")), "1/2");
        assert_eq!(plain(&tex_runs(r"\dfrac{12}{34}")), "12/34", "alphanumeric arguments take no parentheses");
        assert_eq!(plain(&tex_runs(r"\frac{a+b}{c}")), "(a+b)/c");
        assert_eq!(plain(&tex_runs(r"\frac{\alpha}{\Delta t}")), "α/(Δ t)");
    }

    #[test]
    fn quad_is_wide_space() {
        // two spaces for \quad, then the literal space of the source
        assert_eq!(plain(&tex_runs(r"a\quad b")), "a   b");
        assert_eq!(plain(&tex_runs(r"a\qquad{}b")), "a  b");
    }

    #[test]
    fn squared_and_cubed_use_unicode_superscripts() {
        assert_eq!(runs("x^2"), [("x²".to_string(), 0)]);
        assert_eq!(runs("x^3"), [("x³".to_string(), 0)]);
        assert_eq!(runs("x^{10}"), [("x¹⁰".to_string(), 0)]);
        assert_eq!(runs("e^{2}"), [("e²".to_string(), 0)]);
    }

    #[test]
    fn other_superscripts_are_raised_text() {
        assert_eq!(runs("x^4"), [("x".to_string(), 0), ("4".to_string(), 1)]);
        assert_eq!(runs("x^n"), [("x".to_string(), 0), ("n".to_string(), 1)]);
        assert_eq!(runs("x^{n+1}"), [("x".to_string(), 0), ("n+1".to_string(), 1)]);
        assert_eq!(runs("x^{-1}"), [("x".to_string(), 0), ("−1".to_string(), 1)]);
    }

    #[test]
    fn subscripts_are_lowered_text() {
        assert_eq!(runs("x_i"), [("x".to_string(), 0), ("i".to_string(), -1)]);
        assert_eq!(runs("u_{lat}"), [("u".to_string(), 0), ("lat".to_string(), -1)]);
        assert_eq!(runs("x_0 y"), [("x".to_string(), 0), ("0".to_string(), -1), (" y".to_string(), 0)]);
    }

    #[test]
    fn roots_and_accents() {
        assert_eq!(plain(&tex_runs(r"\sqrt{x}")), "√x");
        assert_eq!(plain(&tex_runs(r"\sqrt{x+1}")), "√(x+1)");
        assert_eq!(plain(&tex_runs(r"\sqrt[3]{8}")), "√8", "the index is dropped");
        assert_eq!(plain(&tex_runs(r"\dot{x}")), "x\u{307}");
        assert_eq!(plain(&tex_runs(r"\hat{n}")), "n\u{302}");
        assert_eq!(plain(&tex_runs(r"\vec{F}")), "F\u{20D7}");
    }

    #[test]
    fn hostile_tex_does_not_panic() {
        for t in [r"\frac{", r"\frac{a}", r"x^", r"x_", r"\", r"{{{", "}}}", r"\sqrt[", r"\dot", r"^^^^", r"\left\right", "\u{1F600}^2"] {
            let _ = tex_runs(t);
            let _ = parse(&format!("$$ {t} $$"));
            let _ = inline(&format!("$ {t}$ and ${t}$"));
        }
    }

    // ---- headings() ----

    #[test]
    fn headings_lists_levels_one_to_three() {
        let h = headings("# A\ntext\n## B C\n### D\n#### E\n#NoSpace\n  ## Indented");
        assert_eq!(h, [(1, "A".to_string()), (2, "B C".to_string()), (3, "D".to_string()), (2, "Indented".to_string())]);
        assert!(headings("no headings here").is_empty());
    }

    // ---- the real documentation ----

    /// Targets of the `[[...]]` cross references of a text outside code fences. Bodies that are
    /// not a name (nested brackets, commas) are not references.
    fn cross_targets(text: &str) -> Vec<String> {
        let mut out = vec![];
        let mut in_code = false;
        for line in text.lines() {
            if line.trim().starts_with("```") {
                in_code = !in_code;
                continue;
            }
            if in_code {
                continue;
            }
            let mut rest = line;
            while let Some(a) = rest.find("[[") {
                let after = &rest[a + 2..];
                let Some(e) = after.find("]]") else { break };
                let body = &after[..e];
                if !body.contains('[') && !body.contains(',') && !body.trim().is_empty() {
                    out.push(body.to_string());
                }
                rest = &after[e + 2..];
            }
        }
        out
    }

    /// The link a reference body should become, or the reason it cannot resolve.
    fn check_target(body: &str, manual_titles: &[&str], example_ids: &[&str]) -> Result<(), String> {
        let target = body.split_once('|').map_or(body, |(a, _)| a).trim();
        if let Some(sec) = target.strip_prefix("manual:") {
            return if manual_titles.contains(&sec.trim()) { Ok(()) } else { Err(format!("no manual section `{}`", sec.trim())) };
        }
        if let Some(id) = target.strip_prefix("example:") {
            return if example_ids.contains(&id.trim()) { Ok(()) } else { Err(format!("no example `{}`", id.trim())) };
        }
        if omp::library::def(target).is_some() { Ok(()) } else { Err(format!("no component kind `{target}`")) }
    }

    #[test]
    fn every_manual_section_parses_and_its_references_resolve() {
        let manual = omp::docs::manual();
        let titles: Vec<&str> = manual.iter().map(|(t, _)| *t).collect();
        let demos = omp::demos::demos();
        let ids: Vec<&str> = demos.iter().map(|d| d.id).collect();
        let mut bad: Vec<String> = vec![];
        for (title, text) in &manual {
            let blocks = parse(text);
            assert!(!blocks.is_empty(), "section `{title}` renders nothing");
            let targets = cross_targets(text);
            for t in &targets {
                if let Err(why) = check_target(t, &titles, &ids) {
                    bad.push(format!("`{title}`: [[{t}]]: {why}"));
                }
            }
            // every reference that resolves is a link in the parsed text (backticked kinds add more)
            let n_links = all_spans(&blocks).iter().filter(|s| matches!(s, Span::Link { link: DocLink::Component(_) | DocLink::Manual(_) | DocLink::Example(_), .. })).count();
            assert!(n_links >= targets.len(), "section `{title}`: {} references but only {n_links} links", targets.len());
            // no unresolved equation reference is left over
            assert!(!all_spans(&blocks).iter().any(|s| matches!(s, Span::EqRef(_))), "section `{title}` keeps an unresolved EqRef");
            let _ = headings(text);
        }
        assert!(bad.is_empty(), "unresolved references in the manual:\n{}", bad.join("\n"));
    }

    #[test]
    fn manual_equation_references_all_resolve() {
        for (title, text) in omp::docs::manual() {
            let rendered: String = parse(text).iter().filter_map(|b| if let Block::Para(s) | Block::Item { spans: s, .. } = b { Some(flat(s)) } else { None }).collect::<Vec<_>>().join("\n");
            assert!(!rendered.contains("(?)"), "section `{title}` refers to an equation label that does not exist");
        }
    }

    #[test]
    fn component_notes_and_summaries_parse_and_their_references_resolve() {
        let manual = omp::docs::manual();
        let titles: Vec<&str> = manual.iter().map(|(t, _)| *t).collect();
        let demos = omp::demos::demos();
        let ids: Vec<&str> = demos.iter().map(|d| d.id).collect();
        let mut bad: Vec<String> = vec![];
        for d in omp::library::library() {
            let doc = omp::docs::component_doc(d);
            for (what, text) in [("notes", &doc.notes), ("summary", &doc.summary)] {
                let blocks = parse(text);
                let _ = headings(text);
                if !text.trim().is_empty() {
                    assert!(!blocks.is_empty(), "{} {what} renders nothing", d.kind);
                }
                let targets = cross_targets(text);
                for t in &targets {
                    if let Err(why) = check_target(t, &titles, &ids) {
                        bad.push(format!("{} {what}: [[{t}]]: {why}", d.kind));
                    }
                }
                let n_links = all_spans(&blocks).iter().filter(|s| matches!(s, Span::Link { link: DocLink::Component(_) | DocLink::Manual(_) | DocLink::Example(_), .. })).count();
                assert!(n_links >= targets.len(), "{} {what}: {} references but only {n_links} links", d.kind, targets.len());
            }
        }
        assert!(bad.is_empty(), "unresolved references in component docs:\n{}", bad.join("\n"));
    }

    #[test]
    fn example_descriptions_parse_without_panicking() {
        // a sample over the registry: every 10th example (building one is cheap, all of them is not)
        for d in omp::demos::demos().iter().step_by(10) {
            let p = (d.build)();
            let blocks = parse(&p.description);
            let _ = headings(&p.description);
            assert!(!all_spans(&blocks).iter().any(|s| matches!(s, Span::EqRef(_))), "{}: unresolved equation reference", d.id);
        }
    }
}
