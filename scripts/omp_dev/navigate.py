"""Zero-compile code navigation for coding agents: file outlines, symbol lookup, kind cards, diff summary.

All functions take an optional `root` so they can run against a fixture tree in unit tests.
Everything here is heuristic text scanning (no rustc / rust-analyzer): ranges and name matches can be off
for macro-generated or unusually formatted code.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from .common import REPO_ROOT, run_capture, strip_rust_comments_and_strings

# ---------------------------------------------------------------------------
# Outline
# ---------------------------------------------------------------------------

_VIS = r"(?:pub(?:\s*\([^)]*\))?\s+)?"
_MODS = r"(?:(?:default|unsafe|async|const|extern(?:\s*\"[^\"]*\")?)\s+)*"
_ITEM_RE = re.compile(rf"{_VIS}{_MODS}(fn|struct|enum|trait|impl|mod|union|type)\b")
_EXTERN_STRIPPED_RE = re.compile(r"extern\s+")
_CONST_RE = re.compile(rf"{_VIS}(const|static)\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:")
_MACRO_RE = re.compile(r"macro_rules\s*!\s*([A-Za-z_][A-Za-z0-9_]*)")
_NAME_RE = re.compile(r"\s*(?:r#)?([A-Za-z_][A-Za-z0-9_]*)")
_CONTAINER_KINDS = {"impl", "trait", "mod"}
_SPECIAL_RE = re.compile(r"[{}()\[\];]")


def _line_starts(text: str) -> list[int]:
    starts = [0]
    for m in re.finditer("\n", text):
        starts.append(m.end())
    return starts


def _line_of(starts: list[int], pos: int) -> int:
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= pos:
            lo = mid
        else:
            hi = mid - 1
    return lo + 1


def _skip_ws(text: str, pos: int, end: int) -> int:
    while pos < end and text[pos].isspace():
        pos += 1
    return pos


def _find_item_end(text: str, pos: int, end: int, *, brace_item: bool) -> tuple[int, int | None, int | None]:
    """Scan from `pos` to the end of an item.

    Returns (end_pos_exclusive, body_start, body_end) where body_* are the inside of the first `{ }` at
    parenthesis depth 0 (None when the item has no braces).
    """
    paren = 0
    brace = 0
    body_start: int | None = None
    body_end: int | None = None
    i = pos
    while i < end:
        m = _SPECIAL_RE.search(text, i, end)
        if not m:
            return end, body_start, body_end
        ch = m.group()
        i = m.end()
        if ch in "([":
            paren += 1
        elif ch in ")]":
            paren = max(0, paren - 1)
        elif ch == "{":
            if brace == 0 and paren == 0 and body_start is None:
                body_start = i
            brace += 1
        elif ch == "}":
            brace -= 1
            if brace == 0 and body_start is not None and body_end is None:
                body_end = i - 1
                if brace_item:
                    return i, body_start, body_end
            if brace < 0:
                return i - 1, body_start, body_end
        elif ch == ";" and paren == 0 and brace == 0:
            return i, body_start, body_end
    return end, body_start, body_end


def _skip_statement(text: str, pos: int, end: int) -> int:
    """Skip a non-item statement (use, macro call, ...) and return the position after it."""
    stop, _bs, be = _find_item_end(text, pos, end, brace_item=True)
    # `name! { ... }` and `use a::{b};`: swallow a trailing `;`
    if be is not None:
        j = _skip_ws(text, stop, end)
        if j < end and text[j] == ";":
            return j + 1
    return max(stop, pos + 1)


def _item_name(kind: str, text: str, after_kw: int, end: int) -> str:
    if kind == "impl":
        stop = after_kw
        brace_pos = text.find("{", after_kw, end)
        semi = text.find(";", after_kw, end)
        stop = min(x for x in (brace_pos, semi, end) if x != -1) if brace_pos != -1 or semi != -1 else end
        head = re.sub(r"\s+", " ", text[after_kw:stop]).strip()
        head = re.sub(r"\s+where\b.*$", "", head)
        return head[:80]
    m = _NAME_RE.match(text, after_kw)
    return m.group(1) if m else "?"


def _parse_block(
    text: str,
    starts: list[int],
    raw_lines: list[str],
    pos: int,
    end: int,
    depth: int,
    in_test: bool,
    out: list[dict[str, Any]],
) -> None:
    while True:
        pos = _skip_ws(text, pos, end)
        if pos >= end:
            return
        start_pos = pos
        is_test = False
        # attributes
        while pos < end and text.startswith("#", pos):
            j = _skip_ws(text, pos + 1, end)
            if j < end and text[j] == "!":
                j = _skip_ws(text, j + 1, end)
            if j < end and text[j] == "[":
                level = 0
                k = j
                while k < end:
                    if text[k] == "[":
                        level += 1
                    elif text[k] == "]":
                        level -= 1
                        if level == 0:
                            break
                    k += 1
                attr = text[j : k + 1]
                if re.search(r"cfg\s*\(\s*test\s*\)", attr) or re.fullmatch(r"\[\s*test\s*\]", attr):
                    is_test = True
                pos = _skip_ws(text, k + 1, end)
            else:
                break
        if pos >= end:
            return
        head = text[pos : pos + 160]
        m_item = _ITEM_RE.match(head)
        m_const = _CONST_RE.match(head) if not m_item else None
        m_macro = _MACRO_RE.match(head) if not m_item and not m_const else None
        if m_item:
            kind = m_item.group(1)
            name = _item_name(kind, text, pos + m_item.end(), end)
            stop, bs, be = _find_item_end(text, pos + m_item.end(), end, brace_item=True)
        elif m_const:
            kind = m_const.group(1)
            name = m_const.group(2)
            stop, bs, be = _find_item_end(text, pos + m_const.end(), end, brace_item=False)
        elif m_macro:
            kind = "macro_rules"
            name = m_macro.group(1)
            stop, bs, be = _find_item_end(text, pos + m_macro.end(), end, brace_item=True)
        else:
            pos = _skip_statement(text, pos, end)
            continue
        first = _line_of(starts, start_pos)
        last = _line_of(starts, max(start_pos, stop - 1))
        test_flag = in_test or is_test
        out.append({
            "start": first,
            "end": last,
            "lines": last - first + 1,
            "kind": kind,
            "name": name,
            "depth": depth,
            "test": test_flag,
        })
        if kind in _CONTAINER_KINDS and bs is not None and be is not None:
            _parse_block(text, starts, raw_lines, bs, be, depth + 1, test_flag, out)
        pos = max(stop, pos + 1)


def outline_rust_source(src: str, min_lines: int = 0) -> list[dict[str, Any]]:
    """Return top-level and impl/trait/mod-level items with 1-based inclusive line ranges, in file order.

    Ranges are heuristic: a brace-depth scanner that skips comments and strings. Items inside function bodies
    are not listed. Items under `#[cfg(test)]` carry `test: true`.
    """
    text = strip_rust_comments_and_strings(src, keep_lines=True, strip_chars=True)
    starts = _line_starts(text)
    out: list[dict[str, Any]] = []
    _parse_block(text, starts, src.splitlines(), 0, len(text), 0, False, out)
    if min_lines > 1:
        out = [it for it in out if it["lines"] >= min_lines]
    return out


def build_outline(path: str | Path, root: Path | None = None, min_lines: int = 0) -> dict[str, Any]:
    r = root or REPO_ROOT
    p = Path(path)
    if not p.is_absolute():
        cand = r / p
        p = cand if cand.exists() else p
    src = p.read_text(encoding="utf-8", errors="replace")
    try:
        rel = p.resolve().relative_to(r.resolve()).as_posix()
    except ValueError:
        rel = p.as_posix()
    items = outline_rust_source(src, min_lines=min_lines)
    return {
        "file": rel,
        "total_lines": len(src.splitlines()),
        "heuristic": True,
        "items": items,
    }


# ---------------------------------------------------------------------------
# Workspace file iteration
# ---------------------------------------------------------------------------

_EXCLUDED_TOP = {"chrono", "solidcraft", "target", "cantera", "build", "node_modules", ".git"}


def workspace_members(root: Path | None = None) -> list[str]:
    """Workspace member directories from the root Cargo.toml `members = [...]` list."""
    r = root or REPO_ROOT
    manifest = r / "Cargo.toml"
    if not manifest.is_file():
        return []
    text = manifest.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^\s*members\s*=\s*\[(.*?)\]", text, re.DOTALL | re.MULTILINE)
    if not m:
        return []
    body = re.sub(r"#[^\n]*", "", m.group(1))
    return re.findall(r'"([^"]+)"', body)


def iter_workspace_rs(root: Path | None = None) -> list[Path]:
    r = root or REPO_ROOT
    members = workspace_members(r) or sorted(
        d.name for d in r.iterdir() if d.is_dir() and d.name not in _EXCLUDED_TOP and (d / "Cargo.toml").is_file()
    )
    files: list[Path] = []
    for mem in members:
        if mem.split("/")[0] in _EXCLUDED_TOP:
            continue
        base = r / mem
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.rs")):
            parts = p.relative_to(r).parts
            if "target" in parts or "node_modules" in parts:
                continue
            files.append(p)
    return files


# ---------------------------------------------------------------------------
# Symbol lookup
# ---------------------------------------------------------------------------

HELPER_LOCATIONS: tuple[str, ...] = (
    "omp-core/src/math.rs",
    "omp/tests/common",
    "omp-ui/src",
    "omp/src/app/viewkit.rs",
    "omp-core/src/builder.rs",
)

_DEF_KW = r"(fn|struct|enum|trait|type|union|mod|const|static)"
_DEF_LINE_RE = re.compile(
    rf"^\s*{_VIS}{_MODS}{_DEF_KW}\s+(?:mut\s+)?(?:r#)?([A-Za-z_][A-Za-z0-9_]*)"
)
_MACRO_DEF_RE = re.compile(r"^\s*macro_rules\s*!\s*([A-Za-z_][A-Za-z0-9_]*)")


def _definitions_in(text: str) -> list[tuple[int, str, str]]:
    """(line, kind, name) for every definition-looking line (comments ignored)."""
    out: list[tuple[int, str, str]] = []
    for i, ln in enumerate(text.splitlines(), 1):
        s = ln.lstrip()
        if s.startswith("//"):
            continue
        m = _DEF_LINE_RE.match(ln)
        if m:
            # `const fn` is matched as fn through _MODS; a bare `const NAME` needs a `:`
            if m.group(1) in ("const", "static") and ":" not in ln:
                continue
            out.append((i, m.group(1), m.group(2)))
            continue
        m = _MACRO_DEF_RE.match(ln)
        if m:
            out.append((i, "macro_rules", m.group(1)))
    return out


def _near_name(a: str, b: str) -> str | None:
    """Return why two identifiers are 'near' (exact / substring / tokens / similar) or None."""
    la, lb = a.lower(), b.lower()
    if la == lb:
        return "same"
    ta, tb = {t for t in la.split("_") if t}, {t for t in lb.split("_") if t}
    small, big = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if small and small < big and sum(len(t) for t in small) >= 4:
        return "contains"
    if len(ta) >= 2 and len(tb) >= 2 and len(ta & tb) / len(ta | tb) >= 0.5:
        return "tokens"
    if len(la) >= 5 and difflib.SequenceMatcher(None, la, lb).ratio() >= 0.82:
        return "similar"
    return None


def _helper_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for loc in HELPER_LOCATIONS:
        p = root / loc
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.rs")))
    return files


def build_symbol_index(name: str, root: Path | None = None, max_items: int = 24) -> dict[str, Any]:
    r = root or REPO_ROOT
    word = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
    defs: list[dict[str, Any]] = []
    ref_files = 0
    for p in iter_workspace_rs(r):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if name not in text:
            continue
        if word.search(text):
            ref_files += 1
        rel = p.relative_to(r).as_posix()
        for line, kind, nm in _definitions_in(text):
            if nm == name:
                defs.append({"file": rel, "line": line, "kind": kind})

    helpers: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for p in _helper_files(r):
        rel = p.relative_to(r).as_posix()
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line, kind, nm in _definitions_in(text):
            why = _near_name(name, nm)
            if why and (rel, line) not in seen:
                seen.add((rel, line))
                helpers.append({"file": rel, "line": line, "kind": kind, "name": nm, "match": why})
    order = {"same": 0, "contains": 1, "tokens": 2, "similar": 3}
    helpers.sort(key=lambda h: (order[h["match"]], h["file"], h["line"]))
    return {
        "symbol": name,
        "definitions": defs[:max_items],
        "definition_count": len(defs),
        "ref_files": ref_files,
        "helpers": helpers[:max_items],
    }


# ---------------------------------------------------------------------------
# Kind card
# ---------------------------------------------------------------------------

_CONST_STR_RE = re.compile(r'\bconst\s+([A-Z][A-Z0-9_]*)\s*:\s*&(?:\'static\s+)?str\s*=\s*"([^"]+)"')
_KIND_FIELD_RE = re.compile(r'\bkind\s*:\s*(?:"([a-z][a-z0-9_]*)"|([A-Z][A-Z0-9_]*)\b)')
_IFACE_RE = re.compile(r'\b(?:interface|hp|[a-z]+_iface)\s*\(\s*"([^"]+)"(?:\s*,\s*Domain::([A-Za-z0-9_]+))?')
_KIND_CALL_RE = re.compile(r'"([a-z][a-z0-9_]*)"\s*,\s*"[A-Z0-9][^"\n]*"\s*,')
_PARAM_CALL_RE = re.compile(r'\b(?:num|int|boolean|text|vec3|choice|pd|path|color|choice_[a-z]+)\(\s*"([a-z_][a-z0-9_]*)"')
_PARAMS_REF_RE = re.compile(r"\b([A-Za-z0-9_]+)::param_defs\s*\(\s*\)")
_DEF_PARAMS_RE = re.compile(r"define_params!\s*\{(.*?)\n\}", re.DOTALL)
_PARAM_STRUCT_RE = re.compile(r"\bpub\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}", re.DOTALL)
_CHANNELS_RE = re.compile(r"\bpub\s+const\s+([A-Z0-9_]*CHANNELS[A-Z0-9_]*)\s*:\s*&\[\(&str,\s*&str\)\]\s*=\s*&\[(.*?)\];", re.DOTALL)
_CHAN_PAIR_RE = re.compile(r'\(\s*"([^"]+)"\s*,\s*"([^"]*)"\s*\)')


def collect_kind_defs(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Map kind -> {file, line} for every statically visible `CompDef { kind: ... }` in omp-core/src."""
    r = root or REPO_ROOT
    out: dict[str, dict[str, Any]] = {}
    core = r / "omp-core" / "src"
    if not core.is_dir():
        return out
    for p in sorted(core.rglob("*.rs")):
        text = p.read_text(encoding="utf-8", errors="replace")
        if "CompDef" not in text or "kind" not in text:
            continue
        consts = dict(_CONST_STR_RE.findall(text))
        rel = p.relative_to(r).as_posix()
        for m in _KIND_FIELD_RE.finditer(text):
            val = m.group(1) or consts.get(m.group(2) or "")
            if not val or val in out:
                continue
            out[val] = {"file": rel, "line": text.count("\n", 0, m.start()) + 1, "offset": m.start(), "form": "literal"}
        # helper-built definitions: `ct("th_mass", "Thermal Mass", ...)` inside a `-> Vec<CompDef>` fn
        if "Vec<CompDef>" in text:
            for m in _KIND_CALL_RE.finditer(text):
                val = m.group(1)
                if val not in out:
                    out[val] = {"file": rel, "line": text.count("\n", 0, m.start()) + 1, "offset": m.start(), "form": "call"}
    return out


def closest_kinds(kind: str, names: list[str], n: int = 5) -> list[str]:
    toks = [t for t in kind.lower().split("_") if len(t) >= 3]
    scored: list[tuple[float, str]] = []
    for nm in names:
        lo = nm.lower()
        score = difflib.SequenceMatcher(None, kind.lower(), lo).ratio()
        if toks:
            score += 0.25 * sum(1 for t in toks if t in lo)
        if kind.lower() in lo or lo in kind.lower():
            score += 0.3
        scored.append((score, nm))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [nm for sc, nm in scored[:n] if sc >= 0.3]


def _enclosing_def_span(text: str, offset: int, form: str = "literal") -> tuple[int, int]:
    """Heuristic span of the `CompDef { ... }` literal (or helper call parentheses) around `offset`."""
    if form == "call":
        stripped = strip_rust_comments_and_strings(text, keep_lines=True, strip_chars=True)
        start = text.rfind("(", 0, offset)
        depth = 0
        for i in range(start, len(stripped)):
            if stripped[i] == "(":
                depth += 1
            elif stripped[i] == ")":
                depth -= 1
                if depth == 0:
                    return start, i + 1
        return start, len(text)
    start = text.rfind("CompDef", 0, offset)
    if start == -1:
        start = max(0, offset - 200)
    brace = text.find("{", start)
    if brace == -1:
        return start, min(len(text), offset + 4000)
    depth = 0
    i = brace
    stripped = strip_rust_comments_and_strings(text, keep_lines=True, strip_chars=True)
    while i < len(stripped):
        c = stripped[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return start, i + 1
        i += 1
    return start, len(text)


def _owning_domain(kind: str, root: Path) -> str | None:
    from .index import _parse_domain_descriptors  # lazy: index imports impact

    best: tuple[int, str] | None = None
    for dom, prefixes in _parse_domain_descriptors(root).items():
        for px in prefixes:
            if kind.startswith(px) and (best is None or len(px) > best[0]):
                best = (len(px), dom)
    return best[1] if best else None


def _param_keys_in(struct: str, text: str) -> list[str] | None:
    for dm in _DEF_PARAMS_RE.finditer(text):
        for sm in _PARAM_STRUCT_RE.finditer(dm.group(1)):
            if sm.group(1) == struct:
                keys = re.findall(r"^\s*([a-z_][a-z0-9_]*)(?:\(\"([^\"]+)\"\))?\s*:", sm.group(2), re.MULTILINE)
                return [k[1] or k[0] for k in keys]
    return None


def _find_param_keys(struct: str, own_text: str, own_path: Path, root: Path) -> tuple[list[str], str]:
    keys = _param_keys_in(struct, own_text)
    if keys is not None:
        return keys, own_path.relative_to(root).as_posix()
    needle = f"struct {struct}"
    for p in sorted((root / "omp-core" / "src").rglob("*.rs")):
        if p == own_path:
            continue
        t = p.read_text(encoding="utf-8", errors="replace")
        if needle not in t:
            continue
        keys = _param_keys_in(struct, t)
        if keys is not None:
            return keys, p.relative_to(root).as_posix()
    return [], ""


def build_kind_card(kind: str, root: Path | None = None, max_items: int = 16) -> dict[str, Any] | None:
    from .index import build_touchpoints_index  # lazy: index imports impact

    r = root or REPO_ROOT
    defs = collect_kind_defs(r)
    if kind not in defs:
        return None
    d = defs[kind]
    path = r / d["file"]
    text = path.read_text(encoding="utf-8", errors="replace")
    span_a, span_b = _enclosing_def_span(text, d["offset"], d["form"])
    lit = text[span_a:span_b]

    interfaces = [f"{n}:{dom}" if dom else n for n, dom in _IFACE_RE.findall(lit)]
    attrs: list[str] = []
    attr_source = "none visible"
    m_ref = _PARAMS_REF_RE.search(lit)
    if m_ref:
        struct = m_ref.group(1)
        attrs, where = _find_param_keys(struct, text, path, r)
        attr_source = f"define_params! {struct} ({where})" if attrs else f"{struct}::param_defs() (struct not found)"
    if not attrs:
        inline = _PARAM_CALL_RE.findall(lit)
        if inline:
            attrs = inline
            attr_source = "inline CompDef params"

    channels: dict[str, list[str]] = {}
    for cm in _CHANNELS_RE.finditer(text):
        channels[cm.group(1)] = [f"{n}[{u}]" if u else n for n, u in _CHAN_PAIR_RE.findall(cm.group(2))][:max_items]

    tp = build_touchpoints_index(kind, root=r, max_items=400)
    demos = sorted({h.split(":")[0] for g, hs in tp["hits"].items() if g == "omp-demos/src" for h in hs})
    tests = sorted({h.split(":")[0] for g, hs in tp["hits"].items() if g == "omp/tests" for h in hs})
    return {
        "kind": kind,
        "owning_domain": _owning_domain(kind, r),
        "definition": f"{d['file']}:{d['line']}",
        "interfaces": interfaces[:max_items * 2],
        "attributes": attrs[: max_items * 2],
        "attributes_source": attr_source,
        "channels": channels,
        "touchpoints": {g: hs[:max_items] for g, hs in tp["hits"].items() if g not in ("omp-demos/src", "omp/tests")},
        "touchpoints_truncated": tp["truncated"],
        "demos": demos[:max_items],
        "tests": tests[:max_items],
    }


# ---------------------------------------------------------------------------
# Changed-file summary
# ---------------------------------------------------------------------------

def parse_numstat(text: str) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for ln in text.splitlines():
        parts = ln.split("\t")
        if len(parts) < 3:
            continue
        a, d, path = parts[0], parts[1], parts[2]
        if " => " in path:  # rename: keep new path
            path = re.sub(r"\{[^}]* => ([^}]*)\}", r"\1", path)
            path = path.split(" => ")[-1]
        add = int(a) if a.isdigit() else 0
        dele = int(d) if d.isdigit() else 0
        out[path] = (add, dele)
    return out


def area_for_file(path: str, area_map: dict[str, Any]) -> str:
    best = ""
    label = ""
    for rule in area_map.get("rules", []):
        px = rule.get("prefix", "")
        if px and (path == px.rstrip("/") or path.startswith(px)) and len(px) > len(best):
            best = px
            label = rule.get("doc_group") or px
    if label:
        return label
    return path.split("/")[0] + ("/" if "/" in path else "")


def summarize_changes(
    numstat: dict[str, tuple[int, int]],
    untracked_lines: dict[str, int],
    area_map: dict[str, Any],
    available_mods: set[str] | None = None,
) -> dict[str, Any]:
    from .impact import compute_impact

    files: dict[str, tuple[int, int]] = dict(numstat)
    for p, n in untracked_lines.items():
        files[p] = (n, 0)
    areas: dict[str, dict[str, Any]] = {}
    for path, (a, d) in sorted(files.items()):
        key = area_for_file(path, area_map)
        ar = areas.setdefault(key, {"area": key, "files": 0, "added": 0, "removed": 0, "tests": set()})
        ar["files"] += 1
        ar["added"] += a
        ar["removed"] += d
        ar["tests"].update(compute_impact([path], area_map, available_mods)["test_modules"])
    rows = []
    for ar in sorted(areas.values(), key=lambda x: (-(x["added"] + x["removed"]), x["area"])):
        rows.append({**ar, "tests": sorted(ar["tests"])})
    imp = compute_impact(sorted(files), area_map, available_mods)
    return {
        "files": len(files),
        "added": sum(a for a, _ in files.values()),
        "removed": sum(d for _, d in files.values()),
        "areas": rows,
        "test_modules": imp["test_modules"],
        "rebuilds": imp["rebuilds"],
        "unmapped": imp["unmapped_files"],
    }


def build_changed_summary(base: str | None = None, root: Path | None = None) -> dict[str, Any]:
    from .impact import load_area_test_map

    r = root or REPO_ROOT
    cmd = ["git", "diff", "--numstat", base or "HEAD"]
    cp = run_capture(cmd, cwd=r)
    numstat = parse_numstat(cp.stdout) if cp.returncode == 0 else {}
    cp2 = run_capture(["git", "ls-files", "--others", "--exclude-standard"], cwd=r)
    untracked: dict[str, int] = {}
    if cp2.returncode == 0:
        for rel in cp2.stdout.splitlines():
            rel = rel.strip()
            fp = r / rel
            if not rel or not fp.is_file():
                continue
            try:
                untracked[rel] = sum(1 for _ in fp.open("rb")) if fp.stat().st_size < 2_000_000 else 0
            except OSError:
                untracked[rel] = 0
    from .common import available_test_modules

    area_map = load_area_test_map(r / "scripts" / "area_test_map.json")
    mods = set(available_test_modules(r / "omp" / "tests"))
    out = summarize_changes(numstat, untracked, area_map, mods)
    out["base"] = base or "HEAD"
    return out
