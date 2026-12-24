"""Duplicate-helper check: local copies of the small numeric kernels of `omp-core/src/math.rs`.

A free function elsewhere whose argument types, return type and body are those of a shared kernel
(after renaming the parameters and removing whitespace) is reported, whatever its name is. A copy
that has to stay is marked with a `// kernel-exempt: <reason>` comment on the line above it.

The same check reports a local union-find: a loop that walks a parent array up to its root
(`while p[x] != x { ... }`) outside `omp-core/src/dsu.rs`, which has the shared `Dsu`. The sites that
deliberately keep their own are in `UNION_FIND_ALLOWED`, with the reason.
"""

from __future__ import annotations

import re
from pathlib import Path

from .common import REPO_ROOT, strip_rust_comments_and_strings

KERNEL_FILE = "omp-core/src/math.rs"

# Functions of KERNEL_FILE that other modules must import instead of writing again.
KERNEL_NAMES: tuple[str, ...] = (
    "v3_dot",
    "v3_cross",
    "v3_sub",
    "v3_add",
    "v3_scale",
    "v3_norm",
    "m3_mul_v",
    "qmul",
    "qconj",
    "dot_slices",
    "l2_norm",
    "smoothstep",
    "sort_desc3",
)

# Trees whose free functions are compared with the kernels. Test crates keep their own references, and
# the GPU / f32 crates do not depend on omp-core.
SCAN_ROOTS: tuple[str, ...] = ("omp-core/src", "omp/src", "omp-demos/src")

EXEMPT_MARK = "kernel-exempt:"

# Trees searched for a local union-find (the shared one is DSU_FILE).
UNION_FIND_ROOTS: tuple[str, ...] = ("omp-core/src", "omp/src", "omp-render/src")
DSU_FILE = "omp-core/src/dsu.rs"

# (file, enclosing function) -> why this site keeps its own union-find instead of `Dsu`.
_REFERENCE = "test reference: the former construction, kept verbatim as the independent side of the comparison"
UNION_FIND_ALLOWED: dict[tuple[str, str], str] = {
    ("omp-core/src/nets.rs", "find"): _REFERENCE,
    ("omp-core/src/coupling_lint.rs", "find"): _REFERENCE,
    ("omp-core/src/validate.rs", "find"): _REFERENCE,
    ("omp-core/src/validate.rs", "root"): _REFERENCE + " (keys are component ids in a HashMap)",
    ("omp-core/src/validate.rs", "uf_find"): _REFERENCE,
    ("omp-core/src/circuit/link.rs", "find"): _REFERENCE,
    ("omp-core/src/thermal/net.rs", "find"): _REFERENCE,
    ("omp-core/src/mag/link/build.rs", "find_uf"): _REFERENCE,
    ("omp-core/src/mag/link/lut_bake.rs", "find_uf"): _REFERENCE,
    ("omp-core/src/mag/link/validate.rs", "find_uf"): _REFERENCE,
    ("omp-core/src/mag/fem2d.rs", "find"): "carries the sign parity of every node to its root and links without compression",
    ("omp-core/src/fe/patch.rs", "find"): "links the larger root below the smaller one (roots are the smallest member index)",
    ("omp-core/src/fe/patch.rs", "segment_triangles"): "follows the chain of merged regions; the target of each merge is chosen by area, not by a union",
    ("omp-core/src/fe/geom.rs", "merge_small_patches"): "follows the chain of merged patches; the target of each merge is chosen by shared boundary, not by a union",
}

# Longest body (characters without whitespace) that is still compared; every kernel is far shorter.
_MAX_BODY = 400

_FN_RE = re.compile(
    r"^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?fn[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*\(([^()]*)\)[ \t]*(?:->[ \t]*((?:[^{;]|;[ \t]*\d+[ \t]*\])+?))?[ \t\n]*\{",
    re.MULTILINE,
)

# Local type aliases of a 3-vector that are the same type as `[f64; 3]`.
_V3_ALIASES = ("V3", "Vec3")


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _norm_type(ty: str) -> str:
    t = _squash(ty)
    for alias in _V3_ALIASES:
        t = re.sub(rf"\b{alias}\b", "[f64;3]", t)
    return t


def _split_params(params: str) -> list[tuple[str, str]] | None:
    """`a: [f64; 3], s: f64` -> [("a", "[f64;3]"), ("s", "f64")]; None for a method or a pattern parameter."""
    out: list[tuple[str, str]] = []
    depth = 0
    cur = ""
    parts: list[str] = []
    for ch in params:
        if ch in "[<(":
            depth += 1
        elif ch in "]>)":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    for part in parts:
        if ":" not in part:
            return None
        name, ty = part.split(":", 1)
        name = name.strip()
        if name.startswith("mut "):
            name = name[4:].strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or name == "self":
            return None
        out.append((name, _norm_type(ty)))
    return out


def _norm_body(body: str, names: list[str]) -> str:
    """Body without whitespace, parameters renamed to p0, p1, ... and equivalent iterator spellings unified."""
    b = body
    for i, name in enumerate(names):
        b = re.sub(rf"\b{re.escape(name)}\b", f"\x00{i}\x00", b)
    b = re.sub(r"\x00(\d+)\x00", r"p\1", b)
    b = _squash(b)
    # `a.iter().zip(b.iter())` and `a.iter().zip(b)` visit the same pairs; `|(&x, &y)|` and `|(x, y)|`
    # multiply the same values; `.sum::<f64>()` and `.sum()` are the same sum for an f64 result.
    b = re.sub(r"\.zip\((p\d+)\.iter\(\)\)", r".zip(\1)", b)
    b = b.replace("&", "") if re.search(r"\|\(?&", b) else b
    b = b.replace(".sum::<f64>()", ".sum()")
    return b


def _functions(text: str, *, strip: bool = True) -> list[tuple[str, int, tuple[str, ...], str, str, int]]:
    """(name, line, argument types, return type, normalised body, offset of `fn` line) of every free function."""
    code = strip_rust_comments_and_strings(text, keep_lines=True) if strip else text
    out = []
    for m in _FN_RE.finditer(code):
        params = _split_params(m.group(2))
        if params is None:
            continue
        i = m.end()
        depth = 1
        while i < len(code) and depth > 0:
            c = code[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
            if i - m.end() > 8 * _MAX_BODY:
                break
        if depth != 0:
            continue
        body = code[m.end() : i - 1]
        if len(_squash(body)) > _MAX_BODY:
            continue
        names = [p[0] for p in params]
        out.append(
            (
                m.group(1),
                code.count("\n", 0, m.start()) + 1,
                tuple(p[1] for p in params),
                _norm_type(m.group(3) or ""),
                _norm_body(body, names),
                m.start(),
            )
        )
    return out


def kernel_forms(repo_root: Path | None = None) -> dict[tuple[tuple[str, ...], str, str], str]:
    """(argument types, return type, normalised body) -> kernel name, read from KERNEL_FILE itself."""
    root = repo_root or REPO_ROOT
    path = root / KERNEL_FILE
    forms: dict[tuple[tuple[str, ...], str, str], str] = {}
    if not path.is_file():
        return forms
    by_name = {f[0]: f for f in _functions(path.read_text(encoding="utf-8"))}
    for name in KERNEL_NAMES:
        f = by_name.get(name)
        if f is None:
            continue
        forms[(f[2], f[3], f[4])] = name
    # A norm written through a local dot (`dot(a, a).sqrt()`) is the arithmetic of v3_norm.
    if "v3_norm" in by_name:
        forms[(("[f64;3]",), "f64", "NORM_VIA_DOT")] = "v3_norm"
    # A matrix-vector product written out row by row is the arithmetic of m3_mul_v.
    if "m3_mul_v" in by_name:
        rows = ",".join(f"p0[{r}][0]*p1[0]+p0[{r}][1]*p1[1]+p0[{r}][2]*p1[2]" for r in range(3))
        forms[(("[[f64;3];3]", "[f64;3]"), "[f64;3]", f"[{rows},]")] = "m3_mul_v"
        forms[(("[[f64;3];3]", "[f64;3]"), "[f64;3]", f"[{rows}]")] = "m3_mul_v"
    return forms


_NORM_VIA_DOT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\(p0,p0\)\.sqrt\(\)$")


def scan_kernel_copies(repo_root: Path | None = None, roots: tuple[str, ...] = SCAN_ROOTS) -> list[dict[str, object]]:
    """Free functions outside KERNEL_FILE that repeat a kernel; exempt ones carry `exempt` with the reason."""
    root = repo_root or REPO_ROOT
    forms = kernel_forms(root)
    found: list[dict[str, object]] = []
    if not forms:
        return found
    for sub in roots:
        base = root / sub
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.rs")):
            rel = path.relative_to(root).as_posix()
            if rel == KERNEL_FILE:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if "fn " not in text:
                continue
            lines = text.split("\n")

            def match(f: tuple[str, int, tuple[str, ...], str, str, int]) -> str | None:
                key_body = "NORM_VIA_DOT" if _NORM_VIA_DOT_RE.match(f[4]) else f[4]
                return forms.get((f[2], f[3], key_body))

            # Removing comments and strings is the slow part: do it only for a file whose raw text already
            # shows a copy, then confirm on the cleaned text (so that code inside a comment is not reported).
            if not any(match(f) for f in _functions(text, strip=False)):
                continue
            for f in _functions(text):
                name, line = f[0], f[1]
                kernel = match(f)
                if kernel is None:
                    continue
                reason = None
                # The marker sits on a comment line directly above the function (attributes may come between).
                k = line - 2
                while k >= 0 and lines[k].strip().startswith("#["):
                    k -= 1
                if k >= 0 and EXEMPT_MARK in lines[k] and lines[k].strip().startswith("//"):
                    reason = lines[k].split(EXEMPT_MARK, 1)[1].strip() or "no reason given"
                found.append({"file": rel, "line": line, "name": name, "kernel": kernel, "exempt": reason})
    return found


def audit_kernels(repo_root: Path | None = None) -> tuple[list[str], list[str]]:
    """(errors, notes): one error per copy without an exemption, one note per exempt copy; includes the union-find check."""
    errors: list[str] = []
    notes: list[str] = []
    for c in scan_kernel_copies(repo_root):
        where = f"{c['file']}:{c['line']}"
        if c["exempt"]:
            notes.append(f"{where}: `{c['name']}` repeats math::{c['kernel']} (exempt: {c['exempt']})")
        else:
            crate = "crate" if str(c["file"]).startswith("omp-core/") else "omp_core"
            alias = "" if c["name"] == c["kernel"] else f" as {c['name']}"
            errors.append(
                f"{where}: `{c['name']}` repeats math::{c['kernel']}; import it "
                f"(`use {crate}::math::{c['kernel']}{alias};`) or mark the function `// {EXEMPT_MARK} <reason>`"
            )
    uf_errors, uf_notes = audit_union_find(repo_root)
    return errors + uf_errors, notes + uf_notes


# `while p[x] != x {` and the spelling with a cast on the index (`p[x as usize] != x`) or a reference (`p[&i] != i`).
_UF_WALK_RE = re.compile(r"\bwhile[ \t]+[A-Za-z_][\w.]*\[([^\]\n]+)\][ \t]*!=[ \t]*([A-Za-z_][\w.]*)(?:[ \t]+as[ \t]+\w+)?[ \t]*\{")
_ENCLOSING_FN_RE = re.compile(r"\bfn[ \t]+([A-Za-z_][A-Za-z0-9_]*)")


def _uf_index(expr: str) -> str:
    return re.sub(r"\s+as\s+\w+$", "", expr.strip().lstrip("&").strip())


def scan_union_find_copies(repo_root: Path | None = None, roots: tuple[str, ...] = UNION_FIND_ROOTS) -> list[dict[str, object]]:
    """Loops that walk a parent array to its root outside DSU_FILE: file, line, enclosing function, allow-list reason."""
    root = repo_root or REPO_ROOT
    found: list[dict[str, object]] = []
    for sub in roots:
        base = root / sub
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.rs")):
            rel = path.relative_to(root).as_posix()
            if rel == DSU_FILE:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if "while" not in text or "!=" not in text:
                continue
            code = strip_rust_comments_and_strings(text, keep_lines=True)
            for m in _UF_WALK_RE.finditer(code):
                if _uf_index(m.group(1)) != m.group(2):
                    continue
                fns = list(_ENCLOSING_FN_RE.finditer(code, 0, m.start()))
                name = fns[-1].group(1) if fns else ""
                found.append(
                    {
                        "file": rel,
                        "line": code.count("\n", 0, m.start()) + 1,
                        "name": name,
                        "allowed": UNION_FIND_ALLOWED.get((rel, name)),
                    }
                )
    return found


def audit_union_find(repo_root: Path | None = None) -> tuple[list[str], list[str]]:
    """(errors, notes): one error per local union-find that is not on the allow-list, one note per allowed one."""
    errors: list[str] = []
    notes: list[str] = []
    for c in scan_union_find_copies(repo_root):
        where = f"{c['file']}:{c['line']}"
        if c["allowed"]:
            notes.append(f"{where}: `{c['name']}` is a union-find of its own (kept: {c['allowed']})")
        else:
            errors.append(
                f"{where}: `{c['name']}` walks a parent array to its root; use `crate::dsu::Dsu` "
                f"(`omp_core::dsu::Dsu` outside omp-core) or add the site to UNION_FIND_ALLOWED in scripts/omp_dev/kernels.py with the reason"
            )
    return errors, notes
