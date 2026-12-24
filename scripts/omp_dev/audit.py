"""Static contributor audits, pre-commit/commit-msg hooks, check, baseline, and hooks CLI."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from .build import cmd_build
from .kernels import audit_kernels
from .common import (
    AREA_MAP_BEGIN_MARKER,
    AREA_MAP_END_MARKER,
    BASELINES_DIR,
    CONVENTIONAL_RE,
    DCO_RE,
    DEMOS_DIR,
    GENERATED_OR_PACKAGED_PATHS,
    LAYER_BASELINE_PATH,
    REPO_ROOT,
    REPO_SUBMODULES,
    REPO_TOP_DIRS,
    SIZE_BASELINE_PATH,
    SKIP_PATH_AUDIT_PREFIXES,
    TESTS_DIR,
    UNSAFE_BASELINE_PATH,
    available_test_modules,
    fail,
    header,
    info,
    ok,
    omp_cli_path,
    run_capture,
    run_stream,
    strip_rust_comments_and_strings,
    warn,
)
from .impact import (
    VALID_TEST_TIERS,
    _sync_marked_block,
    compute_impact,
    generate_architecture_table,
    get_changed_files,
    load_area_test_map,
    resolve_tier_plan,
)

# ---------------------------------------------------------------------------
# Test & demo registration audits
# ---------------------------------------------------------------------------

def _audit_unregistered_tests(tests_dir: Path | None = None) -> list[str]:
    tdir = tests_dir or TESTS_DIR
    issues: list[str] = []
    for mod in available_test_modules(tdir):
        mdir = tdir / mod
        main_rs = (mdir / "main.rs").read_text(encoding="utf-8", errors="replace")
        declared = set(re.findall(r"^\s*(?:pub\s+)?mod\s+([A-Za-z0-9_]+)\s*;", main_rs, re.MULTILINE))
        for f in sorted(mdir.glob("*.rs")):
            if f.name == "main.rs":
                continue
            if f.stem not in declared:
                issues.append(f"omp/tests/{mod}/{f.name} is not registered in omp/tests/{mod}/main.rs")
    return issues


def _audit_unregistered_demos(demos_dir: Path | None = None) -> list[str]:
    issues: list[str] = []
    ddir = demos_dir or DEMOS_DIR
    lib_rs_path = ddir / "lib.rs"
    if not lib_rs_path.is_file():
        return [f"missing demo registry file: {lib_rs_path}"]
    lib_text = lib_rs_path.read_text(encoding="utf-8", errors="replace")

    top_mods = set(re.findall(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z0-9_]+)\s*;", lib_text, re.MULTILINE))
    for f in sorted(ddir.glob("*.rs")):
        if f.stem != "lib" and f.stem not in top_mods:
            issues.append(f"omp-demos/src/{f.name} is not declared in omp-demos/src/lib.rs")

    groups_m = re.search(r"const\s+GROUPS\s*:[^=]+=\s*&\[(.*?)\];", lib_text, re.DOTALL)
    listed_groups = (
        set(re.findall(r"\b([A-Za-z0-9_]+)::ENTRIES\b", groups_m.group(1))) if groups_m else set()
    )

    for sub in sorted(ddir.iterdir()):
        if not sub.is_dir() or sub.name == "expected":
            continue
        domain = sub.name
        mod_rs = sub / "mod.rs"
        if not mod_rs.is_file():
            issues.append(f"omp-demos/src/{domain}/ is missing mod.rs")
            continue
        if domain not in listed_groups:
            issues.append(f"omp-demos/src/{domain}::ENTRIES is not listed in GROUPS in omp-demos/src/lib.rs")
        mod_text = mod_rs.read_text(encoding="utf-8", errors="replace")
        explicit_mods = set(
            re.findall(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z0-9_]+)\s*;", mod_text, re.MULTILINE)
        )
        macro_demos = set(re.findall(r"^\s*(?:@\s*[A-Za-z0-9_]+\s*::\s*)?([A-Za-z0-9_]+)\s*:\s*\"", mod_text, re.MULTILINE))
        registered = explicit_mods | macro_demos | {"mod"}
        for f in sorted(sub.glob("*.rs")):
            if f.name == "mod.rs":
                continue
            if f.stat().st_size == 0:
                continue
            if f.stem not in registered:
                issues.append(
                    f"omp-demos/src/{domain}/{f.name} is not registered in omp-demos/src/{domain}/mod.rs"
                )
    return issues


# ---------------------------------------------------------------------------
# Area->test map validation & ARCHITECTURE.md table sync
# ---------------------------------------------------------------------------

_RUST_LIB_SUBDIRS_RE = re.compile(r"\bLIB_SUBDIRS\s*:[^=]*=\s*&?\[(.*?)\]\s*;", re.DOTALL)
_PACKAGE_SH_LIST_RE = re.compile(r"one folder per library\s*\(([^)]*)\)")


def parse_lib_subdirs_rust(text: str) -> list[str] | None:
    """Folder names of a Rust `LIB_SUBDIRS` constant, or None when the constant is not found."""
    m = _RUST_LIB_SUBDIRS_RE.search(_strip_line_comments(text))
    if not m:
        return None
    return re.findall(r'"([^"]+)"', m.group(1))


def _strip_line_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", text)


def parse_lib_subdirs_package_sh(text: str) -> list[str] | None:
    """Folder names in the RUN.txt literal of scripts/package.sh ("one folder per library (a, b, c)")."""
    m = _PACKAGE_SH_LIST_RE.search(text)
    if not m:
        return None
    return [x.strip() for x in m.group(1).split(",") if x.strip()]


def audit_lib_subdirs(root: Path | None = None) -> tuple[list[str], list[str]]:
    """Check that the native-library folder groups agree in omp/build.rs, omp-core/src/platform.rs, scripts/package.sh.

    The two Rust lists are compared strictly (errors). The package.sh list is a prose literal inside the RUN.txt
    heredoc: a mismatch is an error only when it parses, otherwise a warning (report-only).
    """
    r = root or REPO_ROOT
    errors: list[str] = []
    warnings: list[str] = []
    sources = {
        "omp/build.rs": r / "omp" / "build.rs",
        "omp-core/src/platform.rs": r / "omp-core" / "src" / "platform.rs",
    }
    lists: dict[str, list[str]] = {}
    for label, path in sources.items():
        if not path.is_file():
            errors.append(f"{label} not found; cannot compare LIB_SUBDIRS")
            continue
        parsed = parse_lib_subdirs_rust(path.read_text(encoding="utf-8", errors="replace"))
        if parsed is None:
            errors.append(f"{label}: LIB_SUBDIRS constant not found")
        else:
            lists[label] = parsed
    pkg = r / "scripts" / "package.sh"
    if pkg.is_file():
        parsed_pkg = parse_lib_subdirs_package_sh(pkg.read_text(encoding="utf-8", errors="replace"))
        if parsed_pkg is None:
            warnings.append("scripts/package.sh: could not parse the lib/ folder list (report-only); compare by hand")
        else:
            lists["scripts/package.sh"] = parsed_pkg
    else:
        warnings.append("scripts/package.sh not found; LIB_SUBDIRS not compared with the package script")
    if len(lists) >= 2:
        ref_label, ref = next(iter(lists.items()))
        for label, vals in lists.items():
            if vals != ref:
                errors.append(
                    f"LIB_SUBDIRS differ: {label} = {vals} but {ref_label} = {ref} "
                    "(keep omp/build.rs, omp-core/src/platform.rs and scripts/package.sh identical)"
                )
    return errors, warnings


def audit_area_map_and_docs(
    repo_root: Path | None = None,
    area_map_path: Path | None = None,
    arch_path: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Validate scripts/area_test_map.json and verify ARCHITECTURE.md table sync."""
    root = repo_root or REPO_ROOT
    mpath = area_map_path or (root / "scripts" / "area_test_map.json")
    apath = arch_path or (root / "ARCHITECTURE.md")
    errors: list[str] = []
    warnings: list[str] = []

    if not mpath.is_file():
        return [f"missing area-test map: {mpath}"], warnings

    data = load_area_test_map(mpath)
    rules = data.get("rules", [])
    tests_dir = root / "omp" / "tests"
    known_mods = set(available_test_modules(tests_dir))

    covered_mods: set[str] = set()
    for rule in rules:
        prefix = rule.get("prefix", "")
        target = root / prefix.rstrip("/")
        if not target.exists():
            first = prefix.split("/", 1)[0]
            if first not in REPO_SUBMODULES:
                errors.append(f"scripts/area_test_map.json: prefix does not exist: {prefix}")
        for t in rule.get("tests", []):
            covered_mods.add(t)
            if known_mods and t not in known_mods:
                errors.append(f"scripts/area_test_map.json: unknown test module {t!r} in rule {prefix!r}")

    uncovered = sorted((known_mods - covered_mods) - {"perturbation"})
    for m in uncovered:
        warnings.append(f"omp/tests/{m}/ is not mapped by any rule in scripts/area_test_map.json")

    if not apath.is_file():
        warnings.append(f"{apath.name} not found; skipping area-map table sync check")
        return errors, warnings

    table = generate_architecture_table(data)
    doc_text = apath.read_text(encoding="utf-8", errors="replace")
    updated, status = _sync_marked_block(doc_text, AREA_MAP_BEGIN_MARKER, AREA_MAP_END_MARKER, table)
    if status == "missing_markers":
        errors.append(
            f"ARCHITECTURE.md is missing {AREA_MAP_BEGIN_MARKER} / {AREA_MAP_END_MARKER} markers "
            "(wrap Section 4 table with these markers and run `python3 scripts/dev.py docs --write`)"
        )
    elif status == "inverted_markers":
        errors.append(f"ARCHITECTURE.md has {AREA_MAP_END_MARKER} before {AREA_MAP_BEGIN_MARKER}")
    elif status == "updated":
        errors.append(
            "ARCHITECTURE.md area->test table is out of sync with scripts/area_test_map.json "
            "(run `python3 scripts/dev.py docs --write`)"
        )
    return errors, warnings


# ---------------------------------------------------------------------------
# Repository path-existence audit
# ---------------------------------------------------------------------------

_TOP_ALT = "|".join(re.escape(d) for d in sorted(REPO_TOP_DIRS, key=len, reverse=True))
_REPO_PATH_RE = re.compile(rf"(?<![A-Za-z0-9_./:-])((?:{_TOP_ALT})/[A-Za-z0-9_./<>{{}}*?~+-]+)")
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_PLACEHOLDER_RE = re.compile(r"[<{]|my_|your_|\.\.\.")

_KNOWN_CHILD_DIRS: frozenset[str] = frozenset({
    "src", "tests", "bridge", "examples", "workflows", "data", "shaders",
    "sdk", "scripts", "licenses", "assets", "build", "dist", "libs",
    "bin", "lib", "include",
})
_TOOLING_TOP_DIRS: frozenset[str] = frozenset({
    "scripts", ".githooks", ".github", ".cargo", "licenses", "assets",
})


def _looks_like_repo_path(cand: str, repo_root: Path) -> bool:
    """Filter out prose slash-lists (e.g. `omp/omp-fmu/omp-lbm`, `web/wheel/package`)."""
    parts = [p for p in cand.rstrip("/").split("/") if p]
    if len(parts) < 2:
        return False
    top, second = parts[0], parts[1]
    if top not in REPO_TOP_DIRS:
        return False
    if cand.endswith("/"):
        return True
    last = parts[-1]
    if ("." in second and not second.startswith(".")) or ("." in last and not last.startswith(".")):
        return True
    if second in _KNOWN_CHILD_DIRS or top in _TOOLING_TOP_DIRS:
        return True
    if (repo_root / top / second).exists():
        return True
    return False


def _clean_path_token(tok: str) -> str:
    tok = tok.strip("`\"'(),;:")
    tok = re.split(r"[#?]", tok, maxsplit=1)[0]
    tok = re.sub(r":\d+(?:-\d+)?$", "", tok)
    tok = tok.rstrip(".,;:")
    return tok


def _repo_path_exists(rel_path: str, repo_root: Path) -> bool:
    norm = rel_path.rstrip("/")
    if not norm:
        return True
    if norm in GENERATED_OR_PACKAGED_PATHS:
        return True
    if "/out/bridge/" in rel_path or rel_path.endswith("/out/bridge/CMakeCache.txt"):
        return True
    if "$" in rel_path:
        return True
    m_ph = _PLACEHOLDER_RE.search(rel_path)
    if m_ph:
        prefix = rel_path[: m_ph.start()]
        if "/" in prefix:
            parent = prefix.rsplit("/", 1)[0]
            if parent and parent.split("/", 1)[0] in REPO_TOP_DIRS:
                first = parent.split("/", 1)[0]
                if first in REPO_SUBMODULES:
                    sub = repo_root / first
                    if not sub.is_dir() or not any(sub.iterdir()):
                        return True
                return (repo_root / parent).exists()
        return True
    first = rel_path.split("/", 1)[0]
    if first in REPO_SUBMODULES:
        sub = repo_root / first
        if not sub.is_dir() or not any(sub.iterdir()):
            return True
    if "*" in rel_path or "?" in rel_path:
        return any(repo_root.glob(rel_path))
    return (repo_root / rel_path).exists()


def _default_path_audit_files(repo_root: Path) -> list[str]:
    patterns = (
        "*.md",
        ".githooks/*",
        ".github/workflows/*",
        "scripts/*.py",
        "scripts/*.sh",
        "scripts/omp_dev/*.py",
    )
    cp = subprocess.run(
        ["git", "ls-files", *patterns],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
    )
    if cp.returncode == 0:
        files = sorted(set(line.strip() for line in cp.stdout.splitlines() if line.strip()))
    else:
        files = []
        for pat in patterns:
            for p in repo_root.glob(pat):
                if p.is_file():
                    files.append(p.relative_to(repo_root).as_posix())
        files = sorted(set(files))
    # Always include newly added local omp_dev modules even before staging.
    omp_dev_dir = repo_root / "scripts" / "omp_dev"
    if omp_dev_dir.is_dir():
        for p in sorted(omp_dev_dir.glob("*.py")):
            rel = p.relative_to(repo_root).as_posix()
            if rel not in files:
                files.append(rel)
        files.sort()
    return [
        f for f in files
        if not f.startswith(SKIP_PATH_AUDIT_PREFIXES) and not f.startswith("scripts/tests/")
    ]


def audit_paths(repo_root: Path | None = None, files: list[str] | None = None) -> list[tuple[str, int, str]]:
    """Verify quoted repo paths and relative links in tracked docs, hooks, workflows, and scripts."""
    root = (repo_root or REPO_ROOT).resolve()
    target_files = files if files is not None else _default_path_audit_files(root)
    missing: list[tuple[str, int, str]] = []
    seen: set[tuple[str, int, str]] = set()

    def record(rel_file: str, lineno: int, path_str: str) -> None:
        key = (rel_file, lineno, path_str)
        if key not in seen:
            seen.add(key)
            missing.append(key)

    for rel_file in target_files:
        if rel_file.startswith(SKIP_PATH_AUDIT_PREFIXES):
            continue
        p = root / rel_file
        if not p.is_file():
            continue
        is_md = rel_file.endswith(".md")
        is_code = rel_file.endswith((".py", ".sh"))
        in_fence = False
        text = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if is_md and line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue

            if is_md and not in_fence:
                for m in _MD_LINK_RE.finditer(line):
                    raw = m.group(1)
                    if raw.startswith(("http://", "https://", "mailto:", "ftp://", "#", "sidecar://", "file://", "git://")):
                        continue
                    target = _clean_path_token(raw)
                    if not target or _PLACEHOLDER_RE.search(target) or "$" in target:
                        continue
                    if target in GENERATED_OR_PACKAGED_PATHS:
                        continue
                    resolved = (p.parent / target).resolve()
                    try:
                        resolved.relative_to(root)
                    except ValueError:
                        continue
                    if not resolved.exists():
                        record(rel_file, lineno, target)

            if is_md:
                chunks = re.findall(r"`([^`\n]+)`", line) if not in_fence else []
            else:
                chunks = [line]

            for chunk in chunks:
                if "http://" in chunk or "https://" in chunk or "github.com/" in chunk:
                    continue
                for m in _REPO_PATH_RE.finditer(chunk):
                    cand = _clean_path_token(m.group(1))
                    if not cand or cand.endswith("/..."):
                        continue
                    # Ignore f-string / regex escapes in Python/shell scripts
                    if is_code and ("{" in cand or "\\" in cand or "*" in cand):
                        continue
                    if not _looks_like_repo_path(cand, root):
                        continue
                    if not _repo_path_exists(cand, root):
                        record(rel_file, lineno, cand)

    missing.sort()
    return missing


# ---------------------------------------------------------------------------
# omp-core module layer rules & upward-reference ratchet
# ---------------------------------------------------------------------------

DEFAULT_LAYERS: list[dict[str, Any]] = [
    {
        "name": "kernel",
        "modules": [
            "units", "expr", "hash", "colormap", "platform", "versions",
            "demo_registry", "layout_flow", "geom2d",
            "comp_types", "exec", "issue", "math", "psd", "result", "scene", "telemetry", "zipio", "dsu", "hostprobe",
        ],
    },
    {
        "name": "schema",
        "modules": [
            "model", "comp", "comp_def", "params", "typed_params",
            "library", "materials", "migrate", "subassembly", "docs", "nets",
        ],
    },
    {
        "name": "numerics",
        "modules": ["builder", "pde", "fe", "geom", "sph"],
    },
    {
        "name": "domains",
        "modules": [
            "acoustics", "acoustics1d", "aero", "am", "apps", "audio", "bearing", "biomed",
            "cfd", "chem", "chrono", "circuit", "control", "control_blocks", "daq",
            "delphi_dc", "drivetrain", "electrochem", "fluids", "gas", "gears", "hyd",
            "hydro", "hydroelastic", "impact", "life", "mag", "mhd", "mpm", "optics",
            "pcb", "pcm", "plc", "psychoacoustics", "psychro", "radiation", "refrig",
            "robotics", "rotordyn", "sensors", "soft", "tendon", "thermal", "thermal_net", "turbo",
            "usercode", "valvetrain", "vbd", "vehicle", "wbm_link",
        ],
    },
    {
        "name": "engine",
        "modules": [
            "assemble", "cosim", "cosim_energy", "coupling_lint", "domain_registry", "domain_runtime", "run", "validate", "audit",
            "preflight", "studies", "realtime", "realtime_async",
        ],
    },
    {
        "name": "services",
        "modules": [
            "assimilate", "attest", "cloud", "diff", "export", "fmu_export", "fmu_import",
            "gltf_export", "hdf5", "html3d", "io", "mechviz", "opt", "pkg", "post",
            "post3d", "recorder", "report", "result_store", "rom", "scope", "scorecard", "scripts", "stream",
            "thermviz", "topopt", "usd_crate", "usd_import", "capabilities",
        ],
    },
    {
        "name": "ops",
        "modules": ["ops"],
    },
]


def _extract_crate_module_refs(code: str) -> list[str]:
    """Return all top-level module names referenced via `crate::<mod>` or `crate::{a, b::c}`."""
    cleaned = strip_rust_comments_and_strings(code, keep_lines=False, strip_chars=False, string_replacement='""')
    refs: list[str] = []
    for m in re.finditer(r"\bcrate::([A-Za-z_][A-Za-z0-9_]*)\b", cleaned):
        refs.append(m.group(1))
    for m in re.finditer(r"\bcrate::\{([^}]+)\}", cleaned):
        for item in m.group(1).split(","):
            item = item.strip()
            m2 = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", item)
            if m2 and m2.group(1) != "self":
                refs.append(m2.group(1))
    return refs


def scan_layer_upward_refs(
    core_src_dir: Path | None = None,
    layers: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, int], list[str]]:
    """Count upward `crate::<mod>` references across `omp-core/src/`."""
    src_dir = core_src_dir or (REPO_ROOT / "omp-core" / "src")
    layer_defs = layers if layers is not None else DEFAULT_LAYERS
    assigned: dict[str, tuple[int, str]] = {}
    for lvl, layer in enumerate(layer_defs):
        for mod in layer["modules"]:
            assigned[mod] = (lvl, layer["name"])

    unassigned: set[str] = set()
    lib_rs = src_dir / "lib.rs"
    if lib_rs.is_file():
        lib_clean = strip_rust_comments_and_strings(
            lib_rs.read_text(encoding="utf-8", errors="replace"),
            keep_lines=False,
            strip_chars=False,
            string_replacement='""',
        )
        for mod in re.findall(r"\bpub\s+mod\s+([A-Za-z0-9_]+)\s*;", lib_clean):
            if mod not in assigned:
                unassigned.add(mod)

    upward: dict[str, int] = {}
    if not src_dir.is_dir():
        return upward, sorted(unassigned)

    for rs in sorted(src_dir.rglob("*.rs")):
        rel = rs.relative_to(src_dir)
        if rel.name == "lib.rs" or "sdk" in rel.parts:
            continue
        top = rel.parts[0]
        if top.endswith(".rs"):
            src_mod = top[:-3]
        elif top == "wbm":
            src_mod = "wbm_link"
        else:
            src_mod = top
        if src_mod not in assigned:
            unassigned.add(src_mod)
            continue
        src_lvl, _ = assigned[src_mod]
        text = rs.read_text(encoding="utf-8", errors="replace")
        for tgt in _extract_crate_module_refs(text):
            if tgt not in assigned:
                continue
            tgt_lvl, _ = assigned[tgt]
            if tgt_lvl > src_lvl:
                key = f"{src_mod} -> {tgt}"
                upward[key] = upward.get(key, 0) + 1

    return dict(sorted(upward.items())), sorted(unassigned)


def write_layer_baseline(
    core_src_dir: Path | None = None,
    baseline_path: Path | None = None,
    layers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    bpath = baseline_path or LAYER_BASELINE_PATH
    layer_defs = layers if layers is not None else DEFAULT_LAYERS
    upward, unassigned = scan_layer_upward_refs(core_src_dir, layer_defs)
    payload = {
        "version": 1,
        "layers": layer_defs,
        "upward_refs": upward,
    }
    bpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if unassigned:
        warn(f"unassigned omp-core modules (add to scripts/layer_baseline.json): {', '.join(unassigned)}")
    return payload


def audit_layers(
    core_src_dir: Path | None = None,
    baseline_path: Path | None = None,
) -> tuple[list[str], list[str], dict[str, int]]:
    """Check omp-core upward references against scripts/layer_baseline.json."""
    bpath = baseline_path or LAYER_BASELINE_PATH
    errors: list[str] = []
    warnings: list[str] = []
    if not bpath.is_file():
        return (
            [f"missing layer baseline {bpath.name} (run `python3 scripts/dev.py audit --layers --write-baseline`)"],
            warnings,
            {},
        )
    data = json.loads(bpath.read_text(encoding="utf-8"))
    layers = data.get("layers", DEFAULT_LAYERS)
    baseline_refs: dict[str, int] = data.get("upward_refs", {})
    current_refs, unassigned = scan_layer_upward_refs(core_src_dir, layers)

    for mod in unassigned:
        errors.append(f"omp-core module `{mod}` is not assigned to any layer in scripts/layer_baseline.json")

    for edge, cur_cnt in sorted(current_refs.items()):
        base_cnt = baseline_refs.get(edge, 0)
        if cur_cnt > base_cnt:
            if base_cnt == 0:
                errors.append(f"new upward layer reference: {edge} ({cur_cnt} ref(s))")
            else:
                errors.append(f"upward layer reference grew: {edge} ({base_cnt} -> {cur_cnt})")

    reduced = sum(
        base_cnt - current_refs.get(edge, 0)
        for edge, base_cnt in baseline_refs.items()
        if current_refs.get(edge, 0) < base_cnt
    )
    if reduced > 0:
        warnings.append(
            f"{reduced} fewer upward layer reference(s) than baseline — "
            "run `python3 scripts/dev.py audit --layers --write-baseline` to tighten the ratchet"
        )

    stats = {
        "edges": len(current_refs),
        "refs": sum(current_refs.values()),
        "baseline_edges": len(baseline_refs),
        "baseline_refs": sum(baseline_refs.values()),
    }
    return errors, warnings, stats


# ---------------------------------------------------------------------------
# Zero-compile C ABI consistency check
# ---------------------------------------------------------------------------

def _split_top_level_args(params: str) -> list[str]:
    s = params.strip()
    if not s:
        return []
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([{<":
            depth += 1
            cur.append(ch)
        elif ch in ")]}>":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            part = "".join(cur).strip()
            if part:
                parts.append(part)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _strip_c_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def parse_c_header_prototypes(text: str) -> dict[str, int]:
    """Parse C function prototypes inside `extern \"C\"` (or plain C) headers -> {name: arg_count}."""
    cleaned = _strip_c_comments(text)
    cleaned = re.sub(r"^\s*#[^\n]*", "", cleaned, flags=re.M)
    if re.search(r"\bnamespace\s+\w+", cleaned) and 'extern "C"' not in cleaned:
        return {}
    cleaned = re.sub(r'extern\s+"C"\s*\{', "", cleaned)
    cleaned = re.sub(r"typedef\s+struct\s+\w+\s*\{[^}]*\}\s*\w+\s*;", "", cleaned, flags=re.S)
    cleaned = re.sub(r"enum\s+\w*\s*\{[^}]*\}\s*;", "", cleaned, flags=re.S)
    cleaned = re.sub(r"typedef\s+[^;]+;", "", cleaned)
    cleaned = cleaned.replace("}", "")

    funcs: dict[str, int] = {}
    for stmt in cleaned.split(";"):
        stmt = " ".join(stmt.split())
        if not stmt or "(" not in stmt or not stmt.endswith(")"):
            continue
        depth = 0
        open_idx = -1
        for i in range(len(stmt) - 1, -1, -1):
            if stmt[i] == ")":
                depth += 1
            elif stmt[i] == "(":
                depth -= 1
                if depth == 0:
                    open_idx = i
                    break
        if open_idx <= 0:
            continue
        head = stmt[:open_idx].strip()
        params = stmt[open_idx + 1 : -1].strip()
        m = re.match(r"^(?:[\w\s\*]+?)\b([A-Za-z_][A-Za-z0-9_]*)$", head)
        if not m:
            continue
        name = m.group(1)
        if name in {"if", "while", "for", "switch", "return", "sizeof", "typedef"}:
            continue
        nargs = 0 if (not params or params == "void") else len(_split_top_level_args(params))
        funcs[name] = nargs
    return funcs


def parse_rust_extern_c_fns(text: str) -> dict[str, int]:
    """Parse `extern \"C\" { fn name(...); }` declarations in a Rust file -> {name: arg_count}."""
    cleaned = _strip_c_comments(text)
    funcs: dict[str, int] = {}
    for m in re.finditer(r'\bextern\s+"C"\s*\{', cleaned):
        start = m.end()
        depth = 1
        i = start
        n = len(cleaned)
        while i < n and depth > 0:
            if cleaned[i] == "{":
                depth += 1
            elif cleaned[i] == "}":
                depth -= 1
            i += 1
        block = cleaned[start : i - 1]
        for fn_m in re.finditer(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", block):
            name = fn_m.group(1)
            p_start = fn_m.end()
            p_depth = 1
            j = p_start
            bn = len(block)
            while j < bn and p_depth > 0:
                if block[j] == "(":
                    p_depth += 1
                elif block[j] == ")":
                    p_depth -= 1
                j += 1
            params = block[p_start : j - 1].strip()
            funcs[name] = len(_split_top_level_args(params))
    return funcs


def parse_cpp_extern_c_defs(text: str, prefix: str = "omp_ct_") -> tuple[dict[str, int], list[str]]:
    """Parse C ABI function definitions with `prefix` from a C++ bridge file."""
    cleaned = _strip_c_comments(text)
    funcs: dict[str, int] = {}
    mismatches: list[str] = []
    pat = re.compile(
        rf"\b(?:int|void|double|float|int32_t|int64_t|const\s+char\s*\*|void\s*\*)\s+"
        rf"({re.escape(prefix)}[A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{{"
    )
    for m in pat.finditer(cleaned):
        name = m.group(1)
        params = m.group(2).strip()
        nargs = 0 if (not params or params == "void") else len(_split_top_level_args(params))
        if name in funcs and funcs[name] != nargs:
            mismatches.append(f"C++ stub/impl arg-count conflict for `{name}`: {funcs[name]} vs {nargs}")
        funcs[name] = nargs
    return funcs, mismatches


def audit_c_abi(repo_root: Path | None = None) -> tuple[list[str], list[str], dict[str, int]]:
    """Compare C prototypes in omp/bridge/*.h against Rust extern \"C\" declarations."""
    root = repo_root or REPO_ROOT
    errors: list[str] = []
    notes: list[str] = []

    bridge_dir = root / "omp" / "bridge"
    c_funcs: dict[str, int] = {}
    if bridge_dir.is_dir():
        for h in sorted(bridge_dir.glob("*.h")):
            parsed = parse_c_header_prototypes(h.read_text(encoding="utf-8", errors="replace"))
            for name, nargs in parsed.items():
                if name in c_funcs and c_funcs[name] != nargs:
                    errors.append(f"C header conflict for `{name}` in {h.name}: {c_funcs[name]} vs {nargs} args")
                c_funcs[name] = nargs

    rust_sources = [
        root / "omp-core" / "src" / "chrono.rs",
        root / "omp-core" / "src" / "pde" / "accel.rs",
    ]
    rs_funcs: dict[str, tuple[int, str]] = {}
    for rs_path in rust_sources:
        if not rs_path.is_file():
            continue
        rel = rs_path.relative_to(root).as_posix()
        parsed = parse_rust_extern_c_fns(rs_path.read_text(encoding="utf-8", errors="replace"))
        for name, nargs in parsed.items():
            if name in rs_funcs and rs_funcs[name][0] != nargs:
                errors.append(
                    f"Rust extern \"C\" conflict for `{name}` between {rs_funcs[name][1]} ({rs_funcs[name][0]} args) "
                    f"and {rel} ({nargs} args)"
                )
            rs_funcs[name] = (nargs, rel)

    for name, (rs_nargs, rel) in sorted(rs_funcs.items()):
        if name not in c_funcs:
            errors.append(f"{rel}: extern \"C\" fn `{name}` ({rs_nargs} args) has no prototype in omp/bridge/*.h")
        elif c_funcs[name] != rs_nargs:
            errors.append(
                f"C ABI arg-count mismatch for `{name}`: omp/bridge/*.h has {c_funcs[name]} arg(s), "
                f"{rel} declares {rs_nargs} arg(s)"
            )

    c_only = sorted(set(c_funcs) - set(rs_funcs))
    if c_only:
        notes.append(f"C-only header function(s) without Rust binding: {', '.join(c_only)}")

    cantera_cpp = bridge_dir / "omp_cantera.cpp"
    ct_count = 0
    if cantera_cpp.is_file():
        c_ct, cpp_errs = parse_cpp_extern_c_defs(
            cantera_cpp.read_text(encoding="utf-8", errors="replace"),
            prefix="omp_ct_",
        )
        errors.extend(cpp_errs)
        rs_ct: dict[str, tuple[int, str]] = {}
        for rs_path in (root / "omp-core" / "src" / "gas" / "cantera.rs", root / "omp-core" / "src" / "chem" / "mod.rs"):
            if not rs_path.is_file():
                continue
            rel = rs_path.relative_to(root).as_posix()
            for name, nargs in parse_rust_extern_c_fns(rs_path.read_text(encoding="utf-8", errors="replace")).items():
                if name in rs_ct and rs_ct[name][0] != nargs:
                    errors.append(
                        f"Rust Cantera extern \"C\" conflict for `{name}`: {rs_ct[name][1]} ({rs_ct[name][0]}) vs {rel} ({nargs})"
                    )
                rs_ct[name] = (nargs, rel)
        for name, (rs_nargs, rel) in sorted(rs_ct.items()):
            if name not in c_ct:
                errors.append(f"{rel}: extern \"C\" fn `{name}` ({rs_nargs} args) not found in omp/bridge/omp_cantera.cpp")
            elif c_ct[name] != rs_nargs:
                errors.append(
                    f"Cantera C ABI arg-count mismatch for `{name}`: omp_cantera.cpp has {c_ct[name]} arg(s), "
                    f"{rel} declares {rs_nargs} arg(s)"
                )
        ct_count = len(rs_ct)

    stats = {"header_fns": len(c_funcs), "rust_chrono_fns": len(rs_funcs), "cantera_fns": ct_count}
    return errors, notes, stats


# ---------------------------------------------------------------------------
# Rust file-size ratchet (>2500 lines)
# ---------------------------------------------------------------------------

DEFAULT_SIZE_THRESHOLD = 2500


def scan_rust_file_sizes(repo_root: Path | None = None, threshold: int = DEFAULT_SIZE_THRESHOLD) -> dict[str, int]:
    root = repo_root or REPO_ROOT
    cp = subprocess.run(["git", "ls-files", "*.rs"], cwd=str(root), text=True, capture_output=True)
    if cp.returncode == 0:
        rel_files = [line.strip() for line in cp.stdout.splitlines() if line.strip()]
    else:
        rel_files = [
            p.relative_to(root).as_posix()
            for p in root.rglob("*.rs")
            if "target" not in p.parts and ".git" not in p.parts
        ]
    sizes: dict[str, int] = {}
    for rel in sorted(rel_files):
        first = rel.split("/", 1)[0]
        if first in REPO_SUBMODULES:
            continue
        p = root / rel
        if not p.is_file():
            continue
        with p.open("rb") as fh:
            nlines = sum(1 for _ in fh)
        if nlines > threshold:
            sizes[rel] = nlines
    return sizes


def write_size_baseline(
    repo_root: Path | None = None,
    baseline_path: Path | None = None,
    threshold: int = DEFAULT_SIZE_THRESHOLD,
) -> dict[str, Any]:
    bpath = baseline_path or SIZE_BASELINE_PATH
    files = scan_rust_file_sizes(repo_root, threshold=threshold)
    payload = {"version": 1, "threshold": threshold, "files": files}
    bpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def audit_file_sizes(
    repo_root: Path | None = None,
    baseline_path: Path | None = None,
) -> tuple[list[str], list[str], dict[str, int]]:
    bpath = baseline_path or SIZE_BASELINE_PATH
    if not bpath.is_file():
        return (
            [f"missing size baseline {bpath.name} (run `python3 scripts/dev.py audit --sizes --write-size-baseline`)"],
            [],
            {},
        )
    data = json.loads(bpath.read_text(encoding="utf-8"))
    threshold = int(data.get("threshold", DEFAULT_SIZE_THRESHOLD))
    baseline: dict[str, int] = data.get("files", {})
    current = scan_rust_file_sizes(repo_root, threshold=threshold)

    regressions: list[str] = []
    notes: list[str] = []
    for rel, nlines in sorted(current.items()):
        if rel not in baseline:
            regressions.append(f"{rel}: {nlines} lines (new file over {threshold}-line threshold)")
        elif nlines > baseline[rel]:
            regressions.append(f"{rel}: grew {baseline[rel]} -> {nlines} lines (+{nlines - baseline[rel]})")

    shrunk = sum(1 for rel, base_n in baseline.items() if current.get(rel, 0) < base_n)
    if shrunk:
        notes.append(
            f"{shrunk} tracked large file(s) shrank — "
            "run `python3 scripts/dev.py audit --sizes --write-size-baseline` to tighten the ratchet"
        )
    return regressions, notes, {"threshold": threshold, "tracked": len(current)}


# ---------------------------------------------------------------------------
# Ignored / quarantined test audit
# ---------------------------------------------------------------------------

_IGNORE_ATTR_RE = re.compile(r'^\s*#\[ignore(?:\s*=\s*"([^"]*)")?\s*\]')
_FN_DEF_RE = re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def scan_ignored_tests(repo_root: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    root = repo_root or REPO_ROOT
    missing_reason: list[dict[str, Any]] = []
    opt_in_suite: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []

    search_roots = [root / "omp" / "tests"] + [
        root / d / "src"
        for d in ("omp-core", "omp", "omp-demos", "omp-render", "wbm", "lbm", "mpm", "vbd", "cad", "omp-fmu")
    ]
    for sroot in search_roots:
        if not sroot.is_dir():
            continue
        for rs in sorted(sroot.rglob("*.rs")):
            rel = rs.relative_to(root).as_posix()
            lines = rs.read_text(encoding="utf-8", errors="replace").splitlines()
            for idx, line in enumerate(lines):
                m = _IGNORE_ATTR_RE.match(line)
                if not m:
                    continue
                reason = (m.group(1) or "").strip()
                fn_name = "<unknown>"
                for look in range(idx + 1, min(idx + 8, len(lines))):
                    fm = _FN_DEF_RE.match(lines[look])
                    if fm:
                        fn_name = fm.group(1)
                        break
                entry = {"file": rel, "line": idx + 1, "fn": fn_name, "reason": reason}
                if not reason:
                    missing_reason.append(entry)
                elif rel.startswith("omp/tests/perturbation/"):
                    opt_in_suite.append(entry)
                else:
                    quarantined.append(entry)

    return {
        "missing_reason": missing_reason,
        "opt_in_suite": opt_in_suite,
        "quarantined": quarantined,
    }


# ---------------------------------------------------------------------------
# unsafe allow-list & // SAFETY: ratchet (omp-core/src & omp/src)
# ---------------------------------------------------------------------------

DEFAULT_UNSAFE_ALLOWLIST: dict[str, str] = {
    "omp-core/src/chrono.rs": "ffi",
    "omp-core/src/bearing/law.rs": "ffi",
    "omp-core/src/chem/mod.rs": "ffi",
    "omp-core/src/gas/cantera.rs": "ffi",
    "omp-core/src/fmu_import.rs": "ffi",
    "omp-core/src/opt/onnx_npu.rs": "ffi",
    "omp-core/src/usercode/native.rs": "ffi",
    "omp-core/src/usercode/sdk/guest-rust/src/lib.rs": "ffi",
    "omp-core/src/cfd/helper.rs": "gpu_ipc",
    "omp-core/src/pde/gpu/mod.rs": "gpu_ipc",
    "omp/src/app/view3d.rs": "gpu_ipc",
    "omp/src/app/view3d_gpu.rs": "gpu_ipc",
    "omp-core/src/platform.rs": "os_platform",
    "omp-core/src/hostprobe/host.rs": "os_platform",
    "omp-core/src/hostprobe/sys.rs": "os_platform",
    "omp-core/src/run.rs": "os_platform",
    "omp-core/src/telemetry.rs": "os_platform",
    "omp/src/app/mod.rs": "os_platform",
    "omp/src/entrypoints/mcp.rs": "os_platform",
    "omp/src/entrypoints/stream.rs": "os_platform",
    "omp/src/mcp/acp.rs": "os_platform",
    "omp-core/src/gas/nozzle_fv/solver.rs": "perf_concurrency",
    "omp-core/src/realtime/async_rt.rs": "perf_concurrency",
    "omp-core/src/chem/reactor.rs": "temp_cancel_ptr",
    "omp-core/src/fe/mod.rs": "temp_cancel_ptr",
}

_UNSAFE_ITEM_RE = re.compile(r"\bunsafe\b(?=\s*(?:\{|impl\b|fn\b|extern\b|trait\b))")
_SAFETY_COMMENT_RE = re.compile(r"//\s*SAFETY:", re.IGNORECASE)
_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")


def _cfg_test_line_mask(cleaned: str) -> list[bool]:
    lines = cleaned.splitlines()
    masked = [False] * len(lines)
    i = 0
    while i < len(lines):
        if _CFG_TEST_RE.search(lines[i]):
            j = i
            depth = 0
            started = False
            while j < len(lines):
                masked[j] = True
                for ch in lines[j]:
                    if ch == "{":
                        depth += 1
                        started = True
                    elif ch == "}":
                        depth -= 1
                if started and depth <= 0:
                    break
                if not started and ";" in lines[j]:
                    break
                j += 1
            i = j + 1
        else:
            i += 1
    return masked


def scan_unsafe_usage(repo_root: Path | None = None, only: set[str] | None = None) -> dict[str, dict[str, Any]]:
    """Unsafe usage per file under omp-core/src and omp/src; `only` restricts the scan to those repo-relative paths."""
    root = repo_root or REPO_ROOT
    found: dict[str, dict[str, Any]] = {}
    for sub in (root / "omp-core" / "src", root / "omp" / "src"):
        if not sub.is_dir():
            continue
        for rs in sorted(sub.rglob("*.rs")):
            rel = rs.relative_to(root).as_posix()
            if only is not None and rel not in only:
                continue
            raw = rs.read_text(encoding="utf-8", errors="replace")
            raw_lines = raw.splitlines()
            cleaned = strip_rust_comments_and_strings(raw, keep_lines=True, strip_chars=True)
            clean_lines = cleaned.splitlines()
            test_mask = _cfg_test_line_mask(cleaned)

            total = 0
            missing_lines: list[int] = []
            for idx, cl in enumerate(clean_lines):
                if test_mask[idx]:
                    continue
                for m in _UNSAFE_ITEM_RE.finditer(cl):
                    after = cl[m.end() :].lstrip()
                    before = cl[: m.start()].rstrip()
                    if after.startswith("extern") and ("fn(" in cl[m.end() :] or "fn (" in cl[m.end() :]):
                        if before.endswith((":", "<", "=", "(", ",")):
                            continue
                    if re.match(r"fn\s*\(", after) and before.endswith((":", "<", "=", "(", ",")):
                        continue
                    total += 1
                    has_safety = False
                    for look in range(idx, max(-1, idx - 5), -1):
                        if look < idx and (
                            _UNSAFE_ITEM_RE.search(clean_lines[look])
                            or not raw_lines[look].strip()
                            or raw_lines[look].rstrip().endswith("}")
                        ):
                            break
                        if _SAFETY_COMMENT_RE.search(raw_lines[look]):
                            has_safety = True
                            break
                    if not has_safety:
                        missing_lines.append(idx + 1)
            if total > 0:
                found[rel] = {
                    "total": total,
                    "missing_safety": len(missing_lines),
                    "missing_lines": missing_lines,
                }
    return found


def write_unsafe_baseline(
    repo_root: Path | None = None,
    baseline_path: Path | None = None,
    allowlist: dict[str, str] | None = None,
) -> dict[str, Any]:
    bpath = baseline_path or UNSAFE_BASELINE_PATH
    al = allowlist if allowlist is not None else dict(sorted(DEFAULT_UNSAFE_ALLOWLIST.items()))
    scanned = scan_unsafe_usage(repo_root)
    files_payload = {
        rel: {"total": info_d["total"], "missing_safety": info_d["missing_safety"]}
        for rel, info_d in sorted(scanned.items())
    }
    payload = {
        "version": 1,
        "allowlist": dict(sorted(al.items())),
        "files": files_payload,
    }
    bpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def audit_unsafe(
    repo_root: Path | None = None,
    baseline_path: Path | None = None,
) -> tuple[list[str], list[str], dict[str, int]]:
    bpath = baseline_path or UNSAFE_BASELINE_PATH
    if not bpath.is_file():
        return (
            [f"missing unsafe baseline {bpath.name} (run `python3 scripts/dev.py audit --unsafe --write-unsafe-baseline`)"],
            [],
            {},
        )
    data = json.loads(bpath.read_text(encoding="utf-8"))
    allowlist: dict[str, str] = data.get("allowlist", DEFAULT_UNSAFE_ALLOWLIST)
    baseline_files: dict[str, dict[str, int]] = data.get("files", {})
    current = scan_unsafe_usage(repo_root)

    errors: list[str] = []
    warnings: list[str] = []
    for rel, info_d in sorted(current.items()):
        if rel not in allowlist:
            errors.append(
                f"unlisted file uses `unsafe` ({info_d['total']} occurrence(s)): {rel} "
                "(add to allow-list only after audit or refactor to safe code)"
            )
            continue
        base_missing = int(baseline_files.get(rel, {}).get("missing_safety", 0))
        cur_missing = int(info_d["missing_safety"])
        if cur_missing > base_missing:
            sample = ", ".join(str(ln) for ln in info_d["missing_lines"][:8])
            errors.append(
                f"{rel}: missing `// SAFETY:` comments grew {base_missing} -> {cur_missing} "
                f"(lines: {sample})"
            )

    reduced = sum(
        int(binfo.get("missing_safety", 0)) - int(current.get(rel, {}).get("missing_safety", 0))
        for rel, binfo in baseline_files.items()
        if int(current.get(rel, {}).get("missing_safety", 0)) < int(binfo.get("missing_safety", 0))
    )
    if reduced > 0:
        warnings.append(
            f"{reduced} fewer undocumented `unsafe` site(s) than baseline — "
            "run `python3 scripts/dev.py audit --unsafe --write-unsafe-baseline` to tighten the ratchet"
        )

    stats = {
        "files": len(current),
        "total": sum(v["total"] for v in current.values()),
        "missing_safety": sum(v["missing_safety"] for v in current.values()),
    }
    return errors, warnings, stats


# ---------------------------------------------------------------------------
# Ratchet report (file sizes, layers, unsafe) for a session-end hook
# ---------------------------------------------------------------------------

RATCHET_ACCEPT_HINT = (
    "accept deliberate growth with: python3 scripts/dev.py audit --sizes --write-size-baseline | "
    "--layers --write-baseline | --unsafe --write-unsafe-baseline"
)


def audit_ratchets(
    repo_root: Path | None = None,
    marker: Path | None = None,
    size_baseline_path: Path | None = None,
    layer_baseline_path: Path | None = None,
    unsafe_baseline_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Regressions against the three baselines, as dicts (kind, file, base, now, delta, msg), largest first.

    With an existing `marker` file, size and unsafe regressions are reported only for files whose mtime is newer
    than the marker, and layer regressions only when some omp-core/src file is newer. A missing marker reports all.
    No baseline file is written.
    """
    root = repo_root or REPO_ROOT
    cutoff: float | None = None
    if marker is not None and marker.exists():
        cutoff = marker.stat().st_mtime

    def touched(rel: str) -> bool:
        if cutoff is None:
            return True
        try:
            return (root / rel).stat().st_mtime > cutoff
        except OSError:
            return False

    out: list[dict[str, Any]] = []

    # sizes
    sbase = size_baseline_path or (root / "scripts" / "size_baseline.json")
    if sbase.is_file():
        data = json.loads(sbase.read_text(encoding="utf-8"))
        threshold = int(data.get("threshold", DEFAULT_SIZE_THRESHOLD))
        base_files: dict[str, int] = data.get("files", {})
        for rel, n in scan_rust_file_sizes(root, threshold=threshold).items():
            b = base_files.get(rel, threshold)
            if n > b and touched(rel):
                out.append({"kind": "size", "file": rel, "base": b, "now": n, "delta": n - b,
                            "msg": f"size {rel} {b} -> {n} (+{n - b})" + ("" if rel in base_files else " [new over threshold]")})
    else:
        out.append({"kind": "size", "file": "", "base": 0, "now": 0, "delta": 0, "msg": "size baseline missing"})

    # unsafe
    ubase = unsafe_baseline_path or (root / "scripts" / "unsafe_baseline.json")
    if ubase.is_file():
        data = json.loads(ubase.read_text(encoding="utf-8"))
        allow = data.get("allowlist", DEFAULT_UNSAFE_ALLOWLIST)
        bfiles = data.get("files", {})
        only = None
        if cutoff is not None:
            only = {
                p.relative_to(root).as_posix()
                for sub in ("omp-core/src", "omp/src")
                if (root / sub).is_dir()
                for p in (root / sub).rglob("*.rs")
                if p.stat().st_mtime > cutoff
            }
        for rel, info_d in scan_unsafe_usage(root, only=only).items():
            if rel not in allow:
                out.append({"kind": "unsafe", "file": rel, "base": 0, "now": info_d["total"], "delta": info_d["total"],
                            "msg": f"unsafe {rel} not on the allow-list ({info_d['total']} site(s))"})
                continue
            b = int(bfiles.get(rel, {}).get("missing_safety", 0))
            n = int(info_d["missing_safety"])
            if n > b:
                out.append({"kind": "unsafe", "file": rel, "base": b, "now": n, "delta": n - b,
                            "msg": f"unsafe {rel} sites without // SAFETY: {b} -> {n} (+{n - b})"})
    else:
        out.append({"kind": "unsafe", "file": "", "base": 0, "now": 0, "delta": 0, "msg": "unsafe baseline missing"})

    # layers
    lbase = layer_baseline_path or (root / "scripts" / "layer_baseline.json")
    core = root / "omp-core" / "src"
    core_touched = cutoff is None or any(p.stat().st_mtime > cutoff for p in core.rglob("*.rs")) if core.is_dir() else False
    if lbase.is_file() and core_touched:
        data = json.loads(lbase.read_text(encoding="utf-8"))
        brefs: dict[str, int] = data.get("upward_refs", {})
        cur, unassigned = scan_layer_upward_refs(core, data.get("layers", DEFAULT_LAYERS))
        for edge, n in cur.items():
            b = brefs.get(edge, 0)
            if n > b:
                out.append({"kind": "layer", "file": edge, "base": b, "now": n, "delta": n - b,
                            "msg": f"layer {edge} {b} -> {n} (+{n - b})"})
        for mod in unassigned:
            out.append({"kind": "layer", "file": mod, "base": 0, "now": 1, "delta": 1,
                        "msg": f"layer module {mod} has no layer assigned"})
    elif not lbase.is_file():
        out.append({"kind": "layer", "file": "", "base": 0, "now": 0, "delta": 0, "msg": "layer baseline missing"})

    out.sort(key=lambda d: (-d["delta"], d["kind"], d["file"]))
    return out


def format_ratchet_report(regs: list[dict[str, Any]], brief: bool) -> list[str]:
    """Text lines of a ratchet report; brief mode is at most 12 lines including the final accept-hint line."""
    if not regs:
        return []
    lines = [r["msg"] for r in regs]
    if brief and len(lines) > 11:
        lines = lines[:10] + [f"... and {len(regs) - 10} more regression(s) (run without --brief)"]
    lines.append(RATCHET_ACCEPT_HINT)
    return lines


def cmd_audit_ratchets(args: argparse.Namespace) -> int:
    marker_arg = getattr(args, "touched_since", None)
    regs = audit_ratchets(marker=Path(marker_arg) if marker_arg else None)
    lines = format_ratchet_report(regs, bool(getattr(args, "brief", False)))
    for ln in lines:
        print(ln)
    return 1 if regs else 0


# ---------------------------------------------------------------------------
# Commit / staged-file hygiene (also powers .githooks/ shims)

# ---------------------------------------------------------------------------

def _audit_commits(base: str | None) -> tuple[list[str], int]:
    issues: list[str] = []
    if base:
        rev_range = f"{base}..HEAD"
    else:
        up = run_capture(["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"])
        if up.returncode == 0 and up.stdout.strip():
            rev_range = f"{up.stdout.strip()}..HEAD"
        else:
            rev_range = "HEAD~1..HEAD"

    cp = run_capture(["git", "log", "--format=%H%x1f%s%x1f%b%x1e", rev_range])
    if cp.returncode != 0 or not cp.stdout.strip():
        return issues, 0

    count = 0
    for rec in cp.stdout.split("\x1e"):
        rec = rec.strip()
        if not rec:
            continue
        parts = rec.split("\x1f")
        sha = parts[0][:8]
        subject = parts[1] if len(parts) > 1 else ""
        body = parts[2] if len(parts) > 2 else ""
        count += 1

        if subject.startswith(("Merge ", "Revert ", "fixup!", "squash!")):
            continue

        if not DCO_RE.search(body):
            issues.append(f"commit {sha} missing DCO trailer ('Signed-off-by: Name <email>'); use `git commit -s`")

        m = CONVENTIONAL_RE.match(subject)
        if not m:
            issues.append(
                f"commit {sha} subject does not match Conventional Commits `type(scope): summary`: {subject!r}"
            )
        else:
            summary = m.group("summary")
            if len(subject) > 72:
                issues.append(f"commit {sha} subject exceeds 72 chars ({len(subject)}): {subject!r}")
            if summary.endswith("."):
                issues.append(f"commit {sha} summary should not end with a period: {subject!r}")
            if summary and summary[0].isupper() and not summary.split()[0].isupper():
                issues.append(f"commit {sha} summary should start lowercase: {subject!r}")

    return issues, count


def _audit_gitignored_staged() -> list[str]:
    cp = run_capture(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"])
    if cp.returncode != 0:
        return []
    staged = [line.strip() for line in cp.stdout.splitlines() if line.strip()]
    if not staged:
        return []
    chk = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        cwd=str(REPO_ROOT),
        input="\n".join(staged) + "\n",
        text=True,
        capture_output=True,
    )
    ignored = [line.strip() for line in chk.stdout.splitlines() if line.strip()]
    return [f"staged file matches .gitignore (avoid force-adding private/generated files): {p}" for p in ignored]


def audit_staged_files(repo_root: Path | None = None) -> tuple[list[str], list[str]]:
    """Fast pre-commit check on staged files (gitignore, test/demo registration, Cargo notice, optional rustfmt)."""
    root = repo_root or REPO_ROOT
    errors: list[str] = []
    notes: list[str] = []

    cp = run_capture(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"], cwd=root)
    if cp.returncode != 0:
        return [], []
    staged = [line.strip() for line in cp.stdout.splitlines() if line.strip()]
    if not staged:
        return [], []

    # 1. Block force-staged gitignored files
    chk = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        cwd=str(root),
        input="\n".join(staged) + "\n",
        text=True,
        capture_output=True,
    )
    for p in chk.stdout.splitlines():
        p = p.strip()
        if p:
            errors.append(
                f"staged file matches .gitignore: {p} (fix: git reset HEAD {p})"
            )

    # 2. Check staged integration test files are declared in omp/tests/<module>/main.rs
    for rel in staged:
        parts = rel.split("/")
        if len(parts) == 4 and parts[0] == "omp" and parts[1] == "tests" and parts[3].endswith(".rs"):
            mod_name = parts[2]
            stem = Path(parts[3]).stem
            if mod_name == "common" or stem == "main":
                continue
            main_rs = root / "omp" / "tests" / mod_name / "main.rs"
            if main_rs.is_file():
                text = main_rs.read_text(encoding="utf-8", errors="replace")
                if not re.search(rf"^\s*(?:pub\s+)?mod\s+{re.escape(stem)}\s*;", text, re.MULTILINE):
                    errors.append(
                        f"{rel} is not declared in omp/tests/{mod_name}/main.rs "
                        f"(fix: add `mod {stem};`)"
                    )

    # 3. Check staged demos under omp-demos/src/<domain>/ are registered in <domain>/mod.rs
    demos_lib = root / "omp-demos" / "src" / "lib.rs"
    if demos_lib.is_file():
        for rel in staged:
            parts = rel.split("/")
            if len(parts) == 4 and parts[0] == "omp-demos" and parts[1] == "src" and parts[3].endswith(".rs"):
                domain = parts[2]
                stem = Path(parts[3]).stem
                if domain == "expected" or stem == "mod":
                    continue
                mod_rs = root / "omp-demos" / "src" / domain / "mod.rs"
                if not mod_rs.is_file():
                    errors.append(f"{rel} has no domain registry omp-demos/src/{domain}/mod.rs")
                else:
                    text = mod_rs.read_text(encoding="utf-8", errors="replace")
                    pat = rf"(?:^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+{re.escape(stem)}\s*;|^\s*(?:@\s*[A-Za-z0-9_]+\s*::\s*)?{re.escape(stem)}\s*:)"
                    if not re.search(pat, text, re.MULTILINE):
                        errors.append(
                            f"{rel} is not registered in omp-demos/src/{domain}/mod.rs "
                            f"(fix: add `{stem}` inside `crate::demo_group! {{ ... }}`)"
                        )

    # 4. Non-blocking license reminder when Cargo.toml changes
    if any(rel == "Cargo.toml" or rel.endswith("/Cargo.toml") for rel in staged):
        notes.append(
            "Cargo.toml modified — verify any new dependency uses a permissive license "
            "(MIT/Apache-2.0/BSD/ISC/MPL-2.0) and update THIRD_PARTY_NOTICES.md if needed."
        )

    # 5. Optional rustfmt check (OMP_HOOK_RUSTFMT=1)
    if os.environ.get("OMP_HOOK_RUSTFMT") == "1":
        rs_files = [rel for rel in staged if rel.endswith(".rs") and (root / rel).is_file()]
        if rs_files:
            rc = subprocess.run(
                ["rustfmt", "--edition", "2024", "--check", *rs_files],
                cwd=str(root),
                capture_output=True,
                text=True,
            )
            if rc.returncode != 0:
                errors.append(
                    f"staged Rust files need formatting (OMP_HOOK_RUSTFMT=1): rustfmt --edition 2024 {' '.join(rs_files)}"
                )

    return errors, notes


def audit_commit_msg_file(msg_path: Path) -> list[str]:
    """Validate a commit message file for DCO sign-off and Conventional Commits format."""
    if not msg_path.is_file():
        return []
    raw_lines = msg_path.read_text(encoding="utf-8", errors="replace").splitlines()
    clean_lines = [ln for ln in raw_lines if not ln.startswith("#")]
    if not clean_lines:
        return []
    subject = clean_lines[0].rstrip("\r")
    if not subject:
        return []
    if subject.startswith(("Merge ", "Revert ", "fixup! ", "squash! ")):
        return []

    errors: list[str] = []
    clean_msg = "\n".join(clean_lines)
    if not DCO_RE.search(clean_msg):
        errors.append(
            "commit message is missing a DCO sign-off trailer: "
            "Signed-off-by: Your Name <you@example.com> (fix: re-run with `git commit -s`)"
        )

    if not CONVENTIONAL_RE.match(subject):
        errors.append(
            "commit subject must follow Conventional Commits: type(scope): summary "
            f"(valid types: {', '.join(CONVENTIONAL_TYPES)}; got: {subject!r})"
        )
    else:
        if len(subject) > 72:
            errors.append(f"commit subject is {len(subject)} characters (maximum is 72): {subject!r}")
        if subject.endswith("."):
            errors.append(f"commit subject should not end with a period: {subject!r}")

    return errors


def _audit_dependency_diff(base: str | None) -> list[str]:
    warnings: list[str] = []
    files = get_changed_files(base)
    cargo_files = [f for f in files if f.endswith("Cargo.toml")]
    if cargo_files:
        warnings.append(
            f"Cargo.toml modified ({', '.join(cargo_files)}): verify new dependencies are permissive "
            "(MIT/Apache-2.0/BSD/ISC/MPL-2.0, no GPL/AGPL) and update THIRD_PARTY_NOTICES.md + licenses/ if needed."
        )
    return warnings


def _audit_local_agent_sync(repo_root: Path | None = None) -> list[str]:
    """Run optional local sync checker configured via OMP_SYNC_CHECK_SCRIPT."""
    root = repo_root or REPO_ROOT
    script_env = os.environ.get("OMP_SYNC_CHECK_SCRIPT", "").strip()
    if not script_env:
        return []
    sync_script = root / script_env
    if not sync_script.is_file():
        return []
    cp = run_capture(["python3", str(sync_script), "--check"], cwd=root, timeout=15)
    if cp.returncode != 0:
        detail = (cp.stderr or cp.stdout).strip().splitlines()
        msg = detail[0] if detail else "local sync check failed"
        return [f"sync check warning: {msg}"]
    return []


# ---------------------------------------------------------------------------
# Subcommand: audit
# ---------------------------------------------------------------------------

def cmd_audit(args: argparse.Namespace) -> int:
    if getattr(args, "ratchets", False):
        return cmd_audit_ratchets(args)

    # Direct hook modes: fast, silent on success, minimal output on failure.
    if getattr(args, "staged", False):
        s_errs, s_notes = audit_staged_files()
        for note in s_notes:
            print(f"note: {note}", file=os.sys.stderr)
        if s_errs:
            for e in s_errs:
                print(f"error: {e}", file=os.sys.stderr)
            print("\nPre-commit check failed (set OMP_SKIP_HOOKS=1 to bypass).", file=os.sys.stderr)
            return 1
        return 0

    commit_msg_file = getattr(args, "commit_msg", None)
    if commit_msg_file:
        m_errs = audit_commit_msg_file(Path(commit_msg_file))
        if m_errs:
            for e in m_errs:
                print(f"error: {e}", file=os.sys.stderr)
            print("\nSee CONTRIBUTING.md for commit guidelines (set OMP_SKIP_HOOKS=1 to bypass).", file=os.sys.stderr)
            return 1
        return 0

    # Baseline writers
    if getattr(args, "write_baseline", False):
        payload = write_layer_baseline()
        ok(
            f"Wrote scripts/layer_baseline.json "
            f"({len(payload['upward_refs'])} upward edge(s), {sum(payload['upward_refs'].values())} ref(s))"
        )
        if not getattr(args, "write_size_baseline", False):
            return 0
    if getattr(args, "write_size_baseline", False):
        payload = write_size_baseline()
        ok(
            f"Wrote scripts/size_baseline.json "
            f"({len(payload['files'])} file(s) over {payload['threshold']} lines)"
        )
        if not getattr(args, "write_unsafe_baseline", False):
            return 0
    if getattr(args, "write_unsafe_baseline", False):
        payload = write_unsafe_baseline()
        total_u = sum(v["total"] for v in payload["files"].values())
        miss_u = sum(v["missing_safety"] for v in payload["files"].values())
        ok(
            f"Wrote scripts/unsafe_baseline.json "
            f"({len(payload['files'])} allow-listed file(s), {total_u} unsafe site(s), {miss_u} missing // SAFETY:)"
        )
        return 0

    selectors = (
        getattr(args, "layers", False),
        getattr(args, "paths", False),
        getattr(args, "abi", False),
        getattr(args, "sizes", False),
        getattr(args, "quarantine", False),
        getattr(args, "docs", False),
        getattr(args, "unsafe_audit", False),
        getattr(args, "libs", False),
        getattr(args, "kernels", False),
    )
    run_all = not any(selectors)
    verbose = getattr(args, "verbose", False)

    header("OpenMultiPhysics Contributor Audit")
    errors: list[str] = []
    warnings: list[str] = []

    if run_all:
        t_issues = _audit_unregistered_tests()
        if t_issues:
            for i in t_issues:
                fail(i)
            errors.extend(t_issues)
        else:
            ok(f"All integration test files across {len(available_test_modules())} modules are registered in main.rs")

        d_issues = _audit_unregistered_demos()
        if d_issues:
            for i in d_issues:
                fail(i)
            errors.extend(d_issues)
        else:
            ok("All demo files in omp-demos/src/<domain>/ are registered in <domain>/mod.rs and GROUPS")

        g_issues = _audit_gitignored_staged()
        if g_issues:
            for i in g_issues:
                fail(i)
            errors.extend(g_issues)
        else:
            ok("No gitignored files staged")

        if not args.skip_commits:
            c_issues, checked_count = _audit_commits(args.base)
            if checked_count == 0:
                ok("No unpushed commits to check (pass --base <ref> to check a branch range)")
            elif c_issues:
                for i in c_issues:
                    warn(i) if args.soft_commits else fail(i)
                if args.soft_commits:
                    warnings.extend(c_issues)
                else:
                    errors.extend(c_issues)
            else:
                ok(f"Checked {checked_count} commit(s): DCO sign-off and Conventional Commits look good")

        dep_warns = _audit_dependency_diff(args.base)
        for w in dep_warns:
            warn(w)
        warnings.extend(dep_warns)

        sync_warns = _audit_local_agent_sync()
        for w in sync_warns:
            warn(w)
        warnings.extend(sync_warns)

    if run_all or getattr(args, "docs", False):
        doc_errs, doc_warns = audit_area_map_and_docs()
        for w in doc_warns:
            warn(w)
        warnings.extend(doc_warns)
        if doc_errs:
            for e in doc_errs:
                fail(e)
            errors.extend(doc_errs)
        else:
            ok("scripts/area_test_map.json valid and ARCHITECTURE.md table is in sync")

    if run_all or getattr(args, "libs", False):
        lib_errs, lib_warns = audit_lib_subdirs()
        for w in lib_warns:
            warn(w)
        warnings.extend(lib_warns)
        if lib_errs:
            for e in lib_errs:
                fail(e)
            errors.extend(lib_errs)
        else:
            ok("LIB_SUBDIRS agree across omp/build.rs, omp-core/src/platform.rs and scripts/package.sh")

    if run_all or getattr(args, "kernels", False):
        k_errs, k_notes = audit_kernels()
        if verbose:
            for n in k_notes:
                info(n)
        if k_errs:
            for e in k_errs:
                fail(e)
            errors.extend(k_errs)
        else:
            ok(f"No local copies of the shared numeric kernels of omp-core/src/math.rs ({len(k_notes)} exempt)")

    if run_all or getattr(args, "paths", False):
        missing_paths = audit_paths()
        if missing_paths:
            print_all = getattr(args, "paths", False) or verbose or len(missing_paths) <= 40
            if print_all:
                for rel_file, lineno, path_str in missing_paths:
                    fail(f"{rel_file}:{lineno}:{path_str}")
            else:
                by_file: dict[str, list[tuple[int, str]]] = {}
                for rel_file, lineno, path_str in missing_paths:
                    by_file.setdefault(rel_file, []).append((lineno, path_str))
                per_file_cap = 5
                for rel_file, entries in sorted(by_file.items()):
                    for lineno, path_str in entries[:per_file_cap]:
                        fail(f"{rel_file}:{lineno}:{path_str}")
                    if len(entries) > per_file_cap:
                        print(f"         ... (+{len(entries) - per_file_cap} more in {rel_file})")
                warn(
                    f"{len(missing_paths)} missing repo path(s) across {len(by_file)} file(s) "
                    "(run `python3 scripts/dev.py audit --paths` for full list)"
                )
            errors.extend(f"{f}:{ln}:{p}" for f, ln, p in missing_paths)
        else:
            ok("All quoted repository paths and relative Markdown links resolve")

    if run_all or getattr(args, "layers", False):
        l_errs, l_warns, l_stats = audit_layers()
        for w in l_warns:
            warn(w)
        warnings.extend(l_warns)
        if l_errs:
            for e in l_errs:
                fail(e)
            errors.extend(l_errs)
        else:
            ok(
                f"omp-core layer ratchet ok ({l_stats.get('edges', 0)} upward edge(s), "
                f"{l_stats.get('refs', 0)} ref(s) <= baseline)"
            )

    if run_all or getattr(args, "abi", False):
        abi_errs, abi_notes, abi_stats = audit_c_abi()
        if abi_errs:
            for e in abi_errs:
                fail(e)
            errors.extend(abi_errs)
        else:
            note_suffix = f" ({'; '.join(abi_notes)})" if abi_notes else ""
            ok(
                f"C ABI consistent: {abi_stats.get('rust_chrono_fns', 0)} Chrono/PDE + "
                f"{abi_stats.get('cantera_fns', 0)} Cantera extern \"C\" fn(s) match bridge{note_suffix}"
            )

    if run_all or getattr(args, "sizes", False):
        s_regs, s_notes, s_stats = audit_file_sizes()
        for n in s_notes:
            warn(n)
        warnings.extend(s_notes)
        strict_sizes = getattr(args, "strict_sizes", False)
        if s_regs:
            for r in s_regs:
                fail(r) if strict_sizes else warn(r)
            if strict_sizes:
                errors.extend(s_regs)
            else:
                warnings.extend(s_regs)
        else:
            ok(
                f"File-size ratchet ok ({s_stats.get('tracked', 0)} Rust file(s) > "
                f"{s_stats.get('threshold', DEFAULT_SIZE_THRESHOLD)} lines, none grew)"
            )

    if run_all or getattr(args, "quarantine", False):
        q = scan_ignored_tests()
        if q["missing_reason"]:
            for e in q["missing_reason"]:
                msg = f"{e['file']}:{e['line']}: #[ignore] on `{e['fn']}` is missing a reason string"
                fail(msg)
                errors.append(msg)
        if q["quarantined"]:
            for e in q["quarantined"]:
                msg = f"quarantined test {e['file']}:{e['line']} `{e['fn']}`: {e['reason']}"
                warn(msg)
                warnings.append(msg)
        if not q["missing_reason"]:
            ok(
                f"Ignored tests audit ok ({len(q['quarantined'])} quarantined, "
                f"{len(q['opt_in_suite'])} opt-in perturbation, 0 missing reasons)"
            )

    if run_all or getattr(args, "unsafe_audit", False):
        u_errs, u_warns, u_stats = audit_unsafe()
        for w in u_warns:
            warn(w)
        warnings.extend(u_warns)
        if u_errs:
            for e in u_errs:
                fail(e)
            errors.extend(u_errs)
        else:
            ok(
                f"Unsafe allow-list & SAFETY ratchet ok ({u_stats.get('files', 0)} allow-listed file(s), "
                f"{u_stats.get('total', 0)} unsafe site(s), {u_stats.get('missing_safety', 0)} missing // SAFETY: <= baseline)"
            )

    print()
    if errors:
        fail(f"Audit found {len(errors)} issue(s) and {len(warnings)} warning(s).")
        return 1
    ok(f"Audit passed ({len(warnings)} warning(s)).")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: check (pre-PR verification)
# ---------------------------------------------------------------------------

def cmd_check(args: argparse.Namespace) -> int:
    header("OpenMultiPhysics Pre-PR Verification")
    files = get_changed_files(args.base)
    imp = compute_impact(files)
    overall_rc = 0

    if not args.no_audit:
        audit_ns = argparse.Namespace(
            base=args.base,
            skip_commits=False,
            soft_commits=True,
            staged=False,
            commit_msg=None,
            layers=False,
            paths=False,
            abi=False,
            sizes=False,
            quarantine=False,
            docs=False,
            unsafe_audit=False,
            strict_sizes=False,
            write_baseline=False,
            write_size_baseline=False,
            write_unsafe_baseline=False,
            verbose=False,
        )
        if cmd_audit(audit_ns) != 0:
            overall_rc = 1

    if args.build and imp["rebuilds"]:
        header("Building Affected Targets")
        build_ns = argparse.Namespace(
            omp="omp" in imp["rebuilds"],
            gui=False,
            bins=False,
            gpu=any(x in imp["rebuilds"] for x in ("omp-gpu", "omp-lbm", "omp-mpm", "omp-vbd")),
            bridge="bridge" in imp["rebuilds"],
            chrono="chrono" in imp["rebuilds"],
            all=False,
            profile="release",
            dry_run=args.dry_run,
        )
        rc = cmd_build(build_ns)
        if rc != 0:
            return rc

    if not args.no_test and not args.quick:
        tier = getattr(args, "tier", None)
        mods = imp["test_modules"]
        if tier:
            header(f"Integration Tests (tier: {tier})")
            target_mods = None if (args.all_tests or not mods) else mods
            if not args.all_tests and not mods:
                info(f"No affected test modules in diff; selecting all modules with `{tier}` tests.")
            plan = resolve_tier_plan(
                tier,
                modules=target_mods,
                include_ignored=getattr(args, "include_ignored", False),
            )
            if plan["env"]:
                env_str = " ".join(f"{k}={v}" for k, v in sorted(plan["env"].items()))
                info(f"Tier env: {env_str}")
            if plan["skipped_ignored_count"]:
                warn(
                    f"Skipping {plan['skipped_ignored_count']} #[ignore] test(s) in tier `{tier}` "
                    "(pass --include-ignored to include them)"
                )
            for ucmd in plan.get("unit_commands", []):
                if run_stream(ucmd, timeout=max(args.timeout, 120), dry_run=args.dry_run) != 0:
                    overall_rc = 1
            if not plan["commands"]:
                ok(f"No matching `{tier}` integration tests for selected modules.")
            else:
                ok(
                    f"Resolved {plan['total_tests']} `{tier}` test(s) across "
                    f"{len(plan['commands'])} cargo invocation(s)"
                )
                per_mod_timeout = max(args.timeout, plan["default_timeout_s"])
                for entry in plan["commands"]:
                    if run_stream(
                        entry["cmd"],
                        timeout=per_mod_timeout,
                        dry_run=args.dry_run,
                        env_overrides=plan["env"] or None,
                    ) != 0:
                        overall_rc = 1
        else:
            header("Affected Integration Tests")
            if args.all_tests:
                if run_stream(
                    ["cargo", "test", "--release", "-p", "omp"],
                    timeout=max(args.timeout, 1200),
                    dry_run=args.dry_run,
                ) != 0:
                    overall_rc = 1
            elif mods:
                cmd = ["cargo", "test", "--release", "-p", "omp"]
                for m in mods:
                    cmd.extend(["--test", m])
                if run_stream(cmd, timeout=max(args.timeout * len(mods), 600), dry_run=args.dry_run) != 0:
                    overall_rc = 1
            else:
                ok("No affected omp integration test modules for current diff.")

    if not args.no_scorecard:
        header("Open V&V Scorecard")
        cli = omp_cli_path("release")
        if not cli.is_file() and not args.dry_run:
            warn(f"{cli} not built; run `python3 scripts/dev.py build --omp` first.")
        else:
            domains = ["ALL"] if args.scorecard_all else (imp["scorecard_domains"] or ["ALL"])
            if domains == ["ALL"]:
                if run_stream(
                    [str(cli), "scorecard", "--md", "--timeout", str(args.timeout)],
                    timeout=args.timeout + 60,
                    dry_run=args.dry_run,
                ) != 0:
                    overall_rc = 1
            else:
                for dom in domains:
                    if run_stream(
                        [str(cli), "scorecard", "--domain", dom, "--md", "--timeout", str(args.timeout)],
                        timeout=args.timeout + 30,
                        dry_run=args.dry_run,
                    ) != 0:
                        overall_rc = 1

    print()
    if overall_rc == 0:
        ok("All selected verification checks passed.")
    else:
        fail("One or more verification checks failed.")
    return overall_rc


# ---------------------------------------------------------------------------
# Subcommand: baseline
# ---------------------------------------------------------------------------

def cmd_baseline(args: argparse.Namespace) -> int:
    cli = omp_cli_path("release")

    if args.action == "list":
        header("Saved Local Baselines")
        if not BASELINES_DIR.is_dir():
            ok("No baselines saved yet (TEST_OUTPUT/baselines/).")
            return 0
        dirs = sorted(p for p in BASELINES_DIR.iterdir() if p.is_dir())
        if not dirs:
            ok("No baselines saved yet.")
            return 0
        for d in dirs:
            mf = d / "manifest.json"
            if mf.is_file():
                data = json.loads(mf.read_text(encoding="utf-8"))
                print(
                    f"  {d.name}  "
                    f"commit={data.get('commit', '?')}  "
                    f"created={data.get('created', '?')}  "
                    f"demos={', '.join(data.get('demos', []))}"
                )
            else:
                print(f"  {d.name}  (no manifest.json)")
        return 0

    if not cli.is_file() and not args.dry_run:
        fail(f"missing {cli}; build first with `python3 scripts/dev.py build --omp`")
        return 1

    bdir = BASELINES_DIR / args.name

    if args.action == "save":
        demos = list(args.demos or [])
        if args.affected or not demos:
            imp = compute_impact(get_changed_files(args.base))
            demos.extend(imp["demos"])
        demos = sorted(set(demos))
        if not demos:
            demos = ["spring_mass_cases", "el_rc_step", "thermal", "beams_static"]
            warn(f"No demos specified or inferred; defaulting to fast multi-domain set: {', '.join(demos)}")

        header(f"Saving Physics Baseline '{args.name}'")
        if not args.dry_run:
            bdir.mkdir(parents=True, exist_ok=True)
        sha_cp = run_capture(["git", "rev-parse", "--short", "HEAD"])
        commit = sha_cp.stdout.strip() if sha_cp.returncode == 0 else "unknown"

        saved: list[str] = []
        for demo_id in demos:
            out_file = bdir / f"{demo_id}.ompr"
            rc = run_stream(
                [str(cli), "run", demo_id, "--save", str(out_file)],
                timeout=args.timeout,
                dry_run=args.dry_run,
            )
            if rc != 0:
                fail(f"failed to run demo {demo_id}")
                return rc
            saved.append(demo_id)

        if not args.dry_run:
            manifest = {
                "name": args.name,
                "commit": commit,
                "created": datetime.datetime.now().isoformat(timespec="seconds"),
                "demos": saved,
            }
            (bdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            ok(f"Saved {len(saved)} baseline result(s) to {bdir.relative_to(REPO_ROOT)}")
        return 0

    if args.action == "diff":
        mf = bdir / "manifest.json"
        if not mf.is_file():
            fail(f"baseline '{args.name}' not found at {bdir.relative_to(REPO_ROOT)}")
            return 1
        manifest = json.loads(mf.read_text(encoding="utf-8"))
        demos = args.demos if args.demos else manifest.get("demos", [])
        if not demos:
            fail(f"baseline '{args.name}' has no demos recorded")
            return 1

        header(f"Comparing Current Solver Against Baseline '{args.name}' (commit {manifest.get('commit', '?')})")
        curr_dir = bdir / "_current"
        if not args.dry_run:
            curr_dir.mkdir(parents=True, exist_ok=True)

        overall_rc = 0
        for demo_id in demos:
            base_ompr = bdir / f"{demo_id}.ompr"
            curr_ompr = curr_dir / f"{demo_id}.ompr"
            if not base_ompr.is_file() and not args.dry_run:
                warn(f"missing saved file {base_ompr.name}; skipping")
                continue
            rc = run_stream(
                [str(cli), "run", demo_id, "--save", str(curr_ompr)],
                timeout=args.timeout,
                dry_run=args.dry_run,
            )
            if rc != 0:
                overall_rc = 1
                continue
            diff_cmd = [str(cli), "diff", str(base_ompr), str(curr_ompr), "--kpi-tol", str(args.kpi_tol)]
            if args.md:
                diff_cmd.append("--md")
            if args.fail_on_regression:
                diff_cmd.append("--fail-on-regression")
            if run_stream(diff_cmd, timeout=args.timeout, dry_run=args.dry_run) != 0:
                overall_rc = 1
        return overall_rc

    fail(f"unknown baseline action: {args.action}")
    return 1


# ---------------------------------------------------------------------------
# Subcommand: hooks
# ---------------------------------------------------------------------------

def cmd_hooks(args: argparse.Namespace) -> int:
    hooks_dir = REPO_ROOT / ".githooks"
    if args.action == "install":
        if not hooks_dir.is_dir():
            fail(".githooks/ directory not found")
            return 1
        for hook in ("commit-msg", "pre-commit"):
            hp = hooks_dir / hook
            if hp.is_file():
                os.chmod(hp, hp.stat().st_mode | 0o111)
        rc = run_stream(["git", "config", "core.hooksPath", ".githooks"])
        if rc == 0:
            ok("Installed repo git hooks (`core.hooksPath = .githooks`).")
            print("  Tip: set OMP_SKIP_HOOKS=1 to bypass a hook temporarily, or OMP_HOOK_RUSTFMT=1 to check rustfmt on staged files.")
        return rc

    if args.action == "uninstall":
        rc = run_stream(["git", "config", "--unset", "core.hooksPath"])
        if rc in (0, 5):
            ok("Uninstalled repo git hooks (restored default git hooks path).")
            return 0
        return rc

    if args.action == "status":
        cp = run_capture(["git", "config", "--get", "core.hooksPath"])
        val = cp.stdout.strip() if cp.returncode == 0 else "(unset)"
        print(f"core.hooksPath = {val}")
        return 0

    return 1
