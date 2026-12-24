"""Diff-to-test impact mapping, dynamic tier resolution, and ARCHITECTURE.md sync."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .common import (
    ARCHITECTURE_MD,
    AREA_MAP_BEGIN_MARKER,
    AREA_MAP_END_MARKER,
    AREA_TEST_MAP_PATH,
    C,
    REPO_ROOT,
    TESTS_DIR,
    available_test_modules,
    fail,
    header,
    ok,
    run_capture,
)

# ---------------------------------------------------------------------------
# Area -> test / scorecard / rebuild mapping (scripts/area_test_map.json)
# ---------------------------------------------------------------------------

def load_area_test_map(path: Path | None = None) -> dict[str, Any]:
    map_path = path or AREA_TEST_MAP_PATH
    if not map_path.is_file():
        return {"version": 1, "doc_group_order": [], "rules": []}
    return json.loads(map_path.read_text(encoding="utf-8"))


def generate_architecture_table(area_map: dict[str, Any] | None = None) -> str:
    """Render the Section 4 Physics Domain & Test Module table for ARCHITECTURE.md."""
    data = area_map if area_map is not None else load_area_test_map()
    rules = data.get("rules", [])
    order: list[str] = list(data.get("doc_group_order", []))

    groups: dict[str, dict[str, list[str]]] = {}
    for rule in rules:
        if rule.get("doc", True) is False:
            continue
        gid = rule.get("doc_group") or rule["prefix"]
        if gid not in groups:
            groups[gid] = {"sources": [], "tests": [], "scorecard": []}
            if gid not in order:
                order.append(gid)
        g = groups[gid]
        if rule["prefix"] not in g["sources"]:
            g["sources"].append(rule["prefix"])
        for t in rule.get("tests", []):
            if t not in g["tests"]:
                g["tests"].append(t)
        for s in rule.get("scorecard", []):
            if s != "ALL" and s not in g["scorecard"]:
                g["scorecard"].append(s)

    lines = [
        "| Source Area | Primary Test Module(s) | Scorecard Domain(s) |",
        "|---|---|---|",
    ]
    for gid in order:
        if gid not in groups:
            continue
        g = groups[gid]
        src_col = ", ".join(f"`{p}`" for p in g["sources"])
        test_col = ", ".join(f"`{t}`" for t in g["tests"]) if g["tests"] else "—"
        sc_col = ", ".join(f"`{s}`" for s in g["scorecard"]) if g["scorecard"] else "—"
        lines.append(f"| {src_col} | {test_col} | {sc_col} |")
    return "\n".join(lines)


def _sync_marked_block(doc_text: str, begin_marker: str, end_marker: str, new_body: str) -> tuple[str | None, str]:
    """Replace content between begin_marker and end_marker. Returns (updated_text, status)."""
    if begin_marker not in doc_text or end_marker not in doc_text:
        return None, "missing_markers"
    start_idx = doc_text.index(begin_marker) + len(begin_marker)
    end_idx = doc_text.index(end_marker)
    if end_idx < start_idx:
        return None, "inverted_markers"
    replacement = f"\n{new_body.rstrip()}\n"
    updated = doc_text[:start_idx] + replacement + doc_text[end_idx:]
    return updated, ("unchanged" if updated == doc_text else "updated")


def get_changed_files(base: str | None = None) -> list[str]:
    files: set[str] = set()
    if base:
        cp = run_capture(["git", "diff", "--name-only", f"{base}...HEAD"])
        if cp.returncode == 0:
            files.update(line.strip() for line in cp.stdout.splitlines() if line.strip())
    for cmd in (
        ["git", "diff", "--name-only"],
        ["git", "diff", "--cached", "--name-only"],
        ["git", "ls-files", "--others", "--exclude-standard"],
    ):
        cp = run_capture(cmd)
        if cp.returncode == 0:
            files.update(line.strip() for line in cp.stdout.splitlines() if line.strip())
    return sorted(files)


def compute_impact(
    files: list[str],
    area_map: dict[str, Any] | None = None,
    available_mods: set[str] | None = None,
) -> dict[str, Any]:
    data = area_map if area_map is not None else load_area_test_map()
    rules = data.get("rules", [])
    all_mods = available_mods if available_mods is not None else set(available_test_modules())
    test_mods: set[str] = set()
    scorecard_domains: set[str] = set()
    demos: set[str] = set()
    crates: set[str] = set()
    rebuilds: set[str] = set()
    unmapped: list[str] = []

    for rel in files:
        norm = rel.replace("\\", "/")
        matched = False

        if norm.startswith("omp/tests/"):
            parts = norm.split("/")
            if len(parts) >= 3 and parts[2] in all_mods:
                test_mods.add(parts[2])
                crates.add("omp")
                matched = True
            elif len(parts) >= 3 and parts[2] == "common":
                test_mods.add("core")
                crates.add("omp")
                matched = True

        if norm.startswith("omp-demos/src/") and norm.endswith(".rs"):
            rel_demo = norm[len("omp-demos/src/") :]
            stem = Path(norm).stem
            if not rel_demo.startswith("expected/") and stem not in {
                "lib",
                "mod",
                "prelude",
                "layout",
                "layout_hand",
                "engine_kit",
                "rom_kit",
                "expected",
            }:
                demos.add(stem)
                test_mods.add("demos")
                crates.update(["omp-demos", "omp"])
                rebuilds.add("omp")
                matched = True

        if norm == "chrono" or norm.startswith("chrono/"):
            rebuilds.update(["chrono", "bridge", "omp"])
        elif norm.startswith("omp/bridge/") or norm in {"omp-core/build.rs", "omp/build.rs"}:
            rebuilds.update(["bridge", "omp"])
        elif (
            norm.startswith("omp-core/src/")
            or norm == "omp-core/Cargo.toml"
            or norm.startswith("omp-demos/src/")
            or norm == "omp-demos/Cargo.toml"
            or norm.startswith("omp-render/src/")
            or norm == "omp-render/Cargo.toml"
            or norm.startswith("omp/src/")
            or norm == "omp/Cargo.toml"
            or norm.startswith("omp-shim/")
        ):
            rebuilds.add("omp")
        elif norm.startswith("lbm/"):
            rebuilds.add("omp-lbm")
        elif norm.startswith("mpm/"):
            rebuilds.add("omp-mpm")
        elif norm.startswith("vbd/"):
            rebuilds.add("omp-vbd")
        elif norm.startswith("omp-gpu/"):
            rebuilds.add("omp-gpu")
        elif norm.startswith("wbm/"):
            rebuilds.update(["wbm", "omp"])
        elif norm.startswith("cad/") or norm.startswith("solidcraft/"):
            rebuilds.add("omp")
        elif norm.startswith("omp-fmu/"):
            rebuilds.add("omp-fmu")
        elif norm.startswith("pyomp/"):
            rebuilds.add("pyomp")
        elif norm.startswith("web/"):
            rebuilds.add("omp-web")

        for rule in rules:
            prefix = rule["prefix"]
            if norm == prefix.rstrip("/") or norm.startswith(prefix):
                matched = True
                for t in rule.get("tests", []):
                    if t in all_mods:
                        test_mods.add(t)
                scorecard_domains.update(rule.get("scorecard", []))
                demos.update(rule.get("demos", []))
                crates.update(rule.get("crates", []))

        if (
            not matched
            and not norm.endswith((".md", ".yml", ".yaml", ".txt", ".sh", ".py", ".json"))
            and not norm.startswith(".git")
        ):
            unmapped.append(norm)

    scorecard_list = ["ALL"] if "ALL" in scorecard_domains else sorted(scorecard_domains)

    return {
        "files": files,
        "test_modules": sorted(test_mods),
        "scorecard_domains": scorecard_list,
        "demos": sorted(demos),
        "crates": sorted(crates),
        "rebuilds": [
            r
            for r in (
                "chrono",
                "bridge",
                "omp",
                "omp-gpu",
                "omp-lbm",
                "omp-mpm",
                "omp-vbd",
                "wbm",
                "omp-fmu",
                "pyomp",
                "omp-web",
            )
            if r in rebuilds
        ],
        "unmapped_files": unmapped,
    }


def cmd_impact(args: argparse.Namespace) -> int:
    files = args.files if args.files else get_changed_files(args.base)
    imp = compute_impact(files)

    if args.json:
        print(json.dumps(imp, indent=2))
        return 0

    header("Diff Impact Analysis")
    if not files:
        ok("Working tree has no changed files" + (f" relative to {args.base}" if args.base else "."))
        return 0

    print(f"  Changed files: {len(files)}")
    if imp["rebuilds"]:
        print(f"  Rebuilds needed:    {C.YELLOW}{', '.join(imp['rebuilds'])}{C.RESET}")
    else:
        print(f"  Rebuilds needed:    {C.GREEN}none{C.RESET}")

    if imp["test_modules"]:
        print(f"  Test modules ({len(imp['test_modules'])}):  {C.CYAN}{', '.join(imp['test_modules'])}{C.RESET}")
    else:
        print("  Test modules:       (none mapped)")

    if imp["scorecard_domains"]:
        print(f"  Scorecard domains:  {', '.join(imp['scorecard_domains'])}")
    if imp["demos"]:
        print(f"  Suggested demos:    {', '.join(imp['demos'][:12])}" + (" ..." if len(imp["demos"]) > 12 else ""))
    if imp["unmapped_files"]:
        print(f"  Unmapped files:     {', '.join(imp['unmapped_files'][:8])}" + (" ..." if len(imp["unmapped_files"]) > 8 else ""))

    header("Suggested Commands")
    if imp["rebuilds"]:
        flags = []
        if "chrono" in imp["rebuilds"]:
            flags.append("--chrono")
        if "bridge" in imp["rebuilds"]:
            flags.append("--bridge")
        if "omp" in imp["rebuilds"]:
            flags.append("--omp")
        if any(x in imp["rebuilds"] for x in ("omp-gpu", "omp-lbm", "omp-mpm", "omp-vbd")):
            flags.append("--gpu")
        print(f"  Build:     python3 scripts/dev.py build {' '.join(flags)}")
    if imp["test_modules"]:
        targs = " ".join(f"--test {m}" for m in imp["test_modules"])
        print(f"  Tests:     cargo test --release -p omp {targs}")
    if imp["scorecard_domains"]:
        if imp["scorecard_domains"] == ["ALL"]:
            print("  Scorecard: target/release/omp-cli scorecard --md")
        else:
            for d in imp["scorecard_domains"]:
                print(f'  Scorecard: target/release/omp-cli scorecard --domain "{d}" --md')
    print("  All-in-1:  python3 scripts/dev.py check" + (f" --base {args.base}" if args.base else ""))
    return 0


# ---------------------------------------------------------------------------
# Subcommand: docs (sync generated table in ARCHITECTURE.md)
# ---------------------------------------------------------------------------

def cmd_docs(args: argparse.Namespace) -> int:
    from .facts import (
        FACTS_BEGIN_MARKER,
        FACTS_END_MARKER,
        check_crate_table,
        collect_facts,
        render_facts_block,
        scan_stale_module_lists,
        scan_stale_numbers,
    )

    area_map = load_area_test_map()
    table = generate_architecture_table(area_map)
    facts = collect_facts()
    facts_block = render_facts_block(facts)
    if args.print_table:
        print(f"{AREA_MAP_BEGIN_MARKER}\n{table}\n{AREA_MAP_END_MARKER}")
        print(f"{FACTS_BEGIN_MARKER}\n{facts_block}\n{FACTS_END_MARKER}")
        return 0

    if not ARCHITECTURE_MD.is_file():
        fail("ARCHITECTURE.md not found")
        return 1

    doc_text = ARCHITECTURE_MD.read_text(encoding="utf-8")
    updated, status = _sync_marked_block(doc_text, AREA_MAP_BEGIN_MARKER, AREA_MAP_END_MARKER, table)
    if status in ("missing_markers", "inverted_markers"):
        fail(
            f"ARCHITECTURE.md is missing valid {AREA_MAP_BEGIN_MARKER} / {AREA_MAP_END_MARKER} markers."
        )
        print("\nWrap the Section 4 table in ARCHITECTURE.md with:\n")
        print(f"{AREA_MAP_BEGIN_MARKER}\n{table}\n{AREA_MAP_END_MARKER}")
        return 1
    assert updated is not None
    updated2, fstatus = _sync_marked_block(updated, FACTS_BEGIN_MARKER, FACTS_END_MARKER, facts_block)
    if fstatus in ("missing_markers", "inverted_markers"):
        fail(f"ARCHITECTURE.md is missing valid {FACTS_BEGIN_MARKER} / {FACTS_END_MARKER} markers.")
        print(f"\nAdd to Section 2:\n\n{FACTS_BEGIN_MARKER}\n{facts_block}\n{FACTS_END_MARKER}")
        return 1
    assert updated2 is not None
    in_sync = updated2 == doc_text

    if args.write:
        if in_sync:
            ok("ARCHITECTURE.md is already up to date (unchanged).")
        else:
            ARCHITECTURE_MD.write_text(updated2, encoding="utf-8")
            ok("Updated ARCHITECTURE.md (area->test table, workspace facts block).")
        doc_text = updated2
        in_sync = True
    elif in_sync:
        ok("ARCHITECTURE.md area->test table and workspace facts block are in sync.")
    else:
        fail("ARCHITECTURE.md generated blocks are out of sync (run `python3 scripts/dev.py docs --write`).")

    problems = 0 if in_sync else 1
    missing_rows = check_crate_table(REPO_ROOT, facts, doc_text)
    for crate in missing_rows:
        fail(f"ARCHITECTURE.md layout table has no row for workspace crate `{crate}/`")
    problems += len(missing_rows)

    stale = scan_stale_numbers(REPO_ROOT, facts)
    for s in stale:
        fail(f"{s['file']}:{s['line']}: {s['key']} {s['old']} -> {s['new']}   {s['text']}")
    problems += len(stale)
    for s in scan_stale_module_lists(REPO_ROOT, facts):
        fail(f"{s['file']}:{s['line']}: test module list lacks {', '.join(s['missing'])}")
        problems += 1
    if not stale and not missing_rows:
        ok(
            f"Counts match source: {facts['crates']} crates, {facts['test_modules']} test modules, "
            f"{facts['demos']} demos, {facts['mcp_tools']} MCP tools."
        )
    return 1 if problems else 0


# ---------------------------------------------------------------------------
# Dynamic test-tier resolution (replaces static manifest)
# ---------------------------------------------------------------------------

VALID_TEST_TIERS: tuple[str, ...] = ("fast", "model", "slow", "gpu", "helper")

GPU_MODULES: frozenset[str] = frozenset({"cfd", "continuum", "render"})
SLOW_MODULES: frozenset[str] = frozenset({"perturbation", "cross_solver"})
HELPER_MODULES: frozenset[str] = frozenset({"apps", "fmi", "daq", "stream", "platform"})
FAST_CORE_MODULES: frozenset[str] = frozenset({
    "core", "demos", "pcb", "control", "solver", "mesh", "post3d", "rom", "opt", "topopt",
})

TIER_META: dict[str, dict[str, Any]] = {
    "fast": {"default_timeout_s": 60, "env": {"OMP_SKIP_SLOW": "1"}},
    "model": {"default_timeout_s": 180, "env": {"OMP_SKIP_SLOW": "1"}},
    "slow": {"default_timeout_s": 300, "env": {}},
    "gpu": {"default_timeout_s": 300, "env": {"OMP_RUN_CFD": "1"}},
    "helper": {"default_timeout_s": 180, "env": {}},
}

_TEST_ATTR_RE = re.compile(r"^\s*#\[test\]\s*$")
_IGNORE_RE = re.compile(r"^\s*#\[ignore(?:\s*=\s*\"[^\"]*\")?\s*\]\s*$")
_FN_NAME_RE = re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def classify_test_tier(module: str, test_name: str, *, ignored: bool = False) -> str:
    """Classify a test into fast/model/slow/gpu/helper via module, naming, and ignore convention."""
    low = f"{module}::{test_name}".lower()
    if module in GPU_MODULES or any(tok in low for tok in ("_gpu", "lbm", "mpm", "vbd", "cfd_")):
        return "gpu"
    if ignored or module in SLOW_MODULES or any(tok in low for tok in ("slow", "perturb", "sweep", "cross_solver")):
        return "slow"
    if module in HELPER_MODULES:
        return "helper"
    if module in FAST_CORE_MODULES:
        return "fast"
    return "model"


def _scan_module_tests_static(mod_dir: Path) -> list[dict[str, Any]]:
    """Discover `#[test]` functions in `omp/tests/<module>/*.rs` without invoking cargo."""
    tests: list[dict[str, Any]] = []
    mod = mod_dir.name
    for rs in sorted(mod_dir.glob("*.rs")):
        if rs.name == "main.rs":
            continue
        lines = rs.read_text(encoding="utf-8", errors="replace").splitlines()
        i = 0
        while i < len(lines):
            if _TEST_ATTR_RE.match(lines[i]):
                ignored = False
                fn_name = None
                for j in range(i + 1, min(i + 8, len(lines))):
                    if _IGNORE_RE.match(lines[j]):
                        ignored = True
                    fm = _FN_NAME_RE.match(lines[j])
                    if fm:
                        fn_name = fm.group(1)
                        break
                if fn_name:
                    flt = f"{rs.stem}::{fn_name}"
                    tests.append({
                        "filter": flt,
                        "tier": classify_test_tier(mod, fn_name, ignored=ignored),
                        "ignored": ignored,
                    })
            i += 1
    return tests


def discover_module_tests_runtime(module: str, timeout: int = 120) -> list[dict[str, Any]]:
    """Discover tests via `cargo test --release -p omp --test <module> -- --list`."""
    cp = run_capture(
        ["cargo", "test", "--release", "-p", "omp", "--test", module, "--", "--list"],
        timeout=timeout,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"failed to list tests in module {module!r}: {cp.stderr.strip()}")
    tests: list[dict[str, Any]] = []
    for line in cp.stdout.splitlines():
        m = re.match(r"^([A-Za-z0-9_:]+):\s+test$", line.strip())
        if m:
            flt = m.group(1)
            tests.append({
                "filter": flt,
                "tier": classify_test_tier(module, flt, ignored=False),
                "ignored": False,
            })
    return tests


def load_test_tiers(repo_root: Path | None = None, *, include_runtime: bool = False) -> dict[str, Any]:
    """Build dynamic test-tier metadata from `omp/tests/` and `scripts/area_test_map.json`.

    Never relies on a checked-in static manifest.
    """
    root = repo_root or REPO_ROOT
    tdir = root / "omp" / "tests"
    modules: dict[str, Any] = {}
    total_tests = 0
    for mod in available_test_modules(tdir):
        if include_runtime:
            entries = discover_module_tests_runtime(mod)
        else:
            entries = _scan_module_tests_static(tdir / mod)
        modules[mod] = {"tests": entries}
        total_tests += len(entries)
    return {
        "schema_version": 2,
        "source": "dynamic",
        "tiers": TIER_META,
        "modules": modules,
        "summary": {"modules": len(modules), "tests": total_tests},
    }


def resolve_tier_plan(
    tier: str,
    modules: list[str] | None = None,
    tiers_data: dict[str, Any] | None = None,
    include_ignored: bool = False,
) -> dict[str, Any]:
    """Resolve `cargo test` commands and environment overrides for a test tier.

    For `fast`, when `tiers_data` is synthesized dynamically and `modules` is None,
    also includes `omp-core --lib` unit tests via `unit_commands`.
    """
    if tier not in VALID_TEST_TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {', '.join(VALID_TEST_TIERS)}")
    data = tiers_data if tiers_data is not None else load_test_tiers()
    tier_meta = data.get("tiers", {}).get(tier, TIER_META.get(tier, {}))
    tier_env: dict[str, str] = dict(tier_meta.get("env") or {})
    default_timeout_s = int(tier_meta.get("default_timeout_s") or 300)

    all_mod_entries: dict[str, Any] = data.get("modules", {})
    selected_mods = sorted(all_mod_entries.keys()) if modules is None else [m for m in modules if m in all_mod_entries]

    commands: list[dict[str, Any]] = []
    skipped_ignored = 0
    total_tests = 0

    for mod in selected_mods:
        minfo = all_mod_entries[mod]
        tests = minfo.get("tests", [])
        non_ignored_all = [t for t in tests if not t.get("ignored", False)]
        matching_active = [t for t in non_ignored_all if t.get("tier") == tier]
        matching_ignored = [t for t in tests if t.get("ignored", False) and t.get("tier") == tier]

        if matching_active:
            cmd = ["cargo", "test", "--release", "-p", "omp", "--test", mod]
            if len(matching_active) < len(non_ignored_all):
                cmd.append("--")
                cmd.extend(t["filter"] for t in matching_active)
            commands.append({"module": mod, "cmd": cmd, "test_count": len(matching_active), "ignored": False})
            total_tests += len(matching_active)

        if matching_ignored:
            if include_ignored:
                cmd = ["cargo", "test", "--release", "-p", "omp", "--test", mod, "--", "--ignored"]
                all_ignored = [t for t in tests if t.get("ignored", False)]
                if len(matching_ignored) < len(all_ignored):
                    cmd.extend(t["filter"] for t in matching_ignored)
                commands.append({"module": mod, "cmd": cmd, "test_count": len(matching_ignored), "ignored": True})
                total_tests += len(matching_ignored)
            else:
                skipped_ignored += len(matching_ignored)

    unit_commands: list[list[str]] = []
    if tier == "fast" and tiers_data is None and modules is None:
        unit_commands.append(["cargo", "test", "--release", "-p", "omp-core", "--lib"])

    return {
        "tier": tier,
        "env": tier_env,
        "default_timeout_s": default_timeout_s,
        "commands": commands,
        "unit_commands": unit_commands,
        "skipped_ignored_count": skipped_ignored,
        "total_tests": total_tests,
    }
