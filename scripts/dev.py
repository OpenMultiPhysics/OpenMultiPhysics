#!/usr/bin/env python3
"""Unified developer CLI for OpenMultiPhysics.

Zero-dependency (Python 3 standard library only) cross-platform helper for
onboarding, incremental builds, diff-aware physics test selection, baseline
regression checks, static contributor audits, git hooks, and scaffolding.

Quick start:
  python3 scripts/dev.py doctor                 # Check toolchain, deps & build staleness
  python3 scripts/dev.py setup                  # Fetch prebuilt Chrono/Cantera & enable git hooks
  python3 scripts/dev.py hooks install          # Enable opt-in DCO & commit-style git hooks
  python3 scripts/dev.py impact                 # Map current git diff -> tests, scorecard & rebuilds
  python3 scripts/dev.py build                  # Smart incremental build (bridge + omp + stale GPU helpers)
  python3 scripts/dev.py check                  # Pre-PR check: audit + affected tests + scorecard
  python3 scripts/dev.py audit                  # Fast zero-compile checks (paths, layers, C ABI, sizes, DCO)
  python3 scripts/dev.py docs --write           # Regenerate ARCHITECTURE.md area->test table
  python3 scripts/dev.py clean --stale          # Dry-run prune of stale Cargo units in target/ (--apply deletes)
  python3 scripts/dev.py baseline save before   # Save .ompr baseline for affected or selected demos
  python3 scripts/dev.py baseline diff before   # Compare current solver output against saved baseline
  python3 scripts/dev.py new test thermal my_check
  python3 scripts/dev.py new demo my_example --topic "Heat transfer" --dim 0D
  python3 scripts/dev.py new component th_my_block --domain thermal
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = REPO_ROOT / "omp" / "tests"
DEMOS_DIR = REPO_ROOT / "omp-demos" / "src"
BASELINES_DIR = REPO_ROOT / "TEST_OUTPUT" / "baselines"
AREA_TEST_MAP_PATH = REPO_ROOT / "scripts" / "area_test_map.json"
LAYER_BASELINE_PATH = REPO_ROOT / "scripts" / "layer_baseline.json"
SIZE_BASELINE_PATH = REPO_ROOT / "scripts" / "size_baseline.json"
UNSAFE_BASELINE_PATH = REPO_ROOT / "scripts" / "unsafe_baseline.json"
TEST_TIERS_PATH = REPO_ROOT / "scripts" / "test_tiers.json"
ARCHITECTURE_MD = REPO_ROOT / "ARCHITECTURE.md"
AREA_MAP_BEGIN_MARKER = "<!-- BEGIN:AREA_TEST_MAP -->"
AREA_MAP_END_MARKER = "<!-- END:AREA_TEST_MAP -->"

CONVENTIONAL_TYPES = (
    "feat",
    "fix",
    "perf",
    "refactor",
    "docs",
    "test",
    "build",
    "ci",
    "chore",
)
CONVENTIONAL_RE = re.compile(
    r"^(?P<type>" + "|".join(CONVENTIONAL_TYPES) + r")"
    r"(?:\((?P<scope>[a-z0-9][a-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?: "
    r"(?P<summary>.+)$"
)
DCO_RE = re.compile(r"^Signed-off-by:\s+.+<[^>\s]+@[^>\s]+>\s*$", re.MULTILINE)


# ---------------------------------------------------------------------------
# Terminal formatting helpers
# ---------------------------------------------------------------------------

def _use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


class C:
    _on = _use_color()
    BOLD = "\033[1m" if _on else ""
    DIM = "\033[2m" if _on else ""
    RED = "\033[31m" if _on else ""
    GREEN = "\033[32m" if _on else ""
    YELLOW = "\033[33m" if _on else ""
    BLUE = "\033[34m" if _on else ""
    CYAN = "\033[36m" if _on else ""
    RESET = "\033[0m" if _on else ""


def info(msg: str) -> None:
    print(f"{C.CYAN}==>{C.RESET} {msg}")


def ok(msg: str) -> None:
    print(f"  {C.GREEN}[ok]{C.RESET}   {msg}")


def warn(msg: str) -> None:
    print(f"  {C.YELLOW}[warn]{C.RESET} {msg}")


def fail(msg: str) -> None:
    print(f"  {C.RED}[fail]{C.RESET} {msg}")


def header(title: str) -> None:
    print(f"\n{C.BOLD}{title}{C.RESET}")


# ---------------------------------------------------------------------------
# Subprocess & OS helpers
# ---------------------------------------------------------------------------

def is_windows() -> bool:
    return platform.system() == "Windows"


def exe_name(name: str) -> str:
    return f"{name}.exe" if is_windows() else name


def target_root() -> Path:
    return Path(os.environ.get("CARGO_TARGET_DIR") or (REPO_ROOT / "target"))


def omp_cli_path(profile: str = "release") -> Path:
    return target_root() / profile / exe_name("omp-cli")


def run_capture(
    cmd: list[str],
    cwd: Path | None = None,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd or REPO_ROOT),
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def run_stream(
    cmd: list[str],
    cwd: Path | None = None,
    timeout: int | None = None,
    dry_run: bool = False,
    env: dict[str, str] | None = None,
    env_overrides: dict[str, str] | None = None,
) -> int:
    prefix = ""
    if env_overrides:
        prefix = " ".join(f"{k}={v}" for k, v in sorted(env_overrides.items())) + " "
    printable = prefix + " ".join(cmd)
    if dry_run:
        print(f"  {C.DIM}[dry-run]{C.RESET} {printable}")
        return 0
    info(printable)
    run_env = env
    if env_overrides:
        run_env = dict(os.environ if env is None else env)
        run_env.update(env_overrides)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd or REPO_ROOT),
            timeout=timeout,
            env=run_env,
        )
        return proc.returncode
    except subprocess.TimeoutExpired:
        fail(f"command timed out after {timeout}s: {printable}")
        return 124
    except FileNotFoundError:
        fail(f"executable not found: {cmd[0]}")
        return 127


def newest_mtime(paths: list[Path], ignore_dirs: set[str] | None = None) -> float:
    ignore = ignore_dirs or {".git", "target", "__pycache__", "node_modules"}
    latest = 0.0
    for root in paths:
        if not root.exists():
            continue
        if root.is_file():
            latest = max(latest, root.stat().st_mtime)
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in ignore]
            for fn in filenames:
                p = Path(dirpath) / fn
                try:
                    latest = max(latest, p.stat().st_mtime)
                except OSError:
                    pass
    return latest


def find_bridge_dir(profile: str = "release") -> Path | None:
    troot = target_root()
    build_dir = troot / profile / "build"
    if not build_dir.is_dir():
        return None
    caches: list[Path] = []
    for pat in (
        "omp-core-*/out/bridge/CMakeCache.txt",
        "omp-core/*/out/bridge/CMakeCache.txt",
        "omp-*/out/bridge/CMakeCache.txt",
        "omp/*/out/bridge/CMakeCache.txt",
    ):
        caches.extend(build_dir.glob(pat))
    if not caches:
        return None
    caches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return caches[0].parent


def find_chrono_libs() -> list[Path]:
    bc = REPO_ROOT / "build" / "chrono"
    if not bc.is_dir():
        return []
    libs: list[Path] = []
    for pat in ("lib/libChrono*.dylib", "lib/libChrono*.so", "bin/Chrono*.dll", "lib/Chrono*.lib"):
        libs.extend(bc.glob(pat))
    return libs


def is_chrono_source_build() -> bool:
    bc = REPO_ROOT / "build" / "chrono"
    return (bc / "CMakeCache.txt").is_file() and (
        (bc / "build.ninja").is_file() or (bc / "Makefile").is_file() or any(bc.glob("*.sln"))
    )


def chrono_is_stale() -> tuple[bool, str]:
    bc = REPO_ROOT / "build" / "chrono"
    if not bc.is_dir():
        return False, "build/chrono not present"
    if not is_chrono_source_build():
        return False, "prebuilt Chrono package"
    libs = find_chrono_libs()
    if not libs:
        return True, "no compiled Chrono libraries found in build/chrono"
    lib_mtime = max(p.stat().st_mtime for p in libs)
    src_mtime = newest_mtime(
        [REPO_ROOT / "chrono" / "src", REPO_ROOT / "chrono" / "CMakeLists.txt"],
        ignore_dirs={"tests", "demos", ".git"},
    )
    if src_mtime > lib_mtime:
        return True, "chrono/src modified after compiled libraries"
    return False, "up to date"


def bridge_is_stale(profile: str = "release") -> tuple[bool, str]:
    bdir = find_bridge_dir(profile)
    if bdir is None:
        return True, "bridge not built yet"
    libs = (
        list(bdir.glob("libomp_chrono.*"))
        + list(bdir.glob("omp_chrono.*"))
        + list(bdir.glob("Release/omp_chrono.*"))
    )
    if not libs:
        return True, "libomp_chrono not found in bridge dir"
    lib_mtime = max(p.stat().st_mtime for p in libs)
    bridge_src = newest_mtime([REPO_ROOT / "omp" / "bridge"])
    if bridge_src > lib_mtime:
        return True, "omp/bridge modified after bridge build"
    chrono_libs = find_chrono_libs()
    if chrono_libs:
        chrono_mtime = max(p.stat().st_mtime for p in chrono_libs)
        if chrono_mtime > lib_mtime:
            return True, "build/chrono newer than bridge (rebuild bridge to avoid ABI mismatch)"
    return False, "up to date"


def binary_is_stale(bin_path: Path, src_dirs: list[Path]) -> tuple[bool, str]:
    if not bin_path.is_file():
        return True, "not built"
    bm = bin_path.stat().st_mtime
    sm = newest_mtime(src_dirs)
    if sm > bm:
        return True, "sources newer than binary"
    return False, "up to date"


def available_test_modules() -> list[str]:
    if not TESTS_DIR.is_dir():
        return []
    mods = []
    for entry in sorted(TESTS_DIR.iterdir()):
        if entry.is_dir() and entry.name != "common" and (entry / "main.rs").is_file():
            mods.append(entry.name)
    return mods


# ---------------------------------------------------------------------------
# Diff -> Physics / Test / Scorecard / Rebuild Impact Mapping (scripts/area_test_map.json)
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


def get_changed_files(base: str | None = None) -> list[str]:
    files: set[str] = set()
    if base:
        cp = run_capture(["git", "diff", "--name-only", f"{base}...HEAD"])
        if cp.returncode == 0:
            files.update(line.strip() for line in cp.stdout.splitlines() if line.strip())
    # Always include local staged, unstaged, and untracked files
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

        # Direct test file edit -> always include its test module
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

        # Direct demo edit -> include that demo ID + demos test module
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

        # Rebuild rules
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

        # Domain impact rules from scripts/area_test_map.json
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

    if "ALL" in scorecard_domains:
        scorecard_list = ["ALL"]
    else:
        scorecard_list = sorted(scorecard_domains)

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


# ---------------------------------------------------------------------------
# Subcommand: doctor
# ---------------------------------------------------------------------------

def _gpu_helper_specs(
    repo_root: Path | None = None,
    profile: str = "release",
    troot: Path | None = None,
) -> list[tuple[str, str, list[Path]]]:
    """Return (cargo_pkg, bin_name, src_dirs) tuples for GPU compute helpers.

    Recognizes the unified `omp-gpu` helper whenever its crate or built binary is present,
    alongside `omp-lbm`, `omp-mpm`, and `omp-vbd`.
    """
    root = repo_root or REPO_ROOT
    resolved_target = troot if troot is not None else (target_root() if repo_root is None else (root / "target"))
    specs: list[tuple[str, str, list[Path]]] = []
    omp_gpu_crate = root / "omp-gpu" / "Cargo.toml"
    omp_gpu_bin = resolved_target / profile / exe_name("omp-gpu")
    if omp_gpu_crate.is_file() or omp_gpu_bin.is_file():
        specs.append(
            (
                "omp-gpu",
                "omp-gpu",
                [root / "omp-gpu" / "src", root / "lbm" / "src", root / "mpm" / "src", root / "vbd" / "src"],
            )
        )
    for pkg, binary in (("lbm", "omp-lbm"), ("mpm", "omp-mpm"), ("vbd", "omp-vbd")):
        if (root / pkg / "Cargo.toml").is_file():
            specs.append((pkg, binary, [root / pkg / "src"]))
    return specs


def _cmd_version(cmd: list[str]) -> str | None:
    try:
        cp = run_capture(cmd, timeout=10)
        if cp.returncode == 0:
            out = (cp.stdout or cp.stderr).strip().splitlines()
            return out[0] if out else "ok"
    except Exception:
        pass
    return None


def cmd_doctor(args: argparse.Namespace) -> int:
    sys_name = platform.system()
    machine = platform.machine()
    results: dict[str, Any] = {
        "platform": f"{sys_name} ({machine})",
        "checks": [],
        "ready": True,
    }

    def record(name: str, status: str, detail: str, fix: str = "") -> None:
        results["checks"].append({"name": name, "status": status, "detail": detail, "fix": fix})
        if status == "fail":
            results["ready"] = False
        if not args.json:
            if status == "ok":
                ok(f"{name}: {detail}")
            elif status == "warn":
                warn(f"{name}: {detail}" + (f" -> {fix}" if fix else ""))
            else:
                fail(f"{name}: {detail}" + (f" -> {fix}" if fix else ""))

    if not args.json:
        header(f"OpenMultiPhysics Environment Doctor ({sys_name} {machine})")

    # 1. Core toolchains
    if not args.json:
        header("1. Toolchains")
    for name, cmd, required, fix in [
        ("rustc", ["rustc", "--version"], True, "Install Rust via https://rustup.rs"),
        ("cargo", ["cargo", "--version"], True, "Install Rust via https://rustup.rs"),
        ("rustfmt", ["rustfmt", "--version"], False, "rustup component add rustfmt"),
        ("clippy", ["cargo", "clippy", "--version"], False, "rustup component add clippy"),
        ("git", ["git", "--version"], True, "Install Git"),
        ("cmake", ["cmake", "--version"], True, "Install CMake (brew install cmake / apt install cmake)"),
        ("ninja", ["ninja", "--version"], False, "Install Ninja (brew install ninja / apt install ninja-build)"),
        ("clang-format", ["clang-format", "--version"], False, "Optional (required if editing chrono/ C++ sources; upstream uses 19.x)"),
    ]:
        ver = _cmd_version(cmd)
        if ver:
            record(name, "ok", ver)
        else:
            record(name, "fail" if required else "warn", "not found", fix)

    # C++ compiler
    cxx = None
    for cand in ("clang++", "g++", "cl"):
        if shutil.which(cand):
            cxx = _cmd_version([cand, "--version"]) or cand
            break
    if cxx:
        record("C++ compiler", "ok", cxx)
    else:
        record("C++ compiler", "fail", "no C++17 compiler found on PATH", "Install Xcode CLI tools / g++ / VS 2022 C++")

    # 2. Submodules & native libraries
    if not args.json:
        header("2. Submodules & Prebuilt/Local Dependencies")
    for sub in ("chrono", "cantera", "solidcraft"):
        sub_dir = REPO_ROOT / sub
        if sub_dir.is_dir() and any(sub_dir.iterdir()):
            record(f"submodule {sub}/", "ok", "initialized")
        else:
            record(f"submodule {sub}/", "warn", "empty or not initialized", "git submodule update --init --recursive")

    # Chrono
    bc = REPO_ROOT / "build" / "chrono"
    if bc.is_dir():
        stale, reason = chrono_is_stale()
        if stale:
            record("Chrono (build/chrono)", "warn", f"stale ({reason})", "python3 scripts/dev.py build --chrono --bridge")
        else:
            record("Chrono (build/chrono)", "ok", reason)
    else:
        record("Chrono (build/chrono)", "fail", "missing", "scripts/fetch_chrono.sh  (or scripts/build_chrono.sh)")

    # Cantera
    bcan = REPO_ROOT / "build" / "cantera"
    if bcan.is_dir():
        record("Cantera (build/cantera)", "ok", "present")
    else:
        record("Cantera (build/cantera)", "warn", "missing (chemistry/combustion studies disabled)", "scripts/fetch_cantera.sh")

    # OpenCASCADE
    occ = os.environ.get("OMP_OCC_DIR", "")
    if occ and Path(occ).exists():
        record("OpenCASCADE (OMP_OCC_DIR)", "ok", occ)
    else:
        hint = (
            'export OMP_OCC_DIR="$(brew --prefix opencascade)/lib/cmake/opencascade"'
            if sys_name == "Darwin"
            else "Optional for STEP/IGES CAD import; see README.md Building from Source"
        )
        record("OpenCASCADE (OMP_OCC_DIR)", "warn", "not set (optional for STEP/IGES import)", hint)

    # Sparse direct solver backend
    if sys_name == "Darwin" and machine == "arm64":
        record("Sparse direct solver", "ok", "Apple Accelerate (automatic on Apple Silicon)")
    else:
        mkl = os.environ.get("MKLROOT", "")
        if mkl and Path(mkl).exists():
            record("Sparse direct solver (MKLROOT)", "ok", mkl)
        else:
            record("Sparse direct solver (MKLROOT)", "warn", "MKLROOT not set (falls back to Eigen SparseLU)", "Install Intel oneMKL for faster large FEA solves")

    # 3. Build artifacts & staleness
    if not args.json:
        header("3. Build Artifacts & Staleness (release profile)")

    b_stale, b_reason = bridge_is_stale("release")
    record("C++ bridge", "warn" if b_stale else "ok", b_reason, "python3 scripts/dev.py build --bridge" if b_stale else "")

    for bin_name, src_dirs, build_hint in [
        (
            "omp-cli",
            [
                REPO_ROOT / "omp" / "src",
                REPO_ROOT / "omp-core" / "src",
                REPO_ROOT / "omp-demos" / "src",
                REPO_ROOT / "omp-render" / "src",
                REPO_ROOT / "wbm" / "src",
                REPO_ROOT / "cad" / "src",
            ],
            "python3 scripts/dev.py build --omp",
        ),
        (
            "omp",
            [
                REPO_ROOT / "omp" / "src",
                REPO_ROOT / "omp-core" / "src",
                REPO_ROOT / "omp-demos" / "src",
                REPO_ROOT / "omp-render" / "src",
            ],
            "python3 scripts/dev.py build --omp",
        ),
        *[
            (binary, src_dirs, "python3 scripts/dev.py build --gpu")
            for _, binary, src_dirs in _gpu_helper_specs(REPO_ROOT, "release")
        ],
    ]:
        bp = target_root() / "release" / exe_name(bin_name)
        st, reason = binary_is_stale(bp, src_dirs)
        record(f"binary {bin_name}", "warn" if st else "ok", reason, build_hint if st else "")

    # 4. Git contributor setup
    if not args.json:
        header("4. Contributor Git Configuration")
    cp_hooks = run_capture(["git", "config", "--get", "core.hooksPath"])
    hooks_val = cp_hooks.stdout.strip() if cp_hooks.returncode == 0 else ""
    if hooks_val == ".githooks":
        record("git hooks (.githooks)", "ok", "enabled")
    else:
        record("git hooks (.githooks)", "warn", f"not enabled (core.hooksPath={hooks_val or 'unset'})", "python3 scripts/dev.py hooks install")

    cp_name = run_capture(["git", "config", "--get", "user.name"])
    cp_email = run_capture(["git", "config", "--get", "user.email"])
    if cp_name.stdout.strip() and cp_email.stdout.strip():
        record("git identity (DCO)", "ok", f"{cp_name.stdout.strip()} <{cp_email.stdout.strip()}>")
    else:
        record("git identity (DCO)", "warn", "user.name / user.email not configured", "git config user.name ... && git config user.email ...")

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print()
        if results["ready"]:
            info("Core prerequisites look good. Run `python3 scripts/dev.py impact` to see what to check for your changes.")
        else:
            fail("One or more required prerequisites are missing (see [fail] items above).")
    return 0 if results["ready"] else 1


# ---------------------------------------------------------------------------
# Subcommand: setup
# ---------------------------------------------------------------------------

def cmd_setup(args: argparse.Namespace) -> int:
    header("OpenMultiPhysics Contributor Setup")

    if args.submodules:
        rc = run_stream(["git", "submodule", "update", "--init", "--recursive"], dry_run=args.dry_run)
        if rc != 0:
            return rc

    # Fetch Chrono safely (never overwrite local source build without --force)
    bc = REPO_ROOT / "build" / "chrono"
    if bc.is_dir() and not args.force:
        if is_chrono_source_build():
            ok("build/chrono already has a local source build (keeping it; pass --force to replace)")
        else:
            ok("build/chrono already exists (skipping fetch; pass --force to re-fetch)")
    else:
        rc = run_stream(["bash", str(REPO_ROOT / "scripts" / "fetch_chrono.sh")], dry_run=args.dry_run)
        if rc != 0:
            return rc

    # Fetch Cantera safely
    bcan = REPO_ROOT / "build" / "cantera"
    if bcan.is_dir() and not args.force:
        ok("build/cantera already exists (skipping fetch; pass --force to re-fetch)")
    else:
        rc = run_stream(["bash", str(REPO_ROOT / "scripts" / "fetch_cantera.sh")], dry_run=args.dry_run)
        if rc != 0:
            return rc

    if not args.no_hooks:
        rc = run_stream(["git", "config", "core.hooksPath", ".githooks"], dry_run=args.dry_run)
        if rc != 0:
            return rc
        ok("Enabled git hooks (.githooks)")

    if args.build:
        build_args = argparse.Namespace(
            omp=True,
            gpu=True,
            bridge=False,
            chrono=False,
            all=False,
            profile="release",
            dry_run=args.dry_run,
        )
        return cmd_build(build_args)

    print()
    info("Setup complete. Next steps:")
    print("  1. python3 scripts/dev.py doctor")
    print("  2. python3 scripts/dev.py build --all")
    print("  3. target/release/omp-cli scorecard --md")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: build
# ---------------------------------------------------------------------------

def cmd_build(args: argparse.Namespace) -> int:
    profile = args.profile
    profile_flag = ["--release"] if profile == "release" else ["--profile", profile]

    # Default behavior when no specific target flag is provided: smart incremental build
    explicit = any([args.omp, args.gpu, args.bridge, args.chrono, args.all])
    want_chrono = args.chrono
    want_bridge = args.bridge
    want_omp = args.omp or args.all or not explicit
    want_gpu = args.gpu or args.all

    c_stale, c_reason = chrono_is_stale()
    if c_stale and not want_chrono:
        warn(f"Chrono appears stale ({c_reason}). Pass --chrono to rebuild Chrono incrementally first.")

    if want_chrono:
        if not is_chrono_source_build():
            warn("build/chrono is not a local CMake source build; skipping Chrono rebuild.")
        elif not c_stale and not args.dry_run:
            ok("Chrono is already up to date.")
        else:
            rc = run_stream(["cmake", "--build", str(REPO_ROOT / "build" / "chrono"), "-j"], dry_run=args.dry_run)
            if rc != 0:
                return rc
            want_bridge = True  # Always rebuild bridge after Chrono changes

    # Rebuild bridge if explicitly requested or stale when building omp
    b_stale, b_reason = bridge_is_stale(profile)
    if want_bridge or (want_omp and b_stale and find_bridge_dir(profile) is not None):
        bdir = find_bridge_dir(profile)
        if bdir is not None:
            info(f"Rebuilding C++ bridge ({b_reason})")
            rc = run_stream(["cmake", "--build", str(bdir), "--config", "Release"], dry_run=args.dry_run)
            if rc != 0:
                return rc
        elif want_bridge:
            warn("Bridge directory not found yet; running `cargo build` will configure and build it.")

    if want_omp:
        rc = run_stream(["cargo", "build", *profile_flag, "-p", "omp", "--bins"], dry_run=args.dry_run)
        if rc != 0:
            return rc

    if want_gpu:
        for pkg, binary, _ in _gpu_helper_specs(REPO_ROOT, profile):
            if not (REPO_ROOT / pkg / "Cargo.toml").is_file():
                continue
            rc = run_stream(["cargo", "build", *profile_flag, "-p", pkg, "--bin", binary], dry_run=args.dry_run)
            if rc != 0:
                return rc
    elif not explicit:
        # Check if any GPU helper is stale relative to local edits and warn nicely
        stale_helpers = []
        for _, binary, src_dirs in _gpu_helper_specs(REPO_ROOT, profile):
            bp = target_root() / profile / exe_name(binary)
            st, _ = binary_is_stale(bp, src_dirs)
            if st and bp.is_file():
                stale_helpers.append(binary)
        if stale_helpers:
            warn(f"GPU helpers have newer sources ({', '.join(stale_helpers)}). Run `python3 scripts/dev.py build --gpu` to refresh them.")

    return 0


# ---------------------------------------------------------------------------
# Subcommand: impact
# ---------------------------------------------------------------------------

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
# Subcommand: audit (fast static contributor checks)
# ---------------------------------------------------------------------------

def _audit_unregistered_tests() -> list[str]:
    issues: list[str] = []
    for mod in available_test_modules():
        mdir = TESTS_DIR / mod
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

    # 1. Check top-level .rs files are declared as modules in lib.rs
    top_mods = set(re.findall(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z0-9_]+)\s*;", lib_text, re.MULTILINE))
    for f in sorted(ddir.glob("*.rs")):
        if f.stem != "lib" and f.stem not in top_mods:
            issues.append(f"omp-demos/src/{f.name} is not declared in omp-demos/src/lib.rs")

    # 2. Check GROUPS in omp-demos/src/lib.rs lists every domain subfolder's ::ENTRIES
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
        macro_demos = set(re.findall(r"^\s*([A-Za-z0-9_]+)\s*:\s*\"", mod_text, re.MULTILINE))
        registered = explicit_mods | macro_demos | {"mod"}
        for f in sorted(sub.glob("*.rs")):
            if f.name == "mod.rs":
                continue
            # Skip 0-byte empty placeholders
            if f.stat().st_size == 0:
                continue
            if f.stem not in registered:
                issues.append(
                    f"omp-demos/src/{domain}/{f.name} is not registered in omp-demos/src/{domain}/mod.rs"
                )
    return issues


# ---------------------------------------------------------------------------
# A3: Area->Test map validation & ARCHITECTURE.md table sync
# ---------------------------------------------------------------------------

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
    known_mods: set[str] = set()
    if tests_dir.is_dir():
        known_mods = {
            e.name for e in tests_dir.iterdir()
            if e.is_dir() and e.name != "common" and (e / "main.rs").is_file()
        }

    covered_mods: set[str] = set()
    for rule in rules:
        prefix = rule.get("prefix", "")
        target = root / prefix.rstrip("/")
        if not target.exists():
            # Allow uninitialized submodule dirs (e.g. chrono/, solidcraft/)
            first = prefix.split("/", 1)[0]
            if first not in {"chrono", "cantera", "solidcraft"}:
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
# A4: Zero-compile repository path-existence audit
# ---------------------------------------------------------------------------

REPO_TOP_DIRS: frozenset[str] = frozenset({
    ".cargo",
    ".githooks",
    ".github",
    "assets",
    "cad",
    "cantera",
    "chrono",
    "lbm",
    "licenses",
    "mpm",
    "omp",
    "omp-core",
    "omp-demos",
    "omp-fmu",
    "omp-gpu",
    "omp-render",
    "omp-shim",
    "pyomp",
    "scripts",
    "solidcraft",
    "vbd",
    "wbm",
    "web",
})
REPO_SUBMODULES: frozenset[str] = frozenset({"chrono", "cantera", "solidcraft"})
# Paths generated at build/packaging time rather than tracked in git.
GENERATED_OR_PACKAGED_PATHS: frozenset[str] = frozenset({
    "licenses/INVENTORY.txt",
    "licenses/rust",
    "licenses/rust/RUST_CRATES.txt",
    "pyomp/data",
    "pyomp/libs",
    "web/dist",
})
# Upstream third-party attribution logs whose paths refer to upstream repositories.
SKIP_PATH_AUDIT_PREFIXES: tuple[str, ...] = ("licenses/solidcraft/",)

_TOP_ALT = "|".join(re.escape(d) for d in sorted(REPO_TOP_DIRS, key=len, reverse=True))
_REPO_PATH_RE = re.compile(rf"(?<![A-Za-z0-9_./:-])((?:{_TOP_ALT})/[A-Za-z0-9_./<>{{}}*?~+-]+)")
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_PLACEHOLDER_RE = re.compile(r"[<{]|my_|your_|\.\.\.")


_KNOWN_CHILD_DIRS: frozenset[str] = frozenset({
    "src",
    "tests",
    "bridge",
    "examples",
    "workflows",
    "data",
    "shaders",
    "sdk",
    "scripts",
    "licenses",
    "assets",
    "build",
    "dist",
    "libs",
    "bin",
    "lib",
    "include",
})
_TOOLING_TOP_DIRS: frozenset[str] = frozenset({
    "scripts",
    ".githooks",
    ".github",
    ".cargo",
    "licenses",
    "assets",
})


def _looks_like_repo_path(cand: str, repo_root: Path) -> bool:
    """Filter out prose slash-lists (e.g. `omp/omp-fmu/omp-lbm`, `web/wheel/package`)."""
    parts = [p for p in cand.rstrip("/").split("/") if p]
    if len(parts) < 2:
        return False
    top, second = parts[0], parts[1]
    if top not in REPO_TOP_DIRS:
        return False
    # Explicit directory notation (`omp-core/src/mpm/`)
    if cand.endswith("/"):
        return True
    # File with extension in second or final segment (`Cargo.toml`, `omp-render/src/device.rs`, `*.h`)
    last = parts[-1]
    if ("." in second and not second.startswith(".")) or ("." in last and not last.startswith(".")):
        return True
    # Standard child directory (`src`, `tests`, `bridge`, ...) or tooling top-level dir
    if second in _KNOWN_CHILD_DIRS or top in _TOOLING_TOP_DIRS:
        return True
    # Second segment is a real child of `<top>/` in the repo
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
    cp = subprocess.run(
        ["git", "ls-files", "*.md", ".githooks/*", ".github/workflows/*", "scripts/dev.py"],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
    )
    if cp.returncode == 0:
        files = sorted(set(line.strip() for line in cp.stdout.splitlines() if line.strip()))
    else:
        files = []
        for pat in ("*.md", ".githooks/*", ".github/workflows/*", "scripts/dev.py"):
            for p in repo_root.glob(pat):
                if p.is_file():
                    files.append(p.relative_to(repo_root).as_posix())
        files = sorted(set(files))
    return [f for f in files if not f.startswith(SKIP_PATH_AUDIT_PREFIXES)]


def audit_paths(repo_root: Path | None = None, files: list[str] | None = None) -> list[tuple[str, int, str]]:
    """Verify quoted repo paths and relative links in tracked docs, hooks, workflows, and dev.py.

    Returns sorted unique list of (rel_file, line_number, missing_path).
    """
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
                    if not _looks_like_repo_path(cand, root):
                        continue
                    if not _repo_path_exists(cand, root):
                        record(rel_file, lineno, cand)

    missing.sort()
    return missing


# ---------------------------------------------------------------------------
# B0: omp-core module layer rules & upward-reference ratchet
# ---------------------------------------------------------------------------

DEFAULT_LAYERS: list[dict[str, Any]] = [
    {
        "name": "kernel",
        "modules": [
            "units", "expr", "hash", "colormap", "platform", "versions",
            "demo_registry", "layout_flow", "geom2d",
            "comp_types", "exec", "issue", "math", "psd", "result", "scene",
        ],
    },
    {
        "name": "schema",
        "modules": [
            "model", "comp", "comp_def", "params", "typed_params",
            "library", "materials", "migrate", "subassembly", "docs",
        ],
    },
    {
        "name": "numerics",
        "modules": ["pde", "fe", "geom", "sph"],
    },
    {
        "name": "domains",
        "modules": [
            "acoustics", "acoustics1d", "aero", "am", "apps", "audio", "bearing", "biomed",
            "cfd", "chem", "chrono", "circuit", "control", "control_blocks", "daq",
            "delphi_dc", "drivetrain", "electrochem", "fluids", "gas", "gears", "hyd",
            "hydro", "hydroelastic", "impact", "life", "mag", "mhd", "mpm", "optics",
            "pcb", "pcm", "plc", "psychoacoustics", "psychro", "radiation", "refrig",
            "robotics", "sensors", "soft", "tendon", "thermal", "thermal_net", "turbo",
            "usercode", "valvetrain", "vbd", "vehicle", "wbm_link",
        ],
    },
    {
        "name": "engine",
        "modules": [
            "assemble", "cosim", "cosim_energy", "domain_registry", "domain_runtime", "run", "validate", "audit",
            "preflight", "studies", "realtime", "realtime_async",
        ],
    },
    {
        "name": "services",
        "modules": [
            "assimilate", "attest", "cloud", "export", "fmu_export", "fmu_import",
            "gltf_export", "hdf5", "html3d", "io", "mechviz", "opt", "pkg", "post",
            "post3d", "recorder", "report", "result_store", "rom", "scope", "scripts", "stream",
            "thermviz", "topopt", "usd_crate", "usd_import",
        ],
    },
]


def _strip_rust_comments_and_strings(src: str) -> str:
    """Remove // comments, /* */ block comments, and quoted string literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            out.append(" ")
        elif c == '"':
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    break
                i += 1
            out.append('""')
        elif c == "r" and (nxt == '"' or nxt == "#"):
            hashes = 0
            j = i + 1
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                end_tok = '"' + "#" * hashes
                end_pos = src.find(end_tok, j + 1)
                if end_pos == -1:
                    break
                i = end_pos + len(end_tok)
                out.append('""')
            else:
                out.append(c)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _extract_crate_module_refs(code: str) -> list[str]:
    """Return all top-level module names referenced via `crate::<mod>` or `crate::{a, b::c}`."""
    cleaned = _strip_rust_comments_and_strings(code)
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
    """Count upward `crate::<mod>` references across `omp-core/src/`.

    Returns (upward_edge_counts, unassigned_modules).
    """
    src_dir = core_src_dir or (REPO_ROOT / "omp-core" / "src")
    layer_defs = layers if layers is not None else DEFAULT_LAYERS
    assigned: dict[str, tuple[int, str]] = {}
    for lvl, layer in enumerate(layer_defs):
        for mod in layer["modules"]:
            assigned[mod] = (lvl, layer["name"])

    unassigned: set[str] = set()
    lib_rs = src_dir / "lib.rs"
    if lib_rs.is_file():
        lib_clean = _strip_rust_comments_and_strings(lib_rs.read_text(encoding="utf-8", errors="replace"))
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
    """Check omp-core upward references against scripts/layer_baseline.json.

    Returns (errors, warnings, stats).
    """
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

    reduced = 0
    for edge, base_cnt in baseline_refs.items():
        cur_cnt = current_refs.get(edge, 0)
        if cur_cnt < base_cnt:
            reduced += base_cnt - cur_cnt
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
# C4: Zero-compile C ABI consistency check
# ---------------------------------------------------------------------------

def _split_top_level_args(params: str) -> list[str]:
    """Split a C or Rust parameter list on top-level commas (respecting parens/brackets/angles)."""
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
    # If this is a C++ header without extern "C", skip it (e.g. omp_internal.h).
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
        # Find the parameter list matching the final ')'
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
        if not params or params == "void":
            nargs = 0
        else:
            nargs = len(_split_top_level_args(params))
        funcs[name] = nargs
    return funcs


def parse_rust_extern_c_fns(text: str) -> dict[str, int]:
    """Parse `extern \"C\" { fn name(...); }` declarations in a Rust file -> {name: arg_count}."""
    cleaned = _strip_c_comments(text)
    funcs: dict[str, int] = {}
    # Find each `extern "C" { ... }` block with brace balancing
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

    # Also check Cantera bridge definitions (omp_cantera.cpp) against gas/cantera.rs + chem/mod.rs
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
# B6 prep: Rust file-size ratchet (>2500 lines)
# ---------------------------------------------------------------------------

DEFAULT_SIZE_THRESHOLD = 2500


def scan_rust_file_sizes(repo_root: Path | None = None, threshold: int = DEFAULT_SIZE_THRESHOLD) -> dict[str, int]:
    """Return {rel_path: line_count} for tracked workspace .rs files exceeding `threshold` lines."""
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
    """Compare Rust files > threshold against scripts/size_baseline.json."""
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
# E2 prep: Ignored / quarantined test audit
# ---------------------------------------------------------------------------

_IGNORE_ATTR_RE = re.compile(r'^\s*#\[ignore(?:\s*=\s*"([^"]*)")?\s*\]')
_FN_DEF_RE = re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def scan_ignored_tests(repo_root: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Scan workspace Rust tests for `#[ignore]` attributes.

    Categorizes entries into `missing_reason`, `opt_in_suite` (perturbation), and `quarantined`.
    """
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
# C6: unsafe allow-list & // SAFETY: ratchet (omp-core/src & omp/src)
# ---------------------------------------------------------------------------

DEFAULT_UNSAFE_ALLOWLIST: dict[str, str] = {
    # FFI / dynlib
    "omp-core/src/chrono.rs": "ffi",
    "omp-core/src/bearing/law.rs": "ffi",
    "omp-core/src/chem/mod.rs": "ffi",
    "omp-core/src/gas/cantera.rs": "ffi",
    "omp-core/src/fmu_import.rs": "ffi",
    "omp-core/src/opt/onnx_npu.rs": "ffi",
    "omp-core/src/pde/accel.rs": "ffi",
    "omp-core/src/usercode/native.rs": "ffi",
    "omp-core/src/usercode/sdk/guest-rust/src/lib.rs": "ffi",
    # GPU / IPC / graphics
    "omp-core/src/cfd/helper.rs": "gpu_ipc",
    "omp-core/src/pde/gpu/mod.rs": "gpu_ipc",
    "omp/src/app/view3d.rs": "gpu_ipc",
    "omp/src/app/view3d_gpu.rs": "gpu_ipc",
    # OS / platform / process
    "omp-core/src/platform.rs": "os_platform",
    "omp-core/src/preflight.rs": "os_platform",
    "omp-core/src/versions.rs": "os_platform",
    "omp-core/src/run.rs": "os_platform",
    "omp-core/src/exec.rs": "os_platform",
    "omp/src/app/mod.rs": "os_platform",
    "omp/src/entrypoints/mcp.rs": "os_platform",
    "omp/src/entrypoints/stream.rs": "os_platform",
    "omp/src/mcp/acp.rs": "os_platform",
    # Audited perf / concurrency
    "omp-core/src/gas/nozzle_fv/solver.rs": "perf_concurrency",
    "omp-core/src/realtime/async_rt.rs": "perf_concurrency",
    # Temporary cancel-ptr callers
    "omp-core/src/chem/reactor.rs": "temp_cancel_ptr",
    "omp-core/src/fe/mod.rs": "temp_cancel_ptr",
}

_UNSAFE_ITEM_RE = re.compile(r"\bunsafe\b(?=\s*(?:\{|impl\b|fn\b|extern\b|trait\b))")
_SAFETY_COMMENT_RE = re.compile(r"//\s*SAFETY:", re.IGNORECASE)
_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")


def _strip_rust_keep_lines(src: str) -> str:
    """Replace Rust comments, char literals, and string literals with spaces while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and nxt == "*":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
        elif c == "'":
            # Char literal (avoid lifetimes like 'a / 'static): '\x' or 'c'
            if nxt == "\\":
                j = i + 2
                while j < n and src[j] != "'" and src[j] != "\n" and j - i < 12:
                    j += 1
                if j < n and src[j] == "'":
                    out.append(" " * (j - i + 1))
                    i = j + 1
                    continue
            elif i + 2 < n and src[i + 2] == "'" and nxt != "\n":
                out.append("   ")
                i += 3
                continue
            out.append(c)
            i += 1
        elif c == '"':
            out.append(" ")
            i += 1
            while i < n:
                if src[i] == "\\":
                    out.append("  ")
                    i += 2
                    continue
                if src[i] == '"':
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
        elif c == "r" and (nxt == '"' or nxt == "#"):
            hashes = 0
            j = i + 1
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                end_tok = '"' + "#" * hashes
                end_pos = src.find(end_tok, j + 1)
                if end_pos == -1:
                    end_pos = n
                seg = src[i : end_pos + len(end_tok)]
                out.append("".join("\n" if ch == "\n" else " " for ch in seg))
                i = end_pos + len(end_tok)
            else:
                out.append(c)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _cfg_test_line_mask(cleaned: str) -> list[bool]:
    """Return a boolean mask marking lines belonging to `#[cfg(test)]` items/modules."""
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


def scan_unsafe_usage(repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Scan `omp-core/src/` and `omp/src/` (excluding `#[cfg(test)]`) for `unsafe` usage and `// SAFETY:` comments."""
    root = repo_root or REPO_ROOT
    found: dict[str, dict[str, Any]] = {}
    for sub in (root / "omp-core" / "src", root / "omp" / "src"):
        if not sub.is_dir():
            continue
        for rs in sorted(sub.rglob("*.rs")):
            rel = rs.relative_to(root).as_posix()
            raw = rs.read_text(encoding="utf-8", errors="replace")
            raw_lines = raw.splitlines()
            cleaned = _strip_rust_keep_lines(raw)
            clean_lines = cleaned.splitlines()
            test_mask = _cfg_test_line_mask(cleaned)

            total = 0
            missing_lines: list[int] = []
            for idx, cl in enumerate(clean_lines):
                if test_mask[idx]:
                    continue
                for m in _UNSAFE_ITEM_RE.finditer(cl):
                    after = cl[m.end() :].lstrip()
                    # Skip function-pointer type signatures (e.g. `type F = unsafe extern "C" fn(...)`)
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
        rel: {"total": info["total"], "missing_safety": info["missing_safety"]}
        for rel, info in sorted(scanned.items())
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
    """Enforce the `unsafe` module allow-list and `// SAFETY:` comment ratchet."""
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
    for rel, info in sorted(current.items()):
        if rel not in allowlist:
            errors.append(
                f"unlisted file uses `unsafe` ({info['total']} occurrence(s)): {rel} "
                "(add to allow-list only after audit or refactor to safe code)"
            )
            continue
        base_missing = int(baseline_files.get(rel, {}).get("missing_safety", 0))
        cur_missing = int(info["missing_safety"])
        if cur_missing > base_missing:
            sample = ", ".join(str(ln) for ln in info["missing_lines"][:8])
            errors.append(
                f"{rel}: missing `// SAFETY:` comments grew {base_missing} -> {cur_missing} "
                f"(lines: {sample})"
            )

    reduced = 0
    for rel, binfo in baseline_files.items():
        base_missing = int(binfo.get("missing_safety", 0))
        cur_missing = int(current.get(rel, {}).get("missing_safety", 0))
        if cur_missing < base_missing:
            reduced += base_missing - cur_missing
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
# E1: Test-tier resolution from scripts/test_tiers.json
# ---------------------------------------------------------------------------

VALID_TEST_TIERS: tuple[str, ...] = ("fast", "model", "slow", "gpu", "helper")


def load_test_tiers(path: Path | None = None) -> dict[str, Any]:
    tpath = path or TEST_TIERS_PATH
    if not tpath.is_file():
        raise FileNotFoundError(f"test tier manifest not found: {tpath}")
    return json.loads(tpath.read_text(encoding="utf-8"))


def resolve_tier_plan(
    tier: str,
    modules: list[str] | None = None,
    tiers_data: dict[str, Any] | None = None,
    include_ignored: bool = False,
) -> dict[str, Any]:
    """Resolve `cargo test` commands and environment overrides for a test tier.

    Returns dict with keys: `tier`, `env`, `default_timeout_s`, `commands` (list of
    `{"module": str, "cmd": list[str], "test_count": int, "ignored": bool}`),
    `skipped_ignored_count`, `total_tests`.
    """
    if tier not in VALID_TEST_TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {', '.join(VALID_TEST_TIERS)}")
    data = tiers_data if tiers_data is not None else load_test_tiers()
    tier_meta = data.get("tiers", {}).get(tier, {})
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

    return {
        "tier": tier,
        "env": tier_env,
        "default_timeout_s": default_timeout_s,
        "commands": commands,
        "skipped_ignored_count": skipped_ignored,
        "total_tests": total_tests,
    }


def _audit_commits(base: str | None) -> tuple[list[str], int]:
    issues: list[str] = []
    if base:
        rev_range = f"{base}..HEAD"
    else:
        # Try upstream tracking branch; fall back to HEAD~1..HEAD if available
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
    cp = run_capture(["git", "diff", "--cached", "--name-only"])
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


def cmd_audit(args: argparse.Namespace) -> int:
    # Handle baseline write requests directly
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
    )
    run_all = not any(selectors)
    verbose = getattr(args, "verbose", False)

    header("OpenMultiPhysics Contributor Audit")
    errors: list[str] = []
    warnings: list[str] = []

    if run_all:
        # 1. Test registration
        t_issues = _audit_unregistered_tests()
        if t_issues:
            for i in t_issues:
                fail(i)
            errors.extend(t_issues)
        else:
            ok(f"All integration test files across {len(available_test_modules())} modules are registered in main.rs")

        # 2. Demo registration
        d_issues = _audit_unregistered_demos()
        if d_issues:
            for i in d_issues:
                fail(i)
            errors.extend(d_issues)
        else:
            ok("All demo files in omp-demos/src/<domain>/ are registered in <domain>/mod.rs and GROUPS")

        # 3. Staged gitignored files
        g_issues = _audit_gitignored_staged()
        if g_issues:
            for i in g_issues:
                fail(i)
            errors.extend(g_issues)
        else:
            ok("No gitignored files staged")

        # 4. Commits (DCO + Conventional Commits)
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

        # 5. Dependency hygiene reminder
        dep_warns = _audit_dependency_diff(args.base)
        for w in dep_warns:
            warn(w)
        warnings.extend(dep_warns)

    # 6. A3: Area->Test map & ARCHITECTURE.md table sync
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

    # 7. A4: Repository path-existence audit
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

    # 8. B0: omp-core module layer ratchet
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

    # 9. C4: C ABI consistency check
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

    # 10. B6 prep: Rust file-size ratchet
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

    # 11. E2 prep: Ignored / quarantined test audit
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

    # 12. C6: unsafe allow-list & // SAFETY: ratchet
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
# Subcommand: docs (A3: sync generated tables in ARCHITECTURE.md)
# ---------------------------------------------------------------------------

def cmd_docs(args: argparse.Namespace) -> int:
    area_map = load_area_test_map()
    table = generate_architecture_table(area_map)
    if args.print_table:
        print(f"{AREA_MAP_BEGIN_MARKER}\n{table}\n{AREA_MAP_END_MARKER}")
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

    if args.write:
        if status == "unchanged":
            ok("ARCHITECTURE.md is already up to date (unchanged).")
        else:
            assert updated is not None
            ARCHITECTURE_MD.write_text(updated, encoding="utf-8")
            ok("Updated ARCHITECTURE.md area->test table from scripts/area_test_map.json.")
        return 0

    # Default / --check
    if status == "unchanged":
        ok("ARCHITECTURE.md area->test table is in sync with scripts/area_test_map.json.")
        return 0
    fail("ARCHITECTURE.md area->test table is out of sync (run `python3 scripts/dev.py docs --write`).")
    return 1


# ---------------------------------------------------------------------------
# Subcommand: clean (E5: safe stale Cargo target/ pruning via artifact list)
# ---------------------------------------------------------------------------

_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_CLASSIC_UNIT_RE = re.compile(r"^.+-([0-9a-f]{16})$")


def _extract_unit_dir(artifact_path: str, build_dir: Path) -> Path | None:
    """Resolve a path reported by `cargo --message-format=json` to its unit dir under `build_dir`."""
    try:
        p = Path(artifact_path).resolve()
        rel = p.relative_to(build_dir.resolve())
    except (ValueError, OSError):
        return None
    parts = rel.parts
    if not parts:
        return None
    # Classic layout: build/<pkg>-<hex16>/...
    if _CLASSIC_UNIT_RE.match(parts[0]):
        return build_dir / parts[0]
    # Modern layout (Cargo build-dir): build/<pkg>/<hex16>/...
    if len(parts) >= 2 and _HEX16_RE.match(parts[1]):
        return build_dir / parts[0] / parts[1]
    return None


def collect_live_units_from_json_lines(lines: list[str], build_dir: Path) -> set[Path]:
    """Parse `cargo --message-format=json` output lines and return live unit directories under `build_dir`."""
    live: set[Path] = set()
    for line in lines:
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        reason = msg.get("reason")
        candidates: list[str] = []
        if reason == "compiler-artifact":
            candidates.extend(msg.get("filenames") or [])
            exe = msg.get("executable")
            if isinstance(exe, str):
                candidates.append(exe)
        elif reason == "build-script-executed":
            out_dir = msg.get("out_dir")
            if isinstance(out_dir, str):
                candidates.append(out_dir)
        for cand in candidates:
            unit = _extract_unit_dir(cand, build_dir)
            if unit is not None:
                live.add(unit.resolve())
    return live


def enumerate_build_units(build_dir: Path) -> list[Path]:
    """List all Cargo unit directories under `<target>/<profile>/build/` (classic and modern layouts)."""
    units: list[Path] = []
    if not build_dir.is_dir():
        return units
    for entry in sorted(build_dir.iterdir()):
        if not entry.is_dir():
            continue
        if _CLASSIC_UNIT_RE.match(entry.name):
            units.append(entry.resolve())
            continue
        for sub in sorted(entry.iterdir()):
            if sub.is_dir() and _HEX16_RE.match(sub.name):
                units.append(sub.resolve())
    return units


def dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    for dirpath, _, filenames in os.walk(path):
        for fn in filenames:
            try:
                total += (Path(dirpath) / fn).stat().st_size
            except OSError:
                pass
    return total


def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{n} B"


def plan_stale_cleanup(
    target_dir: Path,
    profile: str,
    live_units: set[Path],
    drop_debug: bool = False,
) -> dict[str, Any]:
    """Compute live vs stale unit directories under `<target_dir>/<profile>/build/` (never by date)."""
    build_dir = target_dir / profile / "build"
    all_units = enumerate_build_units(build_dir)
    live_resolved = {u.resolve() for u in live_units}

    # Belt-and-suspenders protection: keep any bridge CMakeCache unit if no live unit owns one
    live_has_bridge = any((u / "out" / "bridge" / "CMakeCache.txt").is_file() for u in live_resolved)
    bridge_protected: list[Path] = []

    live_found: list[Path] = []
    stale_found: list[Path] = []
    for unit in all_units:
        if unit in live_resolved:
            live_found.append(unit)
        elif not live_has_bridge and (unit / "out" / "bridge" / "CMakeCache.txt").is_file():
            live_found.append(unit)
            bridge_protected.append(unit)
        else:
            stale_found.append(unit)

    live_bytes = sum(dir_size_bytes(u) for u in live_found)
    stale_bytes = sum(dir_size_bytes(u) for u in stale_found)

    debug_dir = target_dir / "debug"
    debug_bytes = dir_size_bytes(debug_dir) if (drop_debug and debug_dir.is_dir()) else 0

    return {
        "build_dir": build_dir,
        "live": live_found,
        "stale": stale_found,
        "live_bytes": live_bytes,
        "stale_bytes": stale_bytes,
        "bridge_protected": bridge_protected,
        "debug_dir": debug_dir if (drop_debug and debug_dir.is_dir()) else None,
        "debug_bytes": debug_bytes,
    }


def _default_clean_invocations(target_dir: Path, profile: str, include_all_bins: bool) -> list[list[str]]:
    prof_flag = ["--release"] if profile == "release" else ["--profile", profile]
    invocations: list[list[str]] = [
        ["cargo", "build", *prof_flag, "-p", "omp", "--bin", "omp-cli", "--message-format=json"],
    ]
    prof_dir = target_dir / profile
    optional_bins: list[tuple[str, str]] = [("omp", "omp")]
    for pkg, binary, _ in _gpu_helper_specs(REPO_ROOT, profile):
        if (REPO_ROOT / pkg / "Cargo.toml").is_file():
            optional_bins.append((pkg, binary))
    for pkg, binary in optional_bins:
        if include_all_bins or (prof_dir / exe_name(binary)).is_file():
            invocations.append(
                ["cargo", "build", *prof_flag, "-p", pkg, "--bin", binary, "--message-format=json"]
            )
    return invocations


def cmd_clean(args: argparse.Namespace) -> int:
    if not args.stale:
        fail("Pass `--stale` to analyze or prune stale Cargo units (dry-run by default; `--apply` deletes).")
        return 1

    troot = target_root()
    profile = args.profile
    build_dir = troot / profile / "build"
    if not build_dir.is_dir():
        ok(f"Nothing to clean: {build_dir} does not exist.")
        return 0

    header(f"Stale Cargo Artifact Clean ({profile}, {'APPLY' if args.apply else 'dry-run'})")

    live_units: set[Path] = set()
    if args.from_json:
        for jp in args.from_json:
            p = Path(jp)
            if not p.is_file():
                fail(f"JSON message file not found: {jp}")
                return 1
            live_units.update(collect_live_units_from_json_lines(p.read_text(encoding="utf-8").splitlines(), build_dir))
    else:
        invocations = _default_clean_invocations(troot, profile, args.include_all_bins)
        for cmd in invocations:
            info(f"Querying live units: {' '.join(cmd)}")
            cp = run_capture(cmd)
            if cp.returncode != 0:
                fail(f"Cargo query failed (exit {cp.returncode}); aborting without deleting anything.")
                if cp.stderr.strip():
                    print(cp.stderr.strip().splitlines()[-1])
                return cp.returncode
            live_units.update(collect_live_units_from_json_lines(cp.stdout.splitlines(), build_dir))

    if not live_units:
        fail("Cargo reported 0 live units; refusing to prune anything for safety.")
        return 1

    plan = plan_stale_cleanup(troot, profile, live_units, drop_debug=args.drop_debug)
    if plan["bridge_protected"]:
        warn(f"Protected {len(plan['bridge_protected'])} C++ bridge build dir(s) not listed in queried invocations.")

    ok(f"Live units kept:   {len(plan['live'])} ({_fmt_bytes(plan['live_bytes'])})")
    ok(f"Stale units found: {len(plan['stale'])} ({_fmt_bytes(plan['stale_bytes'])})")
    if plan["debug_dir"] is not None:
        ok(f"target/debug:      {_fmt_bytes(plan['debug_bytes'])}")
    elif (troot / "debug").is_dir():
        warn("target/debug exists (pass --drop-debug to include it).")

    # Summarize top stale crates by size
    by_crate: dict[str, tuple[int, int]] = {}
    for u in plan["stale"]:
        rel = u.relative_to(build_dir.resolve())
        crate_name = rel.parts[0]
        cnt, sz = by_crate.get(crate_name, (0, 0))
        by_crate[crate_name] = (cnt + 1, sz + dir_size_bytes(u))
    if by_crate:
        print("\n  Top stale crates by size:")
        for cname, (cnt, sz) in sorted(by_crate.items(), key=lambda kv: kv[1][1], reverse=True)[:10]:
            print(f"    {cname:<30} {cnt:4d} unit(s)  {_fmt_bytes(sz)}")

    total_reclaim = plan["stale_bytes"] + plan["debug_bytes"]
    if not args.apply:
        print()
        info(f"[dry-run] Would reclaim {_fmt_bytes(total_reclaim)}. Re-run with `--stale --apply` to delete.")
        return 0

    removed = 0
    for u in plan["stale"]:
        shutil.rmtree(u)
        removed += 1
    # Prune empty parent crate directories left behind in modern layout
    for entry in sorted(build_dir.iterdir()):
        if entry.is_dir() and not any(entry.iterdir()):
            entry.rmdir()
    if plan["debug_dir"] is not None:
        shutil.rmtree(plan["debug_dir"])

    ok(f"Deleted {removed} stale unit(s) and reclaimed {_fmt_bytes(total_reclaim)}.")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: check (pre-PR verification)
# ---------------------------------------------------------------------------

def cmd_check(args: argparse.Namespace) -> int:
    header("OpenMultiPhysics Pre-PR Verification")
    files = get_changed_files(args.base)
    imp = compute_impact(files)
    overall_rc = 0

    # 1. Static audit
    if not args.no_audit:
        audit_ns = argparse.Namespace(
            base=args.base,
            skip_commits=False,
            soft_commits=True,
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
        rc = cmd_audit(audit_ns)
        if rc != 0:
            overall_rc = 1

    # 2. Optional rebuild
    if args.build and imp["rebuilds"]:
        header("Building Affected Targets")
        build_ns = argparse.Namespace(
            omp="omp" in imp["rebuilds"],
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

    # 3. Affected integration tests (optionally filtered by E1 tier)
    if not args.no_test and not args.quick:
        tier = getattr(args, "tier", None)
        mods = imp["test_modules"]
        if tier:
            header(f"Integration Tests (tier: {tier})")
            target_mods: list[str] | None
            if args.all_tests or not mods:
                target_mods = None
                if not args.all_tests and not mods:
                    info(f"No affected test modules in diff; selecting all modules with `{tier}` tests.")
            else:
                target_mods = mods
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
            if not plan["commands"]:
                ok(f"No matching `{tier}` tests for selected modules.")
            else:
                ok(
                    f"Resolved {plan['total_tests']} `{tier}` test(s) across "
                    f"{len(plan['commands'])} cargo invocation(s)"
                )
                per_mod_timeout = max(args.timeout, plan["default_timeout_s"])
                for entry in plan["commands"]:
                    rc = run_stream(
                        entry["cmd"],
                        timeout=per_mod_timeout,
                        dry_run=args.dry_run,
                        env_overrides=plan["env"] or None,
                    )
                    if rc != 0:
                        overall_rc = 1
        else:
            header("Affected Integration Tests")
            if args.all_tests:
                rc = run_stream(
                    ["cargo", "test", "--release", "-p", "omp"],
                    timeout=max(args.timeout, 1200),
                    dry_run=args.dry_run,
                )
                if rc != 0:
                    overall_rc = 1
            elif mods:
                cmd = ["cargo", "test", "--release", "-p", "omp"]
                for m in mods:
                    cmd.extend(["--test", m])
                rc = run_stream(cmd, timeout=max(args.timeout * len(mods), 600), dry_run=args.dry_run)
                if rc != 0:
                    overall_rc = 1
            else:
                ok("No affected omp integration test modules for current diff.")

    # 4. Scorecard verification
    if not args.no_scorecard:
        header("Open V&V Scorecard")
        cli = omp_cli_path("release")
        if not cli.is_file() and not args.dry_run:
            warn(f"{cli} not built; run `python3 scripts/dev.py build --omp` first.")
        else:
            domains = ["ALL"] if args.scorecard_all else (imp["scorecard_domains"] or ["ALL"])
            if domains == ["ALL"]:
                rc = run_stream(
                    [str(cli), "scorecard", "--md", "--timeout", str(args.timeout)],
                    timeout=args.timeout + 60,
                    dry_run=args.dry_run,
                )
                if rc != 0:
                    overall_rc = 1
            else:
                for dom in domains:
                    rc = run_stream(
                        [str(cli), "scorecard", "--domain", dom, "--md", "--timeout", str(args.timeout)],
                        timeout=args.timeout + 30,
                        dry_run=args.dry_run,
                    )
                    if rc != 0:
                        overall_rc = 1

    print()
    if overall_rc == 0:
        ok("All selected verification checks passed.")
    else:
        fail("One or more verification checks failed.")
    return overall_rc


# ---------------------------------------------------------------------------
# Subcommand: baseline (save & diff physics results)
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
                    f"  {C.BOLD}{d.name}{C.RESET}  "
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
            rc = run_stream(diff_cmd, timeout=args.timeout, dry_run=args.dry_run)
            if rc != 0:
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


# ---------------------------------------------------------------------------
# Subcommand: new (scaffolders for tests, demos, components)
# ---------------------------------------------------------------------------

IDENT_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _scaffold_test(args: argparse.Namespace) -> int:
    mod = args.module
    name = args.name
    valid_mods = available_test_modules()
    if mod not in valid_mods:
        fail(f"unknown test module {mod!r}. Available modules:\n  " + ", ".join(valid_mods))
        return 1
    if not IDENT_RE.match(name):
        fail(f"test name {name!r} must be snake_case (^[a-z][a-z0-9_]*$)")
        return 1

    target = TESTS_DIR / mod / f"{name}.rs"
    main_rs = TESTS_DIR / mod / "main.rs"
    if target.exists():
        fail(f"file already exists: {target.relative_to(REPO_ROOT)}")
        return 1

    desc = args.desc or f"Analytic verification of {name.replace('_', ' ')}."
    if args.demo:
        body = f"""    let r = run(&demo_id("{args.demo}"), 0);
    // Replace with the component name and output channel being verified:
    // let val = last(&r, "Component", "channel");
    let _ = r;
    let simulated: f64 = 0.0;
    let exact: f64 = 0.0;
    let tol: f64 = 1e-3; // justify tolerance from time-step / discretization error
    assert!(
        (simulated - exact).abs() <= tol,
        "{name}: got {{simulated}}, expected {{exact}} (tol {{tol}})"
    );"""
    else:
        body = f"""    // Build a minimal model from library components using `B`:
    let mut bld = B::new("{name}", "{desc}");
    // Example:
    // let c1 = bld.add("el_resistor", "R1", 100.0, 100.0, &[("r", n(1000.0))]);
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1.0;
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-2;
    let _ = p;

    // Compare simulated output against the closed-form analytic / conservation reference:
    let simulated: f64 = 0.0;
    let exact: f64 = 0.0;
    let tol: f64 = 1e-3; // justify tolerance from time-step / discretization error
    assert!(
        (simulated - exact).abs() <= tol,
        "{name}: got {{simulated}}, expected {{exact}} (tol {{tol}})"
    );"""

    content = f"""//! {desc}
//!
//! Reference: <Author (Year), Title / Textbook / Open Standard — add citation and governing equation>.

use crate::common::*;

#[test]
fn {name}() {{
{body}
}}
"""

    if args.dry_run:
        info(f"[dry-run] Would create {target.relative_to(REPO_ROOT)} and register `mod {name};` in {main_rs.relative_to(REPO_ROOT)}")
        print(content)
        return 0

    target.write_text(content, encoding="utf-8")

    # Insert `mod <name>;` alphabetically into main.rs
    lines = main_rs.read_text(encoding="utf-8").splitlines()
    mod_line = f"mod {name};"
    if mod_line not in lines:
        mod_indices = [i for i, l in enumerate(lines) if re.match(r"^mod\s+[a-z0-9_]+;\s*$", l) and l.strip() != "mod common;"]
        inserted = False
        for idx in mod_indices:
            if lines[idx].strip() > mod_line:
                lines.insert(idx, mod_line)
                inserted = True
                break
        if not inserted:
            if mod_indices:
                lines.insert(mod_indices[-1] + 1, mod_line)
            else:
                lines.append(mod_line)
        main_rs.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ok(f"Created {target.relative_to(REPO_ROOT)}")
    ok(f"Registered `{mod_line}` in {main_rs.relative_to(REPO_ROOT)}")
    print(f"\n  Run this test with:\n    cargo test --release -p omp --test {mod} -- {name}")
    return 0


_DEMO_TOPIC_TO_DOMAIN: list[tuple[str, str]] = [
    ("wbm", "wbm"),
    ("acoustic", "acoustics"),
    ("sound", "acoustics"),
    ("cfd", "cfd"),
    ("fluid", "cfd"),
    ("chem", "chem"),
    ("combust", "chem"),
    ("electro", "circuit"),
    ("circuit", "circuit"),
    ("power", "circuit"),
    ("drive", "circuit"),
    ("pcb", "pcb"),
    ("contact", "contact"),
    ("control", "control"),
    ("plc", "control"),
    ("fea", "fea"),
    ("modal", "fea"),
    ("beam", "fea"),
    ("shell", "fea"),
    ("buckl", "fea"),
    ("gas", "gas"),
    ("hydraul", "hydraulics"),
    ("life", "life"),
    ("fatigue", "life"),
    ("magnet", "magnetics"),
    ("manufactur", "manufacturing"),
    ("additive", "manufacturing"),
    ("topopt", "topopt"),
    ("topology", "topopt"),
    ("opt", "opt"),
    ("rom", "opt"),
    ("refrig", "refrig"),
    ("robot", "robotics"),
    ("heat", "thermal"),
    ("thermal", "thermal"),
    ("vehicle", "vehicle"),
    ("vertical", "verticals"),
    ("mechan", "mechanics"),
]


def _available_demo_domains(demos_dir: Path | None = None) -> list[str]:
    ddir = demos_dir or DEMOS_DIR
    if not ddir.is_dir():
        return []
    return sorted(
        d.name for d in ddir.iterdir()
        if d.is_dir() and d.name != "expected" and (d / "mod.rs").is_file()
    )


def _infer_demo_domain(topic: str, available: list[str]) -> str:
    low = topic.lower()
    for kw, dom in _DEMO_TOPIC_TO_DOMAIN:
        if kw in low and (not available or dom in available):
            return dom
    return "mechanics"


def _scaffold_demo(args: argparse.Namespace) -> int:
    demo_id = args.id
    if not IDENT_RE.match(demo_id):
        fail(f"demo id {demo_id!r} must be snake_case (^[a-z][a-z0-9_]*$)")
        return 1

    available_domains = _available_demo_domains()
    topic = args.topic
    domain = getattr(args, "domain", None) or _infer_demo_domain(topic, available_domains)
    if available_domains and domain not in available_domains:
        fail(f"unknown demo domain {domain!r}. Available domains:\n  " + ", ".join(available_domains))
        return 1

    domain_dir = DEMOS_DIR / domain
    target = domain_dir / f"{demo_id}.rs"
    if target.exists():
        fail(f"file already exists: {target.relative_to(REPO_ROOT)}")
        return 1

    title = args.title or demo_id.replace("_", " ").capitalize()
    dim = args.dim
    complexity = args.complexity

    content = f"""use crate::prelude::*;

/// {title}.
///
/// Analytic / physical check: <state exact formula or expected reference value and tolerance>.
/// Reference: <Author (Year), Title — open literature citation>.
pub fn build() -> Project {{
    let mut b = B::new(
        "{title}",
        "{title}. Analytic check: <expected value and governing equation>.",
    );

    // Lay out components left-to-right (sources -> plant -> loads/sinks) to avoid overlapping lines.
    // let src = b.add("...", "Source", 80.0, 120.0, &[...]);
    // let load = b.add("...", "Load", 300.0, 120.0, &[...]);
    // b.con(src, "out", load, "in");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.0;
    s.dt = 1e-3;
    s.out_dt = 1e-2;
    b.p
}}
"""

    cx_suffix = "" if complexity == "Intermediate" else f", {complexity}"
    reg_line = f'    {demo_id}: "{dim}", "{topic}", "{title}", ""{cx_suffix};'
    mod_rs = domain_dir / "mod.rs"
    mod_rel = f"omp-demos/src/{domain}/mod.rs"

    if args.dry_run:
        info(f"[dry-run] Would create omp-demos/src/{domain}/{demo_id}.rs")
        print(f"  Registration line for {mod_rel}:\n  {reg_line}")
        return 0

    domain_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    ok(f"Created {target.relative_to(REPO_ROOT)}")

    if args.register:
        text = mod_rs.read_text(encoding="utf-8")
        m_start = re.search(r"crate::demo_group!\s*\{", text)
        m_close = re.search(r"\n\}", text[m_start.end() :]) if m_start else None
        if m_start and m_close:
            insert_at = m_start.end() + m_close.start()
            updated = text[:insert_at] + f"\n{reg_line}" + text[insert_at:]
            mod_rs.write_text(updated, encoding="utf-8")
            ok(f"Registered `{demo_id}` in {mod_rel}")
        else:
            warn(f"Could not find `crate::demo_group! {{ ... }}` block in {mod_rel}; add this line manually:")
            print(f"  {reg_line}")
    else:
        print(f"\n  Add this line inside `crate::demo_group! {{ ... }}` in {mod_rel} (or re-run with --register):\n  {reg_line}")

    print(f"\n  Verify after building:\n    target/release/omp-cli check {demo_id}\n    target/release/omp-cli run {demo_id}")
    return 0


DOMAIN_LOCATIONS: dict[str, dict[str, str]] = {
    "thermal": {"solver": "omp-core/src/thermal/ (net.rs, ...)", "test_mod": "thermal", "cat": "Cat::Thermal", "prefix": "th_"},
    "circuit": {"solver": "omp-core/src/circuit/ (engine.rs, link.rs)", "test_mod": "circuit", "cat": "Cat::Electric", "prefix": "el_"},
    "magnetics": {"solver": "omp-core/src/mag/", "test_mod": "magnetics", "cat": "Cat::Magnetic", "prefix": "mag_"},
    "gas": {"solver": "omp-core/src/gas/ (net.rs, link.rs)", "test_mod": "gas", "cat": "Cat::Gas", "prefix": "gas_"},
    "hydraulics": {"solver": "omp-core/src/hyd/ (net.rs, link.rs)", "test_mod": "hydraulics", "cat": "Cat::Hydraulics", "prefix": "hyd_"},
    "refrig": {"solver": "omp-core/src/refrig/", "test_mod": "refrig", "cat": "Cat::Refrigeration", "prefix": "ref_"},
    "cfd": {"solver": "omp-core/src/cfd/ + lbm/src/", "test_mod": "cfd", "cat": "Cat::Cfd", "prefix": "cfd_"},
    "mechanics": {"solver": "omp-core/src/assemble/ + omp/bridge/omp_chrono.cpp", "test_mod": "mechanics", "cat": "Cat::Rigid / Cat::Connection", "prefix": ""},
    "fea": {"solver": "omp-core/src/fe/ + omp-core/src/pde/solid/", "test_mod": "fea", "cat": "Cat::Flexible", "prefix": "fe_"},
    "acoustics": {"solver": "omp-core/src/wbm/ + omp-core/src/acoustics1d/", "test_mod": "acoustics", "cat": "Cat::Analysis", "prefix": "wbm_"},
    "control": {"solver": "omp-core/src/control/ (mod.rs, blocks.rs)", "test_mod": "control", "cat": "Cat::Analysis", "prefix": "ctl_"},
    "valvetrain": {"solver": "omp-core/src/valvetrain/", "test_mod": "valvetrain", "cat": "Cat::Valvetrain", "prefix": "vt_"},
}


def _scaffold_component(args: argparse.Namespace) -> int:
    kind = args.kind
    domain = args.domain
    if not IDENT_RE.match(kind):
        fail(f"component kind {kind!r} must be snake_case (^[a-z][a-z0-9_]*$)")
        return 1
    meta = DOMAIN_LOCATIONS.get(domain, {"solver": "omp-core/src/<domain>/", "test_mod": "core", "cat": "Cat::Analysis", "prefix": ""})

    header(f"New Component Checklist: `{kind}` (domain: {domain})")
    print(f"""  1. Component definition & interfaces:
       omp-core/src/library.rs
       Add a `CompDef` entry with `kind: "{kind}"`, `cat: {meta["cat"]}`,
       interfaces (ports + domains), default parameters with units & `.help(...)`,
       and clear description citing the governing equation.

  2. In-app attribute documentation (if any parameter needs extra help):
       omp-core/src/docs.rs  (`specific("{kind}", "<param>")`)

  3. Model validation rules (port requirements, parameter bounds, study compatibility):
       omp-core/src/validate.rs

  4. Assembly & physics solver implementation:
       {meta["solver"]}
       + omp-core/src/assemble/ / omp-core/src/cosim.rs / omp-core/src/run.rs (if cross-domain coupled)

  5. Result channels & units:
       Expose physically named channels with SI units; check conservation in omp-core/src/audit.rs.

  6. Icon & visual styling (optional, falls back to category icon):
       omp/src/app/icons/  (generate/preview with `scripts/icon_gallery.sh`)

  7. Example model & analytic verification test:
       python3 scripts/dev.py new demo {kind}_example --topic "{domain.capitalize()}"
       python3 scripts/dev.py new test {meta["test_mod"]} {kind}_analytic

  8. Literature citation (clean-room requirement):
       Cite author/year/journal in code comments and add the entry to BIBLIOGRAPHY.md.

  9. Verify your contribution:
       python3 scripts/dev.py impact
       python3 scripts/dev.py check
""")
    return 0


def cmd_new(args: argparse.Namespace) -> int:
    if args.kind_type == "test":
        return _scaffold_test(args)
    if args.kind_type == "demo":
        return _scaffold_demo(args)
    if args.kind_type == "component":
        return _scaffold_component(args)
    return 1


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 scripts/dev.py",
        description="Unified developer CLI for OpenMultiPhysics.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check toolchains, native libs, build staleness, and git hooks")
    p_doc.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_doc.set_defaults(func=cmd_doctor)

    # setup
    p_set = sub.add_parser("setup", help="First-time setup: fetch prebuilt Chrono/Cantera and enable git hooks")
    p_set.add_argument("--submodules", action="store_true", help="Also run `git submodule update --init --recursive`")
    p_set.add_argument("--force", action="store_true", help="Re-fetch Chrono/Cantera even if build/ dirs exist")
    p_set.add_argument("--no-hooks", action="store_true", help="Skip installing .githooks")
    p_set.add_argument("--build", action="store_true", help="Also build omp and GPU helpers after setup")
    p_set.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    p_set.set_defaults(func=cmd_setup)

    # build
    p_bld = sub.add_parser("build", help="Smart incremental build (bridge, omp, GPU helpers, optional Chrono)")
    p_bld.add_argument("--omp", action="store_true", help="Build omp workspace binaries (`omp`, `omp-cli`, `omp-mcp`, ...)")
    p_bld.add_argument("--gpu", action="store_true", help="Build GPU compute helpers (`omp-gpu`, `omp-lbm`, `omp-mpm`, `omp-vbd`)")
    p_bld.add_argument("--bridge", action="store_true", help="Rebuild C++ Chrono/Cantera bridge incrementally")
    p_bld.add_argument("--chrono", action="store_true", help="Incrementally rebuild local build/chrono tree, then bridge")
    p_bld.add_argument("--all", action="store_true", help="Build omp binaries and all GPU compute helpers")
    p_bld.add_argument("--profile", choices=("release", "dist"), default="release", help="Cargo profile (default: release)")
    p_bld.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    p_bld.set_defaults(func=cmd_build)

    # impact
    p_imp = sub.add_parser("impact", help="Map git diff to affected test modules, scorecard domains, demos, and rebuilds")
    p_imp.add_argument("--base", help="Git ref to diff against (e.g. origin/main)")
    p_imp.add_argument("--files", nargs="*", help="Explicit repo-relative file paths instead of git diff")
    p_imp.add_argument("--json", action="store_true", help="Output JSON")
    p_imp.set_defaults(func=cmd_impact)

    # audit
    p_aud = sub.add_parser(
        "audit",
        help="Fast zero-compile checks: tests, demos, paths, layers, C ABI, file sizes, quarantine, DCO",
    )
    p_aud.add_argument("--base", help="Git ref for commit history audit (e.g. origin/main)")
    p_aud.add_argument("--skip-commits", action="store_true", help="Skip commit message / DCO checks")
    p_aud.add_argument("--soft-commits", action="store_true", help="Treat commit-history findings as warnings")
    p_aud.add_argument("--layers", action="store_true", help="Run omp-core module layer ratchet check")
    p_aud.add_argument("--write-baseline", action="store_true", help="Write current omp-core layer upward-ref counts to scripts/layer_baseline.json")
    p_aud.add_argument("--paths", action="store_true", help="Run repository path-existence audit (print every file:line:path)")
    p_aud.add_argument("--abi", action="store_true", help="Run C ABI consistency check (omp/bridge/*.h vs Rust extern \"C\")")
    p_aud.add_argument("--sizes", action="store_true", help="Run Rust file-size ratchet check (>2500 lines)")
    p_aud.add_argument("--strict-sizes", action="store_true", help="Fail instead of warn when a tracked large Rust file grows")
    p_aud.add_argument("--write-size-baseline", action="store_true", help="Write current >2500-line Rust files to scripts/size_baseline.json")
    p_aud.add_argument("--quarantine", action="store_true", help="Run ignored / quarantined test check")
    p_aud.add_argument("--docs", action="store_true", help="Run scripts/area_test_map.json and ARCHITECTURE.md sync check")
    p_aud.add_argument("--unsafe", dest="unsafe_audit", action="store_true", help="Run unsafe allow-list and // SAFETY: ratchet check")
    p_aud.add_argument("--write-unsafe-baseline", action="store_true", help="Write current unsafe allow-list counts to scripts/unsafe_baseline.json")
    p_aud.add_argument("--verbose", "-v", action="store_true", help="Print full lists without per-file truncation")
    p_aud.set_defaults(func=cmd_audit)

    # docs
    p_docs = sub.add_parser("docs", help="Sync or verify generated tables in ARCHITECTURE.md from scripts/area_test_map.json")
    p_docs.add_argument("--write", action="store_true", help="Rewrite marked table block in ARCHITECTURE.md in place")
    p_docs.add_argument("--check", action="store_true", help="Verify ARCHITECTURE.md matches generated table (default)")
    p_docs.add_argument("--print", dest="print_table", action="store_true", help="Print the marked table snippet to stdout")
    p_docs.set_defaults(func=cmd_docs)

    # clean
    p_cln = sub.add_parser("clean", help="Safely prune stale Cargo units from target/ (never by date)")
    p_cln.add_argument("--stale", action="store_true", help="Identify stale units using Cargo's JSON artifact list (dry-run by default)")
    p_cln.add_argument("--apply", action="store_true", help="Actually delete the stale units (without this flag, dry-run only)")
    p_cln.add_argument("--profile", choices=("release", "dist"), default="release", help="Cargo profile under target/ (default: release)")
    p_cln.add_argument("--drop-debug", action="store_true", help="Also include target/debug in the clean-up")
    p_cln.add_argument("--include-all-bins", action="store_true", help="Query omp, omp-gpu, omp-lbm, omp-mpm, omp-vbd even if not currently built")
    p_cln.add_argument("--from-json", nargs="*", help="Read saved `cargo --message-format=json` files instead of running cargo")
    p_cln.set_defaults(func=cmd_clean)

    # check
    p_chk = sub.add_parser("check", help="Pre-PR verification: audit + affected test modules + scorecard")
    p_chk.add_argument("--base", help="Git ref to diff against (e.g. origin/main)")
    p_chk.add_argument("--quick", action="store_true", help="Run audit and scorecard only (skip cargo test)")
    p_chk.add_argument("--build", action="store_true", help="Rebuild affected targets before checking")
    p_chk.add_argument("--no-audit", action="store_true", help="Skip static audit")
    p_chk.add_argument("--no-test", action="store_true", help="Skip integration tests")
    p_chk.add_argument("--tier", choices=VALID_TEST_TIERS, help="Filter integration tests by tier from scripts/test_tiers.json")
    p_chk.add_argument("--include-ignored", action="store_true", help="Also run #[ignore] tests belonging to --tier (e.g. perturbation in slow)")
    p_chk.add_argument("--all-tests", action="store_true", help="Run the full omp test suite instead of only affected modules")
    p_chk.add_argument("--no-scorecard", action="store_true", help="Skip omp-cli scorecard")
    p_chk.add_argument("--scorecard-all", action="store_true", help="Run all 19 scorecard cases instead of only affected domains")
    p_chk.add_argument("--timeout", type=int, default=300, help="Per-model timeout in seconds (default: 300)")
    p_chk.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    p_chk.set_defaults(func=cmd_check)

    # baseline
    p_base = sub.add_parser("baseline", help="Save and diff .ompr simulation baselines across solver edits")
    p_base.add_argument("action", choices=("save", "diff", "list"), help="Baseline action")
    p_base.add_argument("name", nargs="?", default="default", help="Baseline name (stored under TEST_OUTPUT/baselines/<name>)")
    p_base.add_argument("--demos", nargs="*", help="Explicit demo IDs to run")
    p_base.add_argument("--affected", action="store_true", help="Use demos inferred from current git diff")
    p_base.add_argument("--base", help="Git ref for --affected diff")
    p_base.add_argument("--kpi-tol", type=float, default=1e-3, help="Relative KPI tolerance for `diff` (default: 1e-3)")
    p_base.add_argument("--fail-on-regression", action="store_true", help="Return non-zero if `omp-cli diff` detects a regression")
    p_base.add_argument("--md", action="store_true", help="Markdown diff output")
    p_base.add_argument("--timeout", type=int, default=300, help="Per-demo timeout in seconds (default: 300)")
    p_base.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    p_base.set_defaults(func=cmd_baseline)

    # hooks
    p_hk = sub.add_parser("hooks", help="Manage opt-in repository git hooks (.githooks/)")
    p_hk.add_argument("action", choices=("install", "uninstall", "status"))
    p_hk.set_defaults(func=cmd_hooks)

    # new (scaffolders)
    p_new = sub.add_parser("new", help="Scaffold a new validation test, demo, or component checklist")
    sub_new = p_new.add_subparsers(dest="kind_type", required=True)

    p_nt = sub_new.add_parser("test", help="Create and register an integration test in omp/tests/<module>/")
    p_nt.add_argument("module", help="Physics test module under omp/tests/ (e.g. thermal, circuit, fea, mechanics)")
    p_nt.add_argument("name", help="Test file and function name in snake_case")
    p_nt.add_argument("--desc", help="One-line description of the physical verification check")
    p_nt.add_argument("--demo", help="Optional built-in demo ID to run inside the test")
    p_nt.add_argument("--dry-run", action="store_true", help="Preview generated file without writing")
    p_nt.set_defaults(func=cmd_new)

    p_nd = sub_new.add_parser("demo", help="Create a new example model in omp-demos/src/<domain>/")
    p_nd.add_argument("id", help="Demo identifier in snake_case (file name)")
    p_nd.add_argument("--domain", help="Target domain folder under omp-demos/src/ (default: inferred from --topic or 'mechanics')")
    p_nd.add_argument("--title", help="Human-readable demo title")
    p_nd.add_argument("--topic", default="Mechanics", help='Example browser topic (e.g. "Heat transfer", "Electrical circuits")')
    p_nd.add_argument("--dim", default="0D", help='Dimensionality tag (e.g. "0D", "1D", "2D", "3D", "0D+3D")')
    p_nd.add_argument("--complexity", choices=("Simple", "Intermediate", "Advanced", "Flagship"), default="Intermediate")
    p_nd.add_argument("--register", action="store_true", help="Also append registration line to omp-demos/src/<domain>/mod.rs")
    p_nd.add_argument("--dry-run", action="store_true", help="Preview without writing")
    p_nd.set_defaults(func=cmd_new)

    p_nc = sub_new.add_parser("component", help="Print a tailored file-by-file checklist for adding a new component")
    p_nc.add_argument("kind", help="Component kind identifier in snake_case (e.g. th_phase_change_plate)")
    p_nc.add_argument("--domain", choices=sorted(DOMAIN_LOCATIONS.keys()), default="thermal", help="Primary physics domain")
    p_nc.set_defaults(func=cmd_new)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
