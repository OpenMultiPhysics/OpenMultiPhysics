"""Shared constants, terminal formatting, subprocess helpers, and Rust lexer."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TESTS_DIR = REPO_ROOT / "omp" / "tests"
DEMOS_DIR = REPO_ROOT / "omp-demos" / "src"
BASELINES_DIR = REPO_ROOT / "TEST_OUTPUT" / "baselines"
AREA_TEST_MAP_PATH = REPO_ROOT / "scripts" / "area_test_map.json"
LAYER_BASELINE_PATH = REPO_ROOT / "scripts" / "layer_baseline.json"
SIZE_BASELINE_PATH = REPO_ROOT / "scripts" / "size_baseline.json"
UNSAFE_BASELINE_PATH = REPO_ROOT / "scripts" / "unsafe_baseline.json"
ARCHITECTURE_MD = REPO_ROOT / "ARCHITECTURE.md"
AREA_MAP_BEGIN_MARKER = "<!-- BEGIN:AREA_TEST_MAP -->"
AREA_MAP_END_MARKER = "<!-- END:AREA_TEST_MAP -->"

REPO_TOP_DIRS: frozenset[str] = frozenset({
    ".cargo",
    ".githooks",
    ".github",
    "assets",
    "benchmarks",
    "cad",
    "cantera",
    "chrono",
    "lbm",
    "licenses",
    "mpm",
    "omp",
    "omp-core",
    "omp-cubecl-rt",
    "omp-demos",
    "omp-fmu",
    "omp-gpu",
    "omp-ipc",
    "omp-render",
    "omp-shim",
    "omp-sparse-accel",
    "omp-ui",
    "pyomp",
    "scripts",
    "solidcraft",
    "vbd",
    "wbm",
    "web",
})
REPO_SUBMODULES: frozenset[str] = frozenset({"chrono", "cantera", "solidcraft"})
GENERATED_OR_PACKAGED_PATHS: frozenset[str] = frozenset({
    "licenses/INVENTORY.txt",
    "licenses/bundled",
    "licenses/oidn",
    "licenses/rust",
    "licenses/rust/RUST_CRATES.txt",
    "pyomp/__init__.py",
    "pyomp/bin",
    "pyomp/bin/omp-gpu",
    "pyomp/data",
    "pyomp/libs",
    "web/dist",
})
SKIP_PATH_AUDIT_PREFIXES: tuple[str, ...] = ("licenses/solidcraft/",)

IDENT_RE = re.compile(r"^[a-z][a-z0-9_]*$")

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


def _cmd_version(cmd: list[str]) -> str | None:
    try:
        cp = run_capture(cmd, timeout=10)
        if cp.returncode == 0:
            out = (cp.stdout or cp.stderr).strip().splitlines()
            return out[0] if out else "ok"
    except Exception:
        pass
    return None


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


def available_test_modules(tests_dir: Path | None = None) -> list[str]:
    tdir = tests_dir or TESTS_DIR
    if not tdir.is_dir():
        return []
    return sorted(
        entry.name
        for entry in tdir.iterdir()
        if entry.is_dir() and entry.name != "common" and (entry / "main.rs").is_file()
    )


def _available_demo_domains(demos_dir: Path | None = None) -> list[str]:
    ddir = demos_dir or DEMOS_DIR
    if not ddir.is_dir():
        return []
    return sorted(
        d.name
        for d in ddir.iterdir()
        if d.is_dir() and d.name != "expected" and (d / "mod.rs").is_file()
    )


# ---------------------------------------------------------------------------
# Unified Rust comment / string / char lexer
# ---------------------------------------------------------------------------

def strip_rust_comments_and_strings(
    src: str,
    *,
    keep_lines: bool = False,
    strip_chars: bool = False,
    string_replacement: str = '""',
) -> str:
    """Strip Rust `//`, nested `/* */` comments, strings, raw strings, and optional char literals.

    When `keep_lines=True`, every removed character becomes a space except newlines,
    preserving exact 1:1 line numbers and column offsets (ignoring `string_replacement`).
    """
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            if keep_lines:
                out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                if keep_lines:
                    out.append(" ")
                i += 1
        elif c == "/" and nxt == "*":
            depth = 1
            out.append("  " if keep_lines else " ")
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    if keep_lines:
                        out.append("  ")
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    if keep_lines:
                        out.append("  ")
                    i += 2
                else:
                    if keep_lines:
                        out.append("\n" if src[i] == "\n" else " ")
                    i += 1
        elif strip_chars and c == "'":
            # Char literal (avoid lifetimes like 'a / 'static): '\x' or 'c'
            if nxt == "\\":
                j = i + 2
                while j < n and src[j] != "'" and src[j] != "\n" and j - i < 12:
                    j += 1
                if j < n and src[j] == "'":
                    if keep_lines:
                        out.append(" " * (j - i + 1))
                    i = j + 1
                    continue
            elif i + 2 < n and src[i + 2] == "'" and nxt != "\n":
                if keep_lines:
                    out.append("   ")
                i += 3
                continue
            out.append(c)
            i += 1
        elif c == '"':
            out.append(" " if keep_lines else "")
            i += 1
            while i < n:
                if src[i] == "\\":
                    if keep_lines:
                        out.append("  ")
                    i += 2
                    continue
                if src[i] == '"':
                    out.append(" " if keep_lines else "")
                    i += 1
                    break
                if keep_lines:
                    out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if not keep_lines and string_replacement:
                out.append(string_replacement)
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
                    if keep_lines:
                        seg = src[i:]
                        out.append("".join("\n" if ch == "\n" else " " for ch in seg))
                    break
                seg_end = end_pos + len(end_tok)
                if keep_lines:
                    seg = src[i:seg_end]
                    out.append("".join("\n" if ch == "\n" else " " for ch in seg))
                elif string_replacement:
                    out.append(string_replacement)
                i = seg_end
            else:
                out.append(c)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _strip_rust_comments_and_strings(src: str) -> str:
    return strip_rust_comments_and_strings(src, keep_lines=False, strip_chars=False, string_replacement='""')


def _strip_rust_keep_lines(src: str) -> str:
    return strip_rust_comments_and_strings(src, keep_lines=True, strip_chars=True)
