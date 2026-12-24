"""Environment doctor, contributor setup, smart incremental builds, and stale Cargo cleanup."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
from pathlib import Path
from typing import Any

from .common import (
    REPO_ROOT,
    _cmd_version,
    exe_name,
    fail,
    header,
    info,
    newest_mtime,
    ok,
    run_capture,
    run_stream,
    target_root,
    warn,
)

_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_CLASSIC_UNIT_RE = re.compile(r"^.+-([0-9a-f]{16})$")


# ---------------------------------------------------------------------------
# Build-artifact staleness & GPU helper discovery
# ---------------------------------------------------------------------------

_SPARSE_LINE_RE = re.compile(r"omp-sparse-accel\):\s*compiled\s+(\w+),\s*active\s+(\w+)")


def parse_sparse_backend(stdout: str) -> tuple[str, str] | None:
    """`(compiled, active)` linear-algebra backend from the output of `omp-cli info --json` or of plain `omp-cli info`.

    The JSON form (`groups.sparse_real.compiled` / `.active`) is read first; the text line
    `Sparse / dense linear algebra (omp-sparse-accel): compiled X, active Y` is the fallback for binaries that
    predate the JSON report. Returns `None` when neither is present.
    """
    text = stdout.strip()
    if text.startswith("{"):
        try:
            grp = json.loads(text).get("groups", {}).get("sparse_real", {})
            if grp.get("compiled") and grp.get("active"):
                return str(grp["compiled"]), str(grp["active"])
        except (ValueError, AttributeError):
            pass
    m = _SPARSE_LINE_RE.search(stdout)
    return (m.group(1), m.group(2)) if m else None


def binary_sparse_backend(cli: Path) -> tuple[str, str] | None:
    """Ask a built `omp-cli` which sparse / dense linear-algebra backend it compiled and runs (30 s limit)."""
    if not cli.is_file():
        return None
    for args in ([str(cli), "info", "--json"], [str(cli), "info"]):
        try:
            cp = run_capture(args, timeout=30)
        except Exception:
            continue
        if cp.returncode == 0:
            found = parse_sparse_backend(cp.stdout)
            if found:
                return found
    return None


def find_bridge_dir(profile: str = "release") -> Path | None:
    """Current C bridge build dir: $OMP_BRIDGE_DIR, the shared <target>/<profile>/bridge, else the newest legacy one.

    Mirrors scripts/bridge_dir.sh (the shared tree is what omp-core/build.rs writes since the bridge dir was shared).
    """
    override = os.environ.get("OMP_BRIDGE_DIR")
    if override and (Path(override) / "CMakeCache.txt").is_file():
        return Path(override)
    troot = target_root()
    shared = troot / profile / "bridge"
    if (shared / "CMakeCache.txt").is_file():
        return shared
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


def _gpu_helper_specs(
    repo_root: Path | None = None,
    profile: str = "release",
    troot: Path | None = None,
) -> list[tuple[str, str, list[Path]]]:
    """Return (cargo_pkg, bin_name, src_dirs) tuples for GPU compute helpers."""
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


# Source directories (relative to the repo root) whose Rust files, or the Cargo.toml next to them, change a binary.
_OMP_GRAPH: tuple[str, ...] = (
    "omp/src", "omp/Cargo.toml", "omp-core/src", "omp-core/Cargo.toml", "omp-demos/src", "omp-render/src",
    "omp-ui/src", "omp-sparse-accel/src", "omp-ipc/src", "wbm/src", "cad/src",
)
_GPU_GRAPH: tuple[str, ...] = (
    "omp-gpu/src", "lbm/src", "mpm/src", "vbd/src", "omp-cubecl-rt/src", "omp-ipc/src",
)
RELEASE_BINARY_GRAPHS: dict[str, tuple[str, ...]] = {
    "omp": _OMP_GRAPH,
    "omp-cli": _OMP_GRAPH,
    "omp-gpu": _GPU_GRAPH,
    "omp-lbm": _GPU_GRAPH,
    "omp-mpm": _GPU_GRAPH,
    "omp-vbd": _GPU_GRAPH,
    "omp-shim": ("omp-shim/src", "omp-shim/Cargo.toml"),
    "omp-gui-shim": ("omp-shim/src", "omp-shim/Cargo.toml"),
    "omp-web": ("web/src", "web/Cargo.toml", "omp-ui/src"),
    "wbm": ("wbm/src", "wbm/Cargo.toml", "omp-sparse-accel/src"),
    "wbm-cli": ("wbm/src", "wbm/Cargo.toml", "omp-sparse-accel/src"),
}
# Program names that used to be cargo targets. Since the multicall change `omp-cli` dispatches on the program name or
# its first argument (`omp-cli mcp`), so a regular file with one of these names is a leftover build.
ORPHAN_BINARIES: frozenset[str] = frozenset({"omp-mcp", "omp-server", "omp-stream", "omp-worker"})
ORPHAN_HINT = "orphan: not a cargo target since the multicall change; delete it and run `omp-cli mcp` (or symlink it to omp-cli)"
_BUILD_HINT_GPU = "python3 scripts/dev.py build --gpu"


def newest_file(paths: list[Path], ignore_dirs: set[str] | None = None) -> tuple[float, Path | None]:
    """Newest regular file under `paths` as (mtime, path); (0.0, None) when nothing exists."""
    ignore = ignore_dirs or {".git", "target", "__pycache__", "node_modules"}
    best, best_path = 0.0, None
    for root in paths:
        if root.is_file():
            files = [root]
        elif root.is_dir():
            files = []
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in ignore]
                files.extend(Path(dirpath) / fn for fn in filenames)
        else:
            continue
        for f in files:
            try:
                m = f.stat().st_mtime
            except OSError:
                continue
            if m > best:
                best, best_path = m, f
    return best, best_path


def _human_age(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 90:
        return f"{int(seconds)} s"
    if seconds < 5400:
        return f"{int(seconds / 60)} min"
    if seconds < 172800:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} d"


def _is_cargo_executable(p: Path) -> bool:
    if not p.is_file() or p.suffix in {".d", ".rlib", ".dylib", ".so", ".dll", ".lib", ".pdb", ".rmeta", ".a"}:
        return False
    if p.name.startswith("lib"):
        return False
    return os.access(p, os.X_OK) or p.suffix == ".exe"


def release_binary_inventory(
    repo_root: Path | None = None,
    profile: str = "release",
    troot: Path | None = None,
    now: float | None = None,
) -> list[dict[str, Any]]:
    """Every executable in target/<profile> with its age and whether a source of its crate graph is newer.

    The comparison is a plain mtime check against the directories in RELEASE_BINARY_GRAPHS; binaries without
    an entry are listed with `graph: None` and no staleness verdict.
    """
    import time

    root = repo_root or REPO_ROOT
    tdir = (troot if troot is not None else (target_root() if repo_root is None else root / "target")) / profile
    t_now = now if now is not None else time.time()
    names: dict[str, Path] = {}
    if tdir.is_dir():
        for p in sorted(tdir.iterdir()):
            if _is_cargo_executable(p):
                names[p.stem if p.suffix == ".exe" else p.name] = p
    for known in RELEASE_BINARY_GRAPHS:  # list expected binaries even when missing
        names.setdefault(known, tdir / exe_name(known))
    cache: dict[tuple[str, ...], tuple[float, Path | None]] = {}
    out: list[dict[str, Any]] = []
    for name in sorted(names):
        path = names[name]
        graph = RELEASE_BINARY_GRAPHS.get(name)
        if name in ORPHAN_BINARIES:
            if path.is_symlink() or not path.is_file():
                continue  # a symlink to omp-cli is the supported form; a missing file is expected
            entry = {"name": name, "path": str(path), "exists": True, "graph": None, "status": "orphan",
                     "detail": ORPHAN_HINT, "age_s": t_now - path.stat().st_mtime, "newest_source": None}
            out.append(entry)
            continue
        entry: dict[str, Any] = {"name": name, "path": str(path), "exists": path.is_file(), "graph": list(graph) if graph else None}
        if not path.is_file():
            entry.update(status="missing", detail="not built", age_s=None, newest_source=None)
            out.append(entry)
            continue
        mtime = path.stat().st_mtime
        entry["age_s"] = t_now - mtime
        if graph is None:
            entry.update(status="unknown", detail="no crate graph known (not in this workspace?)", newest_source=None)
            out.append(entry)
            continue
        if graph not in cache:
            cache[graph] = newest_file([root / g for g in graph])
        src_m, src_p = cache[graph]
        if src_m > mtime and src_p is not None:
            rel = src_p.relative_to(root).as_posix()
            entry.update(status="stale", detail=f"{rel} is {_human_age(src_m - mtime)} newer", newest_source=rel)
        else:
            entry.update(status="ok", detail="up to date", newest_source=src_p.relative_to(root).as_posix() if src_p else None)
        out.append(entry)
    return out


def mcp_tools_missing_in_binary(binary: Path, tool_names: list[str]) -> list[str]:
    """Source tool names whose literal does not occur in the built binary (slow: scans the whole file)."""
    import mmap

    missing: list[str] = []
    with binary.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for n in tool_names:
            if mm.find(n.encode()) == -1:
                missing.append(n)
    return missing


# ---------------------------------------------------------------------------
# Subcommand: doctor
# ---------------------------------------------------------------------------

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
    prebuilt_dirs = {
        "chrono": REPO_ROOT / "build" / "chrono",
        "cantera": REPO_ROOT / "build" / "cantera",
    }
    for sub in ("chrono", "cantera", "solidcraft"):
        sub_dir = REPO_ROOT / sub
        if sub_dir.is_dir() and any(sub_dir.iterdir()):
            record(f"submodule {sub}/", "ok", "initialized")
        elif sub in prebuilt_dirs and prebuilt_dirs[sub].is_dir():
            record(f"submodule {sub}/", "ok", f"not checked out (using prebuilt build/{sub})")
        elif sub == "solidcraft":
            record("submodule solidcraft/", "warn", "empty or not initialized", "git submodule update --init --depth 1 solidcraft")
        else:
            record(
                f"submodule {sub}/",
                "warn",
                "empty or not initialized",
                f"scripts/fetch_{sub}.sh  (or pass --with-chrono-src to dev.py setup)",
            )

    bc = REPO_ROOT / "build" / "chrono"
    if bc.is_dir():
        stale, reason = chrono_is_stale()
        if stale:
            record("Chrono (build/chrono)", "warn", f"stale ({reason})", "python3 scripts/dev.py build --chrono --bridge")
        else:
            record("Chrono (build/chrono)", "ok", reason)
    else:
        record("Chrono (build/chrono)", "fail", "missing", "scripts/fetch_chrono.sh  (or scripts/build_chrono.sh)")

    bcan = REPO_ROOT / "build" / "cantera"
    if bcan.is_dir():
        record("Cantera (build/cantera)", "ok", "present")
    else:
        record("Cantera (build/cantera)", "warn", "missing (chemistry/combustion studies disabled)", "scripts/fetch_cantera.sh")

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

    cli_path = target_root() / "release" / exe_name("omp-cli")
    cli_entry = next((i for i in release_binary_inventory(REPO_ROOT, "release") if i["name"] == "omp-cli"), None)
    reported = (
        binary_sparse_backend(cli_path) if cli_entry is not None and cli_entry["status"] not in ("missing", "stale") else None
    )
    if reported is not None:
        compiled, active = reported
        expected = "accelerate" if (sys_name == "Darwin" and machine == "arm64") else None
        if expected is not None and compiled != expected:
            record("Sparse direct solver (built binary)", "warn", f"compiled {compiled}, active {active}; expected {expected} on this machine", "python3 scripts/dev.py build --omp")
        elif compiled == "faer" and sys_name != "Darwin" and os.environ.get("MKLROOT"):
            record("Sparse direct solver (built binary)", "warn", f"compiled {compiled}, active {active}; MKLROOT is set but the build has no MKL", "rebuild omp-core with MKLROOT set (and without OMP_SPARSE_NO_MKL / WBM_NO_MKL)")
        else:
            record("Sparse direct solver (built binary)", "ok", f"compiled {compiled}, active {active}")
    elif sys_name == "Darwin" and machine == "arm64":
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

    for inv in release_binary_inventory(REPO_ROOT, "release"):
        label = f"binary {inv['name']}"
        if inv["status"] == "missing":
            if inv["name"] in ("omp-cli", "omp") or inv["name"] in ("omp-gpu",):
                record(label, "warn", "not built", "python3 scripts/dev.py build --omp" if inv["name"] != "omp-gpu" else _BUILD_HINT_GPU)
            continue  # other expected-but-missing binaries are optional
        age = _human_age(inv["age_s"]) + " old"
        if inv["status"] == "orphan":
            record(label, "warn", f"{age}, {inv['detail']}", f"rm target/release/{inv['name']}")
        elif inv["status"] == "stale":
            n = inv["name"]
            if n in ("omp-gpu", "omp-lbm", "omp-mpm", "omp-vbd"):
                hint = _BUILD_HINT_GPU
            elif n in ("omp-shim", "omp-gui-shim"):
                hint = "cargo build --release -p omp-shim"
            elif n in ("wbm", "wbm-cli"):
                hint = "cargo build --release -p wbm"
            elif n == "omp-web":
                hint = "built separately for the web front end (see web/)"
            else:
                hint = "python3 scripts/dev.py build --omp --bins"
            record(label, "warn", f"{age}, stale: {inv['detail']}", hint)
        elif inv["status"] == "unknown":
            record(label, "ok", f"{age}, {inv['detail']}")
        else:
            record(label, "ok", f"{age}, {inv['detail']}")

    # MCP server: `omp-cli mcp` (multicall). Compare the source tool set with the built omp-cli.
    cli_bin = target_root() / "release" / exe_name("omp-cli")
    if cli_bin.is_file():
        from .index import build_mcp_index

        names = [t["name"] for mod in build_mcp_index()["modules"].values() for t in mod]
        mcp_newest, mcp_file = newest_file([REPO_ROOT / "omp" / "src" / "mcp"])
        if mcp_newest > cli_bin.stat().st_mtime and mcp_file is not None:
            record(
                "omp-cli MCP tools",
                "warn",
                f"omp-cli is older than {mcp_file.relative_to(REPO_ROOT).as_posix()}; its tool set may differ from the {len(names)} in source",
                "python3 scripts/dev.py build --omp",
            )
        elif os.environ.get("OMP_DOCTOR_DEEP") == "1":
            miss = mcp_tools_missing_in_binary(cli_bin, names)
            if miss:
                record("omp-cli MCP tools", "warn", f"{len(miss)} of {len(names)} source tools not in the binary: {', '.join(miss[:6])}", "python3 scripts/dev.py build --omp")
            else:
                record("omp-cli MCP tools", "ok", f"all {len(names)} source tools are in the binary")
        else:
            record("omp-cli MCP tools", "ok", f"{len(names)} tools in source, omp-cli newer than omp/src/mcp (set OMP_DOCTOR_DEEP=1 to check the binary itself; slow)")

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

    full_submodules = bool(getattr(args, "submodules", False) or getattr(args, "with_chrono_src", False))
    if full_submodules:
        rc = run_stream(["git", "submodule", "update", "--init", "--recursive"], dry_run=args.dry_run)
        if rc != 0:
            return rc
    else:
        # Default shallow onboarding: initialize solidcraft only when using prebuilt Chrono/Cantera.
        sc_dir = REPO_ROOT / "solidcraft"
        if sc_dir.is_dir() and any(sc_dir.iterdir()):
            ok("solidcraft/ submodule already initialized")
        else:
            rc = run_stream(["git", "submodule", "update", "--init", "--depth", "1", "solidcraft"], dry_run=args.dry_run)
            if rc != 0:
                return rc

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
            gui=False,
            bins=False,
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
    print("  2. python3 scripts/dev.py build --omp          # fast CLI build (--gui or --bins for desktop app)")
    print("  3. target/release/omp-cli scorecard --md")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: build
# ---------------------------------------------------------------------------


def summarize_build_log(lines: list[str], max_errors: int = 20) -> dict[str, Any]:
    """Compiler diagnostics of a build log: error lines (capped), error / warning counts and the last status line."""
    errors = [ln.rstrip() for ln in lines if re.match(r"^\s*error(\[E\d+\])?:", ln)]
    warnings = [ln for ln in lines if re.match(r"^\s*warning:", ln) and "generated" not in ln]
    status = ""
    for ln in reversed(lines):
        if re.match(r"^\s*(Finished|error: could not compile|error: build failed|\[\d+/\d+\].*FAILED)", ln):
            status = ln.strip()
            break
    return {
        "errors": errors[:max_errors],
        "error_count": len(errors),
        "warning_count": len(warnings),
        "status": status,
    }


def make_build_runner(quiet: bool):
    """Return `run(cmd, dry_run=...)`: streams like run_stream, or with --quiet logs to TEST_OUTPUT/ and prints a summary."""
    if not quiet:
        return run_stream
    import datetime
    import subprocess

    log_dir = REPO_ROOT / "TEST_OUTPUT"
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = log_dir / f"build-{stamp}.log"

    def run(cmd: list[str], dry_run: bool = False, **kw: Any) -> int:
        if dry_run:
            return run_stream(cmd, dry_run=True, **kw)
        log_dir.mkdir(parents=True, exist_ok=True)
        info(" ".join(cmd) + f"   (quiet, log {log_path})")
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"$ {' '.join(cmd)}\n")
            fh.flush()
            proc = subprocess.run(cmd, cwd=str(kw.get("cwd") or REPO_ROOT), stdout=fh, stderr=subprocess.STDOUT)
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        summ = summarize_build_log(lines)
        for ln in summ["errors"]:
            fail(ln)
        msg = f"exit {proc.returncode}, {summ['error_count']} error(s), {summ['warning_count']} warning(s)"
        if summ["status"]:
            msg += f"; {summ['status']}"
        (ok if proc.returncode == 0 else fail)(msg)
        info(f"full log: {log_path}")
        return proc.returncode

    return run


def cmd_build(args: argparse.Namespace) -> int:
    profile = args.profile
    run = make_build_runner(bool(getattr(args, "quiet", False)))
    profile_flag = ["--release"] if profile == "release" else ["--profile", profile]

    want_gui = bool(getattr(args, "gui", False))
    want_bins = bool(getattr(args, "bins", False))
    explicit = any([args.omp, want_gui, want_bins, args.gpu, args.bridge, args.chrono, args.all])
    want_chrono = args.chrono
    want_bridge = args.bridge
    want_omp = args.omp or want_gui or want_bins or args.all or not explicit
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
            rc = run(["cmake", "--build", str(REPO_ROOT / "build" / "chrono"), "-j"], dry_run=args.dry_run)
            if rc != 0:
                return rc
            want_bridge = True

    b_stale, b_reason = bridge_is_stale(profile)
    if want_bridge or (want_omp and b_stale and find_bridge_dir(profile) is not None):
        bdir = find_bridge_dir(profile)
        if bdir is not None:
            info(f"Rebuilding C++ bridge ({b_reason})")
            rc = run(["cmake", "--build", str(bdir), "--config", "Release"], dry_run=args.dry_run)
            if rc != 0:
                return rc
        elif want_bridge:
            warn("Bridge directory not found yet; running `cargo build` will configure and build it.")

    if want_omp:
        if want_bins or args.all:
            target_args = ["--bins"]
        elif want_gui:
            target_args = ["--bin", "omp"]
        else:
            target_args = ["--bin", "omp-cli"]
        rc = run(["cargo", "build", *profile_flag, "-p", "omp", *target_args], dry_run=args.dry_run)
        if rc != 0:
            return rc

    if want_gpu:
        for pkg, binary, _ in _gpu_helper_specs(REPO_ROOT, profile):
            if not (REPO_ROOT / pkg / "Cargo.toml").is_file():
                continue
            rc = run(["cargo", "build", *profile_flag, "-p", pkg, "--bin", binary], dry_run=args.dry_run)
            if rc != 0:
                return rc
    elif not explicit:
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
# Subcommand: clean (safe stale Cargo target/ pruning via artifact list)
# ---------------------------------------------------------------------------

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
    if _CLASSIC_UNIT_RE.match(parts[0]):
        return build_dir / parts[0]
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
    for entry in sorted(build_dir.iterdir()):
        if entry.is_dir() and not any(entry.iterdir()):
            entry.rmdir()
    if plan["debug_dir"] is not None:
        shutil.rmtree(plan["debug_dir"])

    ok(f"Deleted {removed} stale unit(s) and reclaimed {_fmt_bytes(total_reclaim)}.")
    return 0
