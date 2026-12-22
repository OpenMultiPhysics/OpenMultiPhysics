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
            "python3 scripts/dev.py build --omp --gui",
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

def cmd_build(args: argparse.Namespace) -> int:
    profile = args.profile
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
            rc = run_stream(["cmake", "--build", str(REPO_ROOT / "build" / "chrono"), "-j"], dry_run=args.dry_run)
            if rc != 0:
                return rc
            want_bridge = True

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
        if want_bins or args.all:
            target_args = ["--bins"]
        elif want_gui:
            target_args = ["--bin", "omp"]
        else:
            target_args = ["--bin", "omp-cli"]
        rc = run_stream(["cargo", "build", *profile_flag, "-p", "omp", *target_args], dry_run=args.dry_run)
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
