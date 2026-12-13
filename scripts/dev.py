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
  python3 scripts/dev.py audit                  # Fast zero-compile checks (test/demo registration, DCO, hygiene)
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
DEMOS_DIR = REPO_ROOT / "omp" / "src" / "demos"
BASELINES_DIR = REPO_ROOT / "TEST_OUTPUT" / "baselines"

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
) -> int:
    printable = " ".join(cmd)
    if dry_run:
        print(f"  {C.DIM}[dry-run]{C.RESET} {printable}")
        return 0
    info(printable)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd or REPO_ROOT),
            timeout=timeout,
            env=env,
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
    target_root = Path(os.environ.get("CARGO_TARGET_DIR") or (REPO_ROOT / "target"))
    build_dir = target_root / profile / "build"
    if not build_dir.is_dir():
        return None
    caches = list(build_dir.glob("omp-*/out/bridge/CMakeCache.txt")) + list(
        build_dir.glob("omp/*/out/bridge/CMakeCache.txt")
    )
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
# Diff -> Physics / Test / Scorecard / Rebuild Impact Mapping
# ---------------------------------------------------------------------------

# Maps path prefixes (relative to repo root) to:
#   tests: list of integration test modules under omp/tests/<mod>/
#   scorecard: list of `omp-cli scorecard --domain` filters
#   demos: representative fast demos to run or baseline
#   crates: workspace crates affected
PATH_IMPACT_RULES: list[tuple[str, dict[str, list[str]]]] = [
    # Standalone workspace crates
    ("wbm/", {"tests": ["acoustics"], "scorecard": ["Acoustics (WBM)"], "demos": ["wbm_pulsating_sphere"], "crates": ["wbm"]}),
    ("lbm/", {"tests": ["cfd", "lbm_verticals"], "scorecard": [], "demos": ["cfd_lid_driven_cavity"], "crates": ["lbm"]}),
    ("mpm/", {"tests": ["cfd", "contact", "mechanics"], "scorecard": [], "demos": ["mpm_granular_sand_slump"], "crates": ["mpm"]}),
    ("vbd/", {"tests": ["fea", "contact", "mechanics"], "scorecard": [], "demos": ["vbd_cloth_drape_contact"], "crates": ["vbd"]}),
    ("cad/", {"tests": ["mesh", "core"], "scorecard": ["CAD + Materials"], "demos": ["csg_bracket"], "crates": ["omp-cad"]}),
    ("solidcraft/", {"tests": ["mesh", "core"], "scorecard": ["CAD + Materials"], "demos": ["csg_bracket"], "crates": ["omp-cad"]}),
    ("omp-fmu/", {"tests": ["fmi"], "scorecard": [], "demos": [], "crates": ["omp-fmu"]}),
    ("pyomp/", {"tests": ["platform", "core"], "scorecard": [], "demos": [], "crates": ["pyomp"]}),
    ("web/", {"tests": ["platform"], "scorecard": [], "demos": [], "crates": ["omp-web"]}),

    # C++ Chrono & bridge
    ("chrono/", {"tests": ["mechanics", "fea", "contact", "solver", "vehicle"], "scorecard": ["Mechanics", "FEA / Solids", "FEA / Beams", "Modal", "Explicit"], "demos": ["spring_mass_cases", "csg_bracket", "beams_static"], "crates": ["omp"]}),
    ("omp/bridge/", {"tests": ["mechanics", "fea", "contact", "solver", "vehicle", "gas"], "scorecard": ["Mechanics", "FEA / Solids", "FEA / Beams", "Modal", "Chemistry"], "demos": ["spring_mass_cases", "csg_bracket", "beams_static"], "crates": ["omp"]}),
    ("omp/build.rs", {"tests": ["core", "solver"], "scorecard": ["Mechanics"], "demos": ["spring_mass_cases"], "crates": ["omp"]}),

    # omp/src domain directories
    ("omp/src/acoustics1d/", {"tests": ["acoustics", "gas"], "scorecard": ["Gas / Acoustics", "Psychoacoustics"], "demos": ["gas_muffler_tl"], "crates": ["omp"]}),
    ("omp/src/am/", {"tests": ["thermal", "fea", "verticals_am_echem_mhd"], "scorecard": ["Thermal", "FEA / Solids"], "demos": ["lpbf_inherent_strain_distortion"], "crates": ["omp"]}),
    ("omp/src/apps/", {"tests": ["apps", "thermal", "circuit"], "scorecard": ["Thermal", "Electronics"], "demos": ["th_delphi"], "crates": ["omp"]}),
    ("omp/src/assimilate/", {"tests": ["rom", "stream", "opt"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/attest/", {"tests": ["platform", "core"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/bearing/", {"tests": ["mechanics", "contact", "life"], "scorecard": ["Mechanics"], "demos": ["spring_mass_cases"], "crates": ["omp"]}),
    ("omp/src/biomed/", {"tests": ["thermal", "fluids", "verticals_aero_bio_marine"], "scorecard": ["Thermal"], "demos": [], "crates": ["omp"]}),
    ("omp/src/cfd/", {"tests": ["cfd", "lbm_verticals", "fluids"], "scorecard": [], "demos": ["cfd_lid_driven_cavity"], "crates": ["omp"]}),
    ("omp/src/chem/", {"tests": ["gas", "thermal"], "scorecard": ["Chemistry"], "demos": [], "crates": ["omp"]}),
    ("omp/src/circuit/", {"tests": ["circuit", "edrive_audio_grid"], "scorecard": ["Electrical"], "demos": ["el_rc_step", "el_rlc_ac"], "crates": ["omp"]}),
    ("omp/src/cloud/", {"tests": ["platform", "stream"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/daq/", {"tests": ["daq"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/demos/", {"tests": ["demos"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/drivetrain/", {"tests": ["mechanics", "edrive_audio_grid", "vehicle"], "scorecard": ["Mechanics"], "demos": [], "crates": ["omp"]}),
    ("omp/src/electrochem/", {"tests": ["circuit", "thermal", "verticals_am_echem_mhd"], "scorecard": ["Electrical", "Thermal"], "demos": [], "crates": ["omp"]}),
    ("omp/src/fe/", {"tests": ["fea", "mesh", "solver"], "scorecard": ["FEA / Solids", "FEA / Beams", "Modal", "Composites", "Structural Post"], "demos": ["csg_bracket", "beams_static", "cantilever_modal"], "crates": ["omp"]}),
    ("omp/src/fluids/", {"tests": ["fluids", "hydraulics", "cfd"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/gas/", {"tests": ["gas"], "scorecard": ["Gas / Acoustics", "Chemistry"], "demos": ["gas_muffler_tl"], "crates": ["omp"]}),
    ("omp/src/gears/", {"tests": ["mechanics", "contact", "life"], "scorecard": ["Mechanics"], "demos": [], "crates": ["omp"]}),
    ("omp/src/geom/", {"tests": ["mesh", "core", "fea"], "scorecard": ["CAD + Materials"], "demos": ["csg_bracket"], "crates": ["omp"]}),
    ("omp/src/html3d/", {"tests": ["render", "post3d"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/hyd/", {"tests": ["hydraulics", "fluids"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/hydro/", {"tests": ["hydro_optics_bridges", "verticals_aero_bio_marine", "mechanics"], "scorecard": ["Mechanics"], "demos": [], "crates": ["omp"]}),
    ("omp/src/hydroelastic/", {"tests": ["contact", "mechanics"], "scorecard": ["Mechanics"], "demos": ["hydroelastic_nut_bolt_thread"], "crates": ["omp"]}),
    ("omp/src/impact/", {"tests": ["contact", "fea", "life"], "scorecard": ["Mechanics", "FEA / Solids"], "demos": [], "crates": ["omp"]}),
    ("omp/src/life/", {"tests": ["life", "fea"], "scorecard": ["Structural Post"], "demos": [], "crates": ["omp"]}),
    ("omp/src/mag/", {"tests": ["magnetics", "pde", "verticals_em_opt_solid_turbo"], "scorecard": ["Magnetics"], "demos": ["mag_c_core_reluctance", "mag_helmholtz_3d"], "crates": ["omp"]}),
    ("omp/src/mcp/", {"tests": ["core", "platform"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/mhd/", {"tests": ["magnetics", "cfd", "verticals_am_echem_mhd"], "scorecard": ["Magnetics"], "demos": [], "crates": ["omp"]}),
    ("omp/src/mpm/", {"tests": ["cfd", "contact", "mechanics"], "scorecard": [], "demos": ["mpm_granular_sand_slump"], "crates": ["omp"]}),
    ("omp/src/opt/", {"tests": ["opt", "verticals_em_opt_solid_turbo"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/optics/", {"tests": ["hydro_optics_bridges", "fea"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/pcb/", {"tests": ["pcb", "circuit", "thermal"], "scorecard": ["Electrical", "Electronics"], "demos": [], "crates": ["omp"]}),
    ("omp/src/pde/", {"tests": ["pde", "fea", "electrostatics", "thermal", "cfd"], "scorecard": ["FEA / Solids", "Thermal", "Magnetics"], "demos": ["thermal", "csg_bracket"], "crates": ["omp"]}),
    ("omp/src/pkg/", {"tests": ["platform", "core"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/plc/", {"tests": ["control", "vertical_components"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/post3d/", {"tests": ["post3d", "fea"], "scorecard": ["Structural Post"], "demos": [], "crates": ["omp"]}),
    ("omp/src/refrig/", {"tests": ["refrig", "thermal"], "scorecard": ["Refrigeration"], "demos": ["ref_co2_heat_pump"], "crates": ["omp"]}),
    ("omp/src/render/", {"tests": ["render"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/robotics/", {"tests": ["mechanics", "control"], "scorecard": ["Mechanics"], "demos": ["robot_ik_pose_tracking"], "crates": ["omp"]}),
    ("omp/src/rom/", {"tests": ["rom"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/sensors/", {"tests": ["control", "mechanics"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/soft/", {"tests": ["fea", "contact", "verticals_aero_bio_marine"], "scorecard": ["FEA / Solids"], "demos": [], "crates": ["omp"]}),
    ("omp/src/sph/", {"tests": ["cfd", "fluids"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/stream/", {"tests": ["stream"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/studies/", {"tests": ["solver", "core"], "scorecard": ["Mechanics"], "demos": ["spring_mass_cases"], "crates": ["omp"]}),
    ("omp/src/tendon/", {"tests": ["mechanics", "contact"], "scorecard": ["Mechanics"], "demos": ["tendon_capstan_benchmark"], "crates": ["omp"]}),
    ("omp/src/topopt/", {"tests": ["topopt", "opt", "pde"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/turbo/", {"tests": ["gas", "verticals_em_opt_solid_turbo"], "scorecard": ["Gas / Acoustics"], "demos": [], "crates": ["omp"]}),
    ("omp/src/usercode/", {"tests": ["control", "core"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/valvetrain/", {"tests": ["valvetrain", "mechanics"], "scorecard": ["Mechanics"], "demos": [], "crates": ["omp"]}),
    ("omp/src/vbd/", {"tests": ["fea", "contact", "mechanics"], "scorecard": [], "demos": ["vbd_cloth_drape_contact"], "crates": ["omp"]}),
    ("omp/src/wbm/", {"tests": ["acoustics"], "scorecard": ["Acoustics (WBM)"], "demos": ["wbm_pulsating_sphere"], "crates": ["omp"]}),
    ("omp/src/app/", {"tests": ["core", "render"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/bin/", {"tests": ["core", "platform"], "scorecard": ["Mechanics"], "demos": [], "crates": ["omp"]}),

    # omp/src top-level files
    ("omp/src/thermal_net.rs", {"tests": ["thermal"], "scorecard": ["Thermal", "Electronics"], "demos": ["thermal", "th_delphi"], "crates": ["omp"]}),
    ("omp/src/radiation.rs", {"tests": ["thermal"], "scorecard": ["Thermal"], "demos": ["thermal"], "crates": ["omp"]}),
    ("omp/src/pcm.rs", {"tests": ["thermal"], "scorecard": ["Thermal"], "demos": [], "crates": ["omp"]}),
    ("omp/src/psychro.rs", {"tests": ["thermal"], "scorecard": ["Thermal"], "demos": [], "crates": ["omp"]}),
    ("omp/src/delphi_dc.rs", {"tests": ["thermal", "apps"], "scorecard": ["Electronics"], "demos": ["th_delphi"], "crates": ["omp"]}),
    ("omp/src/thermviz.rs", {"tests": ["thermal", "render"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/control", {"tests": ["control"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/audio.rs", {"tests": ["acoustics", "edrive_audio_grid"], "scorecard": ["Psychoacoustics"], "demos": [], "crates": ["omp"]}),
    ("omp/src/psychoacoustics.rs", {"tests": ["acoustics"], "scorecard": ["Psychoacoustics"], "demos": [], "crates": ["omp"]}),
    ("omp/src/vehicle.rs", {"tests": ["vehicle"], "scorecard": ["Mechanics"], "demos": [], "crates": ["omp"]}),
    ("omp/src/fmu_", {"tests": ["fmi"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/usd_", {"tests": ["render", "core"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/gltf_export.rs", {"tests": ["render", "core"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/hdf5.rs", {"tests": ["core", "post3d"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/export.rs", {"tests": ["core", "circuit", "post3d"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/post.rs", {"tests": ["fea", "core"], "scorecard": ["Structural Post", "Composites"], "demos": ["csg_bracket"], "crates": ["omp"]}),
    ("omp/src/scorecard.rs", {"tests": ["core", "demos"], "scorecard": ["ALL"], "demos": [], "crates": ["omp"]}),
    ("omp/src/chrono.rs", {"tests": ["mechanics", "fea", "contact", "solver"], "scorecard": ["Mechanics", "FEA / Solids", "Explicit"], "demos": ["spring_mass_cases", "csg_bracket"], "crates": ["omp"]}),
    ("omp/src/cosim.rs", {"tests": ["solver", "mechanics", "thermal", "circuit"], "scorecard": ["Mechanics", "Thermal", "Electrical"], "demos": ["spring_mass_cases", "el_rc_step"], "crates": ["omp"]}),
    ("omp/src/run.rs", {"tests": ["solver", "core", "mechanics"], "scorecard": ["Mechanics", "Thermal", "Electrical", "FEA / Solids"], "demos": ["spring_mass_cases", "el_rc_step", "thermal"], "crates": ["omp"]}),
    ("omp/src/assemble.rs", {"tests": ["core", "mechanics", "fea", "solver"], "scorecard": ["Mechanics", "FEA / Solids", "FEA / Beams"], "demos": ["spring_mass_cases", "csg_bracket", "beams_static"], "crates": ["omp"]}),
    ("omp/src/validate.rs", {"tests": ["core", "demos"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/library.rs", {"tests": ["core", "demos"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/model.rs", {"tests": ["core", "solver"], "scorecard": ["Mechanics"], "demos": [], "crates": ["omp"]}),
    ("omp/src/migrate.rs", {"tests": ["core"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/materials.rs", {"tests": ["core", "fea", "thermal", "magnetics"], "scorecard": ["CAD + Materials"], "demos": [], "crates": ["omp"]}),
    ("omp/src/units.rs", {"tests": ["core"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/expr.rs", {"tests": ["core", "control"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/audit.rs", {"tests": ["core", "perturbation", "solver"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/diff.rs", {"tests": ["core"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/realtime.rs", {"tests": ["mechanics", "stream"], "scorecard": [], "demos": [], "crates": ["omp"]}),
    ("omp/src/docs.rs", {"tests": ["core"], "scorecard": [], "demos": [], "crates": ["omp"]}),
]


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


def compute_impact(files: list[str]) -> dict[str, Any]:
    all_mods = set(available_test_modules())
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
        if norm.startswith("omp/src/demos/") and norm.endswith(".rs"):
            stem = Path(norm).stem
            if stem not in {"mod", "layout", "layout_hand", "engine_kit", "rom_kit"}:
                demos.add(stem)
                test_mods.add("demos")
                crates.add("omp")
                rebuilds.add("omp")
                matched = True

        # Rebuild rules
        if norm == "chrono" or norm.startswith("chrono/"):
            rebuilds.update(["chrono", "bridge", "omp"])
        elif norm.startswith("omp/bridge/") or norm == "omp/build.rs":
            rebuilds.update(["bridge", "omp"])
        elif norm.startswith("omp/src/") or norm == "omp/Cargo.toml":
            rebuilds.add("omp")
        elif norm.startswith("lbm/"):
            rebuilds.add("omp-lbm")
        elif norm.startswith("mpm/"):
            rebuilds.add("omp-mpm")
        elif norm.startswith("vbd/"):
            rebuilds.add("omp-vbd")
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

        # Domain impact rules
        for prefix, mapping in PATH_IMPACT_RULES:
            if norm == prefix.rstrip("/") or norm.startswith(prefix):
                matched = True
                for t in mapping["tests"]:
                    if t in all_mods:
                        test_mods.add(t)
                scorecard_domains.update(mapping["scorecard"])
                demos.update(mapping["demos"])
                crates.update(mapping["crates"])

        if not matched and not norm.endswith((".md", ".yml", ".yaml", ".txt", ".sh", ".py")) and not norm.startswith(".git"):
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
        "rebuilds": [r for r in ("chrono", "bridge", "omp", "omp-lbm", "omp-mpm", "omp-vbd", "wbm", "omp-fmu", "pyomp", "omp-web") if r in rebuilds],
        "unmapped_files": unmapped,
    }


# ---------------------------------------------------------------------------
# Subcommand: doctor
# ---------------------------------------------------------------------------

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
        ("omp-cli", [REPO_ROOT / "omp" / "src", REPO_ROOT / "wbm" / "src", REPO_ROOT / "cad" / "src"], "python3 scripts/dev.py build --omp"),
        ("omp", [REPO_ROOT / "omp" / "src"], "python3 scripts/dev.py build --omp"),
        ("omp-lbm", [REPO_ROOT / "lbm" / "src"], "python3 scripts/dev.py build --gpu"),
        ("omp-mpm", [REPO_ROOT / "mpm" / "src"], "python3 scripts/dev.py build --gpu"),
        ("omp-vbd", [REPO_ROOT / "vbd" / "src"], "python3 scripts/dev.py build --gpu"),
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
        for pkg, binary in (("lbm", "omp-lbm"), ("mpm", "omp-mpm"), ("vbd", "omp-vbd")):
            rc = run_stream(["cargo", "build", *profile_flag, "-p", pkg, "--bin", binary], dry_run=args.dry_run)
            if rc != 0:
                return rc
    elif not explicit:
        # Check if any GPU helper is stale relative to local edits and warn nicely
        stale_helpers = []
        for pkg, binary in (("lbm", "omp-lbm"), ("mpm", "omp-mpm"), ("vbd", "omp-vbd")):
            bp = target_root() / profile / exe_name(binary)
            st, _ = binary_is_stale(bp, [REPO_ROOT / pkg / "src"])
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
        if any(x in imp["rebuilds"] for x in ("omp-lbm", "omp-mpm", "omp-vbd")):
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


def _audit_unregistered_demos() -> list[str]:
    issues: list[str] = []
    mod_rs_path = DEMOS_DIR / "mod.rs"
    if not mod_rs_path.is_file():
        return issues
    text = mod_rs_path.read_text(encoding="utf-8", errors="replace")
    explicit_mods = set(re.findall(r"^\s*(?:pub\s+)?mod\s+([A-Za-z0-9_]+)\s*;", text, re.MULTILINE))
    macro_demos = set(re.findall(r"^\s*(?:@\s*[A-Za-z0-9_]+\s*::\s*)?([A-Za-z0-9_]+)\s*:\s*\"", text, re.MULTILINE))
    registered = explicit_mods | macro_demos | {"mod"}
    for f in sorted(DEMOS_DIR.glob("*.rs")):
        if f.stem not in registered:
            issues.append(f"omp/src/demos/{f.name} is not registered in omp/src/demos/mod.rs")
    return issues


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
    header("OpenMultiPhysics Contributor Audit")
    errors: list[str] = []
    warnings: list[str] = []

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
        ok("All demo files in omp/src/demos/ are registered in omp/src/demos/mod.rs")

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

    # 1. Static audit
    if not args.no_audit:
        audit_ns = argparse.Namespace(base=args.base, skip_commits=False, soft_commits=True)
        rc = cmd_audit(audit_ns)
        if rc != 0:
            overall_rc = 1

    # 2. Optional rebuild
    if args.build and imp["rebuilds"]:
        header("Building Affected Targets")
        build_ns = argparse.Namespace(
            omp="omp" in imp["rebuilds"],
            gpu=any(x in imp["rebuilds"] for x in ("omp-lbm", "omp-mpm", "omp-vbd")),
            bridge="bridge" in imp["rebuilds"],
            chrono="chrono" in imp["rebuilds"],
            all=False,
            profile="release",
            dry_run=args.dry_run,
        )
        rc = cmd_build(build_ns)
        if rc != 0:
            return rc

    # 3. Affected integration tests
    if not args.no_test and not args.quick:
        header("Affected Integration Tests")
        mods = imp["test_modules"]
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


def _scaffold_demo(args: argparse.Namespace) -> int:
    demo_id = args.id
    if not IDENT_RE.match(demo_id):
        fail(f"demo id {demo_id!r} must be snake_case (^[a-z][a-z0-9_]*$)")
        return 1
    target = DEMOS_DIR / f"{demo_id}.rs"
    if target.exists():
        fail(f"file already exists: {target.relative_to(REPO_ROOT)}")
        return 1

    title = args.title or demo_id.replace("_", " ").capitalize()
    topic = args.topic
    dim = args.dim
    complexity = args.complexity

    content = f"""#![allow(unused_imports)]
use super::*;
use crate::model::{{FnSpec, Project, StudyKind, Value}};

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

    if args.dry_run:
        info(f"[dry-run] Would create {target.relative_to(REPO_ROOT)}")
        print(f"  Registration line for omp/src/demos/mod.rs:\n  {reg_line}")
        return 0

    target.write_text(content, encoding="utf-8")
    ok(f"Created {target.relative_to(REPO_ROOT)}")

    if args.register:
        mod_rs = DEMOS_DIR / "mod.rs"
        text = mod_rs.read_text(encoding="utf-8")
        marker = "\n}\n\n// ---------------------------------------------------------------------------------------------\n// physics groups:"
        if marker in text:
            text = text.replace(marker, f"\n{reg_line}{marker}", 1)
            mod_rs.write_text(text, encoding="utf-8")
            ok(f"Registered `{demo_id}` in omp/src/demos/mod.rs")
        else:
            warn("Could not find demos! closing marker in omp/src/demos/mod.rs; add this line manually:")
            print(f"  {reg_line}")
    else:
        print(f"\n  Add this line inside `demos! {{ ... }}` in omp/src/demos/mod.rs (or re-run with --register):\n  {reg_line}")

    print(f"\n  Verify after building:\n    target/release/omp-cli check {demo_id}\n    target/release/omp-cli run {demo_id}")
    return 0


DOMAIN_LOCATIONS: dict[str, dict[str, str]] = {
    "thermal": {"solver": "omp/src/thermal_net.rs", "test_mod": "thermal", "cat": "Cat::Thermal", "prefix": "th_"},
    "circuit": {"solver": "omp/src/circuit/ (engine.rs, link.rs)", "test_mod": "circuit", "cat": "Cat::Electric", "prefix": "el_"},
    "magnetics": {"solver": "omp/src/mag/", "test_mod": "magnetics", "cat": "Cat::Magnetic", "prefix": "mag_"},
    "gas": {"solver": "omp/src/gas/ (net.rs, link.rs)", "test_mod": "gas", "cat": "Cat::Gas", "prefix": "gas_"},
    "hydraulics": {"solver": "omp/src/hyd/ (net.rs, link.rs)", "test_mod": "hydraulics", "cat": "Cat::Hydraulics", "prefix": "hyd_"},
    "refrig": {"solver": "omp/src/refrig/", "test_mod": "refrig", "cat": "Cat::Refrigeration", "prefix": "ref_"},
    "cfd": {"solver": "omp/src/cfd/ + lbm/src/", "test_mod": "cfd", "cat": "Cat::Cfd", "prefix": "cfd_"},
    "mechanics": {"solver": "omp/src/assemble.rs + omp/bridge/omp_chrono.cpp", "test_mod": "mechanics", "cat": "Cat::Rigid / Cat::Connection", "prefix": ""},
    "fea": {"solver": "omp/src/fe/ + omp/src/pde/solid/", "test_mod": "fea", "cat": "Cat::Flexible", "prefix": "fe_"},
    "acoustics": {"solver": "omp/src/wbm/ + omp/src/acoustics1d/", "test_mod": "acoustics", "cat": "Cat::Analysis", "prefix": "wbm_"},
    "control": {"solver": "omp/src/control.rs + omp/src/control_blocks.rs", "test_mod": "control", "cat": "Cat::Analysis", "prefix": "ctl_"},
    "valvetrain": {"solver": "omp/src/valvetrain/", "test_mod": "valvetrain", "cat": "Cat::Valvetrain", "prefix": "vt_"},
}


def _scaffold_component(args: argparse.Namespace) -> int:
    kind = args.kind
    domain = args.domain
    if not IDENT_RE.match(kind):
        fail(f"component kind {kind!r} must be snake_case (^[a-z][a-z0-9_]*$)")
        return 1
    meta = DOMAIN_LOCATIONS.get(domain, {"solver": "omp/src/<domain>/", "test_mod": "core", "cat": "Cat::Analysis", "prefix": ""})

    header(f"New Component Checklist: `{kind}` (domain: {domain})")
    print(f"""  1. Component definition & interfaces:
       omp/src/library.rs
       Add a `CompDef` entry with `kind: "{kind}"`, `cat: {meta["cat"]}`,
       interfaces (ports + domains), default parameters with units & `.help(...)`,
       and clear description citing the governing equation.

  2. In-app attribute documentation (if any parameter needs extra help):
       omp/src/docs.rs  (`specific("{kind}", "<param>")`)

  3. Model validation rules (port requirements, parameter bounds, study compatibility):
       omp/src/validate.rs

  4. Assembly & physics solver implementation:
       {meta["solver"]}
       + omp/src/assemble.rs / omp/src/cosim.rs / omp/src/run.rs (if cross-domain coupled)

  5. Result channels & units:
       Expose physically named channels with SI units; check conservation in omp/src/audit.rs.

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
    p_bld.add_argument("--gpu", action="store_true", help="Build GPU compute helpers (`omp-lbm`, `omp-mpm`, `omp-vbd`)")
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
    p_aud = sub.add_parser("audit", help="Fast zero-compile checks: test/demo registration, DCO, commits, hygiene")
    p_aud.add_argument("--base", help="Git ref for commit history audit (e.g. origin/main)")
    p_aud.add_argument("--skip-commits", action="store_true", help="Skip commit message / DCO checks")
    p_aud.add_argument("--soft-commits", action="store_true", help="Treat commit-history findings as warnings")
    p_aud.set_defaults(func=cmd_audit)

    # check
    p_chk = sub.add_parser("check", help="Pre-PR verification: audit + affected test modules + scorecard")
    p_chk.add_argument("--base", help="Git ref to diff against (e.g. origin/main)")
    p_chk.add_argument("--quick", action="store_true", help="Run audit and scorecard only (skip cargo test)")
    p_chk.add_argument("--build", action="store_true", help="Rebuild affected targets before checking")
    p_chk.add_argument("--no-audit", action="store_true", help="Skip static audit")
    p_chk.add_argument("--no-test", action="store_true", help="Skip integration tests")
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

    p_nd = sub_new.add_parser("demo", help="Create a new example model in omp/src/demos/")
    p_nd.add_argument("id", help="Demo identifier in snake_case (file name)")
    p_nd.add_argument("--title", help="Human-readable demo title")
    p_nd.add_argument("--topic", default="Mechanics", help='Example browser topic (e.g. "Heat transfer", "Electrical circuits")')
    p_nd.add_argument("--dim", default="0D", help='Dimensionality tag (e.g. "0D", "1D", "2D", "3D", "0D+3D")')
    p_nd.add_argument("--complexity", choices=("Simple", "Intermediate", "Advanced", "Flagship"), default="Intermediate")
    p_nd.add_argument("--register", action="store_true", help="Also append registration line to omp/src/demos/mod.rs")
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
