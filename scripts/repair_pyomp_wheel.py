#!/usr/bin/env python3
"""Makes a pyomp wheel self-contained: puts the native libraries of an OpenMultiPhysics package into it.

    python3 scripts/repair_pyomp_wheel.py --wheel target/wheels/pyomp-0.5.0-cp39-abi3-linux_x86_64.whl \
        --package dist/OpenMultiPhysics-0.5.0-linux-x86_64 --out dist/wheels [--plat-tag auto]

`maturin build` produces a wheel that holds only `pyomp/_native` (its rpaths point into the build tree). The package that
`scripts/package.sh` assembled from the same build holds everything the module needs, already relocatable, so the wheel
is completed from it instead of running auditwheel / delocate / delvewheel (which cannot be used with Chrono, oneMKL and
OpenCASCADE: they refuse or rename the libraries that oneMKL and Cantera load by name at run time):

  pyomp/libs/    every shared library of the package (lib/<group>/*, all groups flat; including the `omp-fmu` library,
                 which `Model.export_fmu` packs into FMUs together with the libraries around it)
  pyomp/bin/     unified GPU compute helper (`omp-gpu` / `omp-gpu.exe` for LBM CFD, MLS-MPM, and VBD), when present
  pyomp/data/    Chrono data (vehicle/, colormaps/) and the Cantera mechanism files (cantera/)
  <dist-info>/licenses/   the license texts of everything above, as in the package root: LICENSE-MIT, LICENSE-APACHE,
                 THIRD_PARTY_NOTICES.md, licenses/ (with INVENTORY.txt); every file is a `License-File` of the metadata.
                 `Model.export_fmu` finds this folder (omp-core/src/fmu_export.rs, find_license_root) and packs it into FMUs

and the module is made to look only there:

  Linux    RUNPATH of `_native` = $ORIGIN/libs (the libraries of the package already have $ORIGIN first)
  macOS    rpaths of `_native` = @loader_path/libs, absolute dependencies -> @rpath/<name>, ad-hoc code signature
  Windows  nothing to change: `pyomp/__init__.py` adds pyomp/libs with os.add_dll_directory

`--plat-tag auto` replaces the platform tag of the wheel with one that tells the truth about the bundled libraries (Linux:
manylinux_2_<minor of the glibc of this machine>, macOS: the highest minimum system version of the Mach-O files); a given
tag is used as it is. The wheel is written to --out; RECORD is regenerated.
"""
import argparse
import base64
import csv
import hashlib
import io
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

LIB_RE = re.compile(r"(\.dll$|\.dylib$|\.so$|\.so\.)", re.I)
# folders of lib/ that hold helper programs, runtime-loaded extras, or shaders rather than linked libraries
NOT_LIBS = {"lbm", "mpm", "vbd", "gpu", "ffmpeg", "oidn", "share", "sensor_shaders"}
# Linux libraries that collide with the host Python process's system OpenSSL 3.0 (loaded by stdlib ssl/hashlib):
# conda-forge's libcurl.so.4 (from HDF5's unused ROS3 VFD) requires OPENSSL_3.2.0 and libssl.so.3 requires
# OPENSSL_3.3.0; skipping all three lets libhdf5 resolve against the host OS's libcurl/OpenSSL 3 cleanly.
LINUX_SKIP_RE = re.compile(r"^lib(ssl|crypto|curl)\.so(\.|$)")


def run(*cmd):
    subprocess.run([str(c) for c in cmd], check=True)


def out(*cmd):
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True).stdout


def is_library(p: Path) -> bool:
    return p.is_file() and bool(LIB_RE.search(p.name))


_MACOS_LOAD_CMDS = {
    "LC_LOAD_DYLIB",
    "LC_LOAD_WEAK_DYLIB",
    "LC_REEXPORT_DYLIB",
    "LC_LAZY_LOAD_DYLIB",
    "LC_LOAD_UPWARD_DYLIB",
}


def macos_load_deps(f: Path) -> list[str]:
    """Install names loaded by a Mach-O file (strictly LC_LOAD_* / LC_REEXPORT_DYLIB, excluding LC_ID_DYLIB)."""
    deps = []
    in_load = False
    for ln in out("otool", "-l", f).splitlines():
        s = ln.strip()
        if s.startswith("cmd "):
            in_load = s.split(None, 1)[1] in _MACOS_LOAD_CMDS
        elif in_load and s.startswith("name "):
            deps.append(s.split(None, 1)[1].split(" (offset ", 1)[0])
            in_load = False
    return deps


def needed_names(files, system: str):
    """Library names the given files link against (DT_NEEDED / load commands), or None when they cannot be read."""
    names = set()
    try:
        for f in files:
            if system == "Linux":
                for ln in out("readelf", "-d", f).splitlines():
                    m = re.search(r"\(NEEDED\).*\[(.+)\]", ln)
                    if m:
                        names.add(m.group(1))
            elif system == "Darwin":
                for dep in macos_load_deps(f):
                    names.add(os.path.basename(dep))
            else:
                return None
    except (OSError, subprocess.CalledProcessError):
        return None
    return names


def copy_libs(package: Path, dest: Path, native: Path = None, system: str = "") -> int:
    """Copies the libraries of the package once each. The package keeps a library known by several names as one file plus
    symbolic links, which a wheel cannot hold: the file is stored under the name(s) other libraries actually link against
    (its own name when none does), not once per alias."""
    dest.mkdir(parents=True, exist_ok=True)
    groups = {}  # real file -> [names in the package]
    for group in sorted(p for p in (package / "lib").iterdir() if p.is_dir() and p.name not in NOT_LIBS):
        for f in sorted(group.iterdir()):
            if is_library(f):
                groups.setdefault(f.resolve(), []).append(f.name)
    need = needed_names([*groups, *([native] if native else [])], system)
    n = 0
    for real, names in groups.items():
        names = sorted(set(names), key=lambda x: (x != real.name, x))  # the real name first
        if system == "Linux" and any(LINUX_SKIP_RE.match(x) for x in names):
            continue
        keep = names if need is None else ([x for x in names if x in need] or [real.name])
        for name in keep:
            if not (dest / name).exists():
                shutil.copyfile(real, dest / name)
                shutil.copymode(real, dest / name)
                n += 1
    return n


def copy_data(package: Path, dest: Path) -> list:
    got = []
    for sub in ("vehicle", "colormaps", "cantera"):
        src = package / "data" / sub
        if src.is_dir():
            shutil.copytree(src, dest / sub, dirs_exist_ok=True)
            got.append(sub)
    return got


def copy_gpu_helper(package: Path, dest: Path, system: str) -> str:
    """Copies the unified `omp-gpu` helper executable into pyomp/bin/ when present in the package."""
    exe = "omp-gpu.exe" if system == "Windows" else "omp-gpu"
    src = package / "lib" / "gpu" / exe
    if not src.is_file():
        return ""
    dest.mkdir(parents=True, exist_ok=True)
    out_path = dest / exe
    shutil.copyfile(src, out_path)
    shutil.copymode(src, out_path)
    if system != "Windows":
        os.chmod(out_path, out_path.stat().st_mode | 0o755)
    return exe


def copy_sensor_shaders(package: Path, pyomp_dir: Path) -> int:
    """Copies Chrono::Sensor Vulkan SPIR-V shaders (.spv) preserving the relative path from pyomp/libs/:
    Linux   -> pyomp/share/chrono/sensor_shaders/vulkan/*.spv  (../share/chrono/sensor_shaders/vulkan)
    Windows -> pyomp/sensor_shaders/vulkan/*.spv               (../sensor_shaders/vulkan)
    """
    candidates = [
        (Path("share") / "chrono" / "sensor_shaders" / "vulkan",),
        (Path("sensor_shaders") / "vulkan",),
        (Path("share") / "chrono_sensor" / "shaders" / "vulkan",),
    ]
    for (rel,) in candidates:
        src = package / "lib" / rel
        if not src.is_dir():
            continue
        spvs = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() == ".spv")
        if not spvs:
            continue
        out_dir = pyomp_dir / rel
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in spvs:
            shutil.copyfile(p, out_dir / p.name)
        return len(spvs)
    return 0


LICENSE_FILES = ("LICENSE-MIT", "LICENSE-APACHE", "NOTICE", "LICENSE-chrono", "THIRD_PARTY_NOTICES.md")
LICENSE_REQUIRED = ("LICENSE-MIT", "LICENSE-APACHE", "NOTICE", "THIRD_PARTY_NOTICES.md", "licenses/INVENTORY.txt")


def _find_pkg_license(package: Path, name: str) -> Path | None:
    """Finds a license or notice file at `<pkg>/<name>` or `<pkg>/licenses/<name>`."""
    for cand in (package / name, package / "licenses" / name):
        if cand.is_file():
            return cand
    return None


def add_licenses(package: Path, distinfo: Path) -> int:
    """Copies the license files of the package into <dist-info>/licenses and lists them as License-File in METADATA."""
    for need in LICENSE_REQUIRED:
        if _find_pkg_license(package, need) is None:
            sys.exit(f"error: {package / need} not found: the wheel would carry the bundled libraries without their licenses")
    lic = distinfo / "licenses"
    lic.mkdir(exist_ok=True)
    for name in LICENSE_FILES:
        src = _find_pkg_license(package, name)
        if src is not None:
            shutil.copyfile(src, lic / name)
    shutil.copytree(package / "licenses", lic / "licenses", dirs_exist_ok=True)
    names = sorted(p.relative_to(lic).as_posix() for p in lic.rglob("*") if p.is_file())
    meta = distinfo / "METADATA"
    head, sep, body = meta.read_text(encoding="utf-8").partition("\n\n")
    lines = [ln for ln in head.split("\n") if not ln.startswith("License-File:")]
    lines += [f"License-File: {n}" for n in names]
    meta.write_text("\n".join(lines) + (sep + body if sep else "\n"), encoding="utf-8")
    return len(names)


def macos_rpaths(f: Path):
    lines = out("otool", "-l", f).splitlines()
    res = []
    for i, ln in enumerate(lines):
        if ln.strip() == "cmd LC_RPATH":
            m = re.search(r"path (\S+)", lines[i + 2])
            if m:
                res.append(m.group(1))
    return res


def fix_native(native: Path, system: str):
    if system == "Linux":
        run("patchelf", "--set-rpath", "$ORIGIN/libs", native)
    elif system == "Darwin":
        for rp in macos_rpaths(native):
            run("install_name_tool", "-delete_rpath", rp, native)
        run("install_name_tool", "-add_rpath", "@loader_path/libs", native)
        for dep in macos_load_deps(native):
            if dep.startswith(("/usr/lib/", "/System/", "@rpath/")):
                continue
            run("install_name_tool", "-change", dep, "@rpath/" + os.path.basename(dep), native)
        sign_id = os.environ.get("OMP_APPLE_SIGN_IDENTITY", "").strip() or "-"
        if sign_id == "-":
            run("codesign", "--force", "--sign", "-", native)
        else:
            run("codesign", "--force", "--timestamp", "--sign", sign_id, native)


def macos_min_version(files) -> tuple:
    best = (11, 0)
    for f in files:
        txt = out("otool", "-l", f)
        for blk in re.split(r"Load command \d+", txt):
            if "LC_BUILD_VERSION" in blk and "platform 1" in blk:  # platform 1 = macOS
                m = re.search(r"minos (\d+)\.(\d+)", blk)
            elif "LC_VERSION_MIN_MACOSX" in blk:
                m = re.search(r"version (\d+)\.(\d+)", blk)
            else:
                continue
            if m:
                best = max(best, (int(m.group(1)), int(m.group(2))))
    return best


def platform_tag(system: str, current: str, root: Path) -> str:
    if system == "Linux":
        arch = {"amd64": "x86_64"}.get(platform.machine().lower(), platform.machine())
        libc, ver = platform.libc_ver()
        m = re.match(r"(\d+)\.(\d+)", ver)
        if libc != "glibc" or not m:
            return current
        return f"manylinux_{m.group(1)}_{m.group(2)}_{arch}"
    if system == "Darwin":
        files = [
            p
            for p in root.rglob("*")
            if p.is_file() and (p.suffix in (".dylib", ".so") or p.parent.name == "bin")
        ]
        major, minor = macos_min_version(files)
        if major >= 11:
            # PyPA packaging.tags only emits macosx_<major>_0_<arch> for macOS 11+; a non-zero minor
            # (e.g. macosx_27_3_arm64 from a dylib minos) is rejected by pip on every macOS 11+ host.
            minor = 0
        arch = "arm64" if platform.machine() == "arm64" else "x86_64"
        return f"macosx_{major}_{minor}_{arch}"
    return current


def sha(path: Path):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
            n += len(chunk)
    return "sha256=" + base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode(), n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wheel", required=True, type=Path)
    ap.add_argument("--package", required=True, type=Path, help="dist/OpenMultiPhysics-<version>-<os>-<arch> of scripts/package.sh")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--plat-tag", default="", help="platform tag of the repaired wheel, or 'auto'")
    a = ap.parse_args()
    system = platform.system()
    if not (a.package / "lib").is_dir():
        sys.exit(f"error: {a.package}/lib not found: run scripts/package.sh first")

    work = Path(tempfile.mkdtemp(prefix="pyomp-wheel-"))
    try:
        root = work / "w"
        with zipfile.ZipFile(a.wheel) as z:
            z.extractall(root)
        natives = [p for p in (root / "pyomp").glob("_native*") if p.suffix in (".so", ".pyd", ".dylib")]
        if len(natives) != 1:
            sys.exit(f"error: expected one pyomp/_native module in {a.wheel}, found {natives}")
        n = copy_libs(a.package, root / "pyomp" / "libs", natives[0], system)
        data = copy_data(a.package, root / "pyomp" / "data")
        gpu_exe = copy_gpu_helper(a.package, root / "pyomp" / "bin", system)
        n_spv = copy_sensor_shaders(a.package, root / "pyomp")
        print(
            f"== {n} libraries, data: {', '.join(data) or 'none'}"
            + (f", gpu helper: {gpu_exe}" if gpu_exe else "")
            + (f", {n_spv} sensor shaders" if n_spv else "")
        )
        if n == 0:
            sys.exit("error: the package has no libraries")
        for need in ("omp_chrono", "omp_cantera"):
            if not any(need in p.name for p in (root / "pyomp" / "libs").iterdir()):
                sys.exit(f"error: no {need} library in the package")
        if (a.package / "lib" / "gpu").is_dir() and not gpu_exe:
            sys.exit("error: package has lib/gpu/ directory but no omp-gpu executable")
        if system != "Darwin" and any("chrono_sensor" in p.name.lower() for p in (root / "pyomp" / "libs").iterdir()) and n_spv == 0:
            sys.exit("error: Chrono::Sensor is bundled in pyomp/libs, but no Vulkan SPIR-V shaders (*.spv) were found in the package")
        fix_native(natives[0], system)

        distinfo = next(root.glob("pyomp-*.dist-info"))
        print(f"== {add_licenses(a.package, distinfo)} license files in {distinfo.name}/licenses")
        wheel_file = distinfo / "WHEEL"
        tags = re.findall(r"^Tag: (.+)$", wheel_file.read_text(), re.M)
        name = a.wheel.name[:-4].split("-")
        if a.plat_tag:
            new_plat = platform_tag(system, name[-1], root) if a.plat_tag == "auto" else a.plat_tag
            tags = [t.rsplit("-", 1)[0] + "-" + new_plat for t in tags]
            txt = re.sub(r"^Tag: .+\n", "", wheel_file.read_text(), flags=re.M).rstrip("\n") + "\n"
            txt += "".join(f"Tag: {t}\n" for t in tags)
            wheel_file.write_text(txt)
            name[-1] = new_plat
        print(f"== tag: {', '.join(tags)}")

        # RECORD
        rec = distinfo / "RECORD"
        rows = []
        for p in sorted(root.rglob("*")):
            if p.is_file() and p != rec:
                digest, size = sha(p)
                rows.append((p.relative_to(root).as_posix(), digest, size))
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerows(rows)
        w.writerow((rec.relative_to(root).as_posix(), "", ""))
        rec.write_text(buf.getvalue())

        a.out.mkdir(parents=True, exist_ok=True)
        dest = a.out / ("-".join(name) + ".whl")
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            files = sorted(p for p in root.rglob("*") if p.is_file())
            # RECORD last, as wheel does
            files.sort(key=lambda p: p == rec)
            for p in files:
                info = zipfile.ZipInfo.from_file(p, p.relative_to(root).as_posix())
                info.compress_type = zipfile.ZIP_DEFLATED
                with open(p, "rb") as fh:
                    z.writestr(info, fh.read(), compresslevel=6)
        print(f"== wrote {dest} ({dest.stat().st_size / 1e6:.0f} MB)")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
