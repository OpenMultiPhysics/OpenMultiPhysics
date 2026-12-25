#!/usr/bin/env python3
"""Puts the license files of everything a portable package ships into <package>/licenses (scripts/package.sh).

  python3 collect_licenses.py --pkg <package dir> --manifest <file> --os linux|macos|windows [--strict]
  python3 collect_licenses.py --rust-only --out <dir> [--roots omp-web --target wasm32-unknown-unknown]
                                                           only the Rust crate licenses, all platforms (or one root crate / target)

1. copies the repository's licenses/ folder (the license texts of the known components);
2. for every library below <package>/lib, finds where it came from (the manifest lines "<copy>\t<source>") and copies
   the license files of that Debian package, Homebrew formula, conda package or OCCT archive into licenses/bundled/;
3. writes the license texts of all Rust crates in the executables to licenses/rust/;
4. writes licenses/INVENTORY.txt.

Stops with an error when a library may not be shipped (GPL-only libraries, GPL / nonfree FFmpeg builds, copyleft-only
crates). With --strict it also stops when a library has no license text at all.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
STATIC = os.path.join(ROOT, "licenses")

# a Project Chrono module library (libChrono_core.so, Chrono_core.dll, libChronoModels_vehicle.dylib, ...), with or without
# version suffix: the file name must end here so that chrono_fsi does not match chrono_fsitdpf
CHRONO_END = r"([._-]|$)"
# any Project Chrono library: one that matches no entry of KNOWN is an error in every mode, whatever its origin
CHRONO_ANY = r"(lib)?chrono"

# lower-case file name -> folders of licenses/ that cover it (first match wins)
KNOWN = [
    (r"(lib)?omp_(chrono|cantera|fmu)\.", []),  # OpenMultiPhysics itself
    (r"omp-(gpu|lbm|mpm|vbd)(\.exe)?$", []),  # OpenMultiPhysics itself (Rust crates in licenses/rust/)
    (r"ffmpeg(\.exe)?$", ["ffmpeg"]),  # stand-alone LGPL ffmpeg of lib/ffmpeg (MP4 export)
    # Project Chrono: one entry per audited module. An unknown libChrono* / libChronoModels* file is an error (see
    # CHRONO_ANY below), so a new module is added here only after its dependencies have been checked.
    # chrono-third-party holds the notices of the third-party sources compiled into the modules (Bullet, stb, RapidJSON,
    # the FMI headers, miniz-cpp, fast_matrix_market, FlatBuffers, ...)
    (r"(lib)?chrono_core" + CHRONO_END, ["chrono", "chrono-third-party", "eigen", "spectra", "thrust", "yaml-cpp"]),
    (r"(lib)?chrono_modal" + CHRONO_END, ["chrono", "chrono-third-party", "eigen", "spectra"]),
    (r"(lib)?chrono_multicore" + CHRONO_END, ["chrono", "chrono-third-party", "eigen", "thrust"]),
    (r"(lib)?chrono_vehicle" + CHRONO_END, ["chrono", "chrono-third-party", "eigen", "yaml-cpp"]),  # also vehicle_cosim
    (r"(lib)?chronomodels_(vehicle|robot)" + CHRONO_END, ["chrono", "chrono-third-party", "eigen"]),
    (r"(lib)?chrono_peridynamics" + CHRONO_END, ["chrono", "chrono-third-party", "eigen"]),
    (r"(lib)?chrono_fsi(\.|$)", ["chrono", "chrono-third-party", "eigen"]),  # FSI base (the SPH module is not built)
    (r"(lib)?chrono_fsitdpf" + CHRONO_END, ["chrono", "chrono-third-party", "eigen", "seastack", "yaml-cpp"]),  # SEA-Stack linked in
    (r"(lib)?chrono_fmi" + CHRONO_END, ["chrono", "chrono-third-party", "eigen"]),  # FMI import: fmu-forge, miniz-cpp, FMI headers
    # Chrono::Sensor: stb is in chrono-third-party; the Metal / Vulkan backends use system frameworks and the system Vulkan
    # loader. GLFW / GLEW (optional visualisation, USE_SENSOR_GLFW) and the OptiX / CUDA / OpenVDB backends are not audited:
    # a package that ships their libraries fails --strict until their texts are added
    (r"(lib)?chrono_sensor" + CHRONO_END, ["chrono", "chrono-third-party", "eigen"]),
    (r"(lib)?chrono_pardisomkl" + CHRONO_END, ["chrono", "chrono-third-party", "eigen", "intel-mkl"]),
    (r"(lib)?yaml-cpp", ["yaml-cpp"]),
    (r"(lib)?cantera", ["cantera", "eigen", "highfive", "fmt", "sundials", "yaml-cpp"]),
    (r"(lib)?fmt[.-]", ["fmt"]),
    (r"(lib)?sundials", ["sundials"]),
    (r"(lib)?hdf5", ["hdf5"]),
    (r"(lib)?(openblas|blas|lapack|cblas)", ["openblas"]),
    (r"(lib)?(mkl_|iomp5|svml|imf|irc|irng|intlc|mmd)", ["intel-mkl"]),
    (r"(lib)?tk[a-z0-9]+\.", ["opencascade"]),
    (r"(lib)?openimagedenoise", ["oidn"]),  # optional lib/oidn (OMP_PACKAGE_OIDN=1); licenses/oidn is written by package.sh
    (r"(lib)?tbb", ["onetbb"]),
    (r"(lib)?jemalloc", ["jemalloc"]),
    (r"(lib)?freetype", ["freetype"]),
    (r"(lib)?freeimage", ["freeimage"]),
    (r"openvr_api", ["openvr"]),
    (r"(lib)?(avcodec|avformat|avutil|avdevice|avfilter|swscale|swresample)\b", ["ffmpeg"]),
    (r"(lib)?png", ["libpng"]),
    (r"(lib)?brotli", ["brotli"]),
    (r"(libz|zlib\d*)[._-]", ["zlib"]),
    (r"(lib)?(sz|szip|aec)[._-]", ["libaec"]),
    (r"(lib)?zstd[._-]", ["zstd"]),
    (r"(lib)?icu(uc|dt|data|i18n)[0-9._-]", ["icu"]),
    (r"(vcruntime|msvcp|concrt|vcomp|vccorlib)", ["msvc-runtime"]),
    (r"(dxcompiler|dxil)\.dll$", ["dxc"]),  # Microsoft DirectX Shader Compiler (DX12 SM 6.5+ on Windows)
    (r".*\.spv$", ["chrono"]),  # Chrono::Sensor compiled Vulkan SPIR-V shaders
    (r"libomp[.-]", ["llvm-openmp"]),
    (r"lib(stdc\+\+|gcc_s|gomp|gfortran|quadmath|atomic)", ["gcc-runtime"]),
]

# The one documented exception to the "no GPL" rule: the GCC runtime libraries of Linux packages are GPL-3.0 with the GCC
# Runtime Library Exception 3.1 (libstdc++, libgcc_s, libgomp, libgfortran, libatomic) or LGPL-2.1+ (libquadmath). They are
# accepted by name only, and only when licenses/gcc-runtime carries the three texts (see THIRD_PARTY_NOTICES.md).
GCC_RUNTIME = r"lib(stdc\+\+|gcc_s|gomp|gfortran|quadmath|atomic)"
GCC_RUNTIME_TEXTS = ("GPL-3.0.txt", "GCC-exception-3.1.txt", "LGPL-2.1.txt")

# GPL libraries that distributions pull in through image / video libraries: they must not be in a package
FORBIDDEN = r"(lib)?(jbig|x264|x265|xvidcore|readline|gsl|gslcblas|fftw3|postproc)([.-]|\d|$)"


def die(msg):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def run(*cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except OSError:
        return None
    return r.stdout if r.returncode == 0 else None


def native(path):
    """Git Bash paths (/c/...) to Windows paths."""
    if os.name == "nt":
        m = re.match(r"^/([a-zA-Z])/(.*)$", path)
        if m:
            return f"{m.group(1)}:/{m.group(2)}"
    return path


def safe(name):
    return re.sub(r"[^A-Za-z0-9._+-]", "_", name)


def copy_file(src, dst_dir, name=None):
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, name or os.path.basename(src))
    if not os.path.exists(dst):
        shutil.copyfile(src, dst)  # contents only: sources may be read-only


# ---- where a library came from ---------------------------------------------------------------------------------
# each returns (origin, version, license id, number of license files copied) or None

def conda_license_dir(record, env, stem):
    """info/licenses of the extracted package of a conda-meta record (saved inside env/conda-licenses or in the pkgs cache)."""
    saved = os.path.join(env, "conda-licenses", stem)
    if os.path.isdir(saved):
        return saved
    caches = [os.environ.get("CONDA_PKGS_DIRS")]
    for root in (os.environ.get("MAMBA_ROOT_PREFIX"), os.environ.get("CONDA"), os.path.join(env, "..", ".."),
                 "~/micromamba", "~/.local/share/mamba", "~/AppData/Roaming/mamba"):
        if root:
            caches.append(os.path.join(os.path.expanduser(root), "pkgs"))
    dirs = [record.get("extracted_package_dir")] + [os.path.join(c, stem) for c in caches if c]
    for d in dirs:
        if d and os.path.isdir(os.path.join(d, "info", "licenses")):
            return os.path.join(d, "info", "licenses")
    return None


def from_conda(src, out):
    d = os.path.dirname(src)
    while d != os.path.dirname(d):
        meta = os.path.join(d, "conda-meta")
        if os.path.isdir(meta):
            rel = os.path.relpath(src, d).replace("\\", "/").lower()
            for f in glob.glob(os.path.join(meta, "*.json")):
                with open(f, encoding="utf-8") as fh:
                    j = json.load(fh)
                if rel not in (x.replace("\\", "/").lower() for x in j.get("files", [])):
                    continue
                n = 0
                lic = conda_license_dir(j, d, os.path.basename(f)[:-len(".json")])
                for base, _, files in os.walk(lic) if lic else []:
                    for name in files:
                        flat = safe(os.path.relpath(os.path.join(base, name), lic).replace(os.sep, "_"))
                        copy_file(os.path.join(base, name), os.path.join(out, safe(j["name"])), flat)
                        n += 1
                return f"conda-forge {j['name']}", j.get("version", "?"), j.get("license", "?"), n
            return None
        d = os.path.dirname(d)
    return None


def from_dpkg(src, out):
    candidates = [src, os.path.realpath(src)]
    for p in list(candidates):
        candidates.append(p[4:] if p.startswith("/usr/") else "/usr" + p)  # merged /usr
    for p in candidates:
        found = run("dpkg", "-S", p)
        if not found:
            continue
        pkg = None
        for line in found.splitlines():
            if line.startswith(("diversion ", "local diversion ")):
                continue
            if ":" in line:
                pkg = line.split(":")[0].split(",")[0].strip()
                break
        if not pkg:
            continue
        version = (run("dpkg-query", "-W", "-f", "${Version}", pkg) or "?").strip()
        doc = f"/usr/share/doc/{pkg}/copyright"
        n = 0
        if os.path.exists(doc):
            copy_file(doc, os.path.join(out, safe(pkg)))
            n = 1
            with open(doc, encoding="utf-8", errors="replace") as fh:
                for common in set(re.findall(r"/usr/share/common-licenses/([A-Za-z0-9.+-]*[A-Za-z0-9+])", fh.read())):
                    c = f"/usr/share/common-licenses/{common}"
                    if os.path.exists(c):
                        copy_file(c, os.path.join(out, "common-licenses"))
        return f"Debian package {pkg}", version, "see copyright file", n
    return None


def from_brew(src, out):
    m = re.match(r"^(.*/Cellar/([^/]+)/([^/]+))/", os.path.realpath(src))
    if not m:
        return None
    keg, formula, version = m.groups()
    n = 0
    for base in (keg, os.path.join(keg, "share", "doc", formula)):
        for f in glob.glob(os.path.join(base, "*")):
            if os.path.isfile(f) and re.search(r"(?i)(license|licence|copying|notice|exception)", os.path.basename(f)):
                copy_file(f, os.path.join(out, safe(formula)))
                n += 1
    return f"Homebrew {formula}", version, "see license files", n


def from_occt(src, out):
    """The runtime folder of scripts/fetch_occt_windows.sh, which keeps the license files next to it."""
    lic = os.path.join(os.path.dirname(os.path.dirname(src)), "licenses")
    if os.path.basename(os.path.dirname(src)) != "runtime" or not os.path.isdir(lic):
        return None
    shutil.copytree(lic, os.path.join(out, "occt-windows"), dirs_exist_ok=True)
    return "OCCT release archive", "see scripts/fetch_occt_windows.sh", "see license files", len(os.listdir(lic))


def collect_libraries(pkg, manifest, os_name):
    sources = {}
    with open(manifest, encoding="utf-8") as fh:
        for line in fh:
            if "\t" in line:
                dst, src = line.rstrip("\r\n").split("\t", 1)
                sources[os.path.basename(dst)] = native(src)
    out = os.path.join(pkg, "licenses", "bundled")
    inventory, uncovered, forbidden = [], [], []
    lib_root = os.path.realpath(os.path.join(pkg, "lib"))
    for base, _, files in os.walk(lib_root):
        for name in sorted(files):
            path = os.path.join(base, name)
            if os.path.islink(path):
                continue
            low = name.lower()
            if low.endswith((".txt", ".md")):
                continue  # notes next to a program (lib/ffmpeg/SOURCE.txt), not a library
            if re.match(FORBIDDEN, low):
                forbidden.append(f"{name}: GPL library ({sources.get(name, 'unknown source')})")
            if re.match(r"(lib)?(av|sw|postproc)|ffmpeg(\.exe)?$", low):
                with open(path, "rb") as fh:
                    bad = re.search(rb"lib\w+ license: (GPL[^\0]*|nonfree[^\0]*)|--enable-(gpl|nonfree)", fh.read())
                if bad:
                    forbidden.append(f"{name}: {bad.group(0).decode(errors='replace')}")
            folders = next((c for pattern, c in KNOWN if re.match(pattern, low)), None)
            if re.match(GCC_RUNTIME, low):
                absent = [t for t in GCC_RUNTIME_TEXTS if not os.path.isfile(os.path.join(pkg, "licenses", "gcc-runtime", t))]
                if absent:
                    uncovered.append(f"{name}: GCC runtime exception needs licenses/gcc-runtime/{', '.join(absent)}")
            found = None
            src = sources.get(name)
            if src and os.path.exists(src):
                found = from_conda(src, out) or from_brew(src, out) or from_occt(src, out)
                if not found and os_name == "linux":
                    found = from_dpkg(src, out)
            missing = [c for c in folders or [] if not glob.glob(os.path.join(pkg, "licenses", c, "*"))]
            if folders is None and re.match(CHRONO_ANY, low):
                # a Chrono module nobody audited: its third-party dependencies are unknown, whatever package it came from
                uncovered.append(f"{name}: Project Chrono library without an audited entry in KNOWN (source: {src or 'unknown'})")
            elif missing:
                uncovered.append(f"{name}: licenses/{', '.join(missing)} is empty")
            elif folders is None and not (found and found[3] > 0):
                uncovered.append(f"{name}: no license text (source: {src or 'unknown'})")
            rel = "lib/" + os.path.relpath(path, lib_root).replace(os.sep, "/")
            origin = f"{found[0]} {found[1]} [{found[2]}]" if found else "see THIRD_PARTY_NOTICES.md"
            if re.match(GCC_RUNTIME, low):
                origin += " [GPL-3.0 WITH GCC-exception-3.1 / LGPL-2.1+: documented exception, THIRD_PARTY_NOTICES.md]"
            texts = ", ".join(f"licenses/{c}" for c in folders or [])
            inventory.append(f"{rel}\n    from: {origin}" + (f"\n    texts: {texts}" if texts else ""))
    return inventory, uncovered, forbidden


# ---- Rust crates ------------------------------------------------------------------------------------------------

# SPDX license expressions of crates are checked against an explicit allowlist. An OR is fine when one alternative is
# allowed, an AND needs all of its operands, WITH needs an allowed license and an allowed exception. Anything that is not on
# the list (GPL / AGPL / LGPL-only, SSPL, CC-BY-NC, UNLICENSED, LicenseRef-*, CDDL, EPL, ...) fails.
ALLOWED_LICENSES = {
    "MIT", "Apache-2.0", "BSD-1-Clause", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "BSL-1.0", "0BSD", "Unlicense",
    "Unicode-3.0", "Unicode-DFS-2016", "CC0-1.0", "CDLA-Permissive-2.0", "OFL-1.1", "Ubuntu-font-1.0",
    "MPL-2.0",  # file-level copyleft: allowed unmodified, with its notice and a link to the source (THIRD_PARTY_NOTICES.md)
}
ALLOWED_EXCEPTIONS = {"LLVM-exception"}
# crates without an SPDX `license` field (only a license-file): the license a reviewer read in the file
REVIEWED_LICENSE_FILE = {"cfg_block": "Apache-2.0"}


def spdx_tokens(expr):
    toks = re.findall(r"\(|\)|/|[A-Za-z0-9][A-Za-z0-9.+-]*", expr)
    if "".join(toks).replace("/", "") != re.sub(r"\s+", "", expr).replace("/", ""):
        raise ValueError("unexpected characters")
    return ["OR" if t == "/" else t for t in toks]  # the legacy "MIT/Apache-2.0" form means OR


def spdx_allowed(expr):
    """True when the SPDX expression may be shipped. Raises ValueError for an expression that cannot be parsed."""
    toks, pos = spdx_tokens(expr), [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def simple():
        t = peek()
        if t is None:
            raise ValueError("unexpected end")
        if t == "(":
            take()
            v = alt()
            if peek() != ")":
                raise ValueError("missing )")
            take()
            return v
        if t in (")", "AND", "OR", "WITH"):
            raise ValueError(f"unexpected {t}")
        take()
        ident = t[:-1] if t.endswith("+") else t  # "MPL-2.0+" = that version or later
        ok = ident in ALLOWED_LICENSES
        if peek() == "WITH":
            take()
            exc = take()  # always consumed, whatever ok is
            ok = ok and exc in ALLOWED_EXCEPTIONS
        return ok

    def conj():
        v = simple()
        while peek() == "AND":
            take()
            v = simple() and v  # evaluate both operands
        return v

    def alt():
        v = conj()
        while peek() == "OR":
            take()
            v = conj() or v
        return v

    v = alt()
    if peek() is not None:
        raise ValueError(f"unexpected {peek()}")
    return v


def vendored_license_files(crate_dir):
    """License and notice files that belong to a path crate of a vendored project without a license file of its own.

    The crates of the solidcraft/ submodule (the embedded CAD engine) carry no license file in their folders: their
    copyright line is in the project's NOTICE. The projects vendored in solidcraft/vendor/ (egui, winit) keep their own
    license files in their top folder. The crates of its solidcore kernel (a port of NVIDIA's USD BRep, Apache-2.0
    only) fall under solidcore/LICENSE and solidcore/NOTICE, which Apache-2.0 section 4 requires to stay with copies."""
    d = crate_dir.replace(os.sep, "/")
    m = re.match(r"(.*/solidcraft/vendor/[^/]+)(/|$)", d)
    if m:
        return sorted(glob.glob(os.path.join(m.group(1), "LICENSE*")))
    if "/solidcraft/solidcore/" in d:
        folder, names = "solidcore", ("LICENSE", "NOTICE")
    elif "/solidcraft/" in d:
        folder, names = "solidcraft", ("LICENSE-MIT", "LICENSE-APACHE", "NOTICE")
    else:
        return []
    return [os.path.join(STATIC, folder, n) for n in names if os.path.isfile(os.path.join(STATIC, folder, n))]


# workspace crates whose normal dependencies end up in what a package ships: the executables (omp, omp-gpu, lbm,
# mpm, vbd), the FMU runtime library (omp-fmu, lib/fmu) and the Python extension (pyomp, the wheel)
SHIPPED_ROOTS = ("omp", "omp-gpu", "lbm", "mpm", "vbd", "omp-fmu", "pyomp")
# every root there is, for the license gate of --rust-only: also the browser portal omp-web (CI artifact, not in packages)
ALL_ROOTS = SHIPPED_ROOTS + ("omp-web",)


def rust_licenses(out, all_platforms, roots=SHIPPED_ROOTS, target=None):
    cmd = ["cargo", "metadata", "--format-version", "1", "--locked", "--manifest-path", os.path.join(ROOT, "Cargo.toml")]
    if target:
        cmd += ["--filter-platform", target]
    elif not all_platforms:
        host = re.search(r"^host: (\S+)", run("rustc", "-vV") or "", re.M)
        if host:
            cmd += ["--filter-platform", host.group(1)]
    text = run(*cmd)
    if text is None:
        die("cargo metadata failed (needed for the Rust crate licenses)")
    meta = json.loads(text)
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    # normal dependencies of the root crates: what ends up in the shipped binaries
    todo = [i for i, p in packages.items() if p["name"] in roots and i in meta["workspace_members"]]
    if not todo:
        die(f"none of the root crates {', '.join(roots)} is in the workspace")
    seen = set()
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        todo += [d["pkg"] for d in nodes[i]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]
    crates = sorted((packages[i] for i in seen if i not in meta["workspace_members"]), key=lambda p: (p["name"], p["version"]))

    texts, listing, used_ids, bad = {}, [], set(), []
    for p in crates:
        expr = p.get("license") or ""
        if not expr:
            expr = REVIEWED_LICENSE_FILE.get(p["name"], "")
            if not expr:
                bad.append(f"{p['name']} {p['version']}: no SPDX license field (license-file only): read the file and add the "
                           "crate to REVIEWED_LICENSE_FILE in scripts/collect_licenses.py")
        try:
            if expr and not spdx_allowed(expr):
                bad.append(f"{p['name']} {p['version']}: license `{expr}` is not allowed (allowlist ALLOWED_LICENSES)")
        except ValueError as e:
            bad.append(f"{p['name']} {p['version']}: cannot parse license `{expr}` ({e})")
        crate_dir = os.path.dirname(p["manifest_path"])
        files = []
        for base, dirs, names in os.walk(crate_dir):
            dirs[:] = [d for d in dirs if d not in ("target", ".git")]
            files += [os.path.join(base, n) for n in names
                      if re.match(r"(?i)(licen[sc]e|copying|copyright|notice|unlicense|ofl|ufl)", n)
                      and not n.endswith((".rs", ".toml"))]
        files += vendored_license_files(crate_dir)
        label = f"{p['name']} {p['version']}"
        authors = ", ".join(p.get("authors") or [])
        listing.append(f"{label}  [{expr or 'see license file'}]  {p.get('repository') or ''}"
                       + (f"\n    authors: {authors}" if authors else "")
                       + ("" if files else "\n    (the crate ships no license file: see the standard texts at the end)"))
        for f in sorted(files):
            with open(f, encoding="utf-8", errors="replace") as fh:
                body = fh.read().strip()
            key = hashlib.sha256(" ".join(body.split()).encode()).hexdigest()
            texts.setdefault(key, (body, []))[1].append(f"{label}: {os.path.basename(f)}")
        if not files:
            used_ids.update(re.findall(r"[A-Za-z0-9][A-Za-z0-9.-]+", expr))

    if bad:
        die("Rust crates that may not be shipped:\n   " + "\n   ".join(bad))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "RUST_CRATES.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Rust crates in {', '.join(roots)} ({len(crates)})\n\n" + "\n".join(listing) + "\n")
        fh.write("\n\n" + "=" * 100 + "\nLICENSE AND NOTICE FILES OF THE CRATES\n")
        for body, owners in texts.values():
            fh.write("\n" + "=" * 100 + "\n" + "\n".join(sorted(set(owners))) + "\n" + "-" * 100 + "\n" + body + "\n")
        fh.write("\n" + "=" * 100 + "\nSTANDARD TEXTS (copyright holders: the authors listed above)\n")
        for ident in sorted(used_ids):
            std = os.path.join(STATIC, "spdx", ident + ".txt")
            if os.path.exists(std):
                with open(std, encoding="utf-8") as s:
                    fh.write("\n" + "=" * 100 + f"\n{ident}\n" + "-" * 100 + "\n" + s.read())
    return len(crates)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkg")
    ap.add_argument("--manifest")
    ap.add_argument("--os", choices=["linux", "macos", "windows"])
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--rust-only", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--roots", help="--rust-only: comma-separated workspace crates to start from (default: all of them)")
    ap.add_argument("--target", help="--rust-only: only the dependencies for this target triple (e.g. wasm32-unknown-unknown)")
    a = ap.parse_args()
    if a.rust_only:
        if not a.out:
            ap.error("--rust-only needs --out")
        roots = tuple(r for r in (a.roots or "").split(",") if r) or ALL_ROOTS
        n = rust_licenses(a.out, all_platforms=True, roots=roots, target=a.target)
        print(f"== licenses of {n} Rust crates ({', '.join(roots)}) in {a.out}")
        return
    if not (a.pkg and a.manifest and a.os):
        ap.error("--pkg, --manifest and --os are required")
    pkg = native(a.pkg)
    shutil.copytree(STATIC, os.path.join(pkg, "licenses"), dirs_exist_ok=True)
    inventory, uncovered, forbidden = collect_libraries(pkg, native(a.manifest), a.os)
    n = rust_licenses(os.path.join(pkg, "licenses", "rust"), all_platforms=False)
    with open(os.path.join(pkg, "licenses", "INVENTORY.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Libraries and helper programs of this package ({a.os}) and where they came from.\n"
                 f"Rust crates: rust/RUST_CRATES.txt\n\n" + "\n".join(inventory) + "\n")
    print(f"== licenses: {len(inventory)} libraries / helpers, {n} Rust crates")
    for u in uncovered:
        print(f"   {'error' if a.strict else 'warning'}: {u}", file=sys.stderr)
    if forbidden:
        die("libraries that must not be shipped:\n   " + "\n   ".join(forbidden))
    if uncovered and a.strict:
        die("libraries without license text (add licenses/<component> and a pattern in scripts/collect_licenses.py)")


if __name__ == "__main__":
    main()
