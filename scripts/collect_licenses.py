#!/usr/bin/env python3
"""Puts the license files of everything a portable package ships into <package>/licenses (scripts/package.sh).

  python3 collect_licenses.py --pkg <package dir> --manifest <file> --os linux|macos|windows [--strict]
  python3 collect_licenses.py --rust-only --out <dir>      only the Rust crate licenses, all platforms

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

# lower-case file name -> folders of licenses/ that cover it (first match wins)
KNOWN = [
    (r"(lib)?omp_(chrono|cantera)\.", []),  # OpenMultiPhysics itself
    (r"omp-lbm(\.exe)?$", []),  # OpenMultiPhysics itself (Rust crates in licenses/rust/)
    (r"ffmpeg(\.exe)?$", ["ffmpeg"]),  # stand-alone LGPL ffmpeg of lib/ffmpeg (MP4 export)
    (r"(lib)?chrono", ["chrono", "chrono-third-party", "eigen", "spectra", "thrust", "yaml-cpp"]),
    (r"(lib)?yaml-cpp", ["yaml-cpp"]),
    (r"(lib)?cantera", ["cantera", "eigen", "highfive", "fmt", "sundials", "yaml-cpp"]),
    (r"(lib)?fmt[.-]", ["fmt"]),
    (r"(lib)?sundials", ["sundials"]),
    (r"(lib)?hdf5", ["hdf5"]),
    (r"(lib)?(openblas|blas|lapack|cblas)", ["openblas"]),
    (r"(lib)?(mkl_|iomp5|svml|imf|irc|irng|intlc|mmd)", ["intel-mkl"]),
    (r"(lib)?tk[a-z0-9]+\.", ["opencascade"]),
    (r"(lib)?tbb", ["onetbb"]),
    (r"(lib)?jemalloc", ["jemalloc"]),
    (r"(lib)?freetype", ["freetype"]),
    (r"(lib)?freeimage", ["freeimage"]),
    (r"openvr_api", ["openvr"]),
    (r"(lib)?(avcodec|avformat|avutil|avdevice|avfilter|swscale|swresample)\b", ["ffmpeg"]),
    (r"(lib)?png", ["libpng"]),
    (r"(lib)?brotli", ["brotli"]),
    (r"(vcruntime|msvcp|concrt|vcomp|vccorlib)", ["msvc-runtime"]),
    (r"libomp[.-]", ["llvm-openmp"]),
    (r"lib(stdc\+\+|gcc_s|gomp|gfortran|quadmath|atomic)", ["gcc-runtime"]),
]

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
    """info/licenses of the extracted package of a conda-meta record, in the package cache of conda / micromamba."""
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
                if rel not in (x.lower() for x in j.get("files", [])):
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
        pkg = found.split(":")[0].split(",")[0].strip()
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
    for base, _, files in os.walk(os.path.join(pkg, "lib")):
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
            found = None
            src = sources.get(name)
            if src and os.path.exists(src):
                found = from_conda(src, out) or from_brew(src, out) or from_occt(src, out)
                if not found and os_name == "linux":
                    found = from_dpkg(src, out)
            missing = [c for c in folders or [] if not glob.glob(os.path.join(pkg, "licenses", c, "*"))]
            if missing:
                uncovered.append(f"{name}: licenses/{', '.join(missing)} is empty")
            elif folders is None and not (found and found[3] > 0):
                uncovered.append(f"{name}: no license text (source: {src or 'unknown'})")
            rel = os.path.relpath(path, pkg).replace(os.sep, "/")
            origin = f"{found[0]} {found[1]} [{found[2]}]" if found else "see THIRD_PARTY_NOTICES.md"
            texts = ", ".join(f"licenses/{c}" for c in folders or [])
            inventory.append(f"{rel}\n    from: {origin}" + (f"\n    texts: {texts}" if texts else ""))
    return inventory, uncovered, forbidden


# ---- Rust crates ------------------------------------------------------------------------------------------------

def rust_licenses(out, all_platforms):
    cmd = ["cargo", "metadata", "--format-version", "1", "--locked", "--manifest-path", os.path.join(ROOT, "Cargo.toml")]
    if not all_platforms:
        host = re.search(r"^host: (\S+)", run("rustc", "-vV") or "", re.M)
        if host:
            cmd += ["--filter-platform", host.group(1)]
    text = run(*cmd)
    if text is None:
        die("cargo metadata failed (needed for the Rust crate licenses)")
    meta = json.loads(text)
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    # normal dependencies of the omp and lbm crates: what ends up in the executables
    todo = [i for i, p in packages.items() if p["name"] in ("omp", "lbm") and i in meta["workspace_members"]]
    seen = set()
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        todo += [d["pkg"] for d in nodes[i]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]
    crates = sorted((packages[i] for i in seen if i not in meta["workspace_members"]), key=lambda p: (p["name"], p["version"]))

    texts, listing, used_ids = {}, [], set()
    for p in crates:
        expr = p.get("license") or ""
        alternatives = re.split(r"\s+OR\s+|/", expr)
        if "GPL" in expr and all("GPL" in a for a in alternatives):
            die(f"crate {p['name']} {p['version']} is only available under a copyleft license: {expr}")
        crate_dir = os.path.dirname(p["manifest_path"])
        files = []
        for base, dirs, names in os.walk(crate_dir):
            dirs[:] = [d for d in dirs if d not in ("target", ".git")]
            files += [os.path.join(base, n) for n in names
                      if re.match(r"(?i)(licen[sc]e|copying|copyright|notice|unlicense|ofl|ufl)", n)
                      and not n.endswith((".rs", ".toml"))]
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

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "RUST_CRATES.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Rust crates in the OpenMultiPhysics executables ({len(crates)})\n\n" + "\n".join(listing) + "\n")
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
    a = ap.parse_args()
    if a.rust_only:
        if not a.out:
            ap.error("--rust-only needs --out")
        n = rust_licenses(a.out, all_platforms=True)
        print(f"== licenses of {n} Rust crates in {a.out}")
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
