#!/usr/bin/env python3
"""CI checks of an installed pyomp wheel and of the FMUs it exports.

    python3 scripts/ci_pyomp_check.py wheel          # import, run a model, step it: only the libraries of the wheel
    python3 scripts/ci_pyomp_check.py fmu [--out D]  # export FMI 2.0 / 3.0 FMUs, check layout, fmpy validate + simulate

Run it from a folder outside the repository, with the wheel installed in the active environment (the repository's `pyomp/`
folder, a Cargo crate, would shadow nothing because the wheel is a regular package, but a clean folder shows that nothing
is taken from the checkout). `fmu` needs `pip install fmpy`.

`fmu` proves the FMU is self-contained: the simulation runs in a new process with an environment that holds no library
search path and no OMP_* variable, so the Chrono / Cantera / MKL libraries can only come from `binaries/<platform>/`.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pyomp" / "examples"))

SEARCH_VARS = ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH")


def clean_env() -> dict:
    """An environment without library search paths and without the variables the build and the package set."""
    keep = {k: v for k, v in os.environ.items() if k not in SEARCH_VARS and not k.startswith("OMP_") and k not in ("MKLROOT", "CHRONO_DIR")}
    if os.name == "nt":
        # only the system folders and the folder of the interpreter, where nothing but Python's own DLLs lives
        root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        keep["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), str(Path(root) / "System32"), root])
    else:
        keep["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), "/usr/bin", "/bin"])
    return keep


def plant():
    import _thermal_plant as tp

    return tp, tp.build("ci plant", t_end=100.0, dt=0.25)


def expected(tp, t, p):
    return tp.T_AMB + p / tp.G * (1.0 - math.exp(-t * tp.G / tp.C))


def check_wheel() -> None:
    import pyomp as po

    here = Path(po.__file__).resolve().parent
    print(f"pyomp {po.__version__} from {here}")
    assert "site-packages" in str(here) or "dist-packages" in str(here), "pyomp was not imported from an installation"
    assert (here / "libs").is_dir(), "the wheel has no pyomp/libs folder"
    leaked = [k for k in ("OMP_LIB_DIRS", "OMP_BRIDGE_DIR", "OMP_CHRONO_DIR", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH") if os.environ.get(k)]
    assert not leaked, f"variables in the environment would hide missing libraries (run through scripts/clean_run.sh): {leaked}"
    for k in ("OMP_CHRONO_DATA", "OMP_CANTERA_DATA", "OMP_FMU_LIB", "OMP_GPU_DIR"):
        v = os.environ.get(k, "")
        assert not v or str(here) in v, f"{k}={v} points outside the installation"
    gpu_dir = os.environ.get("OMP_GPU_DIR", "")
    assert gpu_dir, "the wheel did not set OMP_GPU_DIR (pyomp/bin/omp-gpu missing)"
    gpu_bin = Path(gpu_dir) / ("omp-gpu.exe" if sys.platform == "win32" else "omp-gpu")
    assert gpu_bin.is_file(), f"bundled omp-gpu helper not found at {gpu_bin}"
    gpu_cp = subprocess.run([str(gpu_bin), "lbm"], input="HELLO\nQUIT\n", capture_output=True, text=True, timeout=60)
    assert gpu_cp.returncode == 0 and "@@OMP HELLO proto=3" in gpu_cp.stdout, (
        f"bundled omp-gpu failed handshake (rc={gpu_cp.returncode}): {gpu_cp.stdout!r} {gpu_cp.stderr!r}"
    )
    print(f"ok: bundled omp-gpu helper ({gpu_bin})")
    assert len(po.tools()) > 50, "the tool list of the model editor is empty"
    tp, m = plant()
    res = m.run(timeout_s=250)
    t = res.time()
    T = res["Plant | temperature"]
    assert abs(T[-1] - tp.T_AMB) < 1e-6 and t[-1] > 99.0, "heater is off: the plant stays at ambient"
    s = m.stepper(inputs=["Heater | Heat flow"], outputs=["Plant | temperature"])
    s.reset()
    for _ in range(400):
        y = s.step([800.0])
    want = expected(tp, s.time, 800.0)
    assert abs(y[0] - want) < 0.5, f"step(u) -> y: {y[0]} K, analytic {want} K"
    print(f"ok: run {T[-1]:.2f} K, step response {y[0]:.2f} K (analytic {want:.2f} K at t = {s.time:.0f} s)")


def sim_worker(fmu: str, input_name: str, output_name: str, step: float) -> None:
    """Runs in the clean process: fmpy simulates the FMU with a constant 800 W input."""
    import numpy as np
    from fmpy import simulate_fmu

    sig = np.array([(0.0, 800.0), (100.0, 800.0)], dtype=[("time", np.float64), (input_name, np.float64)])
    r = simulate_fmu(fmu, stop_time=100.0, step_size=step, output_interval=1.0, input=sig, output=[output_name])
    print(json.dumps({"t": float(r["time"][-1]), "y": float(r[output_name][-1])}))


def check_fmu(out_dir: Path, versions) -> None:
    import pyomp as po
    from fmpy.validation import validate_fmu

    tp, m = plant()
    out_dir.mkdir(parents=True, exist_ok=True)
    unit = {"2.0": "linux64 darwin64 win64", "3.0": "x86_64-linux aarch64-linux x86_64-darwin aarch64-darwin x86_64-windows"}
    ext = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    failed = []
    for version in versions:
        path = out_dir / f"rc_plant_{version.replace('.', '_')}.fmu"
        print(f"== FMI {version}: {path}")
        msg = m.export_fmu(str(path), version=version, model_identifier="rc_plant", outputs=["Plant | temperature"])
        print(msg)
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            spec = json.loads(z.read("resources/omp_fmu.json"))
        bins = [n for n in names if n.startswith("binaries/") and not n.endswith("/")]
        plats = {n.split("/")[1] for n in bins}
        assert len(plats) == 1 and next(iter(plats)) in unit[version].split(), f"binaries/ layout: {sorted(plats)}"
        plat = next(iter(plats))
        assert f"binaries/{plat}/rc_plant{ext}" in names, f"binaries/{plat}/rc_plant{ext} missing"
        for need in ("omp_chrono", "omp_cantera"):
            assert any(need in n for n in bins), f"{need} library is not in the FMU: it would need the application at run time"
        # the bundled libraries are redistributed: their license texts must travel with the FMU (documentation/)
        for lic in ("LICENSE-MIT", "LICENSE-APACHE", "THIRD_PARTY_NOTICES.md", "licenses/INVENTORY.txt"):
            ok_lic = f"documentation/{lic}" in names or f"documentation/licenses/{lic}" in names
            assert ok_lic, f"documentation/{lic} (or documentation/licenses/{lic}) is missing in the FMU"
        problems = validate_fmu(str(path))
        assert not problems, f"fmpy validate: {problems}"
        print(f"   {len(bins)} files in binaries/{plat}; fmpy validate: ok")
        inp = spec["inputs"][0]["name"]
        step = float(spec["dt"])
        code = f"import sys; sys.path.insert(0, {str(ROOT / 'scripts')!r}); import ci_pyomp_check as c; c.sim_worker({str(path)!r}, {inp!r}, 'Plant | temperature', {step!r})"
        cp = subprocess.run([sys.executable, "-I", "-c", code], env=clean_env(), capture_output=True, text=True, timeout=280, cwd=str(out_dir))
        if cp.returncode != 0:
            print(cp.stdout, cp.stderr, sep="\n")
            failed.append(f"FMI {version}: fmpy simulate exited with {cp.returncode}")
            continue
        r = json.loads(cp.stdout.strip().splitlines()[-1])
        want = expected(tp, r["t"], 800.0)
        ok = abs(r["y"] - want) < 0.5
        print(f"   fmpy simulate (clean environment): T({r['t']:.0f} s) = {r['y']:.2f} K, analytic {want:.2f} K: {'ok' if ok else 'FAILED'}")
        if not ok:
            failed.append(f"FMI {version}: {r['y']} K, analytic {want} K")
    if failed:
        sys.exit("FMU check failed:\n  " + "\n  ".join(failed))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["wheel", "fmu"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fmu-lib", type=Path, default=None, help="export with this omp-fmu library (a package's lib/fmu/...) instead of the wheel's")
    ap.add_argument("--versions", default="2.0,3.0", help="FMI versions to export")
    a = ap.parse_args()
    if a.fmu_lib:
        os.environ["OMP_FMU_LIB"] = str(a.fmu_lib.resolve())
    if a.what == "wheel":
        check_wheel()
    else:
        check_fmu(a.out or Path(tempfile.mkdtemp(prefix="omp-fmu-check-")), a.versions.split(","))


if __name__ == "__main__":
    main()
