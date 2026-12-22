"""pyomp: the Python SDK of OpenMultiPhysics.

    import pyomp as po

    m = po.Model("rc")                              # or po.open("model.json"), po.load_example("el_buck")
    m.add_component("th_heat_source", name="Heater", params={"P": 500})
    ...
    res = m.run()                                   # run_study on the active cases
    t, T = res.time(), res["Plant | temperature"]   # NumPy arrays
    df = m.sweep("g", [5, 10, 20], ["Plant | temperature"])   # pandas DataFrame, one row per case

    env = m.env(inputs=["Heater | Heat flow"], outputs=["Plant | temperature"])   # step(u) -> y loop
    y = env.reset()
    y, reward, terminated, truncated, info = env.step([300.0])

The functions of the model editor are the tools of the AI assistant and the MCP server (`Model.call`, `po.tools()`), so
every component kind, attribute and study setting of the application is available.
"""
from __future__ import annotations

import os as _os
import sys as _sys

if _sys.platform == "win32":  # pragma: no cover - Windows resolves DLLs through explicit directories
    _libs = _os.path.join(_os.path.dirname(__file__), "libs")
    if _os.path.isdir(_libs):
        _os.add_dll_directory(_libs)
        # Child helper processes (e.g. pyomp/bin/omp-gpu.exe) do not inherit add_dll_directory; put libs on PATH
        # so they find the bundled MSVC /MD runtime DLLs even in a clean environment.
        _path_entries = _os.environ.get("PATH", "").split(_os.pathsep)
        if _libs not in _path_entries:
            _os.environ["PATH"] = _os.pathsep.join([p for p in _path_entries if p] + [_libs])
    for _d in _os.environ.get("OMP_LIB_DIRS", "").split(_os.pathsep):
        if _d and _os.path.isdir(_d):
            _os.add_dll_directory(_d)

# A wheel built by scripts/repair_pyomp_wheel.py carries its libraries (libs/), unified GPU helper (bin/),
# Chrono's data files and the Cantera mechanism files (data/), and the FMU runtime library: the application's
# lookup (next to the executable) cannot find them, python is the executable, so they are named here. A variable
# set by the user wins.
_here = _os.path.dirname(__file__)
_data = _os.path.join(_here, "data")
if _os.path.isdir(_os.path.join(_data, "vehicle")):
    _os.environ.setdefault("OMP_CHRONO_DATA", _data)
if _os.path.isdir(_os.path.join(_data, "cantera")):
    _os.environ.setdefault("OMP_CANTERA_DATA", _os.path.join(_data, "cantera"))
_bin = _os.path.join(_here, "bin")
for _gpu_name in ("omp-gpu.exe", "omp-gpu"):
    if _os.path.isfile(_os.path.join(_bin, _gpu_name)):
        _os.environ.setdefault("OMP_GPU_DIR", _bin)
        break
for _name in ("libomp_fmu.so", "libomp_fmu.dylib", "omp_fmu.dll"):
    _fmu = _os.path.join(_here, "libs", _name)
    if _os.path.isfile(_fmu):
        _os.environ.setdefault("OMP_FMU_LIB", _fmu)
        break

from . import _native  # noqa: E402
from . import cad  # noqa: E402
from . import topopt  # noqa: E402
from .cad import CadBuilder, Select  # noqa: E402
from ._api import (  # noqa: E402,A004
    BoxSpace,
    CpuTensor,
    Env,
    Model,
    Results,
    Stepper,
    VecEnv,
    as_dlpack,
    export_mlp_weights,
    load_example,
    open,
    tools,
)

__version__ = _native.__version__
__all__ = [
    "CadBuilder",
    "Select",
    "cad",
    "Model",
    "Results",
    "Stepper",
    "Env",
    "VecEnv",
    "BoxSpace",
    "CpuTensor",
    "as_dlpack",
    "export_mlp_weights",
    "open",
    "load_example",
    "tools",
    "topopt",
    "__version__",
]
