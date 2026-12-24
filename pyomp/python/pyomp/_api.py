"""Python layer of pyomp: models, results and stepped simulation on top of the native extension.

Everything the model editor does goes through the tool layer of OpenMultiPhysics (the one the AI assistant and the MCP
server use), so a new component kind or study option needs no change here. Results come back as NumPy arrays; tables are
pandas DataFrames when pandas is installed.
"""
from __future__ import annotations

import ctypes
import itertools
import json
import sys
import threading
from typing import TYPE_CHECKING, Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import _native

if TYPE_CHECKING:
    # typing only: the generated stub `_ops.pyi` declares every operation of the tool layer with its arguments
    from ._ops import _OpsMixin as _OpsBase
else:
    _OpsBase = object

_OPERATION_NAMES: Optional[FrozenSet[str]] = None


def _operation_names() -> FrozenSet[str]:
    """The names of the operations of the tool layer (read once from the native extension)."""
    global _OPERATION_NAMES
    if _OPERATION_NAMES is None:
        _OPERATION_NAMES = frozenset(_native.Session().tool_names())
    return _OPERATION_NAMES

__all__ = [
    "Model",
    "Results",
    "Stepper",
    "Env",
    "VecEnv",
    "BoxSpace",
    "CpuTensor",
    "as_dlpack",
    "open",
    "load_example",
    "tools",
]

Number = Union[int, float]


def _jsonable(x: Any) -> Any:
    """json.dumps default: NumPy scalars and arrays."""
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"{type(x).__name__} is not JSON serializable")


def _find(names: Sequence[str], query: str, what: str) -> int:
    """Index of `query` in `names`: exact, then ignoring case, then as the only name containing the text."""
    q = query.strip()
    for i, n in enumerate(names):
        if n == q:
            return i
    low = q.lower()
    for i, n in enumerate(names):
        if n.lower() == low:
            return i
    hits = [i for i, n in enumerate(names) if low in n.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        some = ", ".join(names[:8]) + (", ..." if len(names) > 8 else "")
        raise KeyError(f"no {what} '{query}' (available: {some})")
    some = ", ".join(names[i] for i in hits[:6])
    raise KeyError(f"{what} '{query}' is ambiguous: {some}{', ...' if len(hits) > 6 else ''}")


def _pandas():
    try:
        import pandas as pd
    except ImportError as e:  # pragma: no cover
        raise ImportError("this needs pandas: pip install pandas") from e
    return pd


def tools() -> List[str]:
    """Names of all tools of the model editor (`Model.call(name, **arguments)`)."""
    return list(_native.Session().tool_names())


# -- zero-copy CPU DLPack exchange (standard DLManagedTensor C ABI via ctypes PyCapsule) ------------------

_DL_CPU = 1
_DL_INT = 0
_DL_UINT = 1
_DL_FLOAT = 2
_DL_COMPLEX = 5
_DL_BOOL = 6
_DLTENSOR_NAME = b"dltensor"
_NATIVE_BYTEORDER = "<" if sys.byteorder == "little" else ">"


class _DLDevice(ctypes.Structure):
    _fields_ = [
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
    ]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DL_DELETER_TYPE = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DL_DELETER_TYPE),
]

_PYCAPSULE_DESTRUCTOR_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _PYCAPSULE_DESTRUCTOR_TYPE]
_PyCapsule_New.restype = ctypes.py_object

_PyCapsule_IsValid = ctypes.pythonapi.PyCapsule_IsValid
_PyCapsule_IsValid.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_PyCapsule_IsValid.restype = ctypes.c_int

_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p

_DL_LOCK = threading.Lock()
_DL_NEXT_ID = itertools.count(1)
_DL_ACTIVE: Dict[int, "_DLContext"] = {}

_NP_TO_DL_DTYPE: Dict[np.dtype, Tuple[int, int, int]] = {
    np.dtype(np.bool_): (_DL_BOOL, 8, 1),
    np.dtype(np.int8): (_DL_INT, 8, 1),
    np.dtype(np.int16): (_DL_INT, 16, 1),
    np.dtype(np.int32): (_DL_INT, 32, 1),
    np.dtype(np.int64): (_DL_INT, 64, 1),
    np.dtype(np.uint8): (_DL_UINT, 8, 1),
    np.dtype(np.uint16): (_DL_UINT, 16, 1),
    np.dtype(np.uint32): (_DL_UINT, 32, 1),
    np.dtype(np.uint64): (_DL_UINT, 64, 1),
    np.dtype(np.float16): (_DL_FLOAT, 16, 1),
    np.dtype(np.float32): (_DL_FLOAT, 32, 1),
    np.dtype(np.float64): (_DL_FLOAT, 64, 1),
    np.dtype(np.complex64): (_DL_COMPLEX, 64, 1),
    np.dtype(np.complex128): (_DL_COMPLEX, 128, 1),
}


class _DLContext:
    """Retains strong references to the backing NumPy array, shape/strides C arrays, and DLManagedTensor."""

    __slots__ = ("array", "shape_buf", "strides_buf", "managed")

    def __init__(self, array: np.ndarray, shape_buf: Any, strides_buf: Any, managed: _DLManagedTensor) -> None:
        self.array = array
        self.shape_buf = shape_buf
        self.strides_buf = strides_buf
        self.managed = managed


def _dl_managed_deleter_fn(
    managed_ptr: Any,
    _lock: threading.Lock = _DL_LOCK,
    _active: Dict[int, _DLContext] = _DL_ACTIVE,
) -> None:
    if not managed_ptr:
        return
    key = managed_ptr.contents.manager_ctx
    if key:
        with _lock:
            _active.pop(int(key), None)


_DL_MANAGED_DELETER = _DL_DELETER_TYPE(_dl_managed_deleter_fn)


def _dl_capsule_destructor_fn(
    cap_ptr: int,
    _is_valid: Any = _PyCapsule_IsValid,
    _get_ptr: Any = _PyCapsule_GetPointer,
    _name: bytes = _DLTENSOR_NAME,
    _cast: Any = ctypes.cast,
    _ptr_type: Any = ctypes.POINTER(_DLManagedTensor),
    _del: Any = _dl_managed_deleter_fn,
) -> None:
    if not cap_ptr:
        return
    if _is_valid(cap_ptr, _name):
        ptr = _get_ptr(cap_ptr, _name)
        if ptr:
            _del(_cast(ptr, _ptr_type))


_DL_CAPSULE_DESTRUCTOR = _PYCAPSULE_DESTRUCTOR_TYPE(_dl_capsule_destructor_fn)


class CpuTensor:
    """Zero-copy CPU DLPack wrapper around a NumPy array (`kDLCPU = 1, device_id = 0`).

    Implements the standard Python DLPack exchange protocol (`__dlpack__`, `__dlpack_device__`)
    via a `ctypes` `DLManagedTensor` / `PyCapsule` (`"dltensor"`), compatible with
    `numpy.from_dlpack`, `torch.from_dlpack`, and `jax.dlpack.from_dlpack` without requiring
    PyTorch or JAX. The backing NumPy array stays alive until the consumer frees the capsule
    (or an unconsumed capsule is garbage-collected).
    """

    def __init__(self, array: Any) -> None:
        arr = array if isinstance(array, np.ndarray) else np.asarray(array)
        key_dtype = np.dtype(arr.dtype.newbyteorder("="))
        if key_dtype not in _NP_TO_DL_DTYPE:
            raise TypeError(f"dtype '{arr.dtype}' is not supported by DLPack")
        needs_copy = (
            arr.dtype.byteorder not in ("=", "|", _NATIVE_BYTEORDER)
            or not arr.flags.writeable
            or (arr.itemsize > 0 and arr.ctypes.data % arr.itemsize != 0)
            or (arr.ndim > 0 and any(s <= 0 or s % arr.itemsize != 0 for s in arr.strides))
        )
        if needs_copy:
            arr = np.array(arr, dtype=key_dtype, order="C", copy=True)
        self._array = arr
        self._dl_dtype = _NP_TO_DL_DTYPE[key_dtype]

    @property
    def array(self) -> np.ndarray:
        """Backing NumPy ndarray."""
        return self._array

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self._array.shape)

    @property
    def dtype(self) -> np.dtype:
        return self._array.dtype

    @property
    def ndim(self) -> int:
        return int(self._array.ndim)

    @property
    def size(self) -> int:
        return int(self._array.size)

    def numpy(self) -> np.ndarray:
        """Returns the backing NumPy ndarray without copying."""
        return self._array

    def __dlpack_device__(self) -> Tuple[int, int]:
        return (_DL_CPU, 0)

    def __dlpack__(
        self,
        stream: Optional[int] = None,
        *,
        max_version: Optional[Tuple[int, int]] = None,
        dl_device: Optional[Tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any:
        if stream is not None:
            raise ValueError(f"CPU DLPack tensor expects stream=None, got {stream!r}")
        if dl_device is not None and tuple(dl_device) != (_DL_CPU, 0):
            raise BufferError(f"CPU DLPack tensor only supports device ({_DL_CPU}, 0), got {dl_device!r}")
        arr = self._array.copy() if copy else self._array
        ndim = arr.ndim
        if ndim > 0:
            shape_buf = (ctypes.c_int64 * ndim)(*arr.shape)
            strides_buf = (ctypes.c_int64 * ndim)(*(s // arr.itemsize for s in arr.strides))
            shape_ptr = ctypes.cast(shape_buf, ctypes.POINTER(ctypes.c_int64))
            strides_ptr = ctypes.cast(strides_buf, ctypes.POINTER(ctypes.c_int64))
        else:
            shape_buf = None
            strides_buf = None
            shape_ptr = ctypes.POINTER(ctypes.c_int64)()
            strides_ptr = ctypes.POINTER(ctypes.c_int64)()

        code, bits, lanes = self._dl_dtype
        key = next(_DL_NEXT_ID)
        managed = _DLManagedTensor(
            dl_tensor=_DLTensor(
                data=ctypes.c_void_p(arr.ctypes.data),
                device=_DLDevice(_DL_CPU, 0),
                ndim=ndim,
                dtype=_DLDataType(code, bits, lanes),
                shape=shape_ptr,
                strides=strides_ptr,
                byte_offset=0,
            ),
            manager_ctx=ctypes.c_void_p(key),
            deleter=_DL_MANAGED_DELETER,
        )
        ctx = _DLContext(arr, shape_buf, strides_buf, managed)
        with _DL_LOCK:
            _DL_ACTIVE[key] = ctx
        try:
            return _PyCapsule_New(ctypes.addressof(managed), _DLTENSOR_NAME, _DL_CAPSULE_DESTRUCTOR)
        except Exception:
            with _DL_LOCK:
                _DL_ACTIVE.pop(key, None)
            raise

    def __repr__(self) -> str:
        return f"CpuTensor(shape={self.shape}, dtype={self.dtype.name}, device=(1, 0))"


def as_dlpack(arr: Any) -> CpuTensor:
    """Wraps a NumPy array (or array-like) as a zero-copy CPU DLPack `CpuTensor`."""
    if isinstance(arr, CpuTensor):
        return arr
    return CpuTensor(arr)


def _decode_camera_rgba(raw: Optional[Tuple[int, int, float, bytes]]) -> Optional[np.ndarray]:
    if raw is None:
        return None
    w, h, _t, buf = raw
    return np.frombuffer(buf, dtype=np.uint8).reshape(int(h), int(w), 4).copy()


def _decode_camera_depth(raw: Optional[Tuple[int, int, float, bytes]]) -> Optional[np.ndarray]:
    if raw is None:
        return None
    w, h, _t, buf = raw
    return np.frombuffer(buf, dtype="<f4").reshape(int(h), int(w)).copy()


def _decode_lidar_points(raw: Optional[Tuple[float, int, bytes]]) -> Optional[np.ndarray]:
    if raw is None:
        return None
    _t, n, buf = raw
    return np.frombuffer(buf, dtype="<f4").reshape(int(n), 4).copy()


def _maybe_stack(arrays: List[Optional[np.ndarray]], stack: bool) -> Union[np.ndarray, List[Optional[np.ndarray]]]:
    if stack and arrays and all(a is not None for a in arrays):
        first_shape = arrays[0].shape  # type: ignore[union-attr]
        if all(a.shape == first_shape for a in arrays):  # type: ignore[union-attr]
            return np.stack(arrays, axis=0)  # type: ignore[arg-type]
    return arrays


class Results:
    """Results of a run: time histories as NumPy arrays and scalar metrics.

    `res["Component | channel"]` is the history of a channel in the first case, `res.get(name, case=2)` in another one.
    A part of the name is enough when it is unique.
    """

    def __init__(self, session: "_native.Session", meta: List[dict]):
        self._s = session
        self._meta = meta
        self._cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    @property
    def cases(self) -> List[int]:
        return [m["case"] for m in self._meta]

    def case_name(self, case: int = 0) -> str:
        return self._m(case)["case_name"]

    def error(self, case: int = 0) -> Optional[str]:
        return self._m(case)["error"]

    def _m(self, case: int) -> dict:
        for m in self._meta:
            if m["case"] == case:
                return m
        raise KeyError(f"no results for case {case} (cases: {self.cases})")

    def channels(self, case: int = 0) -> List[str]:
        """Channel names as 'Component | channel'."""
        return [f"{c['comp']} | {c['name']}" for c in self._m(case)["channels"]]

    def units(self, case: int = 0) -> List[str]:
        return [c["unit"] for c in self._m(case)["channels"]]

    def _data(self, case: int) -> Tuple[np.ndarray, np.ndarray]:
        if case not in self._cache:
            raw = np.frombuffer(self._s.results_data(case), dtype="<f8")
            nt, nc = int(raw[0]), int(raw[1])
            t = raw[2 : 2 + nt].copy()
            y = raw[2 + nt : 2 + nt + nt * nc].reshape(nc, nt).copy()
            self._cache[case] = (t, y)
        return self._cache[case]

    def time(self, case: int = 0) -> np.ndarray:
        """Output times [s] of a case."""
        return self._data(case)[0]

    def get(self, channel: str, case: int = 0) -> np.ndarray:
        """History of a channel in a case."""
        t, y = self._data(case)
        return y[_find(self.channels(case), channel, "channel")]

    def __getitem__(self, channel: str) -> np.ndarray:
        return self.get(channel, self.cases[0])

    def final(self, channel: str, case: int = 0) -> float:
        """Last value of a channel."""
        h = self.get(channel, case)
        return float(h[-1]) if h.size else float("nan")

    def metrics(self, case: Optional[int] = None) -> Dict[str, float]:
        """Scalar metrics of a case as {'Component | name': value}."""
        m = self._m(self.cases[0] if case is None else case)
        return {f"{x['comp']} | {x['name']}": x["value"] for x in m["metrics"]}

    def to_frame(self, case: int = 0, channels: Optional[Iterable[str]] = None):
        """pandas DataFrame of the histories of a case (index: time)."""
        pd = _pandas()
        t, y = self._data(case)
        names = self.channels(case)
        pick = range(len(names)) if channels is None else [_find(names, c, "channel") for c in channels]
        return pd.DataFrame({names[i]: y[i] for i in pick}, index=pd.Index(t, name="time [s]"))

    def modes(self, case: int = 0) -> List[dict]:
        """Modal / buckling modes of a case (freq, damping, eff_mass, eff_mass_fraction, n_frames)."""
        return self._s.results_modes(case)

    def spectra(self, case: int = 0) -> List[dict]:
        """Frequency-domain spectra of a case (comp, name, unit, freq, data)."""
        return self._s.results_spectra(case)

    def curves(self, case: int = 0) -> List[dict]:
        """x-y curves of a case (comp, name, x_name, x_unit, unit, x, y, log_x, log_y, domain)."""
        return self._s.results_curves(case)

    def frame(self, frame_idx: int = 0, case: int = 0) -> dict:
        """3D snapshot dictionary at `frame_idx` for `case` (ResultStore-aware)."""
        return self._s.results_frame(case, frame_idx)

    def export_vtkhdf(self, path: str, case: int = 0) -> str:
        """Writes the fields of a case as a ParaView VTKHDF file."""
        return self._s.export_vtkhdf(case, str(path))

    def save(self, path: str) -> None:
        """Saves the model with all results as compressed HDF5 (.ompr)."""
        self._s.save_results(str(path))


class Model(_OpsBase):
    """An OpenMultiPhysics model: create it, edit components, parameters, connections, cases and the study, run it.

        m = Model("rc")
        m.add_component("th_mass", name="Plant", params={"mode": "Heat capacity", "c": 500, "T0": 300})
        m.connect("Heater", "Plant", interface_a="node", interface_b="node")
        m.set_study(kind="transient", t_end=250, dt=0.5)
        res = m.run()

    `call(tool, **arguments)` runs any tool of the model editor and returns its text; the methods below are shortcuts for
    the common ones (`tools()` lists all of them, `tool_info(name)` documents one). Every other operation is also a
    method with keyword arguments, `m.fatigue_analysis(channel="Beam|stress")` being `m.call("fatigue_analysis",
    channel="Beam|stress")`; editors and type checkers see their arguments through the generated stub `_ops.pyi`.
    """

    def __init__(self, name: Optional[str] = None):
        self._s = _native.Session()
        self.results: Optional[Results] = None
        if name:
            self.call("new_model", name=name)

    # -- the tool layer ------------------------------------------------------------------------------------
    def call(self, tool: str, **arguments: Any) -> str:
        """Runs a tool of the model editor (None arguments are left out) and returns its text result."""
        args = {k: v for k, v in arguments.items() if v is not None}
        return self._s.call(tool, json.dumps(args, default=_jsonable))

    def __getattr__(self, name: str) -> Any:
        # reached only for names that are not attributes or methods of the class: an operation of the tool layer
        # becomes a method that takes its arguments by keyword
        if name.startswith("_") or name not in _operation_names():
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        def operation(**arguments: Any) -> str:
            return self.call(name, **arguments)

        operation.__name__ = name
        operation.__qualname__ = f"{type(self).__name__}.{name}"
        operation.__doc__ = f"Runs the operation '{name}' (see Model.tool_info('{name}'))."
        return operation

    def __dir__(self) -> List[str]:
        return sorted(set(super().__dir__()) | _operation_names())

    def fork(self) -> "Model":
        """An independent copy of the model (components, connections, cases, study); results are not copied.

        Use it to try a change without touching the original, or to run variants side by side.
        """
        other = type(self)()
        other.project = self.project
        return other

    @staticmethod
    def tool_info(name: str) -> dict:
        """Description and JSON schema of a tool."""
        info = _native.Session().tool_info(name)
        if info is None:
            raise KeyError(f"unknown tool '{name}'")
        return json.loads(info)

    # -- model data ----------------------------------------------------------------------------------------
    @property
    def project(self) -> dict:
        """The model as a dictionary (the content of a model file)."""
        return json.loads(self._s.project_json())

    @project.setter
    def project(self, value: Mapping[str, Any]) -> None:
        self._s.load_project_json(json.dumps(value, default=_jsonable))
        self.results = None

    @property
    def components(self) -> List[dict]:
        """Components with id, name, kind and attributes."""
        return [{"id": c["id"], "name": c["name"], "kind": c["kind"], "params": c.get("params", {})} for c in self.project["components"]]

    @property
    def study(self) -> dict:
        return self.project["study"]

    def summary(self) -> str:
        return self.call("model_summary")

    def validate(self) -> str:
        """Model checks: errors block a run."""
        return self.call("validate_model")

    # -- editing -------------------------------------------------------------------------------------------
    def add_component(self, kind: str, name: Optional[str] = None, params: Optional[Mapping[str, Any]] = None, connect_to: Optional[str] = None, **kw: Any) -> str:
        """Places a component of a library kind (`list_components`, `describe_component`)."""
        return self.call("add_component", kind=kind, name=name, params=dict(params) if params else None, connect_to=connect_to, **kw)

    def remove_component(self, component: Union[str, int]) -> str:
        return self.call("remove_component", component=component)

    def set_params(self, component: Union[str, int], params: Optional[Mapping[str, Any]] = None, **kw: Any) -> str:
        """Sets attributes: `set_params("Plant", c=600)` or `set_params("Plant", {"c": 600})`."""
        merged: Dict[str, Any] = dict(params or {})
        merged.update(kw)
        return self.call("set_params", component=component, params=merged)

    def connect(self, a: Union[str, int], b: Union[str, int], interface_a: Optional[str] = None, interface_b: Optional[str] = None) -> str:
        return self.call("connect", a=a, b=b, interface_a=interface_a, interface_b=interface_b)

    def disconnect(self, a: Union[str, int], b: Optional[Union[str, int]] = None) -> str:
        return self.call("disconnect", a=a, b=b)

    def set_study(self, **settings: Any) -> str:
        """Study and solver settings: kind, t_end, dt, out_dt, integrator, solver, gravity, ..."""
        return self.call("set_study", **settings)

    def set_case_param(
        self,
        name: str,
        values: Union[Number, str, Sequence[Union[Number, str]]],
        unit: Optional[str] = None,
        description: Optional[str] = None,
        options: Optional[Sequence[str]] = None,
    ) -> str:
        """A numeric or choice case parameter, one value per case (a list longer than the number of cases adds cases). Attributes use it as '[name]'."""
        opts = [str(o) for o in options] if options is not None else None
        if isinstance(values, str):
            return self.call("set_case_param", name=name, value=values, unit=unit, description=description, options=opts)
        if isinstance(values, (int, float, np.number)):
            return self.call("set_case_param", name=name, value=float(values), unit=unit, description=description, options=opts)
        seq = list(values)
        if any(isinstance(v, str) for v in seq) or opts is not None:
            return self.call("set_case_param", name=name, values=[str(v) for v in seq], unit=unit, description=description, options=opts)
        return self.call("set_case_param", name=name, values=[float(v) for v in seq], unit=unit, description=description)

    def add_case(self, name: Optional[str] = None) -> str:
        return self.call("add_case", name=name)

    def update_case(self, case: int, name: Optional[str] = None, active: Optional[bool] = None) -> str:
        return self.call("update_case", case=case, name=name, active=active)

    # -- files ---------------------------------------------------------------------------------------------
    def save(self, path: str, with_results: bool = False) -> str:
        """Saves the model (.json), or with results as compressed HDF5 (.ompr)."""
        return self.call("save_model", path=str(path), with_results=with_results)

    def export(self, path: str, **options: Any) -> str:
        """Exports results (csv, vtu, hdf5/vtkhdf, ...): the `export_results` tool."""
        return self.call("export_results", path=str(path), **options)

    def export_fmu(self, path: str, version: str = "2.0", **options: Any) -> str:
        """Exports the model as a Co-Simulation FMU (FMI 2.0 or 3.0): the `export_fmu` tool."""
        return self.call("export_fmu", path=str(path), version=version, **options)

    # -- running -------------------------------------------------------------------------------------------
    def run(self, cases: Optional[Sequence[int]] = None, timeout_s: float = 300.0) -> Results:
        """Runs the study on the active cases (or the given case indices). Raises RuntimeError when a case fails."""
        self.call("run_study", cases=list(cases) if cases is not None else None, timeout_s=timeout_s, max_channels=1)
        self.results = Results(self._s, json.loads(self._s.results_meta()))
        for c in self.results.cases:
            err = self.results.error(c)
            if err:
                raise RuntimeError(f"case {c} ({self.results.case_name(c)}) failed: {err}")
        return self.results

    def cancel(self) -> None:
        """Stops a running study (from another thread)."""
        self._s.cancel()

    def sweep(self, param: str, values: Sequence[Number], outputs: Optional[Sequence[str]] = None, timeout_s: float = 900.0):
        """One case per value of the case parameter `param`; a pandas DataFrame with the parameter and the final value of
        each output (default: all channels) per case, plus the scalar metrics."""
        pd = _pandas()
        values = [float(v) for v in values]
        self.set_case_param(param, values)
        res = self.run(timeout_s=timeout_s)
        rows = []
        for case, v in zip(res.cases, values):
            row: Dict[str, float] = {param: v}
            names = res.channels(case)
            pick = names if outputs is None else [names[_find(names, o, "channel")] for o in outputs]
            for n in pick:
                row[n] = res.final(n, case)
            row.update({f"metric: {k}": x for k, x in res.metrics(case).items()})
            rows.append(row)
        return pd.DataFrame(rows, index=pd.Index(res.cases, name="case"))

    def export_dataset(self, path: str, channels: Optional[Sequence[str]] = None, run: bool = True) -> str:
        """Writes the results of all cases as a dataset for machine learning on physics.

        The case parameters are the inputs X [cases x parameters] and the time histories of the channels the outputs
        Y [cases x channels x time] on the time grid of the first case (other grids are interpolated). The format follows the
        suffix: `.npz` (NumPy: t, X, x_names, Y, y_names, y_units, case_names), `.h5` / `.hdf5` (h5py, gzip compressed; the
        same arrays), `.parquet` / `.csv` (pandas, one row per case and time), `.ompr` / `.vtkhdf` (the native compressed
        HDF5 with the model, all results and the fields, readable by the application and ParaView).
        """
        path = str(path)
        if run or self.results is None:
            self.run()
        res = self.results
        assert res is not None
        low = path.lower()
        if low.endswith((".ompr", ".vtkhdf")):
            res.save(path)
            return path
        proj = self.project
        cases = res.cases
        params = proj.get("cases", {}).get("params", [])
        x_names = [p["name"] for p in params]
        x = np.array([[p["values"][min(c, len(p["values"]) - 1)] for p in params] for c in cases], dtype=float).reshape(len(cases), len(params))
        names0 = res.channels(cases[0])
        pick = names0 if channels is None else [names0[_find(names0, c, "channel")] for c in channels]
        t0 = res.time(cases[0])
        y = np.full((len(cases), len(pick), t0.size), np.nan)
        for i, c in enumerate(cases):
            tc = res.time(c)
            for j, n in enumerate(pick):
                h = res.get(n, c)
                y[i, j] = h if tc.size == t0.size and np.allclose(tc, t0) else np.interp(t0, tc, h)
        units = [res.units(cases[0])[names0.index(n)] for n in pick]
        case_names = [res.case_name(c) for c in cases]
        if low.endswith(".npz"):
            np.savez_compressed(path, t=t0, X=x, x_names=np.array(x_names), Y=y, y_names=np.array(pick), y_units=np.array(units), case_names=np.array(case_names))
        elif low.endswith((".h5", ".hdf5")):
            try:
                import h5py
            except ImportError as e:
                raise ImportError("HDF5 dataset export needs h5py (pip install h5py), or use the .ompr suffix for the native writer") from e
            with h5py.File(path, "w") as f:
                f.create_dataset("t", data=t0, compression="gzip")
                f.create_dataset("X", data=x, compression="gzip")
                f.create_dataset("Y", data=y, compression="gzip")
                f.attrs["x_names"] = json.dumps(x_names)
                f.attrs["y_names"] = json.dumps(pick)
                f.attrs["y_units"] = json.dumps(units)
                f.attrs["case_names"] = json.dumps(case_names)
                f.attrs["model"] = proj.get("name", "")
        elif low.endswith((".parquet", ".csv")):
            pd = _pandas()
            frames = []
            for i, c in enumerate(cases):
                df = pd.DataFrame({n: y[i, j] for j, n in enumerate(pick)})
                df.insert(0, "time [s]", t0)
                for k, xn in enumerate(x_names):
                    df.insert(1 + k, xn, x[i, k])
                df.insert(0, "case", c)
                frames.append(df)
            out = pd.concat(frames, ignore_index=True)
            if low.endswith(".parquet"):
                out.to_parquet(path)
            else:
                out.to_csv(path, index=False)
        else:
            raise ValueError("dataset suffix must be .npz, .h5, .hdf5, .parquet, .csv, .ompr or .vtkhdf")
        return path

    # -- stepping ------------------------------------------------------------------------------------------
    def stepper(self, case: int = 0, inputs: Optional[Sequence[str]] = None, outputs: Optional[Sequence[str]] = None) -> "Stepper":
        """`step(u) -> y` on this model (a Transient study), see `Stepper`."""
        return Stepper(json.dumps(self.project, default=_jsonable), case, inputs, outputs)

    def env(self, inputs: Sequence[str], outputs: Sequence[str], reward: Optional[Callable[[np.ndarray, np.ndarray, float], float]] = None, t_end: Optional[float] = None, action_repeat: int = 1, case: int = 0) -> "Env":
        """A Gymnasium-style environment (`reset`, `step`) on this model, see `Env`."""
        return Env(self.stepper(case, inputs, outputs), reward=reward, t_end=t_end, action_repeat=action_repeat)

    def vec_env(
        self,
        num_envs: int,
        inputs: Optional[Sequence[str]] = None,
        outputs: Optional[Sequence[str]] = None,
        reward: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
        t_end: Optional[float] = None,
        action_repeat: int = 1,
        case: int = 0,
        auto_reset: bool = False,
    ) -> "VecEnv":
        """Rayon-parallel vectorized environment owning `num_envs` (`1..=256`) independent instances, see `VecEnv`."""
        return VecEnv(
            json.dumps(self.project, default=_jsonable),
            num_envs=num_envs,
            case=case,
            inputs=inputs,
            outputs=outputs,
            reward=reward,
            t_end=t_end,
            action_repeat=action_repeat,
            auto_reset=auto_reset,
        )


class BoxSpace:
    """Lightweight Gymnasium-compatible continuous box space (requires no `gymnasium` dependency)."""

    def __init__(self, low: np.ndarray, high: np.ndarray, dtype: Any = np.float64):
        self.low = np.asarray(low, dtype=dtype)
        self.high = np.asarray(high, dtype=dtype)
        if self.low.shape != self.high.shape:
            raise ValueError(f"low shape {self.low.shape} does not match high shape {self.high.shape}")
        self.shape = tuple(self.low.shape)
        self.dtype = np.dtype(dtype)
        self._rng = np.random.default_rng()

    def seed(self, seed: Optional[int] = None) -> int:
        if seed is None:
            seed = int(np.random.SeedSequence().entropy)
        self._rng = np.random.default_rng(seed)
        return seed

    def sample(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        gen = self._rng if rng is None else rng
        lo = np.where(np.isfinite(self.low), self.low, -1.0)
        hi = np.where(np.isfinite(self.high), self.high, 1.0)
        return gen.uniform(lo, hi).astype(self.dtype, copy=False)

    def contains(self, x: Any) -> bool:
        arr = np.asarray(x, dtype=self.dtype)
        return arr.shape == self.shape and bool(np.all(arr >= self.low) and np.all(arr <= self.high))

    def __repr__(self) -> str:
        return f"BoxSpace(shape={self.shape}, dtype={self.dtype.name})"


class Stepper:
    """A model stepped by the caller: `step(u) -> y` with the real-time machinery, without a clock.

    Inputs are the live controls of the model (heat sources, voltage and current sources, drive references, motors,
    valves, PID set-points, ...) named 'Component | label'; outputs are result channels named 'Component | channel'.
    `inputs` / `outputs` choose which ones the arrays of `step` hold (default: all). A value stays set until it is set
    again; an input never set keeps the model's own function of time. One `step` is one study step `dt`.
    Long native calls (`__init__`, `step`, `advance`, `reset`) release the Python GIL.
    """

    def __init__(self, project_json: str, case: int = 0, inputs: Optional[Sequence[str]] = None, outputs: Optional[Sequence[str]] = None):
        self._s = _native.Stepper(project_json, case)
        self.input_info: List[dict] = json.loads(self._s.inputs())
        self.output_info: List[dict] = json.loads(self._s.outputs())
        in_names = [i["name"] for i in self.input_info]
        out_names = [o["name"] for o in self.output_info]
        self._in = list(range(len(in_names))) if inputs is None else [_find(in_names, n, "input") for n in inputs]
        self._out = list(range(len(out_names))) if outputs is None else [_find(out_names, n, "output") for n in outputs]
        self.input_names = [in_names[i] for i in self._in]
        self.output_names = [out_names[i] for i in self._out]

    @property
    def dt(self) -> float:
        """Study step [s] of one `step`."""
        return self._s.dt()

    @property
    def t_end(self) -> float:
        return self._s.t_end()

    @property
    def time(self) -> float:
        return self._s.time()

    @property
    def can_reset_in_place(self) -> bool:
        """True when `reset()` can restore the `t = 0` snapshot in-place without re-assembling."""
        return bool(self._s.can_reset_in_place())

    @property
    def input_low(self) -> np.ndarray:
        return np.array([self.input_info[i]["min"] for i in self._in], dtype=np.float64)

    @property
    def input_high(self) -> np.ndarray:
        return np.array([self.input_info[i]["max"] for i in self._in], dtype=np.float64)

    def outputs(self) -> np.ndarray:
        """The selected outputs now."""
        return np.frombuffer(self._s.sample_selected(self._out), dtype="<f8").copy()

    def reset(self) -> np.ndarray:
        """Back to time 0 (fast in-place restore when supported, full rebuild fallback otherwise); returns the outputs."""
        self._s.reset()
        return self.outputs()

    def reset_in_place(self) -> Tuple[np.ndarray, bool]:
        """Back to time 0; returns `(outputs, used_in_place)`."""
        used = bool(self._s.reset_in_place())
        return self.outputs(), used

    def reset_full(self) -> np.ndarray:
        """Forces full re-assembly back to time 0; returns the outputs."""
        self._s.reset_full()
        return self.outputs()

    def set_gravity(self, g: Sequence[Number]) -> None:
        """Updates gravity `[gx, gy, gz]` [m/s^2] in-place without rebuilding."""
        arr = np.asarray(g, dtype=float).reshape(-1)
        if arr.size != 3:
            raise ValueError(f"gravity needs 3 components, got {arr.size}")
        self._s.set_gravity([float(arr[0]), float(arr[1]), float(arr[2])])

    def set_case_param(self, name: str, value: Number) -> None:
        """Updates a numeric case parameter for the active case (applied on next `reset()`)."""
        self._s.set_case_param(str(name), float(value))

    def set_param(self, component: str, key: str, value: Number) -> None:
        """Updates a numeric component parameter by name and key (applied on next `reset()`)."""
        self._s.set_param(str(component), str(key), float(value))

    def _set(self, u: Union[None, Mapping[str, Number], Sequence[Number], np.ndarray]) -> None:
        if u is None:
            return
        if isinstance(u, Mapping):
            for k, v in u.items():
                self._s.set_input(self._in[_find(self.input_names, k, "input")], float(v))
            return
        vals = np.asarray(u, dtype=float).reshape(-1)
        if vals.size != len(self._in):
            raise ValueError(f"{vals.size} input value(s) given, {len(self._in)} expected: {self.input_names}")
        for i, v in zip(self._in, vals):
            self._s.set_input(i, float(v))

    def _step_selected_with_time(
        self,
        u: Union[Sequence[Number], np.ndarray],
        count: int,
    ) -> Tuple[np.ndarray, float]:
        vals = np.ascontiguousarray(np.asarray(u, dtype="<f8").reshape(-1), dtype="<f8")
        if vals.size != len(self._in):
            raise ValueError(f"{vals.size} input value(s) given, {len(self._in)} expected: {self.input_names}")
        raw, t = self._s.step_selected(self._in, vals.tobytes(), count, self._out)
        return np.frombuffer(raw, dtype="<f8").copy(), float(t)

    def step(self, u: Union[None, Mapping[str, Number], Sequence[Number], np.ndarray] = None, n: int = 1) -> np.ndarray:
        """Sets the inputs `u` (an array in the order of `input_names`, a dict, or None to keep them), takes `n` steps, returns the outputs."""
        count = max(1, int(n))
        if u is not None and not isinstance(u, Mapping):
            obs, _t = self._step_selected_with_time(u, count)
            return obs
        self._set(u)
        self._s.step_n(count)
        return self.outputs()

    def advance(self, seconds: float, u=None) -> np.ndarray:
        """Advances by `seconds` (a multiple of `dt`) with the inputs `u` held."""
        self._set(u)
        self._s.advance(seconds)
        return self.outputs()

    def sensor_names(self) -> List[Tuple[str, str]]:
        """Raw-capturing perception sensors (`sens_camera` / `sens_lidar` with `store_raw = true`), as `(name, kind)` pairs."""
        return list(self._s.sensor_names())

    def camera_rgba(self, name: str) -> Optional[np.ndarray]:
        """Latest RGBA8 frame of color camera `name` as `(H, W, 4)` `uint8`, or `None` when no frame has arrived yet."""
        return _decode_camera_rgba(self._s.camera_rgba(str(name)))

    def camera_depth(self, name: str) -> Optional[np.ndarray]:
        """Latest depth frame of depth camera `name` as `(H, W)` `float32` [m], or `None` when no frame has arrived yet."""
        return _decode_camera_depth(self._s.camera_depth(str(name)))

    def lidar_points(self, name: str) -> Optional[np.ndarray]:
        """Latest LiDAR XYZI point cloud of `name` as `(N, 4)` `float32` (`x, y, z` [m], intensity), or `None` when none yet."""
        return _decode_lidar_points(self._s.lidar_points(str(name)))

    def log(self) -> List[str]:
        """Warnings of the solvers since the last call."""
        return list(self._s.take_log())


class Env:
    """Gymnasium-style environment around a `Stepper` (no hard gymnasium dependency).

    * `reset(seed=None, options=None) -> (obs, info)`; `step(action) -> (obs, reward, terminated, truncated, info)`.
    * `observation_space` / `action_space`: lightweight `BoxSpace` instances; call `as_gymnasium()` for a genuine
      `gymnasium.Env` wrapper when `gymnasium` is installed.
    * observations: the selected outputs; actions: the selected inputs, clipped to the range of the controls
      (`action_low`, `action_high`).
    * `reward(obs, action, time) -> float` (default 0); `terminated` when an observation is not finite, `truncated` at
      `t_end` (default: the end time of the study).
    * `action_repeat` study steps are taken per `step`.
    """

    def __init__(self, stepper: Stepper, reward: Optional[Callable[[np.ndarray, np.ndarray, float], float]] = None, t_end: Optional[float] = None, action_repeat: int = 1):
        self.stepper = stepper
        self.reward = reward
        self.t_end = stepper.t_end if t_end is None else float(t_end)
        self.action_repeat = max(1, int(action_repeat))
        self.action_low = stepper.input_low
        self.action_high = stepper.input_high
        self.observation_names = list(stepper.output_names)
        self.action_names = list(stepper.input_names)
        self._np_random = np.random.default_rng()
        self._observation_space = BoxSpace(
            low=np.full(len(self.observation_names), -np.inf, dtype=np.float64),
            high=np.full(len(self.observation_names), np.inf, dtype=np.float64),
        )
        self._action_space = BoxSpace(low=self.action_low, high=self.action_high)

    @property
    def dt(self) -> float:
        """Simulated time of one `step` [s]."""
        return self.stepper.dt * self.action_repeat

    @property
    def observation_space(self) -> BoxSpace:
        return self._observation_space

    @property
    def action_space(self) -> BoxSpace:
        return self._action_space

    def reset(self, seed: Optional[int] = None, options: Optional[Mapping[str, Any]] = None) -> Tuple[np.ndarray, dict]:
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
            self._action_space.seed(seed)
            self._observation_space.seed(seed)
        if isinstance(options, Mapping) and options.get("full_reset"):
            obs = self.stepper.reset_full()
            used_in_place = False
        else:
            obs, used_in_place = self.stepper.reset_in_place()
        return obs, {"time": 0.0, "in_place_reset": used_in_place}

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), self.action_low, self.action_high)
        obs, t = self.stepper._step_selected_with_time(a, self.action_repeat)
        r = float(self.reward(obs, a, t)) if self.reward is not None else 0.0
        terminated = bool(not np.all(np.isfinite(obs)))
        truncated = bool(t >= self.t_end - 1e-9 * max(1.0, self.t_end))
        return obs, r, terminated, truncated, {"time": t}

    def sensor_names(self) -> List[Tuple[str, str]]:
        """Raw-capturing perception sensors (`sens_camera` / `sens_lidar` with `store_raw = true`), as `(name, kind)` pairs."""
        return self.stepper.sensor_names()

    def camera_rgba(self, name: str) -> Optional[np.ndarray]:
        """Latest RGBA8 frame of color camera `name` as `(H, W, 4)` `uint8`, or `None`."""
        return self.stepper.camera_rgba(name)

    def camera_depth(self, name: str) -> Optional[np.ndarray]:
        """Latest depth frame of depth camera `name` as `(H, W)` `float32` [m], or `None`."""
        return self.stepper.camera_depth(name)

    def lidar_points(self, name: str) -> Optional[np.ndarray]:
        """Latest LiDAR XYZI point cloud of `name` as `(N, 4)` `float32`, or `None`."""
        return self.stepper.lidar_points(name)

    def close(self) -> None:
        """No-op for Gymnasium API compatibility."""

    def as_gymnasium(self):
        """Returns a genuine `gymnasium.Env` wrapper around this environment (requires `gymnasium` installed)."""
        try:
            import gymnasium as gym
        except ImportError as e:  # pragma: no cover
            raise ImportError("as_gymnasium() requires gymnasium: pip install gymnasium") from e

        inner = self

        class _GymEnv(gym.Env):
            metadata = {"render_modes": []}

            def __init__(self) -> None:
                super().__init__()
                self._inner = inner
                self.observation_space = gym.spaces.Box(
                    low=inner.observation_space.low.copy(),
                    high=inner.observation_space.high.copy(),
                    dtype=np.float64,
                )
                self.action_space = gym.spaces.Box(
                    low=inner.action_space.low.copy(),
                    high=inner.action_space.high.copy(),
                    dtype=np.float64,
                )

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                return self._inner.reset(seed=seed, options=options)

            def step(self, action):
                return self._inner.step(action)

            def close(self):
                self._inner.close()

        return _GymEnv()


class VecEnv:
    """Rayon-parallel CPU vectorized environment owning `num_envs` (`1..=256`) independent `CoSim` instances.

    * All `num_envs` environments step and reset in parallel across CPU cores in Rust via Rayon with the Python GIL
      released, using fast in-place `t = 0` resets whenever the model supports them.
    * `reset(indices=None, seed=None, options=None) -> (obs, infos)` where `obs` has shape `(num_envs, obs_dim)`.
    * `step(actions) -> (obs, rewards, terminateds, truncateds, infos)` returning stacked NumPy arrays:
      - `obs`: `float64` of shape `(num_envs, obs_dim)`
      - `rewards`: `float64` of shape `(num_envs,)`
      - `terminateds`: `bool` of shape `(num_envs,)`
      - `truncateds`: `bool` of shape `(num_envs,)`
      - `infos`: dict with `"time"` (`float64` of shape `(num_envs,)`)
    * `reward(obs, actions, times) -> ndarray` takes batched arrays `(N, obs_dim), (N, act_dim), (N,)` and returns
      a 1D `float64` array of shape `(N,)` (default: zeros).
    * Exposes Gymnasium-compatible `observation_space`, `action_space`, `single_observation_space`,
      `single_action_space` without requiring `gymnasium`, plus `as_gymnasium()` when `gymnasium` is installed.
    """

    def __init__(
        self,
        project_json: str,
        num_envs: int,
        case: int = 0,
        inputs: Optional[Sequence[str]] = None,
        outputs: Optional[Sequence[str]] = None,
        reward: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
        t_end: Optional[float] = None,
        action_repeat: int = 1,
        auto_reset: bool = False,
    ):
        n = int(num_envs)
        if n < 1 or n > 256:
            raise ValueError(f"num_envs must be in 1..=256, got {num_envs}")
        self._v = _native.NativeVecEnv(project_json, n, int(case))
        self.num_envs = n
        self.input_info: List[dict] = json.loads(self._v.inputs())
        self.output_info: List[dict] = json.loads(self._v.outputs())
        in_names = [i["name"] for i in self.input_info]
        out_names = [o["name"] for o in self.output_info]
        self._in = list(range(len(in_names))) if inputs is None else [_find(in_names, name, "input") for name in inputs]
        self._out = list(range(len(out_names))) if outputs is None else [_find(out_names, name, "output") for name in outputs]
        self._v.set_selection(self._in, self._out)
        self.action_names = [in_names[i] for i in self._in]
        self.observation_names = [out_names[i] for i in self._out]
        self.action_low = np.array([self.input_info[i]["min"] for i in self._in], dtype=np.float64)
        self.action_high = np.array([self.input_info[i]["max"] for i in self._in], dtype=np.float64)
        self.reward = reward
        self.t_end = self._v.t_end() if t_end is None else float(t_end)
        self.action_repeat = max(1, int(action_repeat))
        self.auto_reset = bool(auto_reset)
        self._np_random = np.random.default_rng()

        obs_dim = len(self._out)
        self._single_observation_space = BoxSpace(
            low=np.full(obs_dim, -np.inf, dtype=np.float64),
            high=np.full(obs_dim, np.inf, dtype=np.float64),
        )
        self._single_action_space = BoxSpace(low=self.action_low, high=self.action_high)
        self._observation_space = BoxSpace(
            low=np.full((self.num_envs, obs_dim), -np.inf, dtype=np.float64),
            high=np.full((self.num_envs, obs_dim), np.inf, dtype=np.float64),
        )
        self._action_space = BoxSpace(
            low=np.broadcast_to(self.action_low, (self.num_envs, len(self._in))).copy(),
            high=np.broadcast_to(self.action_high, (self.num_envs, len(self._in))).copy(),
        )

    @property
    def dt(self) -> float:
        """Simulated time of one `step` [s]."""
        return self._v.dt() * self.action_repeat

    @property
    def times(self) -> np.ndarray:
        """Current simulation time [s] of each environment, shape `(num_envs,)`."""
        return np.frombuffer(self._v.times(), dtype="<f8").copy()

    @property
    def can_reset_in_place(self) -> bool:
        """True when all environments can restore their `t = 0` snapshot in-place."""
        return bool(self._v.can_reset_in_place())

    @property
    def single_observation_space(self) -> BoxSpace:
        return self._single_observation_space

    @property
    def single_action_space(self) -> BoxSpace:
        return self._single_action_space

    @property
    def observation_space(self) -> BoxSpace:
        return self._observation_space

    @property
    def action_space(self) -> BoxSpace:
        return self._action_space

    def outputs(self) -> np.ndarray:
        """Current stacked observations across all environments, shape `(num_envs, obs_dim)`."""
        obs_bytes, _ = self._v.sample()
        return np.frombuffer(obs_bytes, dtype="<f8").reshape(self.num_envs, len(self._out)).copy()

    def reset(
        self,
        indices: Optional[Sequence[int]] = None,
        seed: Optional[int] = None,
        options: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[np.ndarray, dict]:
        """Resets all environments (`indices=None`) or only the given environment indices in parallel via Rayon.

        Returns `(obs, infos)` with `obs.shape == (num_envs, obs_dim)` and
        `infos == {"time": ndarray(num_envs,), "in_place_reset": ndarray(num_envs, bool)}`.
        """
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
            self._action_space.seed(seed)
            self._single_action_space.seed(seed)
            self._observation_space.seed(seed)
            self._single_observation_space.seed(seed)
        if indices is None and isinstance(options, Mapping) and "indices" in options:
            indices = options["indices"]
        idx_arg = None if indices is None else [int(i) for i in indices]
        obs_bytes, times_bytes, in_place = self._v.reset(idx_arg)
        obs = np.frombuffer(obs_bytes, dtype="<f8").reshape(self.num_envs, len(self._out)).copy()
        times = np.frombuffer(times_bytes, dtype="<f8").copy()
        return obs, {"time": times, "in_place_reset": np.asarray(in_place, dtype=bool)}

    def _normalize_actions(self, actions: Any) -> np.ndarray:
        n_in = len(self._in)
        if n_in == 0:
            if actions is None:
                return np.empty((self.num_envs, 0), dtype=np.float64)
            arr = np.asarray(actions, dtype=np.float64)
            if arr.size != 0:
                raise ValueError(f"model has 0 selected inputs, got actions of shape {arr.shape}")
            return np.empty((self.num_envs, 0), dtype=np.float64)
        arr = np.asarray(actions, dtype=np.float64)
        if arr.ndim == 1 and n_in == 1 and arr.shape[0] == self.num_envs:
            arr = arr.reshape(self.num_envs, 1)
        elif arr.shape != (self.num_envs, n_in):
            raise ValueError(f"actions must have shape ({self.num_envs}, {n_in}), got {arr.shape}")
        return np.clip(arr, self.action_low, self.action_high)

    def step(self, actions: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Steps all `num_envs` environments in parallel across CPU cores via Rayon (GIL released).

        Returns `(obs, rewards, terminateds, truncateds, infos)` with stacked NumPy arrays.
        """
        a = self._normalize_actions(actions)
        obs_bytes, times_bytes = self._v.step(
            np.ascontiguousarray(a, dtype="<f8").tobytes(),
            self.action_repeat,
            True,
        )
        obs = np.frombuffer(obs_bytes, dtype="<f8").reshape(self.num_envs, len(self._out)).copy()
        times = np.frombuffer(times_bytes, dtype="<f8").copy()
        if self.reward is None:
            rewards = np.zeros(self.num_envs, dtype=np.float64)
        else:
            r = np.asarray(self.reward(obs, a, times), dtype=np.float64)
            if r.shape != (self.num_envs,):
                raise ValueError(f"VecEnv reward(obs, actions, times) must return shape ({self.num_envs},), got {r.shape}")
            rewards = r.copy()
        terminateds = ~np.all(np.isfinite(obs), axis=1)
        truncateds = times >= (self.t_end - 1e-9 * max(1.0, self.t_end))
        infos: Dict[str, Any] = {"time": times}
        if self.auto_reset:
            done = np.flatnonzero(terminateds | truncateds)
            if done.size > 0:
                infos["final_observation"] = obs.copy()
                infos["final_time"] = times.copy()
                reset_obs, reset_info = self.reset(indices=done.tolist())
                obs[done] = reset_obs[done]
                times[done] = reset_info["time"][done]
                infos["time"] = times
                infos["in_place_reset"] = reset_info["in_place_reset"]
        return obs, rewards, terminateds, truncateds, infos

    def set_gravity(self, g: Sequence[Number], env_index: Optional[int] = None) -> None:
        """Updates gravity `[gx, gy, gz]` [m/s^2] in-place on `env_index` (or all envs when `None`)."""
        arr = np.asarray(g, dtype=float).reshape(-1)
        if arr.size != 3:
            raise ValueError(f"gravity needs 3 components, got {arr.size}")
        g3 = [float(arr[0]), float(arr[1]), float(arr[2])]
        targets = range(self.num_envs) if env_index is None else [int(env_index)]
        for i in targets:
            self._v.set_gravity(i, g3)

    def set_case_param(self, name: str, value: Number, env_index: Optional[int] = None) -> None:
        """Updates a numeric case parameter on `env_index` (or all envs when `None`; applied on next reset)."""
        targets = range(self.num_envs) if env_index is None else [int(env_index)]
        for i in targets:
            self._v.set_case_param(i, str(name), float(value))

    def set_param(self, component: str, key: str, value: Number, env_index: Optional[int] = None) -> None:
        """Updates a numeric component parameter on `env_index` (or all envs when `None`; applied on next reset)."""
        targets = range(self.num_envs) if env_index is None else [int(env_index)]
        for i in targets:
            self._v.set_param(i, str(component), str(key), float(value))

    def sensor_names(self) -> List[Tuple[str, str]]:
        """Raw-capturing perception sensors (`sens_camera` / `sens_lidar` with `store_raw = true`), as `(name, kind)` pairs."""
        return list(self._v.sensor_names())

    def camera_rgba(self, name: str, stack: bool = True) -> Union[np.ndarray, List[Optional[np.ndarray]]]:
        """Latest RGBA8 frames of color camera `name` across all environments.

        Returns a stacked `(num_envs, H, W, 4)` `uint8` array when `stack=True` and every environment has a matching
        frame; otherwise returns a list of length `num_envs` containing `(H, W, 4)` `uint8` arrays or `None`.
        """
        cname = str(name)
        if stack:
            stacked = self._v.camera_rgba_stacked(cname)
            if stacked is not None:
                w, h, buf = stacked
                return np.frombuffer(buf, dtype=np.uint8).reshape(self.num_envs, int(h), int(w), 4)
        frames = [_decode_camera_rgba(raw) for raw in self._v.camera_rgba(cname)]
        return _maybe_stack(frames, stack)

    def camera_depth(self, name: str, stack: bool = True) -> Union[np.ndarray, List[Optional[np.ndarray]]]:
        """Latest depth frames of depth camera `name` across all environments.

        Returns a stacked `(num_envs, H, W)` `float32` [m] array when `stack=True` and every environment has a matching
        frame; otherwise returns a list of length `num_envs` containing `(H, W)` `float32` arrays or `None`.
        """
        cname = str(name)
        if stack:
            stacked = self._v.camera_depth_stacked(cname)
            if stacked is not None:
                w, h, buf = stacked
                return np.frombuffer(buf, dtype="<f4").reshape(self.num_envs, int(h), int(w))
        frames = [_decode_camera_depth(raw) for raw in self._v.camera_depth(cname)]
        return _maybe_stack(frames, stack)

    def lidar_points(self, name: str, stack: bool = True) -> Union[np.ndarray, List[Optional[np.ndarray]]]:
        """Latest LiDAR XYZI point clouds of `name` across all environments.

        Returns a stacked `(num_envs, N, 4)` `float32` array when `stack=True` and every environment has a scan with the
        same point count `N`; otherwise returns a list of length `num_envs` containing `(N_i, 4)` `float32` arrays or `None`.
        """
        cname = str(name)
        if stack:
            stacked = self._v.lidar_points_stacked(cname)
            if stacked is not None:
                n_pts, buf = stacked
                return np.frombuffer(buf, dtype="<f4").reshape(self.num_envs, int(n_pts), 4)
        scans = [_decode_lidar_points(raw) for raw in self._v.lidar_points(cname)]
        return _maybe_stack(scans, stack)

    def close(self) -> None:
        """No-op for Gymnasium API compatibility."""

    def as_gymnasium(self):
        """Returns a genuine `gymnasium.vector.VectorEnv` wrapper (requires `gymnasium` installed)."""
        try:
            import gymnasium as gym
        except ImportError as e:  # pragma: no cover
            raise ImportError("as_gymnasium() requires gymnasium: pip install gymnasium") from e

        inner = self

        class _GymVecEnv(gym.vector.VectorEnv):
            metadata = {"render_modes": []}

            def __init__(self) -> None:
                self._inner = inner
                self.num_envs = inner.num_envs
                self.single_observation_space = gym.spaces.Box(
                    low=inner.single_observation_space.low.copy(),
                    high=inner.single_observation_space.high.copy(),
                    dtype=np.float64,
                )
                self.single_action_space = gym.spaces.Box(
                    low=inner.single_action_space.low.copy(),
                    high=inner.single_action_space.high.copy(),
                    dtype=np.float64,
                )
                self.observation_space = gym.spaces.Box(
                    low=inner.observation_space.low.copy(),
                    high=inner.observation_space.high.copy(),
                    dtype=np.float64,
                )
                self.action_space = gym.spaces.Box(
                    low=inner.action_space.low.copy(),
                    high=inner.action_space.high.copy(),
                    dtype=np.float64,
                )
                self.closed = False

            def reset(self, *, seed=None, options=None):
                indices = options.get("indices") if isinstance(options, Mapping) else None
                return self._inner.reset(indices=indices, seed=seed, options=options)

            def step(self, actions):
                return self._inner.step(actions)

            def close(self, **kwargs):
                self.closed = True
                self._inner.close()

        return _GymVecEnv()


def open(path: str) -> Model:  # noqa: A001 - mirrors the builtin on purpose: pyomp.open("model.json")
    """Opens a model file (.json, .ompr, .vtkhdf, .h5)."""
    m = Model()
    m.call("open_model", path=str(path))
    return m


def load_example(name: str) -> Model:
    """Opens a built-in example by id, number or part of its name (`Model.call("list_examples")` lists them)."""
    m = Model()
    m.call("load_example", name=name)
    return m


def export_mlp_weights(
    layers: Sequence[Union[Mapping[str, Any], Tuple[Any, Any, str], Tuple[Any, Any]]],
    obs_mean: Optional[Sequence[float]] = None,
    obs_std: Optional[Sequence[float]] = None,
    act_scale: Optional[Sequence[float]] = None,
    act_bias: Optional[Sequence[float]] = None,
    path: Optional[str] = None,
) -> str:
    """Serialize dense MLP layers into the zero-dependency JSON format consumed by `ctl_onnx`.

    Each entry in `layers` may be either:
    - a mapping `{"weights": [[...]], "bias": [...], "activation": "tanh"}` (`weights` shaped `[out_dim, in_dim]`), or
    - a tuple `(weights, bias)` (activation defaults to `"linear"`) or `(weights, bias, activation)`.

    If `path` is given, writes the JSON string to that file and still returns it.
    """
    valid_acts = {"linear", "tanh", "relu", "sigmoid", "silu", "elu", "gelu"}
    encoded_layers: List[Dict[str, Any]] = []
    for idx, entry in enumerate(layers):
        if isinstance(entry, Mapping):
            weights = entry["weights"]
            bias = entry.get("bias")
            activation = str(entry.get("activation", "linear")).lower()
        elif isinstance(entry, tuple) and len(entry) in (2, 3):
            weights, bias = entry[0], entry[1]
            activation = str(entry[2]).lower() if len(entry) == 3 else "linear"
        else:
            raise ValueError(f"layer {idx}: expected dict or (weights, bias[, activation]) tuple")
        if activation not in valid_acts:
            raise ValueError(f"layer {idx}: unknown activation '{activation}'; valid: {sorted(valid_acts)}")
        w_mat = [[float(v) for v in row] for row in weights]
        if not w_mat or not w_mat[0]:
            raise ValueError(f"layer {idx}: weights must be a non-empty 2D [out_dim, in_dim] matrix")
        in_dim = len(w_mat[0])
        if any(len(row) != in_dim for row in w_mat):
            raise ValueError(f"layer {idx}: ragged weight matrix rows")
        b_vec = [0.0] * len(w_mat) if bias is None else [float(v) for v in bias]
        if len(b_vec) != len(w_mat):
            raise ValueError(f"layer {idx}: bias length {len(b_vec)} != out_dim {len(w_mat)}")
        encoded_layers.append({"weights": w_mat, "bias": b_vec, "activation": activation})

    payload: Dict[str, Any] = {"layers": encoded_layers}
    for key, vec in (
        ("obs_mean", obs_mean),
        ("obs_std", obs_std),
        ("act_scale", act_scale),
        ("act_bias", act_bias),
    ):
        if vec is not None:
            payload[key] = [float(v) for v in vec]
    text = json.dumps(payload, separators=(",", ":"))
    if path is not None:
        with _os_open_write(str(path)) as fh:
            fh.write(text)
    return text


def _os_open_write(path: str):
    import builtins
    import os

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return builtins.open(path, "w", encoding="utf-8")
