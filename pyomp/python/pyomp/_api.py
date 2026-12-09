"""Python layer of pyomp: models, results and stepped simulation on top of the native extension.

Everything the model editor does goes through the tool layer of OpenMultiPhysics (the one the AI assistant and the MCP
server use), so a new component kind or study option needs no change here. Results come back as NumPy arrays; tables are
pandas DataFrames when pandas is installed.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from . import _native

__all__ = ["Model", "Results", "Stepper", "Env", "open", "load_example", "tools"]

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

    def export_vtkhdf(self, path: str, case: int = 0) -> str:
        """Writes the fields of a case as a ParaView VTKHDF file."""
        return self._s.export_vtkhdf(case, str(path))

    def save(self, path: str) -> None:
        """Saves the model with all results as compressed HDF5 (.ompr)."""
        self._s.save_results(str(path))


class Model:
    """An OpenMultiPhysics model: create it, edit components, parameters, connections, cases and the study, run it.

        m = Model("rc")
        m.add_component("th_mass", name="Plant", params={"mode": "Heat capacity", "c": 500, "T0": 300})
        m.connect("Heater", "Plant", interface_a="node", interface_b="node")
        m.set_study(kind="transient", t_end=250, dt=0.5)
        res = m.run()

    `call(tool, **arguments)` runs any tool of the model editor and returns its text; the methods below are shortcuts for
    the common ones (`tools()` lists all of them, `tool_info(name)` documents one).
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

    def set_case_param(self, name: str, values: Union[Number, Sequence[Number]], unit: Optional[str] = None, description: Optional[str] = None) -> str:
        """A case parameter, one value per case (a list longer than the number of cases adds cases). Attributes use it as '[name]'."""
        if isinstance(values, (int, float, np.number)):
            return self.call("set_case_param", name=name, value=float(values), unit=unit, description=description)
        return self.call("set_case_param", name=name, values=[float(v) for v in values], unit=unit, description=description)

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


class Stepper:
    """A model stepped by the caller: `step(u) -> y` with the real-time machinery, without a clock.

    Inputs are the live controls of the model (heat sources, voltage and current sources, drive references, motors,
    valves, PID set-points, ...) named 'Component | label'; outputs are result channels named 'Component | channel'.
    `inputs` / `outputs` choose which ones the arrays of `step` hold (default: all). A value stays set until it is set
    again; an input never set keeps the model's own function of time. One `step` is one study step `dt`.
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
    def input_low(self) -> np.ndarray:
        return np.array([self.input_info[i]["min"] for i in self._in])

    @property
    def input_high(self) -> np.ndarray:
        return np.array([self.input_info[i]["max"] for i in self._in])

    def outputs(self) -> np.ndarray:
        """The selected outputs now."""
        y = np.frombuffer(self._s.sample(), dtype="<f8")
        return y[self._out]

    def reset(self) -> np.ndarray:
        """Back to time 0 (the model is assembled again); returns the outputs."""
        self._s.reset()
        return self.outputs()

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

    def step(self, u: Union[None, Mapping[str, Number], Sequence[Number], np.ndarray] = None, n: int = 1) -> np.ndarray:
        """Sets the inputs `u` (an array in the order of `input_names`, a dict, or None to keep them), takes `n` steps, returns the outputs."""
        self._set(u)
        for _ in range(max(1, int(n))):
            self._s.step()
        return self.outputs()

    def advance(self, seconds: float, u=None) -> np.ndarray:
        """Advances by `seconds` (a multiple of `dt`) with the inputs `u` held."""
        self._set(u)
        self._s.advance(seconds)
        return self.outputs()

    def log(self) -> List[str]:
        """Warnings of the solvers since the last call."""
        return list(self._s.take_log())


class Env:
    """Gymnasium-style environment around a `Stepper` (no gymnasium dependency).

    * `reset(seed=None) -> (obs, info)`; `step(action) -> (obs, reward, terminated, truncated, info)`.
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

    @property
    def dt(self) -> float:
        """Simulated time of one `step` [s]."""
        return self.stepper.dt * self.action_repeat

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, dict]:
        obs = self.stepper.reset()
        return obs, {"time": 0.0}

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), self.action_low, self.action_high)
        obs = self.stepper.step(a, n=self.action_repeat)
        t = self.stepper.time
        r = float(self.reward(obs, a, t)) if self.reward is not None else 0.0
        terminated = bool(not np.all(np.isfinite(obs)))
        truncated = bool(t >= self.t_end - 1e-9 * max(1.0, self.t_end))
        return obs, r, terminated, truncated, {"time": t}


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
