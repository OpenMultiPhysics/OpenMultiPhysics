# pyomp: the OpenMultiPhysics Python SDK

`pyomp` builds, runs and steps OpenMultiPhysics models from Python. It is a PyO3 extension module (`pyomp._native`) over
the same library the application, `omp-cli` and the MCP server use, plus a small Python layer that returns NumPy arrays
and pandas tables.

```python
import pyomp as po

m = po.Model("rc")                                  # or po.open("model.json"), po.load_example("el_buck")
m.add_component("th_heat_source", name="Heater", params={"P": 500})
m.add_component("th_mass", name="Plant", params={"mode": "Heat capacity", "c": 500, "T0": 300})
m.connect("Heater", "Plant", interface_a="node", interface_b="node")
m.set_study(kind="transient", t_end=100, dt=0.25)

res = m.run()                                       # run_study on the active cases
t, T = res.time(), res["Plant | temperature"]       # NumPy arrays
```

## What it offers

| Area | API |
|---|---|
| Open / create | `Model(name)`, `po.open(path)` (`.json`, `.ompr`, `.vtkhdf`, `.h5`), `po.load_example(id)` |
| CRUD | `add_component`, `remove_component`, `set_params`, `connect`, `disconnect`, `set_study`, `set_case_param`, `add_case`, `update_case`, `validate`, `summary`; any other tool through `Model.call(tool, **args)` (`po.tools()`, `Model.tool_info(name)`) |
| Cases and studies | case parameters (`"[name]"` in attributes), `run(cases=...)`, `sweep(param, values, outputs)` to a pandas DataFrame |
| Results | `Results`: `time()`, `get(channel, case)` / `res["Component \| channel"]` as NumPy arrays, `metrics()`, `to_frame()` (pandas), `export_vtkhdf()`, `save()` (compressed HDF5 `.ompr`) |
| Physics-AI datasets | `Model.export_dataset(path)`: `.npz`, `.h5` (h5py), `.parquet` / `.csv`, native `.ompr` / `.vtkhdf`. X = case parameters, Y = channel histories of all cases |
| Real-time / RL / co-simulation | `Model.stepper()` -> `Stepper.step(u) -> y`, `Model.env()` -> Gymnasium-style `Env` (`as_gymnasium()`), `Model.vec_env(num_envs)` -> Rayon-parallel `VecEnv` |
| Perception & DLPack | `sensor_names()`, `camera_rgba(name)`, `camera_depth(name)`, `lidar_points(name)` on `Stepper` / `Env` / `VecEnv`; zero-copy `as_dlpack(arr)` / `CpuTensor` (`__dlpack__`) |
| FMI | `Model.export_fmu(path, version="2.0" or "3.0")`, see below |

The editing functions are the tools of the AI assistant and the MCP server (the tool layer in `omp/src/mcp/tools.rs`),
so every component kind, attribute and study setting of the application is available and a new library component needs
no change in `pyomp`. Arguments and results are exactly those the tools document (`Model.tool_info("add_component")`).

### `step(u) -> y` and Rayon-parallel `VecEnv`

`Stepper` is `omp::cosim::CoSim`: the assembly and the live controls of the interactive real-time mode (`omp-core/src/realtime/mod.rs`)
without a clock or a thread. Inputs are the live controls of the model (heat sources, voltage / current sources, drive
references, motors, valves, PID set-points, ...), named `"Component | label"`; outputs are result channels, named
`"Component | channel"`. A set input is held until set again, an input never set keeps the function of time of the model.
One `step` is one study step `dt` (`Env(action_repeat=n)` and `VecEnv(action_repeat=n)` take `n` per action). The model
must have a Transient study. `examples/rl_step_loop.py` tunes a proportional controller by random search with it.

`Stepper.reset()` uses a fast in-place `t = 0` snapshot restore (`CoSim::reset_in_place`) whenever all active domains
support in-place checkpointing (Chrono bodies, joints, shafts, FEA / multiphysics solids, and lumped thermal networks),
falling back transparently to full re-assembly when another co-simulated domain is present, contacts are active at reset
time, or parameters were mutated via `set_case_param` / `set_param`.

`Model.vec_env(num_envs, ...)` creates `1..=256` independent `CoSim` instances in Rust (`NativeVecEnv`) and steps/resets
all of them in parallel across CPU cores via Rayon with the Python GIL released, returning stacked NumPy arrays
`(obs, rewards, terminateds, truncateds, infos)`. Both `Env` and `VecEnv` expose lightweight Gymnasium-compatible
`observation_space` / `action_space` (`BoxSpace`) with no hard `gymnasium` dependency, plus `as_gymnasium()` to wrap
them as genuine `gymnasium.Env` / `gymnasium.vector.VectorEnv` objects when `gymnasium` is installed.
`examples/rl_to_multiphysics_sim2real.py` demonstrates parallel CEM policy search on `VecEnv`, zero-copy DLPack
observation hand-off, `ctl_onnx` JSON weight export, and closed-loop mechanical + motor-thermal sim-to-real validation.

### Live Perception Buffers & Zero-Copy DLPack

When a `sens_camera` or `sens_lidar` component has `store_raw = True` (and Chrono::Sensor is built with a ray-tracing
backend), `Stepper`, `Env`, and `VecEnv` expose the latest live perception buffers with the Python GIL released during
native extraction:

* `sensor_names()` -> list of `(component_name, kind)` tuples for raw-capturing sensors.
* `camera_rgba(name)` -> `(H, W, 4)` `uint8` RGBA8 image (or `None` before the first frame). On `VecEnv`, returns a
  stacked `(num_envs, H, W, 4)` array when every environment has a matching frame (or a per-env list otherwise).
* `camera_depth(name)` -> `(H, W)` `float32` depth image in meters (or `None`; stacked `(num_envs, H, W)` on `VecEnv`).
* `lidar_points(name)` -> `(N, 4)` `float32` XYZI point cloud in the sensor frame (or `None`; stacked `(num_envs, N, 4)`
  on `VecEnv` when all scans share `N`, otherwise a per-env list).

`pyomp.as_dlpack(arr)` wraps any native-endian NumPy array (observations, images, depth maps, point clouds) in a
zero-copy CPU `CpuTensor` implementing `__dlpack__(stream=None)` and `__dlpack_device__() -> (1, 0)` (`kDLCPU = 1`) via
the standard `DLManagedTensor` `PyCapsule` ABI. It hands memory directly to `numpy.from_dlpack`, `torch.from_dlpack`, or
`jax.dlpack.from_dlpack` without copying or requiring PyTorch/JAX at import time, keeping the backing array alive until
the consumer releases the capsule.

### Datasets

`examples/parameter_sweep_pandas.py` sweeps a case parameter and writes `X = [g]`, `Y = temperature histories` to a
NumPy file. For fields (VTKHDF / ParaView) or the complete model with results use the `.ompr` / `.vtkhdf` suffix, written by the
native compressed HDF5 writer (`omp-core/src/io/hdf5.rs`).

### FMI

`Model.export_fmu("plant.fmu", version="3.0")` calls the `export_fmu` tool: the model becomes an FMI 2.0 or 3.0 Co-Simulation
FMU whose inputs are the live controls, outputs the result channels and parameters the case parameters (dropdown case
parameters are String parameters: string parameter switching). The FMU needs the `omp-fmu` library
(a wheel carries it; from a source build `cargo build --release -p omp-fmu`, found through `OMP_FMU_LIB` or next to the executable). The exported
FMU is self-contained when the library comes from a wheel or a package (`lib/fmu`): the libraries around it are packed into `binaries/<platform>/`
(`OMP_FMU_NO_BUNDLE=1` packs the library alone). Importing an FMU into a model is the
`ctl_fmu` control block. Details: [`omp/README.md`](../omp/README.md#fmi-functional-mock-up-units), chapter "FMI (Functional Mock-up Units)".

## Building and installing

Requires Python 3.9+, NumPy, a Rust toolchain and a built Chrono tree (`scripts/build_chrono.sh`), like the application.

```bash
pip install maturin
maturin develop --release -m pyomp/Cargo.toml        # into the active virtual environment
python pyomp/examples/rl_step_loop.py
pytest pyomp/tests                                   # skipped when the native module is not built
```

`maturin develop` links the module against the bridge libraries (`libomp_chrono`, `libomp_cantera`) and Chrono of the build
tree with rpaths, so it runs in place. A redistributable wheel needs those libraries inside it: copy them (and the Chrono, Cantera
and MKL libraries `scripts/package.sh` puts under `lib/<group>/`) to `pyomp/libs/` before `maturin build`; the module looks
there (`$ORIGIN/libs`, `@loader_path/libs`; on Windows `pyomp/libs` is added with `os.add_dll_directory`, and
`OMP_LIB_DIRS` lists more directories). Chrono's data directory is found as for the application (`OMP_CHRONO_DATA`).

CI (`.github/workflows/build.yml`) builds the redistributable wheel on Linux, macOS and Windows right after the package:

```bash
maturin build --release -m pyomp/Cargo.toml --out target/wheels
python scripts/repair_pyomp_wheel.py --wheel target/wheels/pyomp-*.whl --package dist/OpenMultiPhysics-<version>-<os>-<arch> \
    --out dist/wheels --plat-tag auto
```

The repair script puts the libraries of the package (`lib/<group>/*`, flat) into `pyomp/libs`, the Chrono and Cantera data into
`pyomp/data`, the `omp-fmu` library next to them (`Model.export_fmu` finds it there and packs it, with all libraries around it,
into the FMU), and replaces the build tree rpaths of the module by `$ORIGIN/libs` / `@loader_path/libs`. The wheel therefore needs
nothing outside itself; CI installs it in a fresh environment with no library search path and runs `pyomp/tests`.
`scripts/ci_pyomp_check.py` is the check CI runs. PyPI upload is the guarded job `publish-pypi` (repository variable `PYPI_PUBLISH`).

The extension is built with `abi3-py39`: one wheel per platform serves Python 3.9 and later.

## Limits

* Long native calls (`run_study`, `Stepper` construction/stepping/reset, `VecEnv` stepping/reset) release the Python GIL;
  each `Stepper` and `VecEnv` guards its solver state with an exclusive `Mutex` so no two threads access the same Chrono
  system concurrently.
* `Stepper.reset()` / `VecEnv.reset()` restore in-place when eligible (Chrono mechanics/FEA + lumped thermal, zero active
  contacts at reset time); models using other co-simulated domains or mutated via `set_case_param` / `set_param` fall back
  to full re-assembly automatically.
* Steps are fixed: `dt` of the study. Variable inputs are held per step (zero-order hold).
* Only a Transient study can be stepped.
