# OpenMultiPhysics Architecture & Contributor Map

This guide is a fast orientation map for developers contributing to OpenMultiPhysics. It explains where each subsystem lives, how a model flows from JSON to simulation results, which test module verifies which physics code, and how to use the developer CLI (`scripts/dev.py`) for day-to-day work.

---

## 1. Quick Developer Loop (`scripts/dev.py`)

`scripts/dev.py` is a zero-dependency Python 3 CLI (standard library only, works on macOS, Linux, and Windows Git Bash) that automates the most error-prone steps of working in a large multiphysics codebase:

```bash
# 1. Verify prerequisites, native libraries (Chrono, Cantera, OCCT), and build staleness
python3 scripts/dev.py doctor

# 2. One-time onboarding: fetch prebuilt Chrono/Cantera and enable opt-in git hooks
python3 scripts/dev.py setup

# 3. Incremental build (rebuilds bridge automatically if stale, plus omp binaries)
python3 scripts/dev.py build --omp          # or --all to include GPU helpers

# 4. After editing code, see which of the 41 test modules & scorecard domains are impacted
python3 scripts/dev.py impact

# 5. Run static checks + affected integration tests + affected V&V scorecard domains
python3 scripts/dev.py check

# 6. Compare physics results before/after a solver edit
python3 scripts/dev.py baseline save before --affected
# ... edit solver ...
python3 scripts/dev.py build --omp
python3 scripts/dev.py baseline diff before --md --fail-on-regression
```

For fast zero-compile checks (unregistered test files, unregistered demos, DCO sign-off, Conventional Commits, license hygiene):

```bash
python3 scripts/dev.py audit
```

---

## 2. Repository & Workspace Layout

OpenMultiPhysics is a Cargo workspace with 9 Rust crates plus 3 Git submodules:

| Path | Kind | Responsibility |
|---|---|---|
| `omp/` | Core crate & binaries | Main desktop GUI (`omp`), headless CLI (`omp-cli`), MCP server (`omp-mcp`), streaming (`omp-stream`), remote worker (`omp-worker`), server (`omp-server`), all 0D/1D/2D/3D multiphysics orchestration, pure-Rust solvers, and C++ bridge (`omp/bridge/`). |
| `lbm/` | Helper crate (`omp-lbm`) | Cross-vendor CubeCL GPU Lattice Boltzmann CFD solver (D2Q9/D3Q19/D3Q27, LES, VOF, MHD, multi-GPU). |
| `mpm/` | Helper crate (`omp-mpm`) | Cross-vendor CubeCL GPU / CPU MLS-MPM continuum solver (sand, snow, elastoplasticity). |
| `vbd/` | Helper crate (`omp-vbd`) | Cross-vendor CubeCL GPU / CPU Vertex Block Descent solver (cloth, soft solids, cables). |
| `wbm/` | Library & app crate | Wave Based Method (WBM) Trefftz acoustics solver and standalone WBM viewer. |
| `cad/` | Library crate (`omp-cad`) | Embedded B-rep/NURBS CAD wrapper over `solidcraft/` and optional OpenCASCADE STEP/IGES import. |
| `omp-fmu/` | C-ABI crate | FMI 2.0 / 3.0 co-simulation FMU runtime library. |
| `pyomp/` | Python bindings | PyO3 Python SDK (`Model`, `Stepper`, Gymnasium `Env`, Rayon-parallel `VecEnv`). |
| `web/` | WASM crate (`omp-web`) | Browser-based `egui`/WebGL2 front end for `omp-server`. |
| `chrono/` | Submodule (C++) | Project Chrono fork (Core, FEA, Modal, Multicore, Vehicle, Peridynamics, FSI-TDPF). |
| `cantera/` | Submodule (C++) | Cantera v3.2 chemical kinetics, thermodynamics, equilibrium, and flame library. |
| `solidcraft/` | Submodule (Rust) | Embedded parametric B-rep CAD kernel. |
| `scripts/` | Tooling | `dev.py` (developer CLI), dependency fetch/build scripts, packaging, perturbation & CI checks. |

---

## 3. End-to-End Simulation Lifecycle (`omp/src/`)

Every simulation (GUI, `omp-cli`, `pyomp`, `omp-fmu`, or `omp-mcp`) runs through the same pipeline:

```text
Model JSON / Demo Builder (omp/src/model.rs, omp/src/demos/)
        │
        ▼
1. Schema Migration (omp/src/migrate.rs)
        │  Upgrades older .omp.json files to the current format version
        ▼
2. Static Validation (omp/src/validate.rs, omp/src/library.rs)
        │  Checks component kinds, parameter bounds, port wiring, and study compatibility
        ▼
3. Domain Assembly (omp/src/assemble.rs + domain linkers)
        │  Splits the model graph into domain backends:
        │   • Chrono multibody/FEA via C++ ABI (omp/src/chrono.rs ↔ omp/bridge/)
        │   • Pure-Rust networks & PDEs (circuit/, mag/, thermal_net.rs, gas/, hyd/, refrig/, fe/, pde/, wbm/, sph/)
        │   • Out-of-process GPU helpers (cfd/ ↔ omp-lbm, mpm/ ↔ omp-mpm, vbd/ ↔ omp-vbd)
        ▼
4. Time Integration / Steady / Modal / Study Execution (omp/src/run.rs, omp/src/cosim.rs, omp/src/studies/)
        │  Multi-rate co-simulation loop, adaptive step control, event location, physics energy audit (audit.rs)
        ▼
5. Post-Processing, Export & Rendering (omp/src/post.rs, post3d/, export.rs, hdf5.rs, render/, diff.rs, scorecard.rs)
           Result channels, 3D field probes, CSV/VTKHDF/OpenUSD/glTF/FMU export, path-traced stills/video
```

---

## 4. Physics Domain & Test Module Map

Integration tests live under `omp/tests/<module>/` (41 domain binaries) so you never need to compile the whole test suite to verify a focused change. Always run only the affected module(s):

```bash
cargo test --release -p omp --test <module>
cargo test --release -p omp --test <module> -- <test_name>
```

| Source Area | Primary Test Module(s) | Scorecard Domain(s) |
|---|---|---|
| `omp/src/assemble.rs`, `omp/src/chrono.rs`, `omp/bridge/`, `chrono/` | `mechanics`, `fea`, `contact`, `solver` | `Mechanics`, `FEA / Solids`, `FEA / Beams`, `Modal`, `Explicit` |
| `omp/src/fe/`, `omp/src/post.rs`, `omp/src/post3d/` | `fea`, `mesh`, `post3d` | `FEA / Solids`, `FEA / Beams`, `Modal`, `Composites`, `Structural Post` |
| `omp/src/pde/` (`solid/`, `fvm/`, `gpu/`) | `pde`, `fea`, `electrostatics`, `thermal`, `cfd` | `FEA / Solids`, `Thermal`, `Magnetics` |
| `omp/src/circuit/`, `omp/src/pcb/`, `omp/src/electrochem/` | `circuit`, `pcb`, `edrive_audio_grid`, `verticals_am_echem_mhd` | `Electrical`, `Electronics` |
| `omp/src/mag/`, `omp/src/mhd/` | `magnetics`, `pde`, `verticals_am_echem_mhd` | `Magnetics` |
| `omp/src/thermal_net.rs`, `radiation.rs`, `pcm.rs`, `psychro.rs`, `delphi_dc.rs`, `am/` | `thermal`, `apps`, `verticals_am_echem_mhd` | `Thermal`, `Electronics` |
| `omp/src/gas/`, `omp/src/chem/`, `omp/src/turbo/` | `gas`, `verticals_em_opt_solid_turbo` | `Gas / Acoustics`, `Chemistry` |
| `omp/src/refrig/` | `refrig`, `thermal` | `Refrigeration` |
| `omp/src/hyd/`, `omp/src/fluids/`, `omp/src/sph/` | `hydraulics`, `fluids`, `cfd` | — |
| `omp/src/cfd/`, `lbm/` | `cfd`, `lbm_verticals` | — |
| `omp/src/mpm/`, `mpm/`, `omp/src/vbd/`, `vbd/` | `cfd`, `fea`, `contact`, `mechanics` | — |
| `omp/src/wbm/`, `wbm/`, `omp/src/acoustics1d/`, `psychoacoustics.rs`, `audio.rs` | `acoustics`, `edrive_audio_grid` | `Acoustics (WBM)`, `Psychoacoustics` |
| `omp/src/control*.rs`, `omp/src/plc/`, `omp/src/robotics/`, `omp/src/sensors/` | `control`, `mechanics`, `vertical_components` | `Mechanics` |
| `omp/src/bearing/`, `gears/`, `drivetrain/`, `hydroelastic/`, `tendon/`, `impact/`, `life/` | `mechanics`, `contact`, `life` | `Mechanics` |
| `omp/src/valvetrain/`, `omp/src/vehicle.rs` | `valvetrain`, `vehicle` | `Mechanics` |
| `omp/src/geom/`, `cad/`, `solidcraft/` | `mesh`, `core` | `CAD + Materials` |
| `omp/src/opt/`, `omp/src/topopt/`, `omp/src/rom/`, `omp/src/assimilate/` | `opt`, `topopt`, `rom` | — |
| `omp/src/render/`, `html3d/`, `usd_*.rs`, `gltf_export.rs` | `render`, `core` | — |
| `omp/src/fmu_*.rs`, `omp-fmu/`, `daq/`, `stream/`, `attest/`, `pkg/`, `mcp/` | `fmi`, `daq`, `stream`, `platform`, `core` | — |
| `omp/src/library.rs`, `validate.rs`, `model.rs`, `migrate.rs`, `demos/` | `core`, `demos` | — |

Tip: you never have to look this up manually — `python3 scripts/dev.py impact` computes it automatically from your `git diff`.

---

## 5. Common Contribution Recipes

### A. Adding a Validation Test

One test per file inside `omp/tests/<module>/`, registered in `omp/tests/<module>/main.rs`:

```bash
python3 scripts/dev.py new test thermal my_analytic_check --desc "Verify 1D lumped RC decay"
```

This creates `omp/tests/thermal/my_analytic_check.rs` using `crate::common::*` helpers and inserts `mod my_analytic_check;` alphabetically in `omp/tests/thermal/main.rs`. Always compare against a closed-form analytical solution, conservation law, or open published reference with tolerances justified by the discretization.

### B. Adding an Example Demo

One file per demo under `omp/src/demos/<demo_id>.rs`, registered inside `demos! { ... }` in `omp/src/demos/mod.rs`:

```bash
python3 scripts/dev.py new demo my_demo_id --dim 0D --topic "Heat transfer" --complexity Simple --register
```

Keep the model-map layout clean (left-to-right flow, minimal crossing lines), include the analytic check in the model description, and verify with:

```bash
target/release/omp-cli check my_demo_id
target/release/omp-cli run my_demo_id
```

### C. Adding or Extending a Physics Component

Run the tailored checklist generator so none of the touchpoints are missed:

```bash
python3 scripts/dev.py new component th_my_block --domain thermal
```

Key files: `omp/src/library.rs` (`CompDef`), `omp/src/docs.rs`, `omp/src/validate.rs`, the domain solver + `omp/src/assemble.rs` / `cosim.rs`, `omp/src/demos/`, `omp/tests/<module>/`, and `BIBLIOGRAPHY.md`.

### D. Working on the `chrono/` Submodule or `omp/bridge/`

* Changes to `chrono/src/` are kept upstream-ready for [Project Chrono](https://projectchrono.org) (see `chrono/AGENTS.md`, format only changed lines with `git clang-format`).
* **Important ABI rule:** whenever `build/chrono` is rebuilt, **always rebuild the C++ bridge** (`python3 scripts/dev.py build --bridge` or `cmake --build "$(scripts/bridge_dir.sh)" --config Release`) before running `omp-cli` or tests, since Cargo does not automatically re-run CMake when only Chrono libraries change.

---

## 6. Build Profiles & Performance Notes

* **`--release` (default for local dev):** `opt-level = 1` for workspace crates with incremental compilation and no LTO, while dependencies and `wbm`/`omp-cad`/`lbm`/`mpm`/`vbd` stay at `opt-level = 3`. Keeps incremental Rust rebuilds fast while simulations remain quick.
* **`--profile dist` (benchmarks & packages):** `opt-level = 3` with thin LTO into `target/dist/`.
* Keep Cargo flags consistent across invocations (`cargo build --release -p omp ...` and `cargo test --release -p omp --test <module>`) so Cargo reuses compiled artifacts and avoids re-running `omp/build.rs`.
