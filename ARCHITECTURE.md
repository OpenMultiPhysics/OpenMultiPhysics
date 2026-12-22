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

# 4. After editing code, see which of the 36 test modules & scorecard domains are impacted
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

OpenMultiPhysics is a Cargo workspace with 13 Rust crates plus 3 Git submodules:

| Path | Kind | Responsibility |
|---|---|---|
| `omp-core/` | Core solver crate | Headless 0D/1D/2D/3D multiphysics orchestration, model graph, pure-Rust solvers, CAD integration, FMI/WASM/streaming/pkg/attest runtime, and Chrono/Cantera C++ bridge bindings (`omp/bridge/`). |
| `omp-demos/` | Example library crate | Built-in multiphysics example registry (745 demos, organized by domain in `omp-demos/src/<domain>/<id>.rs` with `crate::demo_group!`). |
| `omp-render/` | GPU rendering crate | `wgpu` 3D path tracer, BVH traversal, denoiser/OIDN, HUD compositor, and native GPU sparse CSR/Krylov (`pde_gpu/`) and DFSPH (`sph_gpu.rs`) backends. |
| `omp/` | Facade crate & binaries | Desktop GUI (`omp`), headless CLI (`omp-cli`), MCP server (`omp-mcp`), streaming (`omp-stream`), remote worker (`omp-worker`), single-user server (`omp-server`), V&V scorecard, and C++ bridge sources (`omp/bridge/`). |
| `omp-shim/` | Launcher crate | Tiny zero-dependency multi-call launcher shim for Windows console tools. |
| `lbm/` | Helper crate (`omp-lbm`) | Cross-vendor CubeCL GPU Lattice Boltzmann CFD solver (D2Q9/D3Q19/D3Q27, LES, VOF, MHD, multi-GPU). |
| `mpm/` | Helper crate (`omp-mpm`) | Cross-vendor CubeCL GPU / CPU MLS-MPM continuum solver (sand, snow, elastoplasticity). |
| `vbd/` | Helper crate (`omp-vbd`) | Cross-vendor CubeCL GPU / CPU Vertex Block Descent solver (cloth, soft solids, cables). |
| `wbm/` | Library & app crate | Wave Based Method (WBM) Trefftz acoustics solver and standalone WBM viewer. |
| `cad/` | Library crate (`omp-cad`) | Embedded B-rep/NURBS CAD wrapper over `solidcraft/` and optional OpenCASCADE STEP/IGES import. |
| `omp-fmu/` | C-ABI crate | FMI 2.0 / 3.0 co-simulation FMU runtime library. |
| `pyomp/` | Python bindings | PyO3 Python SDK (`Model`, `Stepper`, Gymnasium `Env`, Rayon-parallel `VecEnv`). |
| `web/` | WASM crate (`omp-web`) | Browser-based `egui`/WebGL2 front end for single-user `omp-server`. |
| `chrono/` | Submodule (C++) | Project Chrono fork (Core, FEA, Modal, Multicore, Vehicle, Peridynamics, FSI-TDPF). |
| `cantera/` | Submodule (C++) | Cantera v3.2 chemical kinetics, thermodynamics, equilibrium, and flame library. |
| `solidcraft/` | Submodule (Rust) | Embedded parametric B-rep CAD kernel. |
| `scripts/` | Tooling | `dev.py` (developer CLI), dependency fetch/build scripts, packaging, perturbation & CI checks. |

---

## 3. End-to-End Simulation Lifecycle (`omp-core/src/`)

Every simulation (GUI, `omp-cli`, `pyomp`, `omp-fmu`, or `omp-mcp`) runs through the same pipeline:

```text
Model JSON / Demo Builder (omp-core/src/model.rs, omp-demos/src/)
        │
        ▼
1. Schema Migration (omp-core/src/migrate.rs)
        │  Upgrades older .omp.json files to the current format version
        ▼
2. Static Validation (omp-core/src/validate.rs, omp-core/src/library.rs)
        │  Checks component kinds, parameter bounds, port wiring, and study compatibility
        ▼
3. Domain Assembly (omp-core/src/assemble.rs + domain linkers)
        │  Splits the model graph into domain backends:
        │   • Chrono multibody/FEA via C++ ABI (omp-core/src/chrono.rs ↔ omp/bridge/)
        │   • Pure-Rust networks & PDEs (circuit/, mag/, thermal/, gas/, hyd/, refrig/, fe/, pde/, wbm/, sph/)
        │   • Out-of-process GPU helpers (cfd/ ↔ omp-lbm, mpm/ ↔ omp-mpm, vbd/ ↔ omp-vbd)
        ▼
4. Time Integration / Steady / Modal / Study Execution (omp-core/src/run.rs, omp-core/src/cosim.rs, omp-core/src/studies/)
        │  Multi-rate co-simulation loop, adaptive step control, event location, physics energy audit (audit.rs)
        ▼
5. Post-Processing, Export & Rendering (omp-core/src/post.rs, post3d/, io/, omp-render/src/, omp/src/diff.rs, omp/src/scorecard.rs)
           Result channels, 3D field probes, CSV/VTKHDF/OpenUSD/glTF/FMU export, path-traced stills/video
```

---

## 4. Physics Domain & Test Module Map

Integration tests live under `omp/tests/<module>/` (36 domain binaries) so you never need to compile the whole test suite to verify a focused change. Always run only the affected module(s):

```bash
cargo test --release -p omp --test <module>
cargo test --release -p omp --test <module> -- <test_name>
```

<!-- BEGIN:AREA_TEST_MAP -->
| Source Area | Primary Test Module(s) | Scorecard Domain(s) |
|---|---|---|
| `omp-core/src/assemble/`, `omp-core/src/chrono.rs`, `omp/bridge/`, `chrono/` | `core`, `mechanics`, `fea`, `solver`, `contact`, `vehicle`, `gas` | `Mechanics`, `FEA / Solids`, `FEA / Beams`, `Explicit`, `Modal`, `Chemistry` |
| `omp-core/src/fe/`, `omp-core/src/post.rs`, `omp-core/src/post3d/` | `fea`, `mesh`, `solver`, `core`, `post3d` | `FEA / Solids`, `FEA / Beams`, `Modal`, `Composites`, `Structural Post` |
| `omp-core/src/pde/` | `pde`, `fea`, `electrostatics`, `thermal`, `cfd` | `FEA / Solids`, `Thermal`, `Magnetics` |
| `omp-core/src/circuit/`, `omp-core/src/pcb/`, `omp-core/src/electrochem/` | `circuit`, `demos`, `pcb`, `thermal` | `Electrical`, `Electronics`, `Thermal` |
| `omp-core/src/mag/`, `omp-core/src/mhd/` | `magnetics`, `pde`, `demos`, `cfd` | `Magnetics` |
| `omp-core/src/thermal/`, `omp-core/src/am/` | `thermal`, `apps`, `fea`, `demos` | `Thermal`, `Electronics`, `FEA / Solids` |
| `omp-core/src/gas/`, `omp-core/src/chem/`, `omp-core/src/turbo/` | `gas`, `thermal`, `fea`, `demos` | `Gas / Acoustics`, `Chemistry` |
| `omp-core/src/refrig/` | `refrig`, `thermal` | `Refrigeration` |
| `omp-core/src/hyd/`, `omp-core/src/fluids/`, `omp-core/src/sph/` | `hydraulics`, `fluids`, `cfd`, `continuum` | — |
| `omp-core/src/cfd/`, `lbm/` | `cfd`, `fluids` | — |
| `omp-core/src/mpm/`, `mpm/`, `omp-core/src/vbd/`, `vbd/` | `continuum`, `cfd`, `contact`, `mechanics`, `fea` | — |
| `omp-core/src/wbm/`, `wbm/`, `omp-core/src/acoustics1d/`, `omp-core/src/acoustics/` | `acoustics`, `gas` | `Acoustics (WBM)`, `Gas / Acoustics`, `Psychoacoustics` |
| `omp-core/src/control/`, `omp-core/src/plc/`, `omp-core/src/robotics/`, `omp-core/src/sensors/` | `control`, `mechanics`, `demos` | `Mechanics` |
| `omp-core/src/bearing/`, `omp-core/src/gears/`, `omp-core/src/drivetrain/`, `omp-core/src/hydroelastic/`, `omp-core/src/tendon/`, `omp-core/src/impact/`, `omp-core/src/life/` | `mechanics`, `contact`, `life`, `circuit`, `vehicle`, `continuum`, `fea` | `Mechanics`, `FEA / Solids`, `Structural Post` |
| `omp-core/src/valvetrain/`, `omp-core/src/vehicle.rs` | `valvetrain`, `mechanics`, `vehicle` | `Mechanics` |
| `omp-core/src/geom/`, `cad/`, `solidcraft/` | `mesh`, `core`, `fea` | `CAD + Materials` |
| `omp-core/src/opt/`, `omp-core/src/topopt/`, `omp-core/src/rom/`, `omp-core/src/assimilate/` | `opt`, `topopt`, `demos`, `pde`, `rom`, `stream` | — |
| `omp-render/src/`, `omp-core/src/html3d/`, `omp-core/src/io/usd_crate.rs`, `omp-core/src/io/usd_import.rs`, `omp/src/usd_export.rs`, `omp-core/src/io/gltf_export.rs` | `render`, `post3d`, `core` | — |
| `omp-core/src/fmu_export.rs`, `omp-core/src/fmu_import.rs`, `omp-fmu/`, `omp-core/src/daq/`, `omp-core/src/stream/`, `omp-core/src/attest/`, `omp-core/src/pkg/`, `omp/src/mcp/` | `fmi`, `daq`, `stream`, `platform`, `core` | — |
| `omp-core/src/library.rs`, `omp-core/src/validate.rs`, `omp-core/src/model.rs`, `omp-core/src/migrate.rs`, `omp-demos/src/` | `core`, `demos`, `solver` | `Mechanics` |
<!-- END:AREA_TEST_MAP -->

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

One file per demo under `omp-demos/src/<domain>/<id>.rs`, registered inside `crate::demo_group! { ... }` in `omp-demos/src/<domain>/mod.rs` (with `<domain>::ENTRIES` listed in `GROUPS` in `omp-demos/src/lib.rs`):

```bash
python3 scripts/dev.py new demo my_demo_id --domain thermal --dim 0D --topic "Heat transfer" --complexity Simple --register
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

Key files: `omp-core/src/library.rs` (`CompDef`), `omp-core/src/docs.rs`, `omp-core/src/validate.rs`, the domain solver + `omp-core/src/assemble/` / `omp-core/src/cosim.rs`, `omp-demos/src/`, `omp/tests/<module>/`, and `BIBLIOGRAPHY.md`.

### D. Working on the `chrono/` Submodule or `omp/bridge/`

* Changes to `chrono/src/` are kept upstream-ready for [Project Chrono](https://projectchrono.org) (see `chrono/AGENTS.md`, format only changed lines with `git clang-format`).
* **Important ABI rule:** whenever `build/chrono` is rebuilt, **always rebuild the C++ bridge** (`python3 scripts/dev.py build --bridge` or `cmake --build "$(scripts/bridge_dir.sh)" --config Release`) before running `omp-cli` or tests, since Cargo does not automatically re-run CMake when only Chrono libraries change.

---

## 6. Build Profiles & Performance Notes

* **`--release` (default for local dev):** `opt-level = 1` for workspace crates with incremental compilation and no LTO, while dependencies and `wbm`/`omp-cad`/`lbm`/`mpm`/`vbd` stay at `opt-level = 3`. Keeps incremental Rust rebuilds fast while simulations remain quick.
* **`--profile dist` (benchmarks & packages):** `opt-level = 3` with thin LTO into `target/dist/`.
* Keep Cargo flags consistent across invocations (`cargo build --release -p omp ...` and `cargo test --release -p omp --test <module>`) so Cargo reuses compiled artifacts and avoids re-running `omp/build.rs`.
