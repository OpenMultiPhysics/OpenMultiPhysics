# `omp-core`: OpenMultiPhysics Core Solver Kernel

`omp-core` is the headless multiphysics simulation library at the center of OpenMultiPhysics. It holds the model graph, component library, schema migration, static validation, multi-domain co-simulation engine, pure-Rust physics solvers, CAD integration, and C++ bridge bindings for Project Chrono and Cantera.

It is intentionally kept free of `omp-demos`, `omp-render` (`wgpu`), and desktop GUI (`eframe`/`egui`) dependencies so headless targets (`omp-fmu`, `pyomp`, and incremental solver builds) compile only the simulation kernel.

## Crate Responsibilities

| Area | Key Modules |
|---|---|
| Model graph, schema & validation | `src/model.rs`, `src/library.rs`, `src/validate.rs`, `src/migrate.rs`, `src/subassembly.rs`, `src/docs.rs` |
| Assembly, co-simulation & studies | `src/assemble.rs`, `src/cosim.rs`, `src/run.rs`, `src/studies/`, `src/audit.rs`, `src/realtime.rs` |
| Multibody, FEA, mechanics & robotics | `src/chrono.rs` (links `../omp/bridge/`), `src/fe/`, `src/pde/`, `src/robotics/`, `src/control.rs`, `src/control_blocks.rs`, `src/plc/`, `src/sensors/`, `src/bearing/`, `src/gears/`, `src/drivetrain/`, `src/hydroelastic/`, `src/tendon/`, `src/impact/`, `src/life/`, `src/valvetrain/`, `src/vehicle.rs` |
| Electrical, magnetics, optics, RF & echem | `src/circuit/`, `src/pcb/`, `src/electrochem/`, `src/mag/`, `src/mhd/`, `src/optics/`, `src/rf/` |
| Thermal, fluids, CFD, gas & acoustics | `src/thermal_net.rs`, `src/radiation.rs`, `src/pcm.rs`, `src/psychro.rs`, `src/delphi_dc.rs`, `src/am/`, `src/biomed/`, `src/gas/`, `src/chem/`, `src/turbo/`, `src/refrig/`, `src/fluids/`, `src/hyd/`, `src/hydro/`, `src/sph/`, `src/cfd/`, `src/mpm/`, `src/vbd/`, `src/wbm/`, `src/acoustics1d/`, `src/psychoacoustics.rs`, `src/audio.rs` |
| Optimization, UQ, ROM & assimilation | `src/opt/`, `src/topopt/`, `src/rom/`, `src/assimilate/` |
| Geometry, CAD & post-processing | `src/geom/`, `src/geom2d.rs`, `src/post.rs`, `src/post3d/`, `src/usd_crate.rs`, `src/usd_import.rs`, `src/gltf_export.rs`, `src/html3d/`, `src/hdf5.rs`, `src/export.rs` |
| Extensibility & platform runtime | `src/usercode/` (`wasmi` sandbox), `src/fmu_export.rs`, `src/fmu_import.rs`, `src/daq/`, `src/stream/`, `src/attest/`, `src/pkg/` |

Detailed equations, component reference tables, and assumptions live in the domain guides under `src/<domain>/README_*.md` (indexed in [`../README.md`](../README.md) and [`../omp/README.md`](../omp/README.md)).

## C++ Bridge Linkage

`omp-core/build.rs` sets `links = "omp_bridge"` and exports `DEP_OMP_BRIDGE_*` metadata so downstream crates (`omp`, `omp-fmu`, `pyomp`) locate the compiled Chrono and Cantera bridge libraries without duplicating CMake configuration.

## Runtime Extension Hooks

External crates can register additional capabilities with `omp-core` at process startup without patching `omp-core`:

* `omp_core::attest::checks::register_check_set` (`src/attest/checks.rs`) — custom V&V evidence-pack check sets.
* `omp_core::stream::endpoint::register_scheme` (`src/stream/endpoint.rs`) — custom `omp-stream` transport URL schemes.
* `omp_core::pde::gpu::register_backend` (`src/pde/gpu/mod.rs`) — GPU sparse CSR/Krylov PDE backend (wired by `omp-render`).
* `omp_core::sph::gpu::register_backend` (`src/sph/gpu.rs`) — GPU DFSPH fluid backend (wired by `omp-render`).
* `omp_core::preflight::register_gpu_probe` (`src/preflight.rs`) — runtime GPU adapter probing.

See [`../CONTRIBUTING.md`](../CONTRIBUTING.md#extending-openmultiphysics-without-a-fork) for guidance on choosing an extension point.

## Building and Testing

```bash
# Run solver unit tests inside omp-core
cargo test --release -p omp-core --lib

# Run a focused physics integration test module (hosted in omp/tests/)
cargo test --release -p omp --test thermal
```

## License

Dual-licensed under the [MIT License](../LICENSE-MIT) or the [Apache License 2.0](../LICENSE-APACHE), at your option (SPDX: `MIT OR Apache-2.0`). See [`../NOTICE`](../NOTICE), [`../TRADEMARKS.md`](../TRADEMARKS.md), and [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
