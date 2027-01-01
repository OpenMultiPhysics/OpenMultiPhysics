# `omp-demos`: OpenMultiPhysics Example Library

`omp-demos` contains the built-in multiphysics example library for OpenMultiPhysics: **773 registered models** spanning mechanics, 3D involute gears, FEA, contact, vehicles, robotics, PLC virtual commissioning, circuits, power electronics, PCB, magnetics, optics, full-wave RF electromagnetics, thermal networks, additive manufacturing, CFD (LBM, SPH, FVM), MPM, VBD, gas dynamics, chemistry, electric propulsion, refrigeration, hydraulics, acoustics, optimization, topology optimization, PINO neural operators, inverse problems, and co-simulation.

Splitting the example builders into `omp-demos` keeps `omp-core` and `omp-fmu` fast to compile when working on solver internals.

## Structure

* `src/lib.rs`: defines `Demo`, `Complexity` (`Simple`, `Intermediate`, `Advanced`, `Flagship`), the `demos! { ... }` registry macro, the builder helper `B`, and `omp_demos::register()` (which wires the library into `omp_core::demo_registry`).
* `src/<demo_id>.rs`: one Rust source file per example model, returning a `Project` constructed via the builder API (`B`).

## Adding and Verifying an Example

Scaffold a new example file and register it in `src/lib.rs` using the developer CLI:

```bash
python3 scripts/dev.py new demo my_demo_id --dim 0D --topic "Heat transfer" --complexity Simple --register
```

Keep the model-map layout clean (left-to-right signal/energy flow, minimal crossing wires), include the governing check or reference in the model description, and verify with:

```bash
target/release/omp-cli check my_demo_id
target/release/omp-cli run my_demo_id
cargo test --release -p omp --test demos
```

See [`../ARCHITECTURE.md`](../ARCHITECTURE.md) and [`../CONTRIBUTING.md`](../CONTRIBUTING.md) for full contributor conventions.

## License

Dual-licensed under the [MIT License](../LICENSE-MIT) or the [Apache License 2.0](../LICENSE-APACHE), at your option (SPDX: `MIT OR Apache-2.0`). See [`../NOTICE`](../NOTICE), [`../TRADEMARKS.md`](../TRADEMARKS.md), and [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
