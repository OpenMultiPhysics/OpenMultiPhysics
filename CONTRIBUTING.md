# Contributing to OpenMultiPhysics

Thank you for helping! This page summarizes what a contribution needs and how to verify your work quickly.
For a guided map of crates, physics modules, and the simulation pipeline, see [ARCHITECTURE.md](ARCHITECTURE.md);
for a worked end-to-end walkthrough of adding a new physics component (typed parameters, `DomainDescriptor`, icons, demos, and closed-form tests), see [Your First Component](omp-core/FIRST_COMPONENT.md);
for the user manual, see [omp/README.md](omp/README.md).

## Quick developer workflow

Use the zero-dependency developer CLI (`scripts/dev.py`, Python 3 standard library only) to check your
environment, enable commit hooks, build incrementally, and verify only the physics modules your change touches:

```bash
python3 scripts/dev.py doctor            # check toolchains, Chrono/Cantera, and build staleness
python3 scripts/dev.py setup             # shallow solidcraft init, prebuilt Chrono/Cantera, .githooks/
python3 scripts/dev.py build --omp       # smart incremental build of omp-cli (--gui / --bins for app)
python3 scripts/dev.py impact            # map git diff -> affected test modules & scorecard domains
python3 scripts/dev.py check             # run audit + affected tests + affected scorecard cases
python3 scripts/dev.py audit             # fast zero-compile checks (test/demo registration, DCO, hygiene)
python3 scripts/dev.py index --domain tendon --json   # compact domain/touchpoint/FFI/MCP map
python3 scripts/dev.py telemetry --scorecard-only --out TEST_OUTPUT/telemetry.json  # aggregate V&V JSON
```

To check whether a solver edit changes simulation results, save and diff a local baseline:

```bash
python3 scripts/dev.py baseline save before --affected
# ... edit solver and rebuild ...
python3 scripts/dev.py baseline diff before --md --fail-on-regression
```

To scaffold a new validation test, example demo, or component checklist (see [omp-core/FIRST_COMPONENT.md](omp-core/FIRST_COMPONENT.md) for the full step-by-step tutorial):

```bash
python3 scripts/dev.py new test thermal my_check
python3 scripts/dev.py new demo my_example --topic "Heat transfer" --dim 0D
python3 scripts/dev.py new component th_my_block --domain thermal
```

Opt-in git hooks (`.githooks/`) catch missing DCO sign-offs, non-conforming commit titles, unregistered tests
or demos, and force-staged gitignored files before you push:

```bash
python3 scripts/dev.py hooks install     # or `hooks uninstall` / `hooks status`
```

## License of contributions

OpenMultiPhysics is licensed under `MIT OR Apache-2.0`. Unless you state otherwise, a contribution that you
submit is licensed under the same terms, without additional conditions (inbound = outbound, as in section 5 of
the Apache License 2.0). Do not submit anything you cannot license that way.

## Sign off your commits

Every commit carries a Developer Certificate of Origin sign-off, which says that you wrote the change or have the
right to submit it under the project license (<https://developercertificate.org>):

```
git commit -s
```

This adds a `Signed-off-by: Your Name <you@example.com>` line.

## What not to submit

* Code, text, figures, tables, meshes, models or data copied from vendor manuals, tutorials or verification
  manuals, from standards (ISO, IPC, ASME, JEDEC, IEC, VDI, ...), or from software under a non-permissive license
  (GPL, AGPL, non-commercial, research-only or no license). Write the physics from the governing equations in
  your own words. An equation from a standard may be implemented; its tables and text may not be reproduced.
* Material, fluid and device data from commercial databases or restrictively licensed datasheets. Use generic
  values or open sources and cite them.
* Reverse-engineered proprietary software or file formats.

Cite your sources: the textbook, peer-reviewed paper or public report that a model, correlation or coefficient
comes from (author, year, journal), in a code comment and in the documentation. A new dependency is reported
with its license, and a permissive one (MIT, Apache-2.0, BSD, ISC, Zlib, BSL-1.0) needs its notice in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and a license text in `licenses/`.

Check results against analytic solutions, textbooks, open papers, experiments or public benchmarks.

## Commits and pull requests

Commit titles follow Conventional Commits: `type(scope): summary`, with the type one of `feat`, `fix`, `perf`,
`refactor`, `docs`, `test`, `build`, `ci`, `chore` (add `!` after the scope for a breaking change). The scope is
the area that changes (`solver`, `fea`, `thermal`, `circuit`, `gui`, `mcp`, `examples`, ...). The summary is
imperative, lower case, without a final period, at most 72 characters. The body says what was wrong or new, the
cause, the fix and how it was checked. One topic per commit; commit a test with the change it checks.

The `chrono/` submodule is a fork of Project Chrono and follows the upstream pull request guidelines of
`chrono/AGENTS.md` instead.

## Tests

Tests are grouped by physics module in `omp/tests/<module>/`. Compile and run the module that your change
touches:

```
cargo test --release -p omp --test <module>
cargo test --release -p omp --test <module> -- <test_name>
```

For example `--test thermal` or `--test circuit`. Add a test for a new component, solver change or fix, with a
tolerance that the numerics justify. Solver unit tests inside the core library run with
`cargo test --release -p omp-core --lib` (append `-- <filter>` to narrow to one test).

The app shows the models that the tests run on its **Tests** page. After you add or change such a test, refresh them
with `scripts/update_test_models.sh`. Call `run` or `run_case` of `omp/tests/common` in the test: these save the model.
The CAD parts of the examples are SolidCraft scripts in `omp-demos/parts`; `scripts/make_parts.sh <part>` turns a script
into its STEP file.

## Extending OpenMultiPhysics without a fork

Before forking OpenMultiPhysics or modifying `omp-core` sources, check whether one of the built-in extension
mechanisms fits your workflow. Every mechanism below works against an unmodified release or upstream crate:

| Goal | Mechanism | Where it lives | Trade-offs & limits |
|---|---|---|---|
| Sweep inputs, compare design variants, or drive studies from scripts | **Parameters & cases** (`CaseParam`, `ChoiceCaseParam`, `"[name]"` expressions) | `omp-core/src/model.rs`, GUI Case Setup, `pyomp`, `omp-cli` | Zero code; covers numeric and dropdown-choice variations across any study without touching topology. |
| Package a reusable multi-component subsystem with clean boundary ports | **Subassemblies** (`.ompsub.json`, `kind = "subassembly"`) | `omp-core/src/subassembly.rs` | Hierarchical nesting up to depth 16, promoted ports across any domain, exposed parameters; flattened before solve so solvers see zero overhead. |
| Inject custom control laws, material properties, pipe correlations (`f`, `h`), 2D PDE sources, or KPIs | **WebAssembly `usercode`** (`wasmi` sandbox; `.wasm` / `.wat`) | `omp-core/src/usercode/`, SDK in `omp-core/src/usercode/sdk/README.md` | Deterministic, portable, fuel- and memory-bounded (no filesystem/network access). Native shared libraries (`.so`/`.dylib`/`.dll`) use the same ABI but require `OMP_ALLOW_NATIVE_USERCODE=1` and run unsandboxed. |
| Co-simulate a black-box plant or controller exported from another tool | **FMU import** (FMI 2.0 / 3.0 Co-Simulation via `ctl_fmu`, or Model Exchange via `ChExternalFmu`) | `omp-core/src/fmu_import.rs` | Pure-Rust Co-Simulation loader (`libloading`); fixed zero-order-hold stepping at the signal-graph sample step `dt`. |
| Distribute versioned subassemblies, devices, materials, assemblies, or models | **Packages (`pkg`)** (`omp-pkg.json` manifest + SHA-256 verification) | `omp-core/src/pkg/` | Immutable semantic versions resolved from local folders, Git repositories, or OCI registries into `<config>/pkg/installed/`. |
| Add custom V&V check sets, streaming transports, or GPU solver backends from a separate Rust crate | **Runtime registration hooks** (process-wide Rust API in `omp-core`) | `omp-core/src/attest/checks.rs`, `omp-core/src/stream/endpoint.rs`, `omp-core/src/pde/gpu/mod.rs`, `omp-core/src/sph/gpu.rs` | Requires a small Rust wrapper binary that depends on `omp-core` (and/or `omp`) and registers hooks at startup; built-in check sets and URL schemes cannot be overwritten. |

### Runtime registration hooks in `omp-core`

An external Rust crate can depend on `omp-core` (or `omp`) and register additional capabilities at process startup without patching `omp-core`:

* **`omp_core::domain_registry::register_domain(desc)`** (`omp-core/src/domain_registry.rs`): registers an out-of-tree `DomainDescriptor` (component definitions, validator, per-attribute help, channel notes, and optional schema migration hook) through the exact same path as built-in domains; see [omp-core/FIRST_COMPONENT.md](omp-core/FIRST_COMPONENT.md#option-b--out-of-tree-domain-external-rust-crate-zero-fork). Built-in domain IDs cannot be overwritten.
* **`omp_core::attest::checks::register_check_set(id, standard, title, run)`** (`omp-core/src/attest/checks.rs`): registers an additional V&V evidence-pack check set visible to `omp-cli attest list`, `omp-cli attest run --check <id>`, the `all` set, and the MCP `attest_model` tool. Re-registering a custom `id` replaces it; built-in check set ids are rejected.
* **`omp_core::stream::endpoint::register_scheme(prefixes, connect)`** (`omp-core/src/stream/endpoint.rs`): registers a custom `Transport` constructor for additional `omp-stream --endpoint` URL prefixes (for example `"mybus://"`). Consulted after built-in schemes (`ws-listen://`, `ws://`, `mqtt://`).
* **`omp_core::pde::gpu::register_backend(backend)`** (`omp-core/src/pde/gpu/mod.rs`): registers a `GpuBackend` (`status`, `try_solve_f64`) for GPU-accelerated sparse CSR/Krylov PDE solves (used by `omp-render::pde_gpu`).
* **`omp_core::sph::gpu::register_backend(backend)`** (`omp-core/src/sph/gpu.rs`): registers a `SphGpuBackend` (`available`, `device_name`, `solve_density`, `solve_divergence`) for GPU-accelerated DFSPH fluid solves (used by `omp-render::sph_gpu`).
