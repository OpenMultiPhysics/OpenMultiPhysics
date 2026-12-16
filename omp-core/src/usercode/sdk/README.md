# User-code SDK

A user-code module extends OpenMultiPhysics without recompiling it: a PI controller or any control law
(`ctl_wasm` block), a material property law, a heat transfer or friction correlation, a source term or a KPI.
The plugin ABI (version 1), the entry points and the sandbox are documented in
[`omp-core/src/usercode/mod.rs`](../mod.rs) (`cargo doc --open -p omp`).

Pick the way to write a module:

| way | needs | sandbox |
|---|---|---|
| WAT text (see [`examples/`](../examples)) | nothing | yes |
| Rust to WebAssembly ([`guest-rust/`](guest-rust)) | `rustup target add wasm32-unknown-unknown` | yes |
| C to WebAssembly ([`c/`](c)) | clang with the `wasm32` target | yes |
| C / Rust to a native shared library ([`c/`](c)) | a C compiler | **no**, needs `OMP_ALLOW_NATIVE_USERCODE=1` |

## Use a module

* `ctl_wasm` control block: set **User-code module** to the path of the `.wasm` / `.wat` file (or `builtin:pi`), **Parameters**
  to the numbers passed to `omp_init`, and the number of wired inputs / outputs. The block calls `omp_step` with
  `[t, dt, u1 .. un]` once per sample of the signal graph.
* Relative paths are searched in the working folder, then in `OMP_USERCODE_DIR`.
* Limits of a WebAssembly module: fuel per call (a runaway loop ends with a "fuel exhausted" error), 16 MiB of
  memory, no imports (no files, network, clock; a module that imports anything is rejected).

## Rules for a module

* Inputs and outputs are doubles in SI units; the module owns its state in its own memory.
* `omp_abi_version` must return 1 and `omp_alloc(n)` must return an 8-byte aligned address with room for `n` doubles
  (WebAssembly only; a static scratch area is fine) or 0 to refuse.
* Return 0 on success. A non-zero status, a trap or a non-finite result stops the run with a message that names the
  module and the entry point.
* Keep the work per call small: the default budget is 10 million instructions per call.
