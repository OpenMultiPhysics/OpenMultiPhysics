# Modifications in this fork

This repository is a modified copy of SolidCraft (https://github.com/tangency-labs/solidcraft),
based on upstream commit `0e745cf18244a80ef90789da8f533696f1b0fdf7`. It is reduced to the crates
that a host application needs to embed the parametric CAD engine and its egui UI kit, and adds the
crate `crates/omp-embed` (package `solidcraft-embed`), a facade for such hosts.

It is not an official SolidCraft release and is not endorsed by the SolidCraft maintainers.

## Licenses

* The code, including the changes listed here and `crates/omp-embed`, stays under the MIT License or
  the Apache License 2.0, at your option (`LICENSE-MIT`, `LICENSE-APACHE`).
* The vendored SolidCore kernel (`solidcore/`) stays under the Apache License 2.0, with its own
  `LICENSE` and `NOTICE`.
* `LICENSE-BRAND` is unchanged and still governs the SolidCraft name, logo, app icon and icon
  artwork. This fork removes the brand assets (`assets/branding`, `assets/icons`, `crates/look`,
  the web loading logo) and replaces the code-drawn application mark with a neutral placeholder;
  it does not grant any right to use the SolidCraft name or marks.
* `NOTICE` and `ATTRIBUTION.md` are kept as published upstream. Entries in `ATTRIBUTION.md` for
  files removed here no longer apply to this tree.

Each modified file carries a first-line notice ("Modified in the solidcraft-embedded fork").

## Removed

* Applications, tools and packaging: `apps/`, `xtask/`, `packaging/`, `examples/`.
* Vendored third-party forks: `vendor/` (patched egui and winit, the Open CASCADE C ABI module).
  The UI kit builds against upstream egui instead.
* Crates that embedded hosts do not use: `ui-egui`, `look` (brand icon artwork), `gpu`,
  `viewport-gpu`, `viewport-egui`, `window-gpu`, `control-egui`, `exchange`, `mcp`, `mcp-server`,
  `craft-plugin-wasm`, `design-preview`, `display-units`, `ui-text-macros`, `space-mouse`,
  `threedx-client`, `kernel-probe`, `testkit`.
* Part of the documentation, test data and assets: `docs/design`, `docs/book`,
  `docs/screenshots`; the `tests/` corpora (kernel cases, oracle, SSI corpus, action matrix,
  fixtures); `assets/` branding, app and file icons, platform files, locales, fonts, samples and
  models, and the web loading screen (`assets/styles/web`, which showed the SolidCraft mark).
  The remaining `docs/`, `tests/` and `assets/` files are upstream's and unchanged.

## Changed

* `Cargo.toml`: the workspace lists only the remaining crates; no `vendor/` exclusion.
* `crates/*/package_inputs.rs` (doc, engine, feature-sheet-metal, io, kernel-solidcore): the
  workspace is detected without `xtask/`, and inputs that are not present are skipped.
* `crates/io/build.rs`: `rerun-if-changed` is printed only for paths that exist.
* `crates/engine/Cargo.toml`: no default features; the wasm plugin runtime is not built.
* `crates/kernel-solidcore/Cargo.toml`: the Open CASCADE comparison backend and the kernel probe
  tests are not built (`backend-occt` is an empty feature).
* `crates/io/Cargo.toml`, `crates/sketch/Cargo.toml`: the test-only `solidcraft-testkit` dependency
  is removed.
* `crates/ui-kit`: builds against upstream egui. Cap-height optical centering helpers live in
  `text.rs` (no adjustment), the GPU backdrop blur is always reported as unavailable, the 3D mouse
  re-export, system clipboard reading, native window ownership hooks and the macOS menu bar are
  removed or stubbed.
* `crates/viewport/src/app_icon.rs`: the application mark is replaced by a neutral placeholder.

## Added

* `crates/omp-embed` (`solidcraft-embed`): host facade with the embedded document host, the egui
  ribbon / shortcut UI and original geometric icons (no brand artwork).
