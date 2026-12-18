# Modifications in this fork

This repository is a modified copy of SolidCraft (https://github.com/tangency-labs/solidcraft),
based on upstream tag `v0.66.0` (commit `6cadd4bc4ecbb1de6221fe4bfca0c13580e90b8d`). It keeps the
whole upstream workspace and adds the crate `crates/omp-embed` (package `solidcraft-embed`), with
which a host application embeds CAD documents and the CAD workbench (`solidcraft-ui-egui`).

It is not an official SolidCraft release and is not endorsed by the SolidCraft maintainers.

## Licenses

* The code, including the changes listed here and `crates/omp-embed`, stays under the MIT License or
  the Apache License 2.0, at your option (`LICENSE-MIT`, `LICENSE-APACHE`).
* The vendored SolidCore kernel (`solidcore/`) stays under the Apache License 2.0, with its own
  `LICENSE` and `NOTICE`. The vendored `vendor/egui` (MIT OR Apache-2.0) and `vendor/winit`
  (Apache-2.0) keep their own license files.
* `LICENSE-BRAND` is unchanged and still governs the SolidCraft name, logo, app icon and icon
  artwork. This fork removes that artwork from the source tree it builds and replaces it with
  neutral artwork of its own under MIT OR Apache-2.0; it does not grant any right to use the
  SolidCraft name or marks.
* `NOTICE` is kept as published upstream. `ATTRIBUTION.md` and `attribution/pending/` have the rows
  of the replaced and removed artwork updated.

## Removed

* `assets/branding/` (wordmarks, logos, brand guidelines)
* `assets/icons/app/` (application icons) and `assets/icons/documents/` (document file icons)
* `assets/styles/web/` (the web loading screen with the SolidCraft mark)
* `crates/look/icons/design/svg/`: every upstream icon master (replaced, see below)

Tools that package the stand-alone applications expect these files; they are not used here.

## Changed

* `crates/look/icons/design/svg/`: all 582 icon masters are new drawings, made from analytic geometry
  in the colour roles of `crates/color/inputs/palette.toml` by
  `crates/look/icons/design/tools/author/draw_icons.py`. The upstream artwork was not used.
* `crates/look/Cargo.toml`: SPDX `license` updated to `(MIT OR Apache-2.0) AND OFL-1.1` to reflect the
  replaced neutral icon artwork (IBM Plex fonts remain SIL OFL 1.1).
* `crates/look/icons/design/review.json`: the acceptance records of the upstream artwork are removed.
* `crates/look/src/glyphs.rs`: the code-drawn application mark is a neutral cube.
* `crates/viewport/src/app_icon.rs`: the application icon is a transparent placeholder.
* `crates/ui-egui/src/lib.rs`: `SolveApp::host_fonts`, for a host that installs the fonts itself.
* `crates/ui-egui/src/dialogs.rs`, `crates/ui-egui/src/issue_report.rs`: an embedded editor does not
  offer to report issues to the SolidCraft project.
* `Cargo.lock`: the new crate.

## Added

* `crates/omp-embed` (`solidcraft-embed`): a headless CAD document (`SolidCraftHost`) with bodies,
  persistent face names, joints, motion links, sketches and parameters in SI units; theme synchronization
  (`sync_theme`); and the embedded workbench (`EmbeddedCadEditor`, feature `editor-ui`).
* `crates/look/icons/design/tools/author/draw_icons.py` and `glyph_kit.py`: the icon drawings
  (MIT OR Apache-2.0).
